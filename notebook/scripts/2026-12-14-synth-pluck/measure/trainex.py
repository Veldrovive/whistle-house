"""How loud are the plucked notes of training examples against what is under them, next to
the real clips? All through the `hum-log` front end (what the model sees).

Generator: `ExampleGenerator` with `config_for_mix("pretrain", ("whistle", "hum",
"pluck"), "room", aux=("speech",))` (the pretrain recipe of `pluck-add-pretrain`, notebook
2026-12-04-pluck-class.md section 4) with `window_s` 4.5 (harmonic_long) and every share
but `p_synth_pluck` set to 0, so every example is a synthetic pluck example. Its interferers
here are the mic negatives of the train split (speech, noise, music, silence on this mic)
and synthetic pseudo-speech; on lgn9 the pretrain also drew MUSAN / ESC-50 / DEMAND, which
are not on this Mac. The interferer's level is set by the SNR drawn against the clean
signal (-3..25 dB, broadband), so that part does not depend on which interferer it is.

`example()` is re-done step by step here (same calls, same order, same probabilities, as
of 2026-12-14) to keep the parts apart: the notes (after saturate / reverb / channel), the
interferer, the floor; the mix-level EQ and channel are applied to each part with the same
draw. Per note (onset after the 1 s warm-up, at least 0.35 s before the end):
  note_db     front-end value at the note's pitch 0.1 s after its onset, in the full mix
  under_db    the same in (interferer + floor) alone, median over onset .. onset + 0.3 s
  room_db     the same in the floor alone
Real clips: note_db the same; under_db = room_db = median of the frames before the pluck.
Also the example's level (active_level_db, dBFS) and the floor (dBFS).

Writes OUT/trainex.json. Usage: trainex.py [n_examples]
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
REPO = HERE.parents[3]
OUT = Path("/private/tmp/claude-501/s/624920792947/scratchpad/measure")

from whistle_house.audio.io import load_audio  # noqa: E402
from whistle_house.data.augment import (  # noqa: E402
    active_level_db,
    channel_response_db,
    random_eq,
    random_gain,
    room_reverb,
    rms,
    saturate,
)
from whistle_house.data.store import NEGATIVE_LABELS, RecordingStore  # noqa: E402
from whistle_house.data.training import (  # noqa: E402
    ExampleGenerator,
    TrainingSources,
    config_for_mix,
)


def chan(parts, sr, rng):
    """random_channel on the sum of `parts`, applied to each part with the sum's gain."""
    total = sum(parts)
    if len(total) < 16 or not total.any():
        return parts
    g = channel_response_db(np.fft.rfftfreq(len(total), 1.0 / sr), rng)
    f = lambda x: np.fft.irfft(np.fft.rfft(x.astype(np.float64)) * 10 ** (g / 20), len(x))  # noqa: E731
    out = [f(p) for p in parts]
    k = rms(total) / rms(sum(out))
    return [k * o for o in out]


def at_pitch(fe, x, hz_list):
    _, blk = fe.process_signal(np.asarray(x, np.float32))
    pos = np.log2(np.asarray(fe.axis.freqs) / fe.axis.freqs[0]) * 24
    return blk.times, blk.values, pos


def value(times, vals, pos, hz, t0, t1=None):
    p = 24 * np.log2(hz / 60.0)
    col = np.array([np.interp(p, pos, v) for v in vals])
    if t1 is None:
        return float(np.interp(t0, times, col))
    m = (times >= t0) & (times <= t1)
    return float(np.median(col[m]))


def main():
    n_ex = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    spec = json.loads((REPO / "data/pipelines/hum-log.json").read_text())
    store = RecordingStore(REPO / "data/recordings")
    negs, speech, bgs = [], set(), []
    for r in store.list():
        if r.split == "train" and r.label in NEGATIVE_LABELS:
            p = str(store.audio_path(r.id))
            negs.append(p)
            if r.label == "speech":
                speech.add(p)
            if r.label == "silence":
                bgs.append(p)
    src = TrainingSources(interferers={"mic": negs}, speech_files=frozenset(speech), backgrounds=bgs)
    cfg = config_for_mix("pretrain", ("whistle", "hum", "pluck"), "room", aux=("speech",),
                         window_s=4.5)
    zero = {k: 0.0 for k in vars(cfg) if k.startswith("p_") and k.split("_")[-1] in ("whistle", "hum")
            and k.split("_")[1] in ("mic", "ext", "synth")}
    cfg = config_for_mix("pretrain", ("whistle", "hum", "pluck"), "room", aux=("speech",),
                         window_s=4.5, p_mic_pluck=0.0, p_synth_pluck=1.0, **zero)
    gen = ExampleGenerator(spec, src, cfg, REPO / "data")
    fe, sr, c = gen.frontend, gen.sr, cfg
    out = {"config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(cfg).items()
                      if not isinstance(v, dict)}, "n_mic_negatives": len(negs), "notes": [], "examples": []}
    for e in range(n_ex):
        rng = np.random.default_rng(20261214 + e)
        n = int((c.window_s + c.warmup_s) * sr)
        clean, notes, _ = gen._pluck_notes(n, rng, False)
        clean = clean.astype(np.float64)
        if rng.random() < c.p_saturate:
            clean = saturate(clean, rng).astype(np.float64)
        if rng.random() < c.p_reverb:
            clean = room_reverb(clean, sr, rng).astype(np.float64)
        if rng.random() < c.p_channel:
            clean = chan([clean], sr, rng)[0]
        noise = np.zeros(n)
        kind = "none"
        if rng.random() < c.p_interferer:
            raw, sp, _ = gen._room_interferer(n, rng)
            raw = random_gain(raw, rng, -30, 0).astype(np.float64)
            snr = rng.uniform(*c.snr_db)
            noise = raw * rms(clean) / (rms(raw) * 10 ** (snr / 20))
            kind = "speech" if sp is not None else "other"
        else:
            snr = None
        if rng.random() < c.p_eq:
            r2 = copy.deepcopy(rng)
            clean = random_eq(clean, sr, r2).astype(np.float64)
            noise = random_eq(noise, sr, rng).astype(np.float64)
        if rng.random() < 0.5 * c.p_channel:
            clean, noise = chan([clean, noise], sr, rng)
        mix = clean + noise
        level = rng.uniform(*c.level_dbfs)
        k = 10 ** ((level - active_level_db(mix, sr)) / 20)
        floor_db = rng.uniform(-95.0, min(-60.0, level - 20.0))
        floor = 10 ** (floor_db / 20) * rng.standard_normal(n)
        clean, noise = clean * k, noise * k
        total = np.clip(clean + noise + floor, -1, 1)
        T = at_pitch(fe, total, None)
        U = at_pitch(fe, noise + floor, None)
        F = at_pitch(fe, floor, None)
        out["examples"].append({"level": level, "floor": floor_db, "snr": snr, "interferer": kind,
                                "n_notes": len(notes)})
        for onset, sounding, end, hz in notes:
            if onset < c.warmup_s or onset + 0.35 > n / sr:
                continue
            out["notes"].append({
                "ex": e, "hz": hz, "onset": onset,
                "note_db": value(*T, hz, onset + 0.1),
                "under_db": value(*U, hz, onset, onset + 0.3),
                "room_db": value(*F, hz, onset, onset + 0.3),
                "level": level, "floor": floor_db, "snr": snr, "interferer": kind,
            })
    # the real clips
    real = []
    for row in json.loads((OUT / "real_clips.json").read_text()):
        x, _ = load_audio(REPO / f"data/recordings/{row['id']}.wav", sr)
        times, vals, pos = at_pitch(fe, x, None)
        on = row["onset"]
        real.append({
            "id": row["id"], "hz": row["hz"], "snr_lab": row["snr"], "created": row["created"],
            "note_db": value(times, vals, pos, row["hz"], on + 0.1),
            "room_db": value(times, vals, pos, row["hz"], 0.05, on - 0.06),
            "active_level": active_level_db(x, sr),
            "room_full_dbfs": float(20 * np.log10(rms(x[int(0.03 * sr) : int((on - 0.04) * sr)]))),
        })
    out["real"] = real
    (OUT / "trainex.json").write_text(json.dumps(out))
    print(len(out["notes"]), "training notes,", len(real), "real")


if __name__ == "__main__":
    main()
