"""Features (feat.py) and model's-eye patches of the real single-note kalimba clips and of
synthetic notes drawn at the same pitches, matched in level, over the real room.

For each real note (real_clips.json from select.py):
  * real: note_features on the clip; the front-end patch.
  * synthetic, per real note: N_TINE draws `tine` raw, N_TINE `tine` with the training
    augmentations, N_STR `string` with them (synth.py). Each synthetic note is scaled so
    that its fundamental 0.1 s after the onset has the real note's level (dBFS, measured
    with the same envelope on the clean note), then added to a random 3.6 s stretch of the
    `silence` recording ce153ea8cb0d (the room of 2026-12-08), EQ'd in third-octave bands
    to the real clip's own room before its pluck (match_room), the pluck at 1.0 s.

Patch: the `hum-log` front end (stft_log, 60 Hz-4 kHz, 24 bins/octave, n_fft 4096, hop
512) over the signal; frames interpolated at onset + (-0.15 ... 1.2 s, step one hop), bins
interpolated at the note's own pitch * 2^(k/24), k = -48 ... +96 (NaN off the axis).

Writes OUT/features.json (list of {src, idx, id, hz, variant, info, features}) and
OUT/patches.npz (float16 patches, same order).
Usage: run.py [N_TINE] [N_STR] [workers] [v1|v2]  (v2 writes features_v2.json, patches_v2.npz)
"""

from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
REPO = HERE.parents[3]

from feat import Env, bw_note, note_features  # noqa: E402
from synth import draw_note  # noqa: E402

OUT = Path("/private/tmp/claude-501/s/624920792947/scratchpad/measure")
SR = 44100
KS = np.arange(-48, 97)
TS = np.arange(-0.15, 1.2, 512 / SR)
ROOM_ID = "ce153ea8cb0d"

_fe = None
_room = None


def frontend():
    global _fe
    if _fe is None:
        from whistle_house.pipeline import Frontend

        spec = json.loads((REPO / "data/pipelines/hum-log.json").read_text())
        _fe = Frontend.from_dict(spec, REPO / "data")
    return _fe


def room():
    global _room
    if _room is None:
        from whistle_house.audio.io import load_audio

        _room, _ = load_audio(REPO / f"data/recordings/{ROOM_ID}.wav", SR)
    return _room


def patch(x, onset, hz):
    fe = frontend()
    a = max(0, int((onset - 1.0) * SR))
    seg = np.asarray(x[a : int((onset + 1.4) * SR)], np.float32)
    on = onset - a / SR
    _, blk = fe.process_signal(seg)
    v, t = blk.values, blk.times - on
    freqs = fe.axis.freqs
    pos = np.log2(np.asarray(freqs) / freqs[0]) * 24  # fractional bin of each centre
    p0 = 24 * np.log2(hz / freqs[0])
    # time interpolation then frequency interpolation
    vt = np.stack([np.interp(TS, t, v[:, j]) for j in range(v.shape[1])], axis=1)
    q = p0 + KS
    out = np.full((len(TS), len(KS)), np.nan, np.float32)
    ok = (q >= 0) & (q <= pos[-1])
    for i in range(len(TS)):
        out[i, ok] = np.interp(q[ok], pos, vt[i])
    return out


EDGES = 40.0 * 2 ** (np.arange(0, 29) / 3)  # third-octave bands 40 Hz - 20 kHz


def band_powers(x):
    f = np.fft.rfftfreq(len(x), 1 / SR)
    p = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    return np.array([p[(f >= a) & (f < b)].mean() for a, b in zip(EDGES[:-1], EDGES[1:])])


def match_room(seg, target):
    """EQ a stretch of the silence recording so that its third-octave levels are `target`
    (the real clip's room before its pluck): a smooth gain, interpolated in log-frequency."""
    g = np.sqrt(target / band_powers(seg))
    centres = np.sqrt(EDGES[:-1] * EDGES[1:])
    f = np.fft.rfftfreq(len(seg), 1 / SR)
    gain = np.interp(np.log(np.maximum(f, 1.0)), np.log(centres), g)
    return np.fft.irfft(np.fft.rfft(seg) * gain, len(seg))


def real_job(row):
    from whistle_house.audio.io import load_audio

    x, _ = load_audio(REPO / f"data/recordings/{row['id']}.wav", SR)
    f = note_features(x, row["onset"], row["hz"])
    pre = x[max(int(0.03 * SR), int((row["onset"] - 0.42) * SR)) : int((row["onset"] - 0.04) * SR)]
    # band power per unit length, comparable whatever the stretch's length
    target = band_powers(pre) / len(pre)
    return f, patch(x, row["onset"], row["hz"]), target


def synth_job(args):
    seed, hz, L100, family, aug, target, version = args
    rng = np.random.default_rng(seed)
    x, info = draw_note(rng, hz, family, aug, version=version)
    E = Env(x, 1.0, hz, bw_note(hz))
    scale = 10 ** ((L100 - E.at(0.1)) / 20)
    r = room()
    s = int(rng.integers(0, len(r) - len(x)))
    seg = r[s : s + len(x)].astype(np.float64)
    seg = match_room(seg, target * len(seg))
    mix = x * scale + seg
    f = note_features(mix, 1.0, hz)
    info["gain_db"] = 20 * np.log10(scale)
    return info, f, patch(mix, 1.0, hz)


def clean(v):
    if isinstance(v, dict):
        return {k: clean(w) for k, w in v.items()}
    if isinstance(v, list):
        return [clean(w) for w in v]
    if isinstance(v, (np.floating, float)):
        v = float(v)
        return None if v != v else round(v, 4)
    if isinstance(v, np.integer):
        return int(v)
    return v


def main():
    n_tine = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    n_str = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    version = sys.argv[4] if len(sys.argv) > 4 else "v1"
    suffix = "" if version == "v1" else f"_{version}"
    rows = json.loads((OUT / "real_clips.json").read_text())
    recs, patches = [], []
    with Pool(workers) as pool:
        targets = []
        for row, (f, p, tg) in zip(rows, pool.map(real_job, rows)):
            targets.append(tg)
            recs.append({"src": "real", "id": row["id"], "hz": row["hz"], "variant": "real",
                         "features": f})
            patches.append(p)
        jobs, meta = [], []
        seed = 1000
        for idx, row in enumerate(rows):
            L100 = recs[idx]["features"]["f0_L100"]
            for family, aug, n in (("tine", False, n_tine), ("tine", True, n_tine),
                                   ("string", True, n_str)):
                for _ in range(n):
                    seed += 1
                    jobs.append((seed, row["hz"], L100, family, aug, targets[idx], version))
                    meta.append((idx, row["id"], row["hz"], f"{family}{'-aug' if aug else ''}", seed))
        for (idx, rid, hz, var, sd), (info, f, p) in zip(
            meta, pool.imap(synth_job, jobs, chunksize=8)
        ):
            recs.append({"src": "synth", "idx": idx, "id": rid, "hz": hz, "variant": var,
                         "seed": sd, "info": info, "features": f})
            patches.append(p)
    (OUT / f"features{suffix}.json").write_text(json.dumps(clean(recs)))
    np.savez_compressed(OUT / f"patches{suffix}.npz", p=np.stack(patches).astype(np.float16),
                        ks=KS, ts=TS)
    print(len(recs), "notes")


if __name__ == "__main__":
    main()
