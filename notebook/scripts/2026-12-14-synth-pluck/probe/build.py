"""Synthetic stand-ins of the real clips (same length, note at the labelled onset).

Room: the real clip's own stretch before the pluck (0.02 s to onset - 0.05 s) looped with
50 ms equal-power cross-fades (random start per draw) to the clip's length.
Note: amplitude of the fundamental at the onset = the real clip's (measure.py, A0), decay =
the labeller's rate; placed so that its sample 0 is the labelled onset.

  S0  `augment.synth_pluck(sr, rng, hz, rate, "tine")`, its own draws, no ring-along.
  S1  the same code (copied below, `tine`) with the overtone's ratio, amplitude at the
      onset against the fundamental and decay set to the real clip's (measure.py); left
      out where it was not measurable. 17.5x partial, harmonics, release, thump as drawn.
  S2  S0 + 1-3 tones ringing along as `ExampleGenerator._pluck_notes` adds them (pool of an
      invented instrument around the note; amplitude -40..-12 dB; decay 1.2-2.9x the
      instrument's rate for that pitch).
Draws per clip: DRAWS. -> OUT/stand/<variant>/<id>_<k>.npy + OUT/<variant>.json (manifest).
Usage: build.py [S0 S1 S2]"""

from __future__ import annotations

import json
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402
import numpy as np  # noqa: E402
from scipy.signal import lfilter  # noqa: E402

from whistle_house.data.augment import draw_pluck_voice, synth_pluck  # noqa: E402
from synth_v2 import synth_v2  # noqa: E402
from whistle_house.data.store import RecordingStore  # noqa: E402

SR = common.SR
DRAWS = 5


def loop_room(seg: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    xf = int(0.05 * SR)
    seg = seg.astype(np.float64)
    out = np.zeros(n + len(seg))
    fade_in = np.sin(np.linspace(0, np.pi / 2, xf))
    fade_out = np.cos(np.linspace(0, np.pi / 2, xf))
    s = seg[int(rng.integers(0, max(len(seg) - xf, 1))) :]  # random first piece
    pos = 0
    first = True
    while pos < n:
        p = s.copy() if first else seg.copy()
        if not first:
            p[:xf] *= fade_in
        p[-xf:] *= fade_out
        out[pos : pos + len(p)] += p
        pos += len(p) - xf
        first = False
    return out[:n]


def tine(rng, hz, rate, ov=None, max_s=4.0, rise_s=0.0):
    """`synth_pluck(..., "tine")` with the overtone given: ov = (ratio, dB at onset re the
    fundamental, dB/s) or "none" to leave it out, None = drawn as synth_pluck draws it."""
    rate = max(float(rate), 1.0)
    n = int(min(max_s, 60.0 / rate + 0.05) * SR)
    t = np.arange(n) / SR
    nyq = 0.45 * SR
    parts = []

    def partial(f, amp, r):
        parts.append(f)
        if f >= nyq:
            return np.zeros(n)
        return amp * 10 ** (-r * t / 20) * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))

    x = partial(hz, 1.0, rate)
    if ov is None:
        x += partial(hz * rng.uniform(5.3, 6.9), 10 ** (rng.uniform(-20, 6) / 20), rng.uniform(60, 250))
    elif ov != "none":
        x += partial(hz * ov[0], 10 ** (ov[1] / 20), ov[2])
    if rng.random() < 0.5:
        x += partial(hz * rng.uniform(16.5, 18.5), 10 ** (rng.uniform(-40, -15) / 20), rng.uniform(150, 400))
    if rng.random() < 0.7:
        for k in (2, 3):
            x += partial(k * hz, 10 ** (rng.uniform(-45, -14) / 20), rate * rng.uniform(1, 2))
    x *= np.clip(t / rng.uniform(0.001, 0.006), 0, 1)
    if rise_s:  # a slower rise of the tones (not of the thump), raised cosine
        x *= np.where(t < rise_s, 0.5 - 0.5 * np.cos(np.pi * t / rise_s), 1.0)
    a = rng.uniform(0.0, 0.95)
    thump = lfilter([1 - a], [1, -a], rng.standard_normal(n)) * np.exp(-t / rng.uniform(0.005, 0.025))
    x += 10 ** (rng.uniform(-35, -8) / 20) * thump / max(float(np.abs(thump).max()), 1e-9)
    return x, parts


def ring_along(rng, hz, rate, n):
    """Tones ringing along as _pluck_notes adds them (all with p = 1 here)."""
    m = int(rng.integers(5, 13))
    steps = np.concatenate([[0], np.cumsum(rng.uniform(1.0, 4.0, m - 1))])
    i = int(rng.integers(m))
    pool = hz * 2 ** ((steps - steps[i]) / 12)
    keep = (pool > 60 * 1.05) & (pool < 2500)
    keep[i] = True
    idx = np.flatnonzero(keep)
    i = int(np.flatnonzero(idx == i)[0])
    pool = pool[idx]
    power = rng.uniform(1.0, 1.6)
    rate_of = lambda f: float(np.clip(rate * (f / hz) ** power * np.exp(rng.normal(0, 0.15)), 4.0, 160.0))
    tt = np.arange(n) / SR
    seg = np.zeros(n)
    tones = []
    if len(pool) > 1:
        for j in rng.choice(len(pool), min(len(pool), int(rng.integers(1, 4))), False):
            if j == i:
                continue
            dies = rate_of(pool[j]) * rng.uniform(1.2, 2.9)
            amp = 10 ** (rng.uniform(-40, -12) / 20) * np.clip(tt / 0.003, 0, 1)
            seg += amp * 10 ** (-dies * tt / 20) * np.sin(2 * np.pi * pool[j] * tt)
            tones.append(float(pool[j]))
    return seg, tones


def build(variant: str, gain_db: dict | None = None, draws: int = DRAWS, tag: str | None = None,
          ov_db_off: float = 0.0, ov_rate_mul: float = 1.0, groups: tuple | None = None,
          switches: dict | None = None):
    C = common.clips()
    M = json.loads((common.OUT / "meas.json").read_text())
    st = RecordingStore(common.DATA / "recordings")
    tag = tag or variant
    d = common.OUT / "stand" / tag
    d.mkdir(parents=True, exist_ok=True)
    entries = []
    for rid, c in sorted(C.items()):
        if groups and c["group"] not in groups:
            continue
        x = st.load(rid, SR)[0].astype(np.float64)
        nt = c["note"]
        on, hz, rate = nt["onset"], nt["hz"], nt["rate"]
        a0 = M[rid]["f0_a0_db"] + (gain_db or {}).get(rid, 0.0)
        o = M[rid]["ov"]
        room_seg = x[int(0.02 * SR) : int((on - 0.05) * SR)]
        for k in range(draws):
            rng = np.random.default_rng(zlib.crc32(f"{rid}/{variant.removesuffix('slow')}/{k}".encode()))
            room = loop_room(room_seg, len(x), rng)
            known = []
            if variant in ("S0", "S2"):
                note = synth_pluck(SR, rng, hz, rate, "tine").audio.astype(np.float64)
            elif variant in ("S1", "S1slow"):
                ov = (o["ratio"], o["rel_db"] + ov_db_off, o["rate"] * ov_rate_mul) if o and o.get("measurable") else "none"
                note, parts = tine(rng, hz, rate, ov, rise_s=0.02 if variant == "S1slow" else 0.0)
                known = [p for p in parts[1:] if p < 5 * hz or p > 7.5 * hz]
            elif variant in ("V0", "V1"):
                # v2 (2026-12-14): a fresh voice per stand-in; soft_db as for a single note of
                # a training example: gain U(-12, 0) dB under the example's loudest -> U(0, 12)
                voice = draw_pluck_voice(rng)
                soft = float(rng.uniform(0, 12))
                if variant == "V0" and not switches:
                    note = synth_pluck(SR, rng, hz, rate, "tine", voice=voice, soft_db=soft).audio.astype(np.float64)
                    known = []
                else:
                    ov = (o["ratio"], o["rel_db"], o["rate"]) if variant == "V1" and o and o.get("measurable") else None
                    note, parts = synth_v2(SR, rng, hz, rate, voice, soft, ov=ov, **(switches or {}))
                    known = []
            else:
                raise KeyError(variant)
            if variant == "S2":
                ring, tones = ring_along(rng, hz, rate, len(note))
                note = note + ring
                known = tones
            note *= 10 ** (a0 / 20)
            y = room.copy()
            a = int(round(on * SR))
            m = min(len(note), len(y) - a)
            y[a : a + m] += note[:m]
            key = f"{rid}_{k}"
            p = d / f"{key}.npy"
            np.save(p, y.astype(np.float32))
            entries.append({"key": key, "id": rid, "audio": str(p), "onset": on, "hz": hz, "known": known})
    (common.OUT / f"{tag}.json").write_text(json.dumps(entries, indent=1))
    print(tag, len(entries))


if __name__ == "__main__":
    for v in sys.argv[1:] or ["S0", "S1", "S2"]:
        build(v)
