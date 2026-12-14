"""Decoder settings on the cached maps (no model run): pluck notes found, overtone and other
false pluck events on the 76 kalimba clips, and false pluck events on the other recordings
(speech, hum, whistle, silence, noise, other).

Settings tried: onset_wait (frames an onset is kept waiting for its pitch), on (presence needed
to start a note), min_dur, and two candidate filters:
  ovt   a new note is not started when its pitch is 5.3-6.9x or 16-19x (a tine's overtone) of a
        note that started in the last `k` frames or starts in this frame
  harm  the same for 2-5x (within 40 cents)
Usage: sweep.py <variant>"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from replay import load, replay  # noqa: E402
from score import GT, LOW_C, cents, classify, group, gt_notes  # noqa: E402

from whistle_house.stages.detectors.common import semitones  # noqa: E402


def make_filter(ratios, k=6):
    def is_ratio(hi, lo):
        r = hi / lo
        for a, b in ratios:
            if a == b:
                if abs(1200 * np.log2(r / a)) <= 40:
                    return True
            elif a <= r <= b:
                return True
        return False

    def f(t, s, cands, tr):
        young = [x.points[0].hz for x, age in zip(tr.tracks, tr._age) if x.points and age <= k]
        live = [x.last_hz for x in tr.tracks if x.points]
        out = []
        for hz, v in cands:
            new = not any(abs(semitones(hz, h)) <= tr.same for h in live)
            lows = young + [h for h, _ in cands if h < hz / 1.9]
            if new and any(is_ratio(hz, lo) for lo in lows):
                continue
            out.append((hz, v))
        return out

    return f


OVT = [(5.3, 6.9), (16.0, 19.0)]
HARM = [(2, 2), (3, 3), (4, 4), (5, 5)]
SETTINGS = {
    "deployed (wait 4, on 0.6)": {},
    "onset_wait 8": {"onset_wait": 8},
    "onset_wait 16": {"onset_wait": 16},
    "onset_wait 25": {"onset_wait": 25},
    "on 0.3": {"on": 0.3},
    "on 0.0 (presence ignored)": {"on": 0.0, "off": 0.0},
    "onset_wait 25 + on 0.3": {"onset_wait": 25, "on": 0.3},
    "min_dur 0.3": {"min_dur": 0.3},
    "ovt filter": {"cand_filter": make_filter(OVT)},
    "ovt+harm filter": {"cand_filter": make_filter(OVT + HARM)},
    "onset_wait 25 + ovt filter": {"onset_wait": 25, "cand_filter": make_filter(OVT)},
    "onset_wait 25 + on 0.3 + ovt filter": {"onset_wait": 25, "on": 0.3, "cand_filter": make_filter(OVT)},
    "note_threshold 0.85": {"note": 0.85},
    "onset_threshold 0.75": {"onset": 0.75},
}


def main(variant):
    negs = sorted(p.stem for p in (HERE / "cache_neg" / variant).glob("*.npz"))
    neg_min = sum(len(load(variant, r, True)["map_t"]) for r in negs) * 512 / 44100 / 60 if negs else 0.0
    print(f"== {variant}: 76 kalimba clips; negatives: {len(negs)} recordings, {neg_min:.1f} min")
    print(f"{'setting':38s} | new lowC | old single | old chord | old long | overtone ev (x6.5/h) new/old | other false new/old | neg pluck ev")
    for name, kw in SETTINGS.items():
        found = Counter()
        tot = Counter()
        fal = Counter()
        for rid, clip in GT.items():
            g = group(rid, clip)
            notes, tones = gt_notes(clip)
            evs = replay(load(variant, rid), **kw)
            used = set()
            for e in sorted(evs, key=lambda e: e["start"]):
                cls, _ = classify(e, notes, tones, used)
                if cls != "found":
                    key = "ovt" if cls == "x6.5" or cls.startswith("h") else "oth"
                    fal[(key, g == "new")] += 1
            for i, n in enumerate(notes):
                gg = "newC" if g == "new" and cents(n["hz"], LOW_C) < 60 else g
                if g == "new" and gg != "newC":
                    continue  # the 282 Hz voice-like sound at the end of 23aa03e6a520
                tot[gg] += 1
                found[gg] += i in used
        nneg = sum(len(replay(load(variant, r, True), **kw)) for r in negs)
        print(
            f"{name:38s} | {found['newC']:2d}/{tot['newC']} | {found['old-single']:2d}/{tot['old-single']} | "
            f"{found['old-chord']:2d}/{tot['old-chord']} | {found['old-long']:2d}/{tot['old-long']} | "
            f"{fal[('ovt', True)]:2d} / {fal[('ovt', False)]:2d} | {fal[('oth', True)]:2d} / {fal[('oth', False)]:2d} | {nneg}"
        )


if __name__ == "__main__":
    for v in sys.argv[1:]:
        main(v)
