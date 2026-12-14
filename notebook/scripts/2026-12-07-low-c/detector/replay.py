"""Replay the `pluck` decoding (LearnedDetector._track + RingingTracker) on cached model maps,
so decoder settings can be tried without running the model. `replay(...)` reproduces the
detector's pluck events exactly with the default settings (checked in __main__).

Usage: replay.py <variant> trace <id> [t0 t1]   per-frame trace around a pluck
       replay.py <variant> check                compare replayed vs recorded pluck events"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

from whistle_house.stages.detectors.common import RingingTracker, salience_candidates
from whistle_house.stages.transforms.stft import LogSpectrogram
from whistle_house.stages.base import StageContext

HERE = Path(__file__).parent
AXIS = LogSpectrogram(LogSpectrogram.Config(), StageContext(44100)).axis
P, ONS = 2, 5  # pluck presence / pitch channel, pluck onset channel


def load(variant, rid, neg=False):
    return np.load(HERE / ("cache_neg" if neg else "cache") / variant / f"{rid}.npz")


def replay(z, on=0.6, off=0.4, note=0.5, onset=0.5, needs_onset=True, onset_wait=4,
           refractory=5, max_gap=2, min_dur=0.08, trace=None, cand_filter=None):
    tr = RingingTracker(max_gap_frames=max_gap, min_duration_s=min_dur, needs_onset=needs_onset,
                        onset_wait=onset_wait, refractory=refractory)
    evs = []
    for t, p, s in zip(z["map_t"], z["pres"], z["sal"]):
        thr = off if tr.tracks else on
        present = p[P] >= thr
        starts = salience_candidates(s[ONS], AXIS, onset, 12)
        cands = salience_candidates(s[P], AXIS, note, 12) if present else []
        if cand_filter is not None:
            cands = cand_filter(t, s, cands, tr)
        if trace is not None and trace[0] <= t <= trace[1]:
            print(f"t={t:.3f} pres={p[P]:.2f} thr={thr} cands={[(round(h), round(v, 2)) for h, v in cands]} "
                  f"onsets={[(round(h), round(v, 2)) for h, v in starts]} pending={[(round(o[0]), o[2]) for o in tr._pending]} "
                  f"tracks={[round(x.last_hz) for x in tr.tracks if x.points]}")
        evs += tr.step(float(t), cands, [h for h, _ in starts])
    evs += tr.flush()
    return [{"kind": "pluck", "start": e.start, "end": e.end, "hz": e.median_hz()} for e in evs]


if __name__ == "__main__":
    variant, cmd = sys.argv[1], sys.argv[2]
    if cmd == "trace":
        rid = sys.argv[3]
        t0, t1 = (float(sys.argv[4]), float(sys.argv[5])) if len(sys.argv) > 5 else (0, 99)
        ev = replay(load(variant, rid), trace=(t0, t1))
        print(ev)
    else:
        bad = 0
        gt = json.loads((HERE / "gt.json").read_text())
        for rid in gt:
            rec = [e for e in json.loads((HERE / "cache" / variant / f"{rid}.json").read_text()) if e["kind"] == "pluck"]
            rep = replay(load(variant, rid))
            a = sorted((round(e["start"], 3), round(e["hz"], 1)) for e in rec)
            b = sorted((round(e["start"], 3), round(e["hz"], 1)) for e in rep)
            if a != b:
                bad += 1
                print(rid, a, b)
        print("mismatching clips:", bad)
