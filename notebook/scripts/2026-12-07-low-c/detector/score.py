"""Score cached runs (run.py) against the ground truth (gt.py).

Per clip: GT notes = tones of role `note` (>= 20 dB over floor, rose >= 15 dB at the pluck,
pluck >= 0.15 s into the clip). An event of kind pluck within 60 cents of a note and starting
within 0.1 s of its pluck = found. Every other event is classified by its pitch against the
tones sounding at its start (any tone of a pluck in the 3 s before): `x6.5` (5.3-6.9x a
note: the tine overtone), `h2`..`h5` (harmonic), `ringing` (a soft tone: a softer chord note
or a tine ringing along), `again` (a note's pitch, not at its pluck), `nothing`.
Usage: score.py <variant> [...]   (prints new / old summary, writes score_<variant>.json)"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
GT = json.loads((HERE / "gt.json").read_text())
LOW_C = 265.7


def cents(a, b):
    return abs(1200 * np.log2(a / b))


def gt_notes(clip):
    notes, tones = [], []
    for p in clip["plucks"]:
        if p["t"] < 0.15 or p["t"] > clip["duration"] - 0.2:
            continue
        for t in p["tones"]:
            rec = {**t, "t": p["t"], "click": p["click_db"]}
            tones.append(rec)
            if t["role"] == "note" and t["over_floor"] >= 20 and t["rise"] >= 15:
                notes.append(rec)
    return notes, tones


def classify(e, notes, tones, used):
    if e["kind"] == "pluck":
        for i, n in enumerate(notes):
            if i not in used and cents(e["hz"], n["hz"]) <= 60 and abs(e["start"] - n["t"]) <= 0.1:
                used.add(i)
                return "found", n
    sounding = [t for t in tones if e["start"] - 3.0 <= t["t"] <= e["start"] + 0.1]
    fund = [t for t in sounding if t["role"] in ("note", "soft")]
    for n in fund:
        if cents(e["hz"], n["hz"]) <= 60:
            return ("again" if n["role"] == "note" else "ringing"), n
    for n in fund:
        r = e["hz"] / n["hz"]
        if 5.3 <= r <= 6.9 or 16 <= r <= 19:
            return "x6.5", n
    for n in fund:
        r = e["hz"] / n["hz"]
        k = round(r)
        if 2 <= k <= 5 and cents(r, k) <= 60:
            return f"h{k}", n
    return "nothing", None


def group(rid, clip):
    if clip["new"]:
        return "new"
    notes, _ = gt_notes(clip)
    if clip["notes_field"] == "chord":
        return "old-chord"
    if clip["duration"] < 8 and len({round(n["t"], 1) for n in notes}) == 1:
        return "old-single"
    return "old-long"


def score(variant):
    cache = HERE / "cache" / variant
    res = {}
    for rid, clip in GT.items():
        evs = json.loads((cache / f"{rid}.json").read_text())
        notes, tones = gt_notes(clip)
        used = set()
        rows = []
        for e in sorted(evs, key=lambda e: (e["kind"] != "pluck", e["start"])):
            cls, n = classify(e, notes, tones, used)
            rows.append({**e, "cls": cls, "ref": None if n is None else n["hz"]})
        res[rid] = {
            "group": group(rid, clip),
            "notes": [{"hz": n["hz"], "t": n["t"], "found": i in used} for i, n in enumerate(notes)],
            "events": rows,
        }
    (HERE / f"score_{variant}.json").write_text(json.dumps(res, indent=1))
    return res


def summary(variant, res):
    print(f"== {variant}")
    for g in ("new", "old-single", "old-chord", "old-long"):
        clips = {k: v for k, v in res.items() if v["group"] == g}
        notes = [n for v in clips.values() for n in v["notes"]]
        lowc = [n for n in notes if cents(n["hz"], LOW_C) < 60]
        cls = Counter(e["cls"] for v in clips.values() for e in v["events"] if e["kind"] == "pluck")
        other = Counter(e["kind"] for v in clips.values() for e in v["events"] if e["kind"] != "pluck")
        print(
            f"  {g:10s} {len(clips):2d} clips: notes found {sum(n['found'] for n in notes)}/{len(notes)}"
            f"  low C {sum(n['found'] for n in lowc)}/{len(lowc)}"
            f"  | pluck events other than found: "
            + ", ".join(f"{k} {v}" for k, v in sorted(cls.items()) if k != "found")
            + f"  | whistle/hum events: {dict(other)}"
        )


if __name__ == "__main__":
    for v in sys.argv[1:]:
        summary(v, score(v))
