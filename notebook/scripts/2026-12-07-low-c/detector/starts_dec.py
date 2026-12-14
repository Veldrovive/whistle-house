"""Start time of found pluck events minus the ground-truth pluck time, onset_wait 4 vs 25,
for all found notes and for the late-confirmed ones (onset -> candidate lag >= 4 frames in
lag.json). Plus the extra pluck event on the negatives at 25. Usage: starts_dec.py"""
import json, math, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from score import GT, gt_notes, cents
lag = json.loads((HERE / "lag.json").read_text())
for v in ("none", "dep7", "dep7-warm", "new1"):
    late = {(r["id"], round(r["hz"])) for r in lag[v] if r["lag"] is not None and r["lag"] >= 4}
    for w in (4, 25):
        s = json.loads((HERE / f"score_dec-{v}-w{w}.json").read_text())
        allerr, lateerr = [], []
        for rid, c in s.items():
            notes = gt_notes(GT[rid])[0]
            for e in c["events"]:
                if e["cls"] != "found":
                    continue
                n = min(notes, key=lambda n: cents(e["hz"], n["hz"]) + 1000 * abs(e["start"] - n["t"]))
                err = (e["start"] - n["t"]) * 1000
                allerr.append(err)
                if (rid, round(n["hz"])) in late:
                    lateerr.append(round(err))
        print(f"{v:9s} wait {w:2d}: all found n={len(allerr)} start-GT median {np.median(allerr):+.0f} ms, 5-95% {np.percentile(allerr,5):+.0f}..{np.percentile(allerr,95):+.0f}; late-confirmed (lag>=4, n={len(late)}): {lateerr}")
N = HERE / "cache_neg"
for p in sorted((N / "dec-dep7-w25").glob("*.json")):
    if p.name.startswith("_"):
        continue
    a = [e for e in json.loads((N / "dec-dep7-w4" / p.name).read_text()) if e["kind"] == "pluck"]
    b = [e for e in json.loads(p.read_text()) if e["kind"] == "pluck"]
    if a or b:
        rec = json.loads((Path(__import__("os").environ["WHISTLE_HOUSE_DATA"]) / "recordings" / p.name).read_text())
        print("negatives", p.stem, rec["label"], rec.get("notes"), "w4:", [(round(e["start"], 2), round(e["hz"])) for e in a], "w25:", [(round(e["start"], 2), round(e["hz"]), round(e["end"] - e["start"], 2)) for e in b])
