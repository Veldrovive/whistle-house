"""Low-C plucks: level, over floor, click, overtone and 2nd harmonic level, decay vs the lag
(frames from onset to a pitch candidate) in each variant; and lag against level for all notes."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from score import GT, LOW_C, cents, gt_notes
L = json.loads((HERE / "lag.json").read_text())
V = list(L)
idx = {v: {(r["id"], round(r["hz"])): r for r in L[v]} for v in V}
print("low C plucks:  dB  over  click decay | ov(6.5x) rel f0 @0/100/300ms | h2 rel @0 | lag " + " ".join(V))
for rid, clip in GT.items():
    for p in clip["plucks"]:
        for t in p["tones"]:
            if t["role"] != "note" or cents(t["hz"], LOW_C) > 60 or t["over_floor"] < 20 or p["t"] < 0.15:
                continue
            ov = [o for o in p["tones"] if o.get("of") == t["hz"] and o["role"] == "overtone"]
            h2 = [o for o in p["tones"] if o.get("of") == t["hz"] and o["role"] == "harmonic" and round(o["hz"] / t["hz"]) == 2]
            ovs = "  -" if not ov else f"{ov[0]['db'] - t['db']:+5.1f} {(ov[0]['db100'] or 0) - (t['db100'] or 0):+5.1f} {(ov[0]['db300'] or 0) - (t['db300'] or 0):+5.1f}"
            h2s = "  -" if not h2 else f"{h2[0]['db'] - t['db']:+5.1f}"
            lags = " ".join(f"{str(idx[v].get((rid, round(t['hz'])), {}).get('lag')):>4s}{'' if idx[v].get((rid, round(t['hz'])), {}).get('found') else '*'}" for v in V)
            print(f"{'N' if clip['new'] else 'o'} {rid} {p['t']:5.2f} {t['db']:5.0f} {t['over_floor']:4.0f} {p['click_db']:5.1f} {t['decay_db_s']} | {ovs} | {h2s} | {lags}")
print("\nall GT notes, ungated: lag vs level (dB) and click")
rows = []
for v in ["none"]:
    for r in L[v]:
        clip = GT[r["id"]]
        for p in clip["plucks"]:
            for t in p["tones"]:
                if abs(t["hz"] - r["hz"]) < 0.01:
                    rows.append((t["db"], p["click_db"], r["lag"], r["found"], clip["new"], t["over_floor"]))
rows = [x for x in rows if x[2] is not None]
for lo, hi in ((-200, -70), (-70, -65), (-65, -60), (-60, -50), (-50, 0)):
    s = [x for x in rows if lo <= x[0] < hi]
    if s:
        print(f"  level {lo:5d}..{hi:4d} dB: n={len(s):3d} lag median {np.median([x[2] for x in s]):.0f}, lag>4 {sum(x[2] > 4 for x in s)}")
for lo, hi in ((-50, 3), (3, 10), (10, 20), (20, 99)):
    s = [x for x in rows if x[1] is not None and lo <= x[1] < hi]
    if s:
        print(f"  click {lo:3d}..{hi:3d} dB: n={len(s):3d} lag median {np.median([x[2] for x in s]):.0f}, lag>4 {sum(x[2] > 4 for x in s)}")
