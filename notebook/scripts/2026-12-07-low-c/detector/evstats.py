"""Per pluck event on the 76 clips: its class (found / x6.5 overtone / harmonic / other) and the
map values that started and carried it: onset map at its pitch around its start, pitch map
(max and mean over its first 0.1 s), duration, and the fundamental's pitch value at the same
time for overtone events. Do thresholds separate true notes from overtone events?
Usage: evstats.py <variant> [...]"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from replay import load
from score import GT
F = np.array(json.loads((HERE / "cache/none/_meta.json").read_text())["freqs"])
def bins(hz):
    k = np.searchsorted(F, hz)
    return slice(max(k - 2, 0), k + 2)
for v in sys.argv[1:]:
    sc = json.loads((HERE / f"score_{v}.json").read_text())
    rows = []
    for rid, s in sc.items():
        z = load(v, rid)
        mt = z["map_t"]
        for e in s["events"]:
            if e["kind"] != "pluck":
                continue
            w0 = (mt >= e["start"] - 0.035) & (mt <= e["start"] + 0.035)
            w1 = (mt >= e["start"]) & (mt <= e["start"] + 0.1)
            on = z["sal"][w0][:, 5, bins(e["hz"])].max()
            pm = z["sal"][w1][:, 2, bins(e["hz"])].max(1)
            cls = "found" if e["cls"] == "found" else "overtone" if e["cls"] in ("x6.5",) or e["cls"].startswith("h") else "other"
            fund = None
            if cls == "overtone" and e["ref"]:
                fund = float(z["sal"][w1][:, 2, bins(e["ref"])].max())
            rows.append((cls, float(on), float(pm.max()), float(pm.mean()), e["end"] - e["start"], fund, e["hz"]))
    print(f"== {v}")
    for cls in ("found", "overtone", "other"):
        r = [x for x in rows if x[0] == cls]
        if not r:
            continue
        a = np.array([x[1:5] for x in r])
        q = lambda c: f"{np.min(a[:, c]):.2f} / {np.percentile(a[:, c], 10):.2f} / {np.median(a[:, c]):.2f} / {np.max(a[:, c]):.2f}"
        print(f"  {cls:8s} n={len(r):3d}  onset min/p10/med/max {q(0)} | pitch max {q(1)} | pitch mean 0.1s {q(2)} | duration {q(3)}")
        if cls == "overtone":
            print("     overtone events (hz, onset, pitch max, dur, fundamental's pitch max):", [(round(x[6]), round(x[1], 2), round(x[2], 2), round(x[4], 2), None if x[5] is None else round(x[5], 2)) for x in r])
    f = [x for x in rows if x[0] == "found"]
    o = [x for x in rows if x[0] == "overtone"]
    if o:
        for name, c in (("onset", 1), ("pitch max", 2), ("duration", 4)):
            thr = max(x[c] for x in o)
            print(f"  {name}: true notes at or below the highest overtone event ({thr:.2f}): {sum(x[c] <= thr for x in f)} of {len(f)}")
