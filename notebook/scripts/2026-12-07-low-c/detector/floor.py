"""Room floor of each clip before its first pluck (raw stft_log dB) against the profiles, and the
steady low tone near 133 Hz (half the low C: the harmonic stack's 1/2 view of the low C).
Usage: floor.py"""
import json, os, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from score import GT, LOW_C, cents, gt_notes
DATA = Path(os.environ["WHISTLE_HOUSE_DATA"])
profs = {p.stem: json.loads(p.read_text()) for p in sorted((DATA / "noise_profiles").glob("*.json"))}
profs = {k: np.array(v["mean"]) for k, v in profs.items() if len(v["mean"]) == 146 and k != "room"}
F = np.array(json.loads((HERE / "cache/dep7/_meta.json").read_text())["freqs"])
lag = {(r["id"], round(r["hz"])): r for r in json.loads((HERE / "lag.json").read_text())["dep7"]}
lag0 = {(r["id"], round(r["hz"])): r for r in json.loads((HERE / "lag.json").read_text())["none"]}
band = (F >= 150) & (F < 500)
k133 = int(np.argmin(np.abs(np.log(F / 133))))
print("bin of 133 Hz:", k133, F[k133 - 1:k133 + 2].round(1))
rows = []
for rid, clip in GT.items():
    z = np.load(HERE / "cache/none" / f"{rid}.npz")
    notes = gt_notes(clip)[0]
    t1 = min([n["t"] for n in notes] + [clip["duration"]]) - 0.15
    w = (z["times"] > 0.15) & (z["times"] < t1)
    if w.sum() < 10:
        continue
    fl = z["raw"][w].mean(0)
    d = {k: float(np.sqrt(np.mean((fl - m)[band] ** 2))) for k, m in profs.items()}
    best = min(d, key=d.get)
    tone = fl[k133 - 1:k133 + 2].max() - np.median(np.r_[fl[k133 - 6:k133 - 2], fl[k133 + 3:k133 + 7]])
    lc = [n for n in notes if cents(n["hz"], LOW_C) < 60]
    info = ""
    for n in lc:
        r, r0 = lag.get((rid, round(n["hz"]))), lag0.get((rid, round(n["hz"])))
        info += f" lowC lag gated {r['lag']} ungated {r0['lag']} found {r['found']}/{r0['found']}"
    rows.append((clip["new"], rid, fl[51:53].mean(), tone, best, d[best], d.get("new-silence"), info))
for r in sorted(rows, key=lambda r: (r[0], r[1])):
    print(f"{'N' if r[0] else 'o'} {r[1]} floor@lowC {r[2]:6.1f}  133Hz tone {r[3]:+5.1f} dB  closest profile(150-500) {r[4]:28s} {r[5]:4.1f} dB rms (new-silence {r[6]:4.1f}){r[7]}")
