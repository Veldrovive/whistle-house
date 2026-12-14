"""The noise profiles vs the new silence, and what the adaptive gate believes on the clips.

1. Each profile's mean (dB, stft_log axis) in bands, minus the new-silence profile; the mean at
   the low C's bins, at its overtone and at the steady ~133 Hz tone.
2. Per new clip (and old low-C clips): the profile the gate believes in (posterior averaged over
   the clip, and at the pluck), foreground probability at the pluck, and the gate's effect:
   raw dB, gated dB at the fundamental and the overtone, ov - f0 before and after.
Usage: gatecheck.py <variant> [...]"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import os  # noqa: E402

from score import GT, LOW_C, cents, gt_notes  # noqa: E402

DATA = Path(os.environ["WHISTLE_HOUSE_DATA"])
profs = {}
for p in sorted((DATA / "noise_profiles").glob("*.json")):
    d = json.loads(p.read_text())
    if len(d["freqs"]) == 146:
        profs[p.stem] = (np.array(d["freqs"]), np.array(d["mean"]), np.array(d["std"]))
F = profs["fifine"][0]
ref = profs["new-silence"][1]
bands = [(60, 150), (150, 500), (500, 1500), (1500, 4000)]
b = lambda hz: int(np.argmin(np.abs(np.log(F / hz))))  # noqa: E731
print("profile minus new-silence, mean dB per band | mean at 133Hz, 261.7/269.4 (low C bins), 1710/1760 (overtone bins) | std at low C bins")
for name, (f, mu, sd) in profs.items():
    diffs = [float(np.mean((mu - ref)[(f >= lo) & (f < hi)])) for lo, hi in bands]
    print(f"  {name:30s} " + " ".join(f"{d:+6.1f}" for d in diffs)
          + f" | {mu[b(133)]:6.1f} {mu[51]:6.1f} {mu[52]:6.1f} {mu[115]:6.1f} {mu[116]:6.1f} | {sd[51]:.1f} {sd[52]:.1f}")
names = json.loads((HERE / "cache" / "dep7" / "_meta.json").read_text())["profiles"]
for variant in sys.argv[1:]:
    meta = json.loads((HERE / "cache" / variant / "_meta.json").read_text())
    names = meta["profiles"]
    print(f"== {variant}: profiles {names}")
    print("  id           belief over clip (top 2)          | at pluck: top profile, fg | raw f0 ov  ov-f0 | gated f0 ov ov-f0")
    for rid, clip in GT.items():
        notes = [n for n in gt_notes(clip)[0] if cents(n["hz"], LOW_C) < 60]
        if not notes:
            continue
        z = np.load(HERE / "cache" / variant / f"{rid}.npz")
        t = z["times"]
        for n in notes:
            w = (t >= n["t"]) & (t <= n["t"] + 0.15)
            raw0, rawo = z["raw"][w][:, [51, 52]].max(), z["raw"][w][:, [115, 116]].max()
            g0, go = z["filt"][w][:, [51, 52]].max(), z["filt"][w][:, [115, 116]].max()
            if "gate_probs" in z:
                gp = z["gate_probs"]
                avg = gp.mean(0)
                top = np.argsort(avg)[::-1][:2]
                j = np.flatnonzero(w)[0]
                desc = ", ".join(f"{names[k]} {avg[k]:.2f}" for k in top)
                atp = f"{names[int(np.argmax(gp[j]))]} {gp[j].max():.2f}, fg {z['gate_fg'][j]:.2f}"
            else:
                desc, atp = "-", "-"
            print(f"  {rid} {'N' if clip['new'] else 'o'} {desc:40s} | {atp:38s} | {raw0:5.1f} {rawo:5.1f} {rawo - raw0:+5.1f} | {g0:5.1f} {go:5.1f} {go - g0:+5.1f}")
