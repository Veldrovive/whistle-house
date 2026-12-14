"""Noise profile means (stft_log dB) of the seven deployed profiles and the new silence, with the
low C, its 6.5x overtone and the gate threshold marked. Usage: fig_profiles.py <out.png>"""
import json, os, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
P = Path(os.environ["WHISTLE_HOUSE_DATA"]) / "noise_profiles"
fig, axs = plt.subplots(1, 2, figsize=(14, 5))
for name in ["fifine", "fifine-fan-door-open", "fifine-fan-door-closed", "fifine-fan-both-doors-closed", "fifine-fridge", "weird-hum", "hum-2", "new-silence"]:
    d = json.loads((P / f"{name}.json").read_text())
    f, m = np.array(d["freqs"]), np.array(d["mean"])
    kw = dict(lw=2.5, color="k") if name == "new-silence" else dict(lw=1)
    lw = kw.pop("lw")
    for ax in axs:
        ax.plot(f, m, label=name, lw=lw, **kw)
for ax, (lo, hi) in zip(axs, [(60, 4000), (150, 500)]):
    ax.set_xscale("log"); ax.set_xlim(lo, hi)
    ax.axvline(265.7, color="r", ls="--"); ax.axvline(1735, color="m", ls="--")
    ax.set_xlabel("Hz"); ax.set_ylabel("profile mean, dB (stft_log)")
axs[0].legend(fontsize=7)
axs[0].set_title("noise profiles (red: low C 265.7 Hz, magenta: its 6.5x overtone)")
axs[1].set_title("zoom 150-500 Hz: the gate picks fan-door-closed / fridge, 5-8 dB over the room at low C")
fig.tight_layout(); fig.savefig(sys.argv[1], dpi=80)
