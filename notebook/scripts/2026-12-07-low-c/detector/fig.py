"""Figure of one clip: raw and gated spectrogram (stft_log, what the model sees), pluck pitch and
onset maps, presence curves, events on top. Columns = variants.
Usage: fig.py <out.png> <id> <t0> <t1> <variant> [<variant> ...]"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
out, rid, t0, t1, variants = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), sys.argv[5:]
F = np.array(json.loads((HERE / "cache" / variants[0] / "_meta.json").read_text())["freqs"])
gt = json.loads((HERE / "gt.json").read_text())[rid]
yt = [100, 133, 265.7, 531, 1000, 1735, 3000]
fig, axs = plt.subplots(5, len(variants), figsize=(5.2 * len(variants), 13), squeeze=False, sharex=True)
for c, v in enumerate(variants):
    z = np.load(HERE / "cache" / v / f"{rid}.npz")
    evs = json.loads((HERE / "cache" / v / f"{rid}.json").read_text())
    t, mt = z["times"], z["map_t"]
    w, wm = (t >= t0) & (t <= t1), (mt >= t0) & (mt <= t1)
    yb = lambda hz: np.interp(np.log(hz), np.log(F), np.arange(len(F)))  # noqa: E731
    panels = [
        ("input, raw stft_log dB", z["raw"][w], t[w], "magma", None),
        (f"after filter ({v})", z["filt"][w], t[w], "magma", None),
        ("pluck pitch map", z["sal"][wm][:, 2], mt[wm], "viridis", (0, 1)),
        ("pluck onset map", z["sal"][wm][:, 5], mt[wm], "viridis", (0, 1)),
    ]
    for r, (title, img, tt, cmap, lim) in enumerate(panels):
        ax = axs[r, c]
        vmin, vmax = lim if lim else (np.percentile(img, 5), img.max())
        ax.pcolormesh(tt, np.arange(len(F)), img.T, shading="nearest", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_yticks([yb(h) for h in yt])
        ax.set_yticklabels([str(h) for h in yt], fontsize=7)
        ax.set_title(title, fontsize=9)
        for p in gt["plucks"]:
            if t0 <= p["t"] <= t1:
                ax.axvline(p["t"], color="w", ls=":", lw=0.8)
        for e in evs:
            if e["end"] >= t0 and e["start"] <= t1:
                col = {"pluck": "red", "hum": "cyan", "whistle": "lime"}[e["kind"]]
                ax.plot([e["start"], e["end"]], [yb(e["hz"])] * 2, color=col, lw=2.5, alpha=0.8)
                ax.plot([e["start"]], [yb(e["hz"])], "o", color=col, ms=5)
    ax = axs[4, c]
    tt = mt[wm]
    for i, (name, col) in enumerate([("whistle", "lime"), ("hum", "c"), ("pluck", "r"), ("speech", "k")]):
        ax.plot(tt, z["pres"][wm][:, i], color=col, label=f"{name} presence")
    b0 = [51, 52]
    ax.plot(tt, z["sal"][wm][:, 5][:, 49:55].max(1), "m--", label="pluck onset @ low C (max bins 49-54)")
    ax.plot(tt, z["sal"][wm][:, 2][:, b0].max(1), "b--", label="pluck pitch @ low C")
    ax.plot(tt, z["sal"][wm][:, 2][:, 114:118].max(1), "y--", label="pluck pitch @ 1735 Hz")
    ax.axhline(0.6, color="gray", lw=0.5)
    ax.axhline(0.5, color="gray", lw=0.5, ls=":")
    for p in gt["plucks"]:
        if t0 <= p["t"] <= t1:
            ax.axvline(p["t"], color="gray", ls=":", lw=0.8)
            ax.axvspan(p["t"], p["t"] + 4 * 512 / 44100, color="m", alpha=0.08)
    ax.set_ylim(0, 1.02)
    ax.set_title("presence / map values (gray: 0.6 = on_threshold, 0.5 = note/onset threshold)", fontsize=8)
    if c == 0:
        ax.legend(fontsize=6, loc="center right")
    ax.set_xlabel("s")
    for a in axs[:, c]:
        a.set_xlim(t0, t1)
fig.suptitle(f"{rid}  (red = pluck events, white dotted = pluck from ground truth)", fontsize=10)
fig.tight_layout()
fig.savefig(out, dpi=80)
