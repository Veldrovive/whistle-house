"""Overview figure: spectrogram (4096 window, log freq) + band energies of each clip."""

import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from gt import NEW, SR, stft_db  # noqa: E402

from whistle_house.data.store import RecordingStore

DATA = Path(os.environ["WHISTLE_HOUSE_DATA"])
store = RecordingStore(DATA / "recordings")
ids = sys.argv[2:] or NEW
out = sys.argv[1]
fig, axs = plt.subplots(len(ids), 1, figsize=(14, 2.6 * len(ids)))
for ax, rid in zip(np.atleast_1d(axs), ids):
    x, _ = store.load(rid, SR)
    S, t, f = stft_db(x.astype(float), 4096, 256)
    m = (f > 100) & (f < 6000)
    ax.pcolormesh(t, f[m], S[:, m].T, shading="auto", vmin=np.percentile(S[:, m], 30), vmax=S[:, m].max(), cmap="magma")
    ax.set_yscale("log")
    ax.set_yticks([133, 265.7, 531, 1000, 1735, 3000])
    ax.set_yticklabels(["133", "265.7", "531", "1k", "1735", "3k"])
    S2, t2, f2 = stft_db(x.astype(float), 1024, 128)
    hi = 10 * np.log10((10 ** (S2[:, (f2 > 2500) & (f2 < 10000)] / 10)).sum(1))
    a2 = ax.twinx()
    a2.plot(t2, hi, "c-", lw=0.6)
    ax.set_title(rid, fontsize=8)
fig.tight_layout()
fig.savefig(out, dpi=70)
