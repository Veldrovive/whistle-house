"""Which tensors of the int8 model cost the accuracy? Switch groups of grids off (FakeQuant.on)
in a quantised checkpoint and count frames on the local Fifine recordings (no gate).

  uv run --extra ml python notebook/scripts/2026-11-28-fixed-point/which_grid.py <float.pt> <int8.pt>
"""

import sys
from pathlib import Path

import numpy as np
import torch

from whistle_house.audio.io import load_audio
from whistle_house.data.store import RecordingStore
from whistle_house.ml.model import load_checkpoint
from whistle_house.ml.quant import quantizers
from whistle_house.pipeline import Frontend

DATA = Path("data").resolve()


def path(p):
    return Path(p) if "/" in p else DATA / "models" / p


fl, ck = load_checkpoint(path(sys.argv[1]))
q8, _ = load_checkpoint(path(sys.argv[2]))
fe = Frontend.from_dict(ck["frontend"], DATA)
store = RecordingStore(DATA / "recordings")
feats = {}
for r in store.list():
    if (r.device or "").startswith("USB PnP") and r.label in ("speech", "hum", "whistle"):
        x, _ = load_audio(store.audio_path(r.id), fe.sample_rate)
        fe.reset()
        v = fe.push(x)[1].values
        f = ((v - ck["norm"]["mean"]) / ck["norm"]["std"]).astype(np.float32)
        feats.setdefault(r.label, []).append(torch.from_numpy(f)[None])
grids = quantizers(q8)
GROUPS = {
    "all grids on (int8)": lambda n: False,
    "input grid off": lambda n: n == "q.in",
    "head outputs off (sal, pres, aux)": lambda n: n in ("q.sal", "q.pres", "q.aux"),
    "head pooling off (mean, pool)": lambda n: n in ("q.mean", "q.pool"),
    "block pooling off (mean, pool, ctx)": lambda n: (
        n.startswith("blocks") and n.rsplit(".", 1)[1] in ("mean", "pool", "ctx")
    ),
    "block pre-activation off": lambda n: n.endswith(".pre"),
    "block activation off": lambda n: n.endswith(".act"),
    "block sums off (mid, out, skip)": lambda n: (
        n.startswith("blocks") and n.rsplit(".", 1)[1] in ("mid", "out", "skip")
    ),
    "all grids off (int8 weights only)": lambda n: True,
}


def rates(model):
    out = {}
    for lab, fs in feats.items():
        tot, n = 0, 0
        for f in fs:
            with torch.no_grad():
                p = (torch.sigmoid(model(f)[0])[0] >= 0.5).numpy()
            tot, n = tot + p.sum(0), n + len(p)
        out[lab] = 100 * tot / n
    return out


def show(name, r):  # columns: whistle, hum, speech
    print(
        f"{name:38s} speech->hum {r['speech'][1]:5.2f}  speech out {r['speech'][2]:5.1f}  "
        f"hum {r['hum'][1]:5.1f}  whistle {r['whistle'][0]:5.1f}  whistle->hum {r['whistle'][1]:4.2f}",
        flush=True,
    )


show("float", rates(fl))
for name, off in GROUPS.items():
    for n, g in grids.items():
        g.on = not off(n)
    show(name, rates(q8))
