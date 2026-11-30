"""Frame-level presence rates of checkpoints on the local Fifine recordings (no gate, whole clips)."""
import sys
from pathlib import Path

import numpy as np
import torch

from whistle_house.audio.io import load_audio
from whistle_house.data.store import RecordingStore
from whistle_house.ml.model import load_checkpoint
from whistle_house.pipeline import Frontend

DATA = Path("data").resolve()
models = {Path(p).stem: load_checkpoint(Path(p) if "/" in p else DATA / "models" / p) for p in sys.argv[1:]}
ck = next(iter(models.values()))[1]
fe = Frontend.from_dict(ck["frontend"], DATA)
store = RecordingStore(DATA / "recordings")
by = {}
for r in store.list():
    if (r.device or "").startswith("USB PnP"):
        by.setdefault(r.label, []).append(r)
tot = {}
for lab in ("speech", "hum", "whistle", "silence", "noise"):
    for r in by.get(lab, []):
        x, _ = load_audio(store.audio_path(r.id), fe.sample_rate)
        fe.reset(); v = fe.push(x)[1].values
        for name, (m, c) in models.items():
            f = torch.from_numpy(((v - c["norm"]["mean"]) / c["norm"]["std"]).astype(np.float32))[None]
            with torch.no_grad():
                p = (torch.sigmoid(m(f)[0])[0] >= 0.5).numpy()
            t = tot.setdefault((lab, name), np.zeros(p.shape[1] + 1))
            t[:-1] += p.sum(0); t[-1] += len(p)
names = list(next(iter(models.values()))[0].cfg.classes) + list(next(iter(models.values()))[0].cfg.aux)
for (lab, name), t in tot.items():
    print(f"{lab:8s} {len(by[lab]):3d} clips {t[-1]/86.13/60:5.1f} min  {name:28s}", {n: round(100 * v / t[-1], 2) for n, v in zip(names, t[:-1])})
