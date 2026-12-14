"""Run manifests of clips through the four detector configurations and score them.

A manifest (json list) holds entries {key, id, audio: path of a .npy (float32, 44.1 kHz) or
"rec:<recording id>", onset, hz, known: [Hz]}. Results: OUT/res/<manifest name>.<config>.jsonl,
one line per entry (the entry's key + `common.score`). With --maps the maps are kept too
(OUT/maps/<manifest name>.<config>/<key>.npz, float16).
Usage: run.py <manifest.json> [--maps] [--configs ft-none,ft-gate,...] [--workers N]"""

from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402  (sets the thread limits before numpy)
import numpy as np  # noqa: E402

_pipes: dict = {}


def _audio(src: str) -> np.ndarray:
    if src.startswith("rec:"):
        from whistle_house.data.store import RecordingStore

        return RecordingStore(common.DATA / "recordings").load(src[4:], common.SR)[0].astype(np.float32)
    return np.load(src).astype(np.float32)


def _job(args):
    config, entry, maps_dir = args
    if config not in _pipes:
        p = common.make_pipeline(config)
        _pipes[config] = (p, common.meta(p))
    pipe, m = _pipes[config]
    maps, evs = common.run_clip(pipe, _audio(entry["audio"]))
    r = common.score(maps, evs, m, entry["onset"], entry["hz"], entry.get("known", []))
    r["key"] = entry["key"]
    r["events"] = evs
    if maps_dir:
        np.savez_compressed(
            Path(maps_dir) / f"{entry['key']}.npz",
            map_t=maps["map_t"],
            pres=maps["pres"].astype(np.float16),
            sal=maps["sal"].astype(np.float16),
        )
    return config, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("--maps", action="store_true")
    ap.add_argument("--configs", default=",".join(common.CONFIGS))
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    entries = json.loads(Path(a.manifest).read_text())
    name = Path(a.manifest).stem
    (common.OUT / "res").mkdir(parents=True, exist_ok=True)
    jobs = []
    for c in a.configs.split(","):
        md = None
        if a.maps:
            md = common.OUT / "maps" / f"{name}.{c}"
            md.mkdir(parents=True, exist_ok=True)
        jobs += [(c, e, md and str(md)) for e in entries]
    out = {c: [] for c in a.configs.split(",")}
    with Pool(a.workers) as pool:
        for c, r in pool.imap_unordered(_job, jobs, chunksize=4):
            out[c].append(r)
    for c, rs in out.items():
        with open(common.OUT / "res" / f"{name}.{c}.jsonl", "w") as f:
            for r in sorted(rs, key=lambda r: r["key"]):
                f.write(json.dumps(r) + "\n")
        print(name, c, len(rs), "found", sum(r["found"] for r in rs), "ov", sum(r["ov_events"] for r in rs))


if __name__ == "__main__":
    main()
