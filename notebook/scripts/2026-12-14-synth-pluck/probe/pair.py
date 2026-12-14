"""Paired comparison real clip vs its stand-ins (mean over the draws of each clip), for the
three lowest tines. Per config: clips where the real clip has an overtone event / a lag > 4 /
onset@f0 < 0.5 / is missed, and how often its stand-ins do the same; per-clip differences of
the map values (real - stand-in mean), median over clips with sign counts.
Usage: pair.py <stand-in name> [configs]"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402
import numpy as np  # noqa: E402

C = common.clips()


def load(name, config):
    out = defaultdict(list)
    for line in open(common.OUT / "res" / f"{name}.{config}.jsonl"):
        r = json.loads(line)
        out[r["key"].split("_")[0]].append(r)
    return out


def main():
    name = sys.argv[1]
    configs = sys.argv[2].split(",") if len(sys.argv) > 2 else list(common.CONFIGS)
    for cfg in configs:
        R, S = load("real", cfg), load(name, cfg)
        print(f"\n== {cfg}: real vs {name}")
        for g in ("C4", "D4", "E4", "low3"):
            ids = [i for i in R if (C[i]["group"] == g if g != "low3" else C[i]["group"] in ("C4", "D4", "E4"))]
            if not ids:
                continue
            line = [f"{g} n={len(ids)}"]
            for label, f in (
                ("ov", lambda r: r["ov_events"] > 0),
                ("lag>4", lambda r: r["lag"] is None or r["lag"] > 4),
                ("onset<0.5", lambda r: r["onset_f0"] < 0.5),
                ("missed", lambda r: not r["found"]),
            ):
                rr = [f(R[i][0]) for i in ids]
                ss = [np.mean([f(s) for s in S[i]]) for i in ids]
                line.append(f"{label}: real {sum(rr)} / stand-in {sum(ss):.1f}")
            print("  " + "; ".join(line))
            for k in ("pitch_ov", "onset_ov", "onset_f0", "pres_max"):
                d = np.array([R[i][0][k] - np.mean([s[k] for s in S[i]]) for i in ids])
                print(f"     {k:9s} real - stand-in: median {np.median(d):+.2f}, real higher in {int((d > 0).sum())}/{len(d)}")
            lr = np.array([np.nan if R[i][0]["lag"] is None else R[i][0]["lag"] for i in ids], float)
            ls = np.array([np.nanmean([np.nan if s["lag"] is None else s["lag"] for s in S[i]]) for i in ids], float)
            d = lr - ls
            print(f"     lag frames real - stand-in: median {np.nanmedian(d):+.1f}, real later in {int((d > 0).sum())}/{int(np.isfinite(d).sum())}")


if __name__ == "__main__":
    main()
