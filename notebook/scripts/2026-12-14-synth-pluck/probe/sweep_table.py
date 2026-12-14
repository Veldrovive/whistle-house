"""Step 4 table: S1 stand-ins of the three lowest tines (draws 0-1) with one thing changed
(sweep_build.py), against S1 itself (draws 0-1 of the same clips), per config.
Also S1slow (tones rising over 20 ms instead of 1-6 ms) and H2 (hybrid2.py) if present.
Usage: sweep_table.py [configs]"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402
import numpy as np  # noqa: E402

C = common.clips()
LOW3 = ("C4", "D4", "E4")


def load(name, cfg, keyfilter=None):
    f = common.OUT / "res" / f"{name}.{cfg}.jsonl"
    if not f.exists():
        return None
    rs = [json.loads(line) for line in open(f)]
    rs = [r for r in rs if C[r["key"].split("_")[0]]["group"] in LOW3]
    if keyfilter:
        rs = [r for r in rs if keyfilter(r["key"])]
    return rs


def row(label, rs):
    lag = np.array([60 if r["lag"] is None else r["lag"] for r in rs], float)
    return (f"| {label} | {len(rs)} | {100 * np.mean([r['ov_events'] > 0 for r in rs]):.0f} | {np.median([r['pitch_ov'] for r in rs]):.2f} | "
            f"{np.median([r['onset_ov'] for r in rs]):.2f} | {lag.mean():.1f} | {100 * np.mean(lag > 4):.0f} | "
            f"{np.median([r['onset_f0'] for r in rs]):.2f} | {100 * np.mean([r['onset_f0'] < 0.5 for r in rs]):.0f} | {sum(not r['found'] for r in rs)} |")


def main():
    configs = sys.argv[1].split(",") if len(sys.argv) > 1 else list(common.CONFIGS)
    d01 = lambda k: k.split("_")[1] in ("0", "1")
    for cfg in configs:
        print(f"\n**{cfg}** (C4 + D4 + E4)\n")
        print("| stand-in | n | ov event % | pitch@ov | onset@ov | lag mean | lag > 4 % | onset@f0 | onset@f0 < 0.5 % | missed |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        real = load("real", cfg)
        print(row("real clips", real))
        print(row("S1 (as matched)", load("S1", cfg, d01)))
        for t in ("lev-15", "lev-10", "lev-5", "lev+5", "lev+10", "lev+15", "ovdb-20", "ovdb-10", "ovdb-5", "ovdb+5", "ovdb+10", "ovr0.5", "ovr2.0"):
            rs = load(f"sw_{t}", cfg)
            if rs:
                print(row(t, rs))
        rs = load("S1slow", cfg)
        if rs:
            print(row("S1slow (tones rise over 20 ms)", rs))
        rs = load("H2", cfg)
        if rs:
            print(f"\n**{cfg}**: one part swapped (hybrid2.py; R- = real clip with that part from S1, S+ = S1 with that part real)\n")
            print("| hybrid | n | ov event % | pitch@ov | onset@ov | lag mean | lag > 4 % | onset@f0 | onset@f0 < 0.5 % | missed |")
            print("|---|---|---|---|---|---|---|---|---|---|")
            h1 = load("H_S1", cfg)
            if h1:
                print(row("RRR (real)", [r for r in h1 if r["key"].endswith("RRR")]))
                print(row("SSS (S1)", [r for r in h1 if r["key"].endswith("SSS")]))
            for tag in ("R-", "S+"):
                for part in ("Elow", "Emid", "Ehigh", "Eatk", "Eaft", "Oatk", "Oaft"):
                    print(row(tag + part, [r for r in rs if r["key"].endswith(tag + part)]))


if __name__ == "__main__":
    main()
