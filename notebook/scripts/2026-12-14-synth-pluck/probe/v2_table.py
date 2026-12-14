"""Side by side: real / S0 / S1 / V0 / V1 (or the sets given), per config.
C4 + D4 + E4: found %, clips with an overtone event %, lag mean / > 4 %, onset@f0 median /
< 0.5 %; higher tines: found %; other pluck events per clip by class (all 92 clips).
Usage: v2_table.py [set ...]"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402
import numpy as np  # noqa: E402

C = common.clips()


def load(name, cfg):
    f = common.OUT / "res" / f"{name}.{cfg}.jsonl"
    return [json.loads(line) for line in open(f)] if f.exists() else None


def main():
    sets = sys.argv[1:] or ["real", "S0", "S1", "V0", "V1"]
    for cfg in common.CONFIGS:
        print(f"\n**{cfg}**\n")
        print("| set | n low3 | found % | overtone event % | lag mean / > 4 % | onset@f0 median / < 0.5 % | n higher | higher found % | other pluck events per clip (all tines) |")
        print("|---|---|---|---|---|---|---|---|---|")
        for s in sets:
            rs = load(s, cfg)
            if rs is None:
                continue
            g = lambda r: C[r["key"].split("_")[0]]["group"]
            lo = [r for r in rs if g(r) in ("C4", "D4", "E4")]
            hi = [r for r in rs if g(r) == "rest"]
            lag = np.array([60 if r["lag"] is None else r["lag"] for r in lo], float)
            oth = Counter(o for r in rs for o in r["other"] if o != "ov")
            per = ", ".join(f"{k} {v / len(rs):.2f}" for k, v in sorted(oth.items())) or "-"
            print(
                f"| {s} | {len(lo)} | {100 * np.mean([r['found'] for r in lo]):.0f} | {100 * np.mean([r['ov_events'] > 0 for r in lo]):.0f} | "
                f"{lag.mean():.1f} / {100 * np.mean(lag > 4):.0f} | {np.median([r['onset_f0'] for r in lo]):.2f} / {100 * np.mean([r['onset_f0'] < 0.5 for r in lo]):.0f} | "
                f"{len(hi)} | {100 * np.mean([r['found'] for r in hi]):.0f} | {per} |"
            )


if __name__ == "__main__":
    main()
