"""Table of the band-swap hybrids (hybrid.py, run.py): per combination of sources (fundamental
band F, overtone band O, everything else E; R = real, S = stand-in), the three lowest tines:
share with an overtone event, presence lag (mean frames, share > 4), onset map at the note
(median, share < 0.5), pluck presence max, missed. Also checks RRR against the real clip run.
Usage: hybrid_table.py <hybrid manifest name> [configs]"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402
import numpy as np  # noqa: E402

C = common.clips()


def main():
    name = sys.argv[1]
    configs = sys.argv[2].split(",") if len(sys.argv) > 2 else list(common.CONFIGS)
    for cfg in configs:
        rs = [json.loads(line) for line in open(common.OUT / "res" / f"{name}.{cfg}.jsonl")]
        real = {json.loads(line)["key"]: json.loads(line) for line in open(common.OUT / "res" / f"real.{cfg}.jsonl")}
        same = [r for r in rs if r["key"].endswith("_RRR")]
        agree = sum(
            r["lag"] == real[r["key"].split("_")[0]]["lag"]
            and r["ov_events"] == real[r["key"].split("_")[0]]["ov_events"]
            and r["found"] == real[r["key"].split("_")[0]]["found"]
            and abs(r["onset_f0"] - real[r["key"].split("_")[0]]["onset_f0"]) < 1e-3
            for r in same
        )
        print(f"\n**{cfg}** ({name}; RRR identical to the real clip in lag, overtone events, found and onset@f0: {agree}/{len(same)})\n")
        print("| F O E | group | n | ov event % | lag mean | lag > 4 % | onset@f0 median | onset@f0 < 0.5 % | onset@ov | pitch@ov | missed |")
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        for g in ("low3", "C4", "D4", "E4"):
            for combo in ("RRR", "SRR", "RSR", "RRS", "RSS", "SRS", "SSR", "SSS"):
                sel = [r for r in rs if r["key"].endswith(combo) and (g == "low3" or C[r["key"].split("_")[0]]["group"] == g)]
                if not sel:
                    continue
                lag = np.array([60 if r["lag"] is None else r["lag"] for r in sel], float)
                print(
                    f"| {' '.join(combo)} | {g} | {len(sel)} | {100 * np.mean([r['ov_events'] > 0 for r in sel]):.0f} | {lag.mean():.1f} | "
                    f"{100 * np.mean(lag > 4):.0f} | {np.median([r['onset_f0'] for r in sel]):.2f} | {100 * np.mean([r['onset_f0'] < 0.5 for r in sel]):.0f} | "
                    f"{np.median([r['onset_ov'] for r in sel]):.2f} | {np.median([r['pitch_ov'] for r in sel]):.2f} | {sum(not r['found'] for r in sel)} |"
                )
            if g != "low3":
                continue


if __name__ == "__main__":
    main()
