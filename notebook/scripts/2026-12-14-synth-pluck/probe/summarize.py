"""Tables of run.py results by tine group and loudness band (the real clip's labeller snr).

Per cell: n (clips x draws), found %, overtone events per clip and share of clips with one,
other pluck events (by class), median pitch / onset map at the note and in the overtone band
(0.3 s after the onset), presence lag (frames from the labelled onset to pluck presence >=
on_threshold; "none" = not within 0.6 s), share with lag > 4.
Usage: summarize.py <config> <name> [<name> ...] [--by group|band|both] [--md]"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402
import numpy as np  # noqa: E402

C = common.clips()


def load(name, config):
    rs = [json.loads(line) for line in open(common.OUT / "res" / f"{name}.{config}.jsonl")]
    for r in rs:
        r["id"] = r["key"].split("_")[0]
    return rs


def cell(rs):
    if not rs:
        return None
    med = lambda k: np.median([r[k] for r in rs if r[k] is not None]) if any(r[k] is not None for r in rs) else float("nan")
    lags = [r["lag"] for r in rs]
    other = Counter(o for r in rs for o in r["other"] if o != "ov")
    return {
        "n": len(rs),
        "found": 100 * np.mean([r["found"] for r in rs]),
        "ov_per": np.mean([r["ov_events"] for r in rs]),
        "ov_any": 100 * np.mean([r["ov_events"] > 0 for r in rs]),
        "other": dict(other),
        "pitch_f0": med("pitch_f0"),
        "onset_f0": med("onset_f0"),
        "pitch_ov": med("pitch_ov"),
        "onset_ov": med("onset_ov"),
        "lag_med": np.median([lg for lg in lags if lg is not None]) if any(lg is not None for lg in lags) else float("nan"),
        "lag_gt4": 100 * np.mean([lg is None or lg > 4 for lg in lags]),
        "lag_none": sum(lg is None for lg in lags),
        "onset_weak": 100 * np.mean([r["onset_f0"] < 0.5 for r in rs]),
    }


GROUPS = [("C4", None), ("D4", None), ("E4", None), ("rest", None)]


def keys(by):
    if by == "group":
        return [(g, lambda c, g=g: c["group"] == g) for g in ("C4", "D4", "E4", "rest")] + [("all", lambda c: True)]
    if by == "band":
        return [(b, lambda c, b=b: c["band"] == b) for b in ("<38", "38-50", ">=50")]
    out = []
    for g in ("C4", "D4", "E4", "rest"):
        for b in ("<38", "38-50", ">=50"):
            out.append((f"{g} {b}", lambda c, g=g, b=b: c["group"] == g and c["band"] == b))
    return out


def fmt(c):
    if c is None:
        return "| – " * 9
    o = ", ".join(f"{k} {v}" for k, v in sorted(c["other"].items()))
    return (f"| {c['n']} | {c['found']:.0f} | {c['ov_per']:.2f} ({c['ov_any']:.0f}%) | {c['pitch_f0']:.2f} | {c['onset_f0']:.2f} | "
            f"{c['pitch_ov']:.2f} | {c['onset_ov']:.2f} | {c['lag_med']:.0f} / {c['lag_gt4']:.0f}% | {c['onset_weak']:.0f}% | {o or '-'} |")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    by = "group"
    for a in sys.argv:
        if a.startswith("--by="):
            by = a[5:]
    config, names = args[0], args[1:]
    print(f"\n**{config}**, by {by}\n")
    print("| cell | set | n | found % | ov events/clip (clips with one) | pitch@f0 | onset@f0 | pitch@ov band | onset@ov band | lag med / >4 | onset@f0 < 0.5 | other pluck events |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    data = {n: load(n, config) for n in names}
    for label, sel in keys(by):
        for n in names:
            rs = [r for r in data[n] if sel(C[r["id"]])]
            if rs:
                print(f"| {label} | {n} " + fmt(cell(rs)))


if __name__ == "__main__":
    main()
