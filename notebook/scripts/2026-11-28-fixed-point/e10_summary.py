"""Compact view of an E10 result: one column per model, the rows that decide a port.

.venv/bin/python scratch/svh/e10_summary.py e10_final.pkl [front]     (front: "+g6" or "")
"""

import pickle
import sys

import svh
from svh import groups, summarize

res = pickle.loads((svh.HERE / "results" / sys.argv[1]).read_bytes())
front = sys.argv[2] if len(sys.argv) > 2 else "+g6"
g = groups(res)
tags = [t for t in res[0]["variants"] if t.endswith(front) and " hold" not in t]
if front == "":
    tags = [t for t in tags if "+g" not in t]
WEIRD = "fifine: 120 Hz hum on, nobody there (3 clips)"


def val(grp, tag, metric, hold=False):
    t = tag + (" hold1" if hold else "")
    if t not in g[grp][0]["variants"]:
        return "-"
    return summarize(g[grp], t).get(metric, "-")


def tunes(grp, tag):
    clips = [r for r in g.get(grp, []) if r["meta"].get("tune")]
    hit = sum(any(m[3] >= 0.5 for m in r["variants"][tag]["matches"]["strict"]) for r in clips)
    return f"{hit}/{len(clips)}"


def n_matches(grp, tag, hold):
    t = tag + (" hold1" if hold else "")
    if t not in g[grp][0]["variants"]:
        return "-"
    return sum(m[3] >= 0.5 for r in g[grp] for m in r["variants"][t]["matches"]["dirk"])


rows = {
    "fifine speech: hum % of frames": lambda t: val("fifine:speech", t, "hum%"),
    "fifine speech: hum ev/min": lambda t: val("fifine:speech", t, "hum_ev/min"),
    "fifine speech: hum ev/min, hold": lambda t: val("fifine:speech", t, "hum_ev/min", True),
    "fifine speech unseen (5): hum ev/min": lambda t: val(
        "fifine:speech (val+test clips)", t, "hum_ev/min"
    ),
    "fifine speech: tune matches lenient, hold": lambda t: n_matches("fifine:speech", t, True),
    "fifine speech: tune matches lenient, no hold": lambda t: n_matches("fifine:speech", t, False),
    "fifine speech: speech out %": lambda t: val("fifine:speech", t, "speech%"),
    "fifine hum: % of voiced": lambda t: val("fifine:hum", t, "hum%_of_voiced"),
    "fifine hum: speech out %": lambda t: val("fifine:hum", t, "speech%"),
    "hummed tune clips": lambda t: tunes("fifine:hum", t),
    "hummed tune clips, hold": lambda t: (
        tunes("fifine:hum", t + " hold1") if t + " hold1" in g["fifine:hum"][0]["variants"] else "-"
    ),
    "fifine whistle: % of frames": lambda t: val("fifine:whistle", t, "whistle%"),
    "whistled tune clips": lambda t: tunes("fifine:whistle", t),
    "120 Hz clips: hum ev/min": lambda t: val(WEIRD, t, "hum_ev/min"),
    "fifine silence: hum+wh ev/min": lambda t: (
        val("fifine:silence", t, "hum_ev/min") + val("fifine:silence", t, "wh_ev/min")
    ),
    "musan speech: hum ev/min": lambda t: val("musan speech val", t, "hum_ev/min"),
    "musan speech: hum ev/min, hold": lambda t: val("musan speech val", t, "hum_ev/min", True),
    "musan music: hum ev/min, hold": lambda t: val("musan music val", t, "hum_ev/min", True),
    "musan noise: hum ev/min, hold": lambda t: val("musan noise val", t, "hum_ev/min", True),
    "musan noise: whistle ev/min": lambda t: val("musan noise val", t, "wh_ev/min"),
    "musan all: tune matches lenient, hold": lambda t: sum(
        n_matches(k, t, True) for k in ("musan speech val", "musan music val", "musan noise val")
    ),
    "mlend hums: % of voiced": lambda t: val("mlend hums val", t, "hum%_of_voiced"),
    "mlend whistles: % of frames": lambda t: val("mlend whistles val", t, "whistle%"),
    "mac speech: hum ev/min": lambda t: val("mac:speech", t, "hum_ev/min"),
}
w0 = max(len(k) for k in rows) + 1
short = [t[: len(t) - len(front)] if front else t for t in tags]
w = max(9, *(len(s) + 1 for s in short))
print(f"front: {front or '(none)'}")
print(" " * w0 + "".join(f"{s:>{w}}" for s in short))
for name, fn in rows.items():
    print(f"{name:<{w0}}" + "".join(f"{fn(t)!s:>{w}}" for t in tags))
