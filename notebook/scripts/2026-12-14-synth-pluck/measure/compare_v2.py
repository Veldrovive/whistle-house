"""Before / after: real notes against the v1 and the v2 synthesiser (run.py ... v1 / v2:
features.json + patches.npz, features_v2.json + patches_v2.npz). Same real notes, same
matching. Prints markdown (appended to RESULTS.md as "v2 (2026-12-14)").

"outside" = a real note outside the 1-99% range of the synthetic pool of its own pitch
group (C4, D4, E4, rest), as in analyze.py. "corner" = the real median of a group under the
pool's 10th or over its 90th percentile.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

OUT = Path("/private/tmp/claude-501/s/624920792947/scratchpad/measure")
rows = {r["id"]: r for r in json.loads((OUT / "real_clips.json").read_text())}
GROUPS = ["C4", "D4", "E4", "rest"]
BANDS = ["soft", "medium", "loud"]


def group(hz):
    return "C4" if hz < 280 else "D4" if hz < 310 else "E4" if hz < 345 else "rest"


def band(snr):
    return "soft" if snr < 38 else "medium" if snr < 50 else "loud"


def load(suffix):
    R = json.loads((OUT / f"features{suffix}.json").read_text())
    real = [r for r in R if r["src"] == "real"]
    for r in R:
        r["g"] = group(r["hz"])
    for r in real:
        r["b"] = band(rows[r["id"]]["snr"])
    for r in R:
        if r["src"] == "synth":
            r["b"] = real[r["idx"]]["b"]
    return R, real


# argv[1]: the suffix of the v2 run to compare with v1 ("_v2" = final, "_v2a" = intermediate)
import sys  # noqa: E402

SUF2 = sys.argv[1] if len(sys.argv) > 1 else "_v2"
R1, real = load("")
R2, _ = load(SUF2)

# decay law of the real notes (for ring-along tones), as analyze.py
hz = np.array([r["features"]["f0"] for r in real])
rate = np.array([r["features"]["f0_rate"] or np.nan for r in real])
ok = np.isfinite(rate)
a_real, logc = np.polyfit(np.log(hz[ok]), np.log(rate[ok]), 1)
law_real = lambda h: np.exp(logc) * h**a_real  # noqa: E731


def derive(r, law):
    f = r["features"]
    rg = f.get("ring") or []
    sus = [x for x in rg if (x.get("dur") or 0) >= 0.15 and x.get("rate")]
    # ring-along proper = not the extra inharmonic partials at 7-10x
    rs = [x for x in sus if not 6.9 <= x["ratio"] <= 10.5]
    r100 = [x["rel100"] for x in rs if x.get("rel100") is not None]
    f["ring_rel100"] = max(r100) if r100 else None
    dv = [x["rate"] / law(x["hz"], r) for x in rs]
    f["ring_decay_vs_law"] = float(np.median(dv)) if dv else None
    ex = [x for x in rg if 6.9 <= x["ratio"] <= 10.5]
    f["x710_n"] = len(ex)
    e100 = [x["rel100"] for x in ex if x.get("rel100") is not None]
    f["x710_rel100"] = max(e100) if e100 else None
    f["ot_rate_per_khz"] = (f["ot_rate"] / (f["ot_hz"] / 1000)) if f.get("ot_rate") else None
    f["thump_excess"] = (
        10 * np.log10(max(10 ** (f["thump_bb_dbfs"] / 10) - 10 ** (f["room_bb_dbfs"] / 10), 1e-15))
    )


for r in real:
    derive(r, lambda h, r: law_real(h))
for R in (R1, R2):
    for s in R:
        if s["src"] == "synth":
            derive(s, lambda h, r: r["info"]["scale"] * h ** r["info"]["power"])


def val(r, k):
    v = r["features"].get(k)
    return np.nan if v is None else float(v)


def pool(R, var, g=None, b=None):
    return [s for s in R if s["src"] == "synth" and s["variant"] == var
            and (g is None or s["g"] == g) and (b is None or s["b"] == b)]


def outside(R, var, key, rr):
    n_out = n = 0
    for r in rr:
        x = val(r, key)
        if not np.isfinite(x):
            continue
        pg = np.array([val(s, key) for s in pool(R, var, r["g"])])
        pg = pg[np.isfinite(pg)]
        if len(pg) < 20:
            continue
        lo, hi = np.percentile(pg, [1, 99])
        n += 1
        n_out += x < lo or x > hi
    return f"{n_out}/{n}"


def pct(R, var, key, g=None, b=None):
    p = np.array([val(s, key) for s in pool(R, var, g, b)])
    p = p[np.isfinite(p)]
    if len(p) < 6:
        return ""
    return "/".join(f"{x:.{DEC}f}" for x in np.percentile(p, [1, 50, 99]))


DEC = 1


def row(label, key, g=None, b=None, dec=1):
    global DEC
    DEC = dec
    rr = [r for r in real if (g is None or r["g"] == g) and (b is None or r["b"] == b)]
    v = np.array([val(r, key) for r in rr])
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return None
    real_s = f"{np.median(v):.{dec}f} ({v.min():.{dec}f}..{v.max():.{dec}f}) n={len(v)}"
    return (f"| {label} | {real_s} | {pct(R1, 'tine', key, g, b)} | {pct(R2, 'tine', key, g, b)} | "
            f"{outside(R1, 'tine', key, rr)} | {outside(R2, 'tine', key, rr)} | "
            f"{outside(R1, 'tine-aug', key, rr)} | {outside(R2, 'tine-aug', key, rr)} |")


def slope_line():
    out = []
    for g in GROUPS + ["low3"]:
        sel = (lambda r: r["g"] != "rest") if g == "low3" else (lambda r, g=g: r["g"] == g)
        cells = []
        for name, items in (("real", [r for r in real if sel(r)]),
                            ("v1", [s for s in pool(R1, "tine") if sel(s)]),
                            ("v2", [s for s in pool(R2, "tine") if sel(s)])):
            x = np.array([val(r, "f0_L100") for r in items])
            y = np.array([val(r, "thump_excess") for r in items])
            m = np.isfinite(x) & np.isfinite(y) & (y > -140)
            cells.append(f"{np.polyfit(x[m], y[m], 1)[0]:.2f}")
        out.append(f"| {g} | " + " | ".join(cells) + " |")
    return "\n".join(out)


TABLE = [
    ("2 thump over room, soft (dB)", "thump_bb_snr", None, "soft", 1),
    ("2 thump over room, medium", "thump_bb_snr", None, "medium", 1),
    ("2 thump over room, loud", "thump_bb_snr", None, "loud", 1),
    ("2 thump - f0 at 30 ms, C4/D4/E4/rest", None, None, None, 1),
    ("2 thump duration, loud (s)", "thump_dur", None, "loud", 3),
    ("2 thump duration, medium (s)", "thump_dur", None, "medium", 3),
    ("2 thump 4-8 kHz over room, C4", "thump_4000_8000", "C4", None, 1),
    ("2 thump 4-8 kHz over room, D4", "thump_4000_8000", "D4", None, 1),
    ("2 thump 4-8 kHz over room, E4", "thump_4000_8000", "E4", None, 1),
    ("2 thump centroid, C4 (Hz)", "thump_centroid", "C4", None, 0),
    ("2 thump centroid, D4", "thump_centroid", "D4", None, 0),
    ("2 thump centroid, E4", "thump_centroid", "E4", None, 0),
    ("2 thump centroid, rest", "thump_centroid", "rest", None, 0),
    ("3 overtone - f0 at 0.1 s, C4 (dB)", "ot_rel_100", "C4", None, 1),
    ("3 overtone - f0 at 0.1 s, D4", "ot_rel_100", "D4", None, 1),
    ("3 overtone - f0 at 0.1 s, E4", "ot_rel_100", "E4", None, 1),
    ("3 overtone audible, C4 (s)", "ot_dur", "C4", None, 3),
    ("3 overtone audible, D4", "ot_dur", "D4", None, 3),
    ("3 overtone audible, E4", "ot_dur", "E4", None, 3),
    ("3 overtone audible, rest", "ot_dur", "rest", None, 3),
    ("3 overtone decay per kHz, low 3 (dB/s/kHz)", "ot_rate_per_khz", "low3", None, 0),
    ("3 overtone decay per kHz, rest", "ot_rate_per_khz", "rest", None, 0),
    ("3 overtone decay, rest (dB/s)", "ot_rate", "rest", None, 0),
    ("4 tones at 7-10x f0 per note, D4", "x710_n", "D4", None, 2),
    ("4 tones at 7-10x f0 per note, E4", "x710_n", "E4", None, 2),
    ("4 loudest 7-10x tone - f0 at 0.1 s, all", "x710_rel100", None, None, 1),
    ("4 18x partial peak - f0 peak, C4/D4/E4", "ot2_rel_peak", "low3", None, 1),
    ("5 ring-along - f0 at 0.1 s, rest (dB)", "ring_rel100", "rest", None, 1),
    ("5 ring-along decay / law, rest", "ring_decay_vs_law", "rest", None, 2),
    ("6 2nd harmonic - f0 at 0.1 s, all (dB)", "h2_rel100", None, None, 1),
    ("6 2nd harmonic measurable (snr >= 8 at peak), all", "h2_snr", None, None, 1),
    ("6 3rd harmonic - f0 at 0.1 s, all", "h3_rel100", None, None, 1),
    ("6 2nd harmonic decay / f0 decay, all", "h2_rate_ratio", None, None, 2),
    ("7 f0 peak time, loud (s)", "f0_tpeak_wide", None, "loud", 3),
    ("7 f0 10-90% rise, loud (s)", "f0_rise", None, "loud", 3),
    ("7 f0 10-90% rise, soft", "f0_rise", None, "soft", 3),
    ("7 overtone peak time, C4/D4/E4 (s)", "ot_tpeak", "low3", None, 3),
    ("7 overtone peak - f0 peak (s), C4/D4/E4", "ot_lead", "low3", None, 3),
]


def before_after():
    lines = ["| item / feature | real median (min..max) | v1 tine p1/p50/p99 | v2 tine p1/p50/p99 | "
             "outside v1 tine | outside v2 tine | outside v1 tine-aug | outside v2 tine-aug |",
             "|---|---|---|---|---|---|---|---|"]
    for label, key, g, b, d in TABLE:
        if key is None:
            for gg in GROUPS:
                x = row(f"2 thump - f0 at 30 ms, {gg} (dB)", "thump_rel_f0", gg, None, 1)
                if x:
                    lines.append(x)
            continue
        if g == "low3":
            # pooled over the three low tines
            x = None
            rr = [r for r in real if r["g"] != "rest"]
            v = np.array([val(r, key) for r in rr])
            v = v[np.isfinite(v)]
            if len(v):
                def pc(R):
                    p = np.array([val(s, key) for s in pool(R, "tine") if s["g"] != "rest"])
                    p = p[np.isfinite(p)]
                    return "/".join(f"{q:.{d}f}" for q in np.percentile(p, [1, 50, 99]))
                x = (f"| {label} | {np.median(v):.{d}f} ({v.min():.{d}f}..{v.max():.{d}f}) n={len(v)} | {pc(R1)} | {pc(R2)} | "
                     f"{outside(R1, 'tine', key, rr)} | {outside(R2, 'tine', key, rr)} | "
                     f"{outside(R1, 'tine-aug', key, rr)} | {outside(R2, 'tine-aug', key, rr)} |")
        else:
            x = row(label, key, g, b, d)
        if x:
            lines.append(x)
    return "\n".join(lines)


def thump_by_band():
    lines = ["| band | real median | v1 tine median (matched) | v2 tine median (matched) |", "|---|---|---|---|"]
    for b in BANDS:
        rv = [val(r, "thump_bb_snr") for r in real if r["b"] == b]
        lines.append(f"| {b} | {np.median(rv):.1f} | "
                     f"{np.nanmedian([val(s, 'thump_bb_snr') for s in pool(R1, 'tine', b=b)]):.1f} | "
                     f"{np.nanmedian([val(s, 'thump_bb_snr') for s in pool(R2, 'tine', b=b)]):.1f} |")
    return "\n".join(lines)


def eyes():
    blocks_t = [("before", -0.15, -0.06), ("onset", -0.05, 0.05), ("0.05-0.3 s", 0.05, 0.3),
                ("0.3-0.7 s", 0.3, 0.7), ("0.7-1.2 s", 0.7, 1.2)]
    blocks_f = [("f0/4-f0/1.5", -48, -14), ("just under f0", -13, -2), ("f0", -1, 1),
                ("f0-2f0", 2, 22), ("2f0", 23, 25), ("2f0-3f0", 26, 36), ("3f0", 37, 39),
                ("3f0-4f0", 40, 46), ("4f0", 47, 49), ("4.2-6x", 50, 61), ("6-7x", 62, 67),
                ("7-16x", 68, 96)]
    P = {}
    for suf, R in (("", R1), (SUF2, R2)):
        z = np.load(OUT / f"patches{suf}.npz")
        p = z["p"].astype(np.float32)
        ks, ts = z["ks"], z["ts"]
        i0, j1 = int(np.argmin(abs(ks))), int(np.argmin(abs(ts - 0.1)))
        P[suf] = (p - p[:, j1 : j1 + 1, i0 : i0 + 1], R)
    groups = [(g, None) for g in GROUPS] + [(g, b) for g in ("C4", "D4", "E4") for b in BANDS]
    onset_lines = ["| group | band | real n | v1 tine | v2 tine | v1 tine-aug | v2 tine-aug |",
                   "|---|---|---|---|---|---|---|"]
    new_lines = []
    below_lines = []
    for g, b in groups:
        cells = []
        nreal = 0
        ex = {}
        for var in ("tine", "tine-aug"):
            for suf in ("", SUF2):
                p, R = P[suf]
                ir = [i for i, r in enumerate(R) if r["src"] == "real" and r["g"] == g and (b is None or r["b"] == b)]
                isy = [i for i, r in enumerate(R) if r["src"] == "synth" and r["variant"] == var
                       and r["g"] == g and (b is None or r["b"] == b)]
                nreal = len(ir)
                if len(ir) < 3:
                    continue
                med = np.nanmedian(p[ir], axis=0)
                lo, hi = np.nanpercentile(p[isy], [5, 95], axis=0)
                e = np.where(med > hi, med - hi, np.where(med < lo, med - lo, 0.0))
                e[~np.isfinite(med)] = np.nan
                ex[(var, suf)] = e
        if nreal < 3:
            continue
        ti = (ts >= -0.05) & (ts <= 0.05)
        for var in ("tine", "tine-aug"):
            for suf in ("", SUF2):
                e = ex[(var, suf)][ti]
                fin = np.isfinite(e)
                above, below = np.mean(e[fin] > 0), np.mean(e[fin] < 0)
                cells.append(f"{above + below:.0%} (+{above:.0%} / -{below:.0%})")
        onset_lines.append(f"| {g} | {b or 'all'} | {nreal} | " + " | ".join(cells) + " |")
        for var in ("tine", "tine-aug"):
            e2 = ex[(var, SUF2)]
            for tn, ta, tb in blocks_t:
                tm = (ts >= ta) & (ts <= tb)
                for fn, ka, kb in blocks_f:
                    km = (ks >= ka) & (ks <= kb)
                    a2 = e2[np.ix_(tm, km)]
                    f2 = np.isfinite(a2)
                    if f2.sum() and np.mean(a2[f2] < 0) >= 0.10:
                        nz = a2[f2 & (a2 < 0)]
                        below_lines.append(f"| {g} {b or 'all'} | {var} | {tn} | {fn} | "
                                           f"{np.mean(a2[f2] < 0):.0%} | {np.median(nz):+.1f} |")
        # new regions: >= 25% of a region outside with v2 where v1 had < 25%, or the sign flipped
        for var in ("tine", "tine-aug"):
            e1, e2 = ex[(var, "")], ex[(var, SUF2)]
            for tn, ta, tb in blocks_t:
                tm = (ts >= ta) & (ts <= tb)
                for fn, ka, kb in blocks_f:
                    km = (ks >= ka) & (ks <= kb)
                    a1, a2 = e1[np.ix_(tm, km)], e2[np.ix_(tm, km)]
                    f1, f2 = np.isfinite(a1), np.isfinite(a2)
                    if f2.sum() == 0:
                        continue
                    s1a, s1b = np.mean(a1[f1] > 0), np.mean(a1[f1] < 0)
                    s2a, s2b = np.mean(a2[f2] > 0), np.mean(a2[f2] < 0)
                    if (s2a >= 0.25 and s1a < 0.25) or (s2b >= 0.25 and s1b < 0.25):
                        nz = a2[f2 & (a2 != 0)]
                        new_lines.append(
                            f"| {g} {b or 'all'} | {var} | {tn} | {fn} | v1 +{s1a:.0%}/-{s1b:.0%} | "
                            f"v2 +{s2a:.0%}/-{s2b:.0%} | {np.median(nz):+.1f} |")
    global BELOW
    BELOW = below_lines
    return "\n".join(onset_lines), "\n".join(
        ["| group band | variant | time | freq | v1 share above/below | v2 share above/below | median distance (dB) |",
         "|---|---|---|---|---|---|---|"] + new_lines) if new_lines else "none"


CORNER_KEYS = ["f0_snr", "f0_tpeak_wide", "f0_rise", "f0_rate", "rate_vs_law", "f0_rate_ratio",
               "f0_beat_std", "f0_glide_g1", "ot_ratio", "ot_rel_start", "ot_rel_peak",
               "ot_rel_100", "ot_lead", "ot_tpeak", "ot_rate", "ot_rate_per_khz", "ot_dur", "ot_snr",
               "ot2_rel_peak", "ot2_rate", "h2_rel100", "h2_rate_ratio", "h3_rel100", "h2_snr",
               "h3_snr", "thump_bb_snr", "thump_rel_f0", "thump_dur", "thump_centroid",
               "thump_60_150", "thump_150_400", "thump_400_1000", "thump_1000_2000",
               "thump_2000_4000", "thump_4000_8000", "body_60_150", "body_150_400",
               "body_400_1000", "body_1000_2000", "body_2000_4000", "x710_n", "x710_rel100",
               "ring_rel100", "ring_decay_vs_law"]


def corners():
    lines = ["| feature | group | real median | v1 tine pct of real median | v2 tine pct | v2 tine-aug pct |",
             "|---|---|---|---|---|---|"]
    for key in CORNER_KEYS:
        for g in GROUPS:
            v = np.array([val(r, key) for r in real if r["g"] == g])
            v = v[np.isfinite(v)]
            if len(v) < 4:
                continue
            m = np.median(v)
            res = []
            for R, var in ((R1, "tine"), (R2, "tine"), (R2, "tine-aug")):
                p = np.array([val(s, key) for s in pool(R, var, g)])
                p = p[np.isfinite(p)]
                res.append(100 * np.mean(p < m) if len(p) > 20 else np.nan)
            if (res[1] < 10 or res[1] > 90) and np.isfinite(res[1]):
                lines.append(f"| {key} | {g} | {m:.3g} | {res[0]:.0f} | {res[1]:.0f} | {res[2]:.0f} |")
    return "\n".join(lines)


def thump_pcts():
    items = [("thump over room", "thump_bb_snr", "b", BANDS), ("thump - f0 at 30 ms", "thump_rel_f0", "g", GROUPS),
             ("thump duration", "thump_dur", "b", BANDS), ("thump 4-8 kHz", "thump_4000_8000", "g", GROUPS),
             ("thump centroid", "thump_centroid", "g", GROUPS)]
    out = ["| item | cell | real median | pct in v1 tine | pct in v2 tine | pct in v2 tine-aug |", "|---|---|---|---|---|---|"]
    for name, key, by, cells in items:
        for c in cells:
            rr = [r for r in real if r[by] == c]
            v = np.array([val(r, key) for r in rr])
            v = v[np.isfinite(v)]
            if len(v) < 3:
                continue
            m = np.median(v)
            res = []
            for R, var in ((R1, "tine"), (R2, "tine"), (R2, "tine-aug")):
                p = np.array([val(s, key) for s in R if s["src"] == "synth" and s["variant"] == var and s[by] == c])
                p = p[np.isfinite(p)]
                res.append(100 * np.mean(p < m))
            out.append(f"| {name} | {c} | {m:.3g} | {res[0]:.0f} | {res[1]:.0f} | {res[2]:.0f} |")
    return "\n".join(out)


def extremes():
    """v2 draws at the far end: what voice made them."""
    out = []
    S = pool(R2, "tine")
    checks = [("thump_rel_f0", ">", 15), ("thump_dur", ">", 0.15), ("thump_dur", ">", 0.2), ("f0_rise", ">", 0.1),
              ("f0_rise", ">", 0.06), ("ot_tpeak", ">", 0.085), ("thump_bb_snr", ">", 37),
              ("ot_rel_100", ">", 10), ("ot_dur", ">", 0.8), ("ot_rel_start", ">", 12),
              ("thump_bb_snr", ">", 40), ("f0_tpeak_wide", ">", 0.1)]
    for key, op, thr in checks:
        sel = [s for s in S if np.isfinite(val(s, key)) and val(s, key) > thr]
        rsel = [r for r in real if np.isfinite(val(r, key)) and val(r, key) > thr]
        if not sel:
            out.append(f"- {key} > {thr}: v2 tine {0}/{len(S)}; real {len(rsel)}/92")
            continue
        vs = [s["info"]["voice"] for s in sel]
        desc = ", ".join(f"{k} {np.median([v[k] for v in vs]):.3g}" for k in
                         ("rise_s", "overtone_rise_s", "thump_db", "thump_slope", "thump_tau_s",
                          "thump_hz", "overtone_db", "overtone_decay"))
        soft = np.median([s["info"]["soft_db"] for s in sel])
        out.append(f"- {key} > {thr}: v2 tine {len(sel)}/{len(S)} ({100 * len(sel) / len(S):.1f}%), "
                   f"real {len(rsel)}/92; v2 max {max(val(s, key) for s in sel):.3g}; "
                   f"their voices (median): {desc}; soft_db {soft:.1f}")
    # all-voice reference
    vs = [s["info"]["voice"] for s in S]
    out.append("- all v2 tine draws (median): " + ", ".join(
        f"{k} {np.median([v[k] for v in vs]):.3g}" for k in
        ("rise_s", "overtone_rise_s", "thump_db", "thump_slope", "thump_tau_s", "thump_hz",
         "overtone_db", "overtone_decay")) + f"; soft_db {np.median([s['info']['soft_db'] for s in S]):.1f}")
    return "\n".join(out)


if __name__ == "__main__":
    print("### Before / after per item (raw `tine`; real notes against their own pitch group's pool)\n")
    print(before_after())
    print("\n### Thump over the room by loudness band (medians, synthetic matched to the real notes of the band)\n")
    print(thump_by_band())
    print("\n### Slope of thump excess (dBFS) against f0 level (dBFS)\n")
    print("| group | real | v1 tine | v2 tine |\n|---|---|---|---|")
    print(slope_line())
    o, n = eyes()
    print("\n### Model's eye, onset row (-0.05..+0.05 s): share of cells with the real median outside the synthetic 5-95% band (+ above / - below)\n")
    print(o)
    print("\n### Model's eye: regions (time x frequency block) newly outside with v2 (>= 25% of cells, above or below, where v1 had < 25%)\n")
    print(n)
    print("\n### Real medians in a far corner of v2 (under its 10th / over its 90th percentile; columns = percentile of the real median in each pool)\n")
    print(corners())
    print("\n### Regions where the real median is below the v2 5-95% band in >= 10% of cells\n")
    print("| group band | variant | time | freq | share below | median distance (dB) |\n|---|---|---|---|---|---|")
    print("\n".join(BELOW) or "none")
    print("\n### Percentile of the real median in the v2 pool (thump items; raw tine / tine-aug)\n")
    print(thump_pcts())
    print("\n### v2 draws at the far end\n")
    print(extremes())
