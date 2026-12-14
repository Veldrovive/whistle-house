"""Tables and figures from run.py (features.json, patches.npz) and trainex.py (trainex.json).

Prints markdown tables (pasted into RESULTS.md), writes notes.json next to this script
(per real clip: id, hz, snr, date, every feature) and figures to OUT/fig_*.png.

Groups of real notes by measured pitch: C4 (250-280 Hz), D4 (280-310), E4 (320-345),
rest (> 345, 14 tines); bands by the labeller's snr: soft < 38 <= medium < 50 <= loud.
Synthetic pools: the draws made at the pitches (and levels) of that group's real notes.
"Outside" = a real note outside the 1-99% range of its group's synthetic pool.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).parent
OUT = Path("/private/tmp/claude-501/s/624920792947/scratchpad/measure")
REPO = HERE.parents[3]

import sys as _sys

# `--synth v2`: the synthetic notes of run.py ... v2 (features_v2.json, patches_v2.npz);
# figures get the suffix too. The real notes are the same in both files.
SUFFIX = ""
if "--synth" in _sys.argv:
    _v = _sys.argv[_sys.argv.index("--synth") + 1]
    SUFFIX = "" if _v == "v1" else f"_{_v}"
    del _sys.argv[_sys.argv.index("--synth") : _sys.argv.index("--synth") + 2]
R = json.loads((OUT / f"features{SUFFIX}.json").read_text())
rows = {r["id"]: r for r in json.loads((OUT / "real_clips.json").read_text())}
real = [r for r in R if r["src"] == "real"]
syn = [r for r in R if r["src"] == "synth"]
VARS = ["tine", "tine-aug", "string-aug"]


def group(hz):
    return "C4" if hz < 280 else "D4" if hz < 310 else "E4" if hz < 345 else "rest"


def band(snr):
    return "soft" if snr < 38 else "medium" if snr < 50 else "loud"


GROUPS = ["C4", "D4", "E4", "rest"]
BANDS = ["soft", "medium", "loud"]
for i, r in enumerate(real):
    r["g"] = group(r["hz"])
    r["b"] = band(rows[r["id"]]["snr"])
    r["snr_lab"] = rows[r["id"]]["snr"]
    r["date"] = rows[r["id"]]["created"][:10]
    r["take"] = bool(rows[r["id"]]["parent_id"])
for s in syn:
    s["g"] = group(s["hz"])
    s["b"] = real[s["idx"]]["b"]

# ---------------------------------------------------------------- derived per-note values
# decay law fitted on the real notes (my f0_rate)
hz = np.array([r["features"]["f0"] for r in real])
rate = np.array([r["features"]["f0_rate"] or np.nan for r in real])
ok = np.isfinite(rate)
a_real, logc = np.polyfit(np.log(hz[ok]), np.log(rate[ok]), 1)
c_real = np.exp(logc)
law_real = lambda h: c_real * h**a_real  # noqa: E731
lab_rate = np.array([rows[r["id"]]["rate"] for r in real])
a_lab, logc_lab = np.polyfit(np.log(hz), np.log(lab_rate), 1)


def derive(r, law):
    f = r["features"]
    rg = f.get("ring") or []
    sus = [x for x in rg if (x.get("dur") or 0) >= 0.15 and x.get("rate")]
    tr = [x for x in rg if x not in sus]
    f["ring_sus_n"] = len(sus)
    f["ring_tr_n"] = len(tr)
    f["ring_sus_rel"] = max([x["rel"] for x in sus], default=None)
    r100 = [x.get("rel100") for x in sus if x.get("rel100") is not None]
    f["ring_sus_rel100"] = max(r100, default=None)
    f["ring_sus_t3"] = float(np.median([x["t3"] for x in sus])) if sus else None
    ratios = [x["rate"] / law(x["hz"], r) for x in sus]
    f["ring_sus_decay_vs_law"] = float(np.median(ratios)) if ratios else None
    f["rate_vs_law"] = (f["f0_rate"] / law(f["f0"], r)) if f.get("f0_rate") else None
    f["ot_rate_per_khz"] = (f["ot_rate"] / (f["ot_hz"] / 1000)) if f.get("ot_rate") else None
    f["ot_vis"] = 1.0 if (f.get("ot_hz") or 1e9) < 4000 else 0.0


for r in real:
    derive(r, lambda h, r: law_real(h))
for s in syn:
    inf = s["info"]
    derive(s, lambda h, r: r["info"]["scale"] * h ** r["info"]["power"])


def val(r, k):
    v = r["features"].get(k)
    return np.nan if v is None else float(v)


FEATURES = [
    ("f0_snr", "f0 0.1 s after onset over the room in its band (dB)"),
    ("f0_over_room_bb", "f0 at 0.1 s over the room 60 Hz-4 kHz broadband (dB)"),
    ("f0_L100", "f0 at 0.1 s (dBFS RMS)"),
    ("f0_tpeak_wide", "time of f0 maximum (40 Hz envelope, s)"),
    ("f0_rise", "f0 10-90% rise (40 Hz envelope, s)"),
    ("f0_rate", "f0 decay 0.1 s to 10 dB over room (dB/s)"),
    ("rate_vs_law", "f0 decay / decay law at its pitch (real: fitted law; synth: its own)"),
    ("f0_rate_early", "f0 decay 0.1-0.4 s (dB/s)"),
    ("f0_rate_late", "f0 decay 0.5-1.5 s (dB/s)"),
    ("f0_rate_ratio", "late / early decay"),
    ("f0_beat_std", "f0 envelope wobble around a straight decay, std (dB)"),
    ("f0_beat_p2p", "same, peak to peak (dB)"),
    ("f0_glide_g1", "f0 pitch 10-50 ms against 0.4-0.8 s (cents)"),
    ("f0_glide_g2", "f0 pitch 50-100 ms (cents)"),
    ("f0_glide_g3", "f0 pitch 100-200 ms (cents)"),
    ("ot_ratio", "tine overtone (strongest new peak 4.5-8x) / f0"),
    ("ot_rel_start", "overtone - f0 at 30 ms (dB)"),
    ("ot_rel_peak", "overtone peak - f0 peak (dB)"),
    ("ot_rel_100", "overtone - f0 at 100 ms (dB)"),
    ("ot_lead", "overtone peak time - f0 peak time (s)"),
    ("ot_rate", "overtone decay (dB/s)"),
    ("ot_rate_per_khz", "overtone decay per kHz of its frequency (dB/s/kHz)"),
    ("ot_dur", "overtone audible (until within 6 dB of room, s)"),
    ("ot_snr", "overtone peak over room (dB)"),
    ("ot2_found", "a 14-20x partial found (1/0)"),
    ("ot2_ratio", "14-20x partial / f0"),
    ("ot2_rel_peak", "14-20x partial peak - f0 peak (dB)"),
    ("ot2_rate", "14-20x partial decay (dB/s)"),
    ("h2_rel100", "2nd harmonic - f0 at 0.1 s (dB; only where > 8 dB over room)"),
    ("h2_rate", "2nd harmonic decay (dB/s)"),
    ("h2_rate_ratio", "2nd harmonic decay / f0 decay"),
    ("h2_cents", "2nd harmonic's peak against 2 f0 (cents)"),
    ("h3_rel100", "3rd harmonic - f0 at 0.1 s (dB)"),
    ("h4_rel100", "4th harmonic - f0 at 0.1 s (dB)"),
    ("h2_snr", "2nd harmonic peak over room (dB)"),
    ("h3_snr", "3rd harmonic peak over room (dB)"),
    ("thump_bb_snr", "thump (partials notched) 60 Hz-4 kHz, peak 5.8 ms frame over room (dB)"),
    ("thump_rel_f0", "thump peak power - f0 at 30 ms (dB)"),
    ("thump_dur", "thump: until 60 Hz-4 kHz residual within 6 dB of room (s)"),
    ("thump_centroid", "thump spectral centroid of excess, 60 Hz-4 kHz (Hz)"),
    ("thump_60_150", "thump 60-150 Hz over room (dB)"),
    ("thump_150_400", "thump 150-400 Hz over room (dB)"),
    ("thump_400_1000", "thump 400-1000 Hz over room (dB)"),
    ("thump_1000_2000", "thump 1-2 kHz over room (dB)"),
    ("thump_2000_4000", "thump 2-4 kHz over room (dB)"),
    ("thump_4000_8000", "thump 4-8 kHz over room (dB)"),
    ("body_60_150", "residual 60-150 Hz, 0.06-0.3 s, over room (dB)"),
    ("body_150_400", "residual 150-400 Hz, 0.06-0.3 s, over room (dB)"),
    ("body_400_1000", "residual 400-1000 Hz, 0.06-0.3 s, over room (dB)"),
    ("body_1000_2000", "residual 1-2 kHz, 0.06-0.3 s (dB)"),
    ("body_2000_4000", "residual 2-4 kHz, 0.06-0.3 s (dB)"),
    ("ring_sus_n", "tones ringing along (new after the pluck, >= 0.15 s, decay measurable)"),
    ("ring_tr_n", "short new tones (< 0.15 s or no decay)"),
    ("ring_sus_rel", "loudest tone ringing along - f0 (dB)"),
    ("ring_sus_rel100", "loudest tone ringing along - f0, both at 0.1 s (dB)"),
    ("ring_sus_t3", "tones ringing along: time to within 3 dB of their max (s)"),
    ("ring_sus_decay_vs_law", "tones ringing along: decay / decay law at their pitch"),
]


def fmt(v, d=1):
    return "" if v is None or not np.isfinite(v) else f"{v:.{d}f}"


def table(key, desc):
    d = 3 if any(w in key for w in ("tpeak", "rise", "lead", "_dur", "t3")) else 2 if any(
        w in key for w in ("ratio", "vs_law", "_n", "found")) else 1

    def fmt(v, dd=d):
        return "" if v is None or not np.isfinite(v) else f"{v:.{dd}f}"

    lines = [f"**{key}**: {desc}", "",
             "| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for g in GROUPS + ["all"]:
        rr = [r for r in real if g == "all" or r["g"] == g]
        v = np.array([val(r, key) for r in rr])
        fin = np.isfinite(v)
        if fin.sum() == 0:
            lines.append(f"| {g} | 0 | | | | | | | | | |")
            continue
        cells = []
        for b in BANDS:
            vb = np.array([val(r, key) for r in rr if r["b"] == b])
            vb = vb[np.isfinite(vb)]
            sb = np.array([val(s, key) for s in syn if s["variant"] == "tine" and s["b"] == b
                           and (g == "all" or s["g"] == g)])
            sb = sb[np.isfinite(sb)]
            cells.append(f"{fmt(np.median(vb))} ({len(vb)}) / {fmt(np.median(sb)) if len(sb) else ''}" if len(vb) else "")
        pools = {}
        for var in VARS:
            pv = np.array([val(s, key) for s in syn if s["variant"] == var and (g == "all" or s["g"] == g)])
            pools[var] = pv[np.isfinite(pv)]

        def pct(p):
            return "/".join(fmt(x) for x in np.percentile(p, [1, 50, 99])) if len(p) > 5 else ""

        def outside(var):
            p = pools[var]
            if len(p) < 20:
                return ""
            if g == "all":  # each real note against its own group's pool
                n_out = 0
                for r, x in zip(rr, v):
                    if not np.isfinite(x):
                        continue
                    pg = np.array([val(s, key) for s in syn if s["variant"] == var and s["g"] == r["g"]])
                    pg = pg[np.isfinite(pg)]
                    lo, hi = np.percentile(pg, [1, 99])
                    n_out += x < lo or x > hi
                return f"{n_out}/{fin.sum()}"
            lo, hi = np.percentile(p, [1, 99])
            return f"{int(((v[fin] < lo) | (v[fin] > hi)).sum())}/{fin.sum()}"

        lines.append(
            f"| {g} | {fin.sum()}/{len(rr)} | {fmt(np.median(v[fin]))} ({fmt(v[fin].min())}..{fmt(v[fin].max())}) | "
            + " | ".join(cells)
            + f" | {pct(pools['tine'])} | {pct(pools['tine-aug'])} | {fmt(np.median(pools['string-aug'])) if len(pools['string-aug']) else ''} | {outside('tine')} | {outside('tine-aug')} |"
        )
    return "\n".join(lines)


def dependencies():
    """Spearman of each feature with the labeller's snr over the three low tines (feature
    minus its tine's median, so the tine does not count), real and synthetic tine-aug
    (synthetic snr = its real partner's)."""
    out = ["| feature | real rho (n) | p | synthetic tine rho |", "|---|---|---|---|"]
    low = [r for r in real if r["g"] != "rest"]
    for key, _ in FEATURES:
        xs, ys = [], []
        for g in ("C4", "D4", "E4"):
            rr = [r for r in low if r["g"] == g]
            v = np.array([val(r, key) for r in rr])
            if np.isfinite(v).sum() < 4:
                continue
            m = np.nanmedian(v)
            for r, x in zip(rr, v):
                if np.isfinite(x):
                    xs.append(r["snr_lab"])
                    ys.append(x - m)
        if len(xs) < 10:
            continue
        rho, p = spearmanr(xs, ys)
        sx, sy = [], []
        for g in ("C4", "D4", "E4"):
            ss = [s for s in syn if s["g"] == g and s["variant"] == "tine"]
            v = np.array([val(s, key) for s in ss])
            if np.isfinite(v).sum() < 4:
                continue
            m = np.nanmedian(v)
            for s, x in zip(ss, v):
                if np.isfinite(x):
                    sx.append(real[s["idx"]]["snr_lab"])
                    sy.append(x - m)
        srho = spearmanr(sx, sy)[0] if len(sx) > 10 else np.nan
        flag = " **" if p < 0.01 else ""
        out.append(f"| {key}{flag} | {rho:+.2f} ({len(xs)}) | {p:.3g} | {srho:+.2f} |")
    return "\n".join(out)


def by_date():
    """Low tines: 2026-12-04 against 2026-12-08 at matched loudness band."""
    out = ["| feature | tine | band | 12-04 median (n) | 12-08 median (n) |", "|---|---|---|---|---|"]
    keys = ["f0_snr", "f0_rate", "f0_rate_ratio", "f0_beat_std", "ot_rel_start", "ot_rate",
            "h2_rel100", "thump_bb_snr", "thump_rel_f0", "thump_dur", "thump_centroid",
            "ring_sus_n", "f0_glide_g1", "body_60_150", "body_150_400"]
    for key in keys:
        for g in ("C4", "D4", "E4"):
            for b in BANDS:
                a = [val(r, key) for r in real if r["g"] == g and r["b"] == b and r["date"] == "2026-12-04"]
                c = [val(r, key) for r in real if r["g"] == g and r["b"] == b and r["date"] == "2026-12-08"]
                a = [x for x in a if np.isfinite(x)]
                c = [x for x in c if np.isfinite(x)]
                if len(a) >= 2 and len(c) >= 2:
                    out.append(f"| {key} | {g} | {b} | {np.median(a):.1f} ({len(a)}) | {np.median(c):.1f} ({len(c)}) |")
    return "\n".join(out)


def counts():
    out = ["| group | soft | medium | loud | 12-04 | 12-08 | cut from a take |", "|---|---|---|---|---|---|---|"]
    for g in GROUPS:
        rr = [r for r in real if r["g"] == g]
        out.append(f"| {g} | " + " | ".join(str(sum(r["b"] == b for r in rr)) for b in BANDS)
                   + f" | {sum(r['date'] == '2026-12-04' for r in rr)} | {sum(r['date'] == '2026-12-08' for r in rr)} | {sum(r['take'] for r in rr)} |")
    return "\n".join(out)


def decay_law():
    out = [f"Real fit (feat.py f0_rate, n={ok.sum()}): rate = {c_real:.4g} * hz^{a_real:.3f}; "
           f"at 400 Hz {law_real(400):.1f} dB/s; residual scatter (std of log) "
           f"{np.std(np.log(rate[ok]) - np.log(law_real(hz[ok]))):.3f}.",
           f"Labeller's rate, same notes: rate = {np.exp(logc_lab):.4g} * hz^{a_lab:.3f}; at 400 Hz "
           f"{np.exp(logc_lab) * 400**a_lab:.1f} dB/s; scatter "
           f"{np.std(np.log(lab_rate) - (logc_lab + a_lab * np.log(hz))):.3f}."]
    rng = np.random.default_rng(0)
    pw = rng.uniform(1.0, 1.6, 100000)
    at400 = 0.0056 * 400**1.37 * np.exp(rng.normal(0, 0.5, 100000))
    out.append(f"Synthetic instruments (training code): power U(1.0, 1.6); rate at 400 Hz "
               f"p1/p50/p99 {np.percentile(at400, 1):.1f}/{np.percentile(at400, 50):.1f}/"
               f"{np.percentile(at400, 99):.1f} dB/s (lognormal sigma 0.5), per-note scatter "
               f"sigma 0.15, clipped to 4-160 dB/s.")
    # rate against snr per tine
    for g in ("C4", "D4", "E4"):
        rr = [r for r in real if r["g"] == g and np.isfinite(val(r, "f0_rate"))]
        rho, p = spearmanr([r["snr_lab"] for r in rr], [val(r, "f0_rate") for r in rr])
        out.append(f"{g}: decay vs snr rho {rho:+.2f} (n={len(rr)}, p={p:.2g}), decay "
                   f"{np.min([val(r, 'f0_rate') for r in rr]):.1f}-{np.max([val(r, 'f0_rate') for r in rr]):.1f} dB/s")
    return "\n\n".join(out)


def ring_detail():
    """Frequencies of the tones that ring along, relative to the note."""
    out = []
    for g in GROUPS:
        fr = []
        for r in real:
            if r["g"] != g:
                continue
            for x in r["features"].get("ring") or []:
                if (x.get("dur") or 0) >= 0.15 and x.get("rate"):
                    fr.append((x["hz"], x.get("rel100") if x.get("rel100") is not None else float("nan"), x["t3"], x["rate"] / law_real(x["hz"]), x["ratio"]))
        if fr:
            fr.sort()
            out.append(f"{g}: " + ", ".join(f"{h:.0f} Hz = {q:.2f} f0 ({rel:+.0f} dB at 0.1 s, t3 {t3 * 1000:.0f} ms, decay x{d:.1f} law)" for h, rel, t3, d, q in fr))
    return "\n\n".join(out)


def trainex():
    T = json.loads((OUT / "trainex.json").read_text())
    nt = T["notes"]
    re = T["real"]
    out = []
    a = np.array([n["note_db"] - n["under_db"] for n in nt])
    b = np.array([n["note_db"] - n["room_db"] for n in nt])
    nd = np.array([n["note_db"] for n in nt])
    lv = np.array([e["level"] for e in T["examples"]])
    fl = np.array([e["floor"] for e in T["examples"]])
    out.append(f"Training (trainex.py, {len(T['examples'])} examples, {len(nt)} notes after the warm-up):")
    out.append("| quantity | training p1 / p5 / p50 / p95 / p99 | real (92) min / p5 / p50 / p95 / max | real under training p1 / p5 |")
    out.append("|---|---|---|---|")
    rv = np.array([r["note_db"] - r["room_db"] for r in re])
    rn = np.array([r["note_db"] for r in re])
    ra = np.array([r["active_level"] for r in re])
    rf = np.array([r["room_full_dbfs"] for r in re])

    def row(name, tr, rl):
        p = np.percentile(tr, [1, 5, 50, 95, 99])
        q = [rl.min(), *np.percentile(rl, [5, 50, 95]), rl.max()]
        out.append(f"| {name} | {' / '.join(f'{x:.1f}' for x in p)} | {' / '.join(f'{x:.1f}' for x in q)} | "
                   f"{(rl < p[0]).sum()} / {(rl < p[1]).sum()} |")

    row("note over what is under it, at its pitch (front-end dB)", a, rv)
    row("note over the floor alone, at its pitch", b, rv)
    row("note's value at its pitch (front-end dB)", nd, rn)
    row("example level / clip active level (dBFS)", lv, ra)
    row("floor (white, dBFS) / room before the pluck (full band, dBFS)", fl, rf)
    for kind in ("none", "speech", "other"):
        sel = np.array([n["interferer"] == kind for n in nt])
        if sel.any():
            out.append(f"\nnote over what is under it, interferer {kind}: n={sel.sum()}, p5/p50/p95 "
                       + "/".join(f"{x:.1f}" for x in np.percentile(a[sel], [5, 50, 95])))
    # per tine group
    for g in GROUPS:
        sel = [group(r["hz"]) == g for r in re]
        v = rv[sel]
        out.append(f"\nreal {g}: note over room at its pitch p0/p50/p100 {v.min():.1f}/{np.median(v):.1f}/{v.max():.1f}")
    lowtr = np.array([n["hz"] < 345 for n in nt])
    out.append(f"\ntraining notes under 345 Hz: n={lowtr.sum()}, note over under p5/p50/p95 "
               + "/".join(f"{x:.1f}" for x in np.percentile(a[lowtr], [5, 50, 95])))
    return "\n".join(out)


# ---------------------------------------------------------------- model's eye
def eyes():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    z = np.load(OUT / f"patches{SUFFIX}.npz")
    P = z["p"].astype(np.float32)
    ks, ts = z["ks"], z["ts"]
    i0 = int(np.argmin(abs(ks)))
    j1 = int(np.argmin(abs(ts - 0.1)))
    P = P - P[:, j1 : j1 + 1, i0 : i0 + 1]
    reals = [i for i, r in enumerate(R) if r["src"] == "real"]
    lines = []
    blocks_t = [("before", -0.15, -0.06), ("onset", -0.05, 0.05), ("0.05-0.3 s", 0.05, 0.3),
                ("0.3-0.7 s", 0.3, 0.7), ("0.7-1.2 s", 0.7, 1.2)]
    blocks_f = [("f0/4-f0/1.5", -48, -14), ("just under f0", -13, -2), ("f0", -1, 1),
                ("f0-2f0", 2, 22), ("2f0", 23, 25), ("2f0-3f0", 26, 36), ("3f0", 37, 39),
                ("3f0-4f0", 40, 46), ("4f0", 47, 49), ("4.2-6x", 50, 61), ("6-7x (overtone)", 62, 67),
                ("7-16x", 68, 96)]

    def sel(g, b=None, var="real"):
        if var == "real":
            return [i for i in reals if (g == "all" or R[i]["g"] == g) and (b is None or R[i]["b"] == b)]
        return [i for i, r in enumerate(R) if r["src"] == "synth" and r["variant"] == var
                and (g == "all" or r["g"] == g) and (b is None or r["b"] == b)]

    groups = [(g, None) for g in GROUPS] + [(g, b) for g in ("C4", "D4", "E4") for b in BANDS]
    for var in ("tine", "tine-aug"):
        fig, axes = plt.subplots(len(groups), 4, figsize=(18, 3.0 * len(groups)))
        for row, (g, b) in enumerate(groups):
            ir, isy = sel(g, b), sel(g, b, var)
            if len(ir) < 3:
                for ax in axes[row]:
                    ax.axis("off")
                continue
            med = np.nanmedian(P[ir], axis=0)
            smed = np.nanmedian(P[isy], axis=0)
            lo, hi = np.nanpercentile(P[isy], [5, 95], axis=0)
            ex = np.where(med > hi, med - hi, np.where(med < lo, med - lo, 0.0))
            ext = [ks[0], ks[-1], ts[-1], ts[0]]
            for ax, im, title, cm, vr in (
                (axes[row, 0], med, f"real {g} {b or ''} (n={len(ir)}) median", "magma", (-60, 10)),
                (axes[row, 1], smed, f"synth {var} median (n={len(isy)})", "magma", (-60, 10)),
                (axes[row, 2], med - smed, "real - synth median", "RdBu_r", (-20, 20)),
                (axes[row, 3], ex, "real median outside synth 5-95%", "RdBu_r", (-20, 20)),
            ):
                h = ax.imshow(im, aspect="auto", extent=ext, cmap=cm, vmin=vr[0], vmax=vr[1])
                ax.set_title(title, fontsize=9)
                for kk in (0, 24, 38, 48, 64.8):
                    ax.axvline(kk, color="w" if cm == "magma" else "k", lw=0.3, ls=":")
                ax.axhline(0, color="c", lw=0.3)
                plt.colorbar(h, ax=ax)
            axes[row, 0].set_ylabel("s from onset")
        for ax in axes[-1]:
            ax.set_xlabel("bins over f0 (24/oct; 24 = 2f0, 38 = 3f0, 48 = 4f0, 65 = 6.5x)")
        fig.tight_layout()
        fig.savefig(OUT / f"fig_eyes_{var}{SUFFIX}.png", dpi=70)
        plt.close(fig)
        # block table
        lines.append(f"\n#### Real median minus synthetic ({var}) 5-95% band, by region (cells where >= 25% of the region is outside: median distance outside the band in dB, + = real above p95, - = below p5, [share of cells outside]; in brackets real median - synthetic median; 0 = inside)\n")
        for g, b in groups:
            ir, isy = sel(g, b), sel(g, b, var)
            if len(ir) < 3:
                continue
            med = np.nanmedian(P[ir], axis=0)
            lo, hi = np.nanpercentile(P[isy], [5, 95], axis=0)
            smed = np.nanmedian(P[isy], axis=0)
            ex = np.where(med > hi, med - hi, np.where(med < lo, med - lo, 0.0))
            lines.append(f"\n{g} {b or 'all bands'} (real n={len(ir)}, synthetic n={len(isy)})\n")
            lines.append("| time \\ freq | " + " | ".join(n for n, _, _ in blocks_f) + " |")
            lines.append("|---" * (len(blocks_f) + 1) + "|")
            for tn, ta, tb in blocks_t:
                ti = (ts >= ta) & (ts <= tb)
                cells = []
                for fn, ka, kb in blocks_f:
                    ki = (ks >= ka) & (ks <= kb)
                    e = ex[np.ix_(ti, ki)]
                    d = (med - smed)[np.ix_(ti, ki)]
                    if np.isfinite(e).sum() == 0:
                        cells.append("")
                        continue
                    share = np.mean(e[np.isfinite(e)] != 0)
                    nz = e[np.isfinite(e) & (e != 0)]
                    m = float(np.median(nz)) if len(nz) else 0.0
                    cells.append(f"{m:+.0f} [{share:.0%}] ({np.nanmedian(d):+.0f})" if share >= 0.25 else f"0 ({np.nanmedian(d):+.0f})")
                lines.append(f"| {tn} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def scatter_figs():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = ["f0_rate", "rate_vs_law", "f0_rate_ratio", "f0_beat_std", "f0_glide_g1", "ot_rel_start",
            "ot_rate", "ot_dur", "h2_rel100", "thump_bb_snr", "thump_rel_f0", "thump_dur",
            "thump_centroid", "ring_sus_n", "f0_rise", "body_150_400"]
    fig, axes = plt.subplots(4, 4, figsize=(18, 15))
    for ax, k in zip(axes.flat, keys):
        for var, col in (("tine", "0.75"), ("tine-aug", "0.5")):
            ss = [s for s in syn if s["variant"] == var]
            ax.scatter([s["features"]["f0"] for s in ss], [val(s, k) for s in ss], s=2, c=col, alpha=0.4,
                       label=var)
        cm = {"soft": "tab:blue", "medium": "tab:green", "loud": "tab:red"}
        for b in BANDS:
            rr = [r for r in real if r["b"] == b]
            ax.scatter([r["features"]["f0"] for r in rr], [val(r, k) for r in rr], s=14, c=cm[b], label=f"real {b}")
        ax.set_xscale("log")
        ax.set_title(k)
    axes.flat[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / f"fig_features_vs_pitch{SUFFIX}.png", dpi=70)
    plt.close(fig)


def write_notes_json():
    out = []
    for r in real:
        f = {k: v for k, v in r["features"].items()}
        out.append({"id": r["id"], "hz": rows[r["id"]]["hz"], "snr": r["snr_lab"], "band": r["b"],
                    "group": r["g"], "date": r["date"], "cut_from_take": r["take"],
                    "labeller": {k: rows[r["id"]][k] for k in ("onset", "end", "level", "snr", "rate")},
                    "features": f})
    (HERE / "notes.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    import sys

    what = sys.argv[1:] or ["all"]
    if "all" in what or "tables" in what:
        print("## counts\n")
        print(counts())
        print("\n## decay law\n")
        print(decay_law())
        print("\n## features\n")
        for k, d in FEATURES:
            print(table(k, d))
            print()
        print("\n## dependence on pluck strength\n")
        print(dependencies())
        print("\n## by date\n")
        print(by_date())
        print("\n## ring detail\n")
        print(ring_detail())
    if "all" in what or "trainex" in what:
        print("\n## training levels\n")
        print(trainex())
    if "all" in what or "eyes" in what:
        print("\n## model's eye\n")
        print(eyes())
        scatter_figs()
    if not SUFFIX:
        write_notes_json()
