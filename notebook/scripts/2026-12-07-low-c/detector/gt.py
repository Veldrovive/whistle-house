"""Simple ground truth for kalimba clips, independent of data/pluck_labels.py.

Plucks: times where some tone (peak of a 4096-point spectrum, hop 256) rises by >= 10 dB within
~90 ms and ends >= 20 dB over the clip's room floor; refined to the frame of the steepest rise of
the broadband (150 Hz-10 kHz) energy in a 1024 window. Tones of a pluck: peaks of an 8192-point
spectrum starting 25 ms after it that rose at the pluck (>= 8 dB over their level 60 ms before)
and are >= 15 dB over the floor: frequency, level, over floor, decay (dB/s, fit over levels
tracked every 25 ms while > floor + 6 dB, until the next pluck or 1.5 s). Each tone is called
`note` / `overtone` (5.3-6.9x or 16-19x of a louder-at-100ms lower tone of the pluck) /
`harmonic` (2-5x within 40 cents of a lower tone of the pluck) / `soft` (another fundamental
6+ dB under the loudest note: a softer chord note or a tine ringing along).

Usage: gt.py -> gt.json next to this script (all kalimba clips) and a printed summary."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks, get_window

from whistle_house.data.store import RecordingStore

DATA = Path(os.environ["WHISTLE_HOUSE_DATA"])
HERE = Path(__file__).parent
SR = 44100
NEW = "f97255b72bf5 646a0ba28e09 8079580b68b3 9791cec2bf6e 23aa03e6a520 002d4849bd32 bf43042cd7bf 296baf75d25b 664e04a6f27e 78f89acd3706 1e85cf5531dd 6432d3954e5d cfd5cf440b9d 21d0d817f368 dbb0828bb264 e62a1e79c874 2040fa9ef018 b0568d754325".split()
LOW_C = 265.7


def st(a, b):
    return 12 * np.log2(a / b)


def stft_db(x, n, hop, start=0):
    w = get_window("hann", n)
    nf = 1 + max(0, (len(x) - n) // hop)
    fr = np.stack([x[i * hop : i * hop + n] * w for i in range(nf)])
    p = np.abs(np.fft.rfft(fr, axis=1)) ** 2 / (w.sum() ** 2 / 4)
    return 10 * np.log10(p + 1e-14), (np.arange(nf) * hop) / SR, np.fft.rfftfreq(n, 1 / SR)


def spec_at(x, t, n=8192):
    a = int(round(t * SR))
    s = x[max(a, 0) : a + n]
    if a < 0 or len(s) < n:
        return None
    w = get_window("hann", n)
    return 10 * np.log10(np.abs(np.fft.rfft(s * w)) ** 2 / (w.sum() ** 2 / 4) + 1e-14)


def level(spec, hz, n=8192, tol=0.35):
    f = np.fft.rfftfreq(n, 1 / SR)
    m = np.abs(st(np.maximum(f, 1), hz)) < tol
    return float(spec[m].max())


def pluck_times(x):
    S, t, f = stft_db(x, 4096, 256)  # frame j covers [t_j, t_j + 93 ms]
    band = (f > 150) & (f < 5000)
    floor = np.percentile(S, 20, axis=0)
    lag = 16
    r = np.full_like(S, 0.0)
    r[lag:] = S[lag:] - np.maximum.accumulate(S, axis=0)[lag:] * 0 - S[:-lag]
    good = (r > 10) & (S - floor > 20) & band[None]
    score = (good * np.minimum(r, 30)).sum(1)
    pk, _ = find_peaks(score, height=40, distance=int(0.1 * SR / 256))
    # broadband fine timing
    S2, t2, f2 = stft_db(x, 1024, 64)
    bb = 10 * np.log10((10 ** (S2[:, (f2 > 150) & (f2 < 10000)] / 10)).sum(1))
    d = np.diff(bb, prepend=bb[0])
    out = []
    for p in pk:
        # the tone rose somewhere in [t_p, t_p + 93ms]: steepest broadband rise there
        lo, hi = t[p] - 0.01, t[p] + 4096 / SR + 0.01
        m = (t2 + 1024 / SR / 2 >= lo) & (t2 + 1024 / SR / 2 <= hi)
        if not m.any():
            continue
        j = np.flatnonzero(m)[np.argmax(d[m])]
        out.append(float(t2[j] + 1024 / SR / 2))
    merged = []
    for o in sorted(out):
        if merged and o - merged[-1] < 0.08:
            continue
        merged.append(o)
    return merged, floor, f


def pluck_tones(x, t0, t_next, floor4096):
    n = 8192
    sp = spec_at(x, t0 + 0.025, n)
    if sp is None:
        return []
    before = spec_at(x, t0 - 0.06 - n / SR, n)
    f = np.fft.rfftfreq(n, 1 / SR)
    fl = np.interp(f, np.fft.rfftfreq(4096, 1 / SR), floor4096) - 3.0  # 8192 vs 4096: -3 dB noise/bin
    pk, _ = find_peaks(np.where((f > 120) & (f < 6000), sp, -300), prominence=10)
    tones = []
    end = min(t_next - 0.02, t0 + 1.5)
    for p in pk:
        if sp[p] - fl[p] < 15:
            continue
        a, b, c = sp[p - 1], sp[p], sp[p + 1]
        dd = a - 2 * b + c
        hz = (p + (0.5 * (a - c) / dd if dd else 0)) * SR / n
        rise = sp[p] - (level(before, hz, n) if before is not None else -140)
        if rise < 8:
            continue
        ts = np.arange(t0 + 0.025, end - n / SR + 1e-9, 0.025)
        lv = []
        for tt in ts:
            s2 = spec_at(x, tt, n)
            if s2 is None:
                break
            lv.append(level(s2, hz, n))
        lv = np.array(lv)
        rate = None
        if len(lv) >= 4:
            m = lv > fl[p] + 6
            if m.sum() >= 4:
                tt = ts[: len(lv)][m]
                rate = float(-np.polyfit(tt - tt[0], lv[m], 1)[0])
        s100 = spec_at(x, t0 + 0.1, n)
        s300 = spec_at(x, t0 + 0.3, n)
        tones.append(
            {
                "hz": round(float(hz), 2),
                "db": round(float(sp[p]), 1),
                "db100": None if s100 is None else round(level(s100, hz, n), 1),
                "db300": None if s300 is None else round(level(s300, hz, n), 1),
                "over_floor": round(float(sp[p] - fl[p]), 1),
                "rise": round(float(rise), 1),
                "decay_db_s": None if rate is None else round(rate, 1),
            }
        )
    tones.sort(key=lambda r: r["hz"])
    # roles
    for i, tn in enumerate(tones):
        tn["role"] = "note"
        for lo in tones[:i]:
            if lo.get("role") not in ("note", "soft"):
                continue
            ratio = tn["hz"] / lo["hz"]
            if 5.3 <= ratio <= 6.9 or 16 <= ratio <= 19:
                tn["role"], tn["of"] = "overtone", lo["hz"]
                break
            k = round(ratio)
            if 2 <= k <= 5 and abs(1200 * np.log2(ratio / k)) < 40:
                tn["role"], tn["of"] = "harmonic", lo["hz"]
                break
    notes = [t for t in tones if t["role"] == "note"]
    if notes:
        top = max(t["db"] for t in notes)
        for t in notes:
            if t["db"] < top - 6:
                t["role"] = "soft"
    return tones


def main():
    store = RecordingStore(DATA / "recordings")
    recs = sorted((r for r in store.list() if r.label == "kalimba"), key=lambda r: r.created)
    out = {}
    for r in recs:
        x, _ = store.load(r.id, SR)
        x = x.astype(np.float64)
        times, floor, f = pluck_times(x)
        plucks = []
        for i, t0 in enumerate(times):
            t_next = times[i + 1] if i + 1 < len(times) else len(x) / SR
            plucks.append({"t": round(t0, 3), "tones": pluck_tones(x, t0, t_next, floor)})
        # broadband click per pluck: 2.5-10 kHz level jump (dB) in a 1024 window
        S2, t2, f2 = stft_db(x, 1024, 128)
        hi = 10 * np.log10((10 ** (S2[:, (f2 > 2500) & (f2 < 10000)] / 10)).sum(1))
        for p in plucks:
            m0 = (t2 > p["t"] - 0.15) & (t2 < p["t"] - 0.03)
            m1 = (t2 > p["t"] - 0.02) & (t2 < p["t"] + 0.03)
            p["click_db"] = round(float(hi[m1].max() - np.median(hi[m0])), 1) if m0.any() and m1.any() else None
        fl = lambda hz: float(np.interp(hz, f, floor))  # noqa: E731
        out[r.id] = {
            "created": r.created,
            "notes_field": r.notes,
            "duration": round(len(x) / SR, 2),
            "split": r.split,
            "new": r.id in NEW,
            "floor_at_lowc": round(fl(LOW_C), 1),
            "floor_at_1735": round(fl(1735.0), 1),
            "plucks": plucks,
        }
    (HERE / "gt.json").write_text(json.dumps(out, indent=1))
    for rid, o in out.items():
        print(rid, "NEW" if o["new"] else "old", o["duration"], "s", o["notes_field"], "floor@lowC", o["floor_at_lowc"])
        for p in o["plucks"]:
            tn = ", ".join(
                f"{t['role'][0]}{t['hz']:.1f} {t['db']:.0f}(+{t['over_floor']:.0f},r{t['rise']:.0f}) {t['decay_db_s']}"
                for t in p["tones"]
                if t["role"] in ("note", "soft")
            )
            print(f"   t={p['t']:.3f} click {p['click_db']}: {tn}")


if __name__ == "__main__":
    main()
