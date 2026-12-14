"""Measure, per real clip, what a stand-in has to match: the fundamental's amplitude at the
pluck (dB re full-scale amplitude of a sine, extrapolated to the onset with the labeller's
decay rate) and the tine overtone (ratio, amplitude at the onset against the fundamental's,
decay in dB/s).

Envelopes are single-bin DFTs with a Hann window at the tone's exact frequency, scaled so a
sine of amplitude A reads 20 log10 A. Fundamental: 4096-sample window, frames 0.06-0.6 s
after the onset (or until 6 dB over the floor), A0 = mean(env + rate * t). Overtone: its
frequency from a 8192-sample spectrum from the onset (peak in 5-7.5x f0, parabolic refine),
envelope with a 1024-sample window from onset + 12 ms (its centre), straight-line fit over
the frames from the envelope's peak until it is 25 dB down or 6 dB over the floor before the
pluck. "Measurable" = peak >= 12 dB over that floor and >= 3 frames in the fit.
-> OUT/meas.json"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402
import numpy as np  # noqa: E402

from whistle_house.data.store import RecordingStore  # noqa: E402

SR = common.SR


def env(x: np.ndarray, f: float, centres: np.ndarray, win: int) -> np.ndarray:
    """dB amplitude of the sine at f around each centre time (s)."""
    w = np.hanning(win)
    k = np.exp(-2j * np.pi * f * np.arange(win) / SR) * w
    out = np.full(len(centres), -200.0)
    for i, c in enumerate(centres):
        a = int(round(c * SR)) - win // 2
        if a < 0 or a + win > len(x):
            continue
        v = abs(np.dot(x[a : a + win], k)) * 2 / w.sum()
        out[i] = 20 * np.log10(max(v, 1e-12))
    return out


def fund(x, onset, hz, rate):
    t = onset + np.arange(0.06, 0.6, 0.01)
    e = env(x, hz, t, 4096)
    floor = np.median(env(x, hz, np.arange(0.05, max(onset - 0.05, 0.06), 0.01), 4096))
    ok = (e > floor + 6) & (e > -190)
    a0 = float(np.mean(e[ok] + rate * (t[ok] - onset))) if ok.any() else None
    return a0, float(floor), int(ok.sum())


def overtone(x, onset, hz, a0, rate):
    win = 8192
    a = int(onset * SR)
    seg = x[a : a + win]
    if len(seg) < win:
        return None
    sp = np.abs(np.fft.rfft(seg * np.hanning(win)))
    fr = np.fft.rfftfreq(win, 1 / SR)
    sel = np.flatnonzero((fr >= 5 * hz) & (fr <= 7.5 * hz) & (fr < 0.45 * SR))
    if not len(sel):
        return None
    k = sel[np.argmax(sp[sel])]
    y0, y1, y2 = np.log(sp[k - 1 : k + 2] + 1e-20)
    d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) if (y0 - 2 * y1 + y2) != 0 else 0.0
    fo = float((k + d) * SR / win)
    t = onset + 0.012 + np.arange(0, 0.8, 0.005)
    e = env(x, fo, t, 1024)
    pre = np.arange(0.02, max(onset - 0.03, 0.03), 0.005)
    floor = float(np.median(env(x, fo, pre, 1024))) if len(pre) else -150.0
    j = int(np.argmax(e[:20]))  # the peak within the first 0.1 s
    peak = e[j]
    res = {"hz": fo, "ratio": fo / hz, "peak_db": float(peak), "floor_db": floor, "peak_over_floor": float(peak - floor)}
    stop = np.flatnonzero((e[j:] < peak - 25) | (e[j:] < floor + 6))
    end = j + (stop[0] if len(stop) else len(e) - j)
    if peak - floor < 12 or end - j < 3:
        res["measurable"] = False
        return res
    tt, ee = t[j:end] - onset, e[j:end]
    slope, icpt = np.polyfit(tt, ee, 1)
    res.update(
        measurable=True,
        rate=float(-slope),
        a0_db=float(icpt),  # at the onset, by the line
        rel_db=float(icpt - a0),  # against the fundamental's amplitude at the onset
        fit_frames=int(end - j),
        peak_t=float(t[j] - onset),
    )
    return res


def main():
    C = common.clips()
    st = RecordingStore(common.DATA / "recordings")
    out = {}
    for rid, c in sorted(C.items()):
        x = st.load(rid, SR)[0].astype(np.float64)
        n = c["note"]
        a0, floor, nfr = fund(x, n["onset"], n["hz"], n["rate"])
        lab_ov = [t for t in c["rest"] if t["why"].startswith("overtone")]
        out[rid] = {
            "f0_a0_db": a0,
            "f0_floor_db": floor,
            "f0_frames": nfr,
            "ov": overtone(x, n["onset"], n["hz"], a0, n["rate"]),
            "lab_ov": lab_ov[0] if lab_ov else None,
            "len": len(x) / SR,
        }
    (common.OUT / "meas.json").write_text(json.dumps(out, indent=1))
    ok = [v for v in out.values() if v["ov"] and v["ov"].get("measurable")]
    print("clips", len(out), "overtone measurable", len(ok))
    for g in ("C4", "D4", "E4", "rest"):
        vs = [(rid, v) for rid, v in out.items() if C[rid]["group"] == g]
        m = [v["ov"] for _, v in vs if v["ov"] and v["ov"].get("measurable")]
        if m:
            print(
                g,
                len(vs),
                "measurable",
                len(m),
                "ratio %.2f-%.2f" % (min(o["ratio"] for o in m), max(o["ratio"] for o in m)),
                "rel dB med %.1f (%.1f..%.1f)" % (np.median([o["rel_db"] for o in m]), min(o["rel_db"] for o in m), max(o["rel_db"] for o in m)),
                "rate med %.0f (%.0f..%.0f)" % (np.median([o["rate"] for o in m]), min(o["rate"] for o in m), max(o["rate"] for o in m)),
            )


if __name__ == "__main__":
    main()
