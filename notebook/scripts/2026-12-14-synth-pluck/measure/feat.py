"""Per-note features of one plucked note, one code for real and synthetic notes.

`note_features(x, onset, hz)` takes a mono 44.1 kHz signal with room noise before the pluck
(at least 0.45 s) and the pluck at `onset` (s), and measures the note by complex demodulation
(heterodyne at a partial + zero-phase 4th-order Butterworth low-pass; envelope sampled every
5 ms) and by long-window spectra. Levels are RMS dBFS of the component. Times are seconds
from `onset`. A value that cannot be measured (under the room, clip too short) is NaN.

Envelope bandwidths: `bw_note(f)` = 4% of f within 8-25 Hz (separates tines a semitone
apart; time resolution ~30-60 ms at low C); `BW_WIDE` = 40 Hz for rise times, overtones
and pitch glides (~10 ms). Both sides of every comparison go through the same filters, so
their smearing is a shared bias, not a difference.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, iirnotch, sosfiltfilt, filtfilt

SR = 44100
STEP = 0.005
HOP = int(STEP * SR)
BW_WIDE = 40.0
NAN = float("nan")


def bw_note(f: float) -> float:
    return float(np.clip(0.04 * f, 8.0, 25.0))


_sos_cache: dict = {}


def _lp(bw: float):
    if bw not in _sos_cache:
        _sos_cache[bw] = butter(4, bw, fs=SR, output="sos")
    return _sos_cache[bw]


def demod(x: np.ndarray, f: float, bw: float) -> np.ndarray:
    """Complex envelope of x at f (every STEP s)."""
    t = np.arange(len(x)) / SR
    z = x * np.exp(-2j * np.pi * f * t)
    sos = _lp(bw)
    zr = sosfiltfilt(sos, z.real) + 1j * sosfiltfilt(sos, z.imag)
    return zr[::HOP]


def level(z: np.ndarray) -> np.ndarray:
    return 20 * np.log10(np.sqrt(2) * np.abs(z) + 1e-12)


def spectrum(x: np.ndarray, a: float, b: float, nfft: int = 1 << 18):
    """Power spectrum (dB, Hann, amplitude-normalised: a sine of RMS r shows 20log10 r)."""
    seg = x[max(0, int(a * SR)) : int(b * SR)]
    w = np.hanning(len(seg))
    s = np.abs(np.fft.rfft(seg * w, nfft)) / (w.sum() / 2) / np.sqrt(2)
    return np.fft.rfftfreq(nfft, 1 / SR), 20 * np.log10(s + 1e-12)


def peak_near(f, db, lo, hi):
    k = np.flatnonzero((f >= lo) & (f <= hi))
    if len(k) == 0:
        return NAN, NAN
    i = k[np.argmax(db[k])]
    if 0 < i < len(db) - 1:
        a, b, c = db[i - 1], db[i], db[i + 1]
        d = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
        return float(f[i] + d * (f[1] - f[0])), float(b - 0.25 * (a - c) * d)
    return float(f[i]), float(db[i])


def fit_rate(t, L, a, b, floor, margin=8.0, min_span=0.15):
    """-slope (dB/s) of L over t in [a, b] where L > floor + margin (first contiguous run)."""
    m = (t >= a) & (t <= b)
    idx = np.flatnonzero(m)
    if len(idx) == 0:
        return NAN
    ok = L[idx] > floor + margin
    # stop at the first point under the floor + margin
    if not ok[0]:
        return NAN
    stop = np.argmin(ok) if not ok.all() else len(ok)
    idx = idx[:stop]
    if len(idx) < 4 or t[idx[-1]] - t[idx[0]] < min_span:
        return NAN
    p = np.polyfit(t[idx], L[idx], 1)
    return float(-p[0])


class Env:
    """Envelope of one partial, times relative to the onset."""

    def __init__(self, x, onset, f, bw):
        z = demod(x, f, bw)
        self.t = np.arange(len(z)) * STEP - onset
        self.z = z
        self.L = level(z)
        pre = (self.t >= -0.42) & (self.t <= -0.06) & (self.t + onset >= 0.03)
        self.room = float(10 * np.log10(np.mean(10 ** (self.L[pre] / 10)))) if pre.any() else NAN
        self.tmax = float(self.t[-1] - 0.05)  # last trustworthy time (filter edge)

    def at(self, tt):
        if tt > self.tmax:
            return NAN
        return float(np.interp(tt, self.t, self.L))

    def peak(self, a=-0.02, b=0.6):
        m = (self.t >= a) & (self.t <= min(b, self.tmax))
        i = np.flatnonzero(m)[np.argmax(self.L[m])]
        return float(self.t[i]), float(self.L[i])


def note_features(x: np.ndarray, onset: float, hz: float, ring_law=None) -> dict:
    """All features of the note at `onset` with fundamental near `hz`."""
    x = np.asarray(x, np.float64)
    # crop: 0.5 s before (as available) to 2.6 s after
    a = max(0, int((onset - 0.5) * SR))
    x = x[a : int((onset + 2.6) * SR)]
    onset = onset - a / SR
    out: dict = {}
    f, db = spectrum(x, onset + 0.05, onset + 0.55)
    f0, _ = peak_near(f, db, hz * 0.97, hz * 1.03)
    out["f0"] = f0

    E = Env(x, onset, f0, bw_note(f0))
    W = Env(x, onset, f0, BW_WIDE)
    tp, Lp = E.peak()
    out.update(
        f0_room=E.room,
        f0_L100=E.at(0.1),
        f0_snr=E.at(0.1) - E.room,
        f0_peak=Lp,
        f0_tpeak=tp,
    )
    # rise on the wide envelope, linear amplitude over the room
    twp, Lwp = W.peak(-0.02, 0.4)
    amp = np.sqrt(np.maximum(10 ** (W.L / 10) - 10 ** (W.room / 10), 0))
    pk = 10 ** (Lwp / 20)
    m = (W.t >= -0.1) & (W.t <= twp)
    tt, aa = W.t[m], amp[m]

    def cross(frac):
        k = np.flatnonzero(aa >= frac * pk)
        return float(tt[k[0]]) if len(k) else NAN

    out.update(f0_tpeak_wide=twp, f0_t10=cross(0.1), f0_t90=cross(0.9))
    out["f0_rise"] = out["f0_t90"] - out["f0_t10"]
    # decay
    out["f0_rate"] = fit_rate(E.t, E.L, 0.1, 2.5, E.room, 10.0)
    out["f0_rate_early"] = fit_rate(E.t, E.L, 0.1, 0.4, E.room, 10.0)
    out["f0_rate_late"] = fit_rate(E.t, E.L, 0.5, 1.5, E.room, 10.0, 0.3)
    out["f0_rate_ratio"] = out["f0_rate_late"] / out["f0_rate_early"]
    # beating: residual of a straight-line fit (0.1 s to 10 dB over the room, at most 2 s)
    m = (E.t >= 0.1) & (E.t <= min(2.0, E.tmax))
    idx = np.flatnonzero(m)
    ok = E.L[idx] > E.room + 10
    if len(idx) and ok[0]:
        idx = idx[: (np.argmin(ok) if not ok.all() else len(ok))]
    if len(idx) >= 20:
        r = E.L[idx] - np.polyval(np.polyfit(E.t[idx], E.L[idx], 1), E.t[idx])
        out["f0_beat_std"] = float(r.std())
        out["f0_beat_p2p"] = float(r.max() - r.min())
        out["f0_fit_span"] = float(E.t[idx[-1]] - E.t[idx[0]])
    else:
        out["f0_beat_std"] = out["f0_beat_p2p"] = out["f0_fit_span"] = NAN
    # glide: instantaneous frequency of the wide envelope, cents against 0.4-0.8 s
    ph = np.unwrap(np.angle(W.z))
    inst = f0 + np.gradient(ph) / (2 * np.pi * STEP)
    good = W.L > W.room + 15

    def cents(a, b):
        mm = (W.t >= a) & (W.t <= b) & good
        return float(np.median(inst[mm])) if mm.sum() >= 3 else NAN

    ref = cents(0.4, 0.8)
    for a_, b_, name in ((0.01, 0.05, "g1"), (0.05, 0.1, "g2"), (0.1, 0.2, "g3")):
        v = cents(a_, b_)
        out[f"f0_glide_{name}"] = 1200 * np.log2(v / ref) if ref == ref and v == v else NAN

    # ---- spectra just after the pluck, and the room's
    fo, dbo = spectrum(x, onset, onset + 0.12)
    pre_specs = []
    for s in np.arange(max(0.03, onset - 0.45), onset - 0.12 - 0.04, 0.06):
        pre_specs.append(10 ** (spectrum(x, s, s + 0.12)[1] / 10))
    dbpre = 10 * np.log10(np.mean(pre_specs, axis=0)) if pre_specs else np.full_like(dbo, NAN)

    def overtone(lo, hi, name):
        hi = min(hi, 0.45 * SR)
        if lo >= hi:
            out.update({f"{name}_ratio": NAN, f"{name}_found": 0})
            return None
        k = np.flatnonzero((fo >= lo) & (fo <= hi))
        ex = dbo[k] - dbpre[k]
        if not len(k) or np.nanmax(ex) < 10:
            out.update({f"{name}_ratio": NAN, f"{name}_found": 0})
            return None
        i = k[np.nanargmax(ex)]
        fr, _ = peak_near(fo, dbo, fo[i] - 15, fo[i] + 15)
        Eo = Env(x, onset, fr, BW_WIDE)
        tpo, Lpo = Eo.peak(-0.02, 0.3)
        tail_end = np.flatnonzero((Eo.t > tpo) & (Eo.L < Eo.room + 6))
        dur = float(Eo.t[tail_end[0]]) if len(tail_end) else NAN
        out.update(
            {
                f"{name}_found": 1,
                f"{name}_hz": fr,
                f"{name}_ratio": fr / f0,
                f"{name}_snr": Lpo - Eo.room,
                f"{name}_rel_peak": Lpo - Lp,  # its peak against the fundamental's peak
                f"{name}_rel_start": Eo.at(0.03) - W.at(0.03),  # at 30 ms, wide envelopes
                f"{name}_tpeak": tpo,
                f"{name}_lead": tpo - twp,
                f"{name}_rate": fit_rate(Eo.t, Eo.L, tpo, tpo + 1.0, Eo.room, 6.0, 0.03),
                f"{name}_dur": dur,  # until back within 6 dB of the room
                f"{name}_rel_100": Eo.at(0.1) - W.at(0.1),
            }
        )
        return fr

    ot1 = overtone(4.5 * f0, 8.0 * f0, "ot")
    ot2 = overtone(14.0 * f0, 20.0 * f0, "ot2")

    # ---- harmonics
    for k in (2, 3, 4):
        fk, _ = peak_near(f, db, k * f0 * 0.99, k * f0 * 1.01)
        Ek = Env(x, onset, fk, bw_note(fk))
        tk, Lk = Ek.peak(-0.02, 0.6)
        snr = Lk - Ek.room
        out[f"h{k}_snr"] = snr
        out[f"h{k}_cents"] = 1200 * np.log2(fk / (k * f0))
        if snr < 8:
            out.update({f"h{k}_rel100": NAN, f"h{k}_tpeak": NAN, f"h{k}_rate": NAN, f"h{k}_relpk": NAN})
            out[f"h{k}_bound"] = Lk - Lp  # upper bound of its level against the fundamental
            continue
        out[f"h{k}_bound"] = NAN
        out[f"h{k}_rel100"] = Ek.at(0.1) - E.at(0.1) if Ek.at(0.1) > Ek.room + 6 else NAN
        out[f"h{k}_relpk"] = Lk - Lp
        out[f"h{k}_tpeak"] = tk
        out[f"h{k}_rate"] = fit_rate(Ek.t, Ek.L, max(tk, 0.05), 2.5, Ek.room, 8.0)
        out[f"h{k}_rate_ratio"] = out[f"h{k}_rate"] / out["f0_rate"]

    # ---- tones ringing along: peaks that are new after the pluck, not partials of the note
    fr_, dbr = spectrum(x, onset + 0.05, onset + 0.45)
    pre2 = []
    for s in np.arange(max(0.03, onset - 0.45), onset - 0.4 - 0.04 + 1e-9, 0.05):
        pre2.append(10 ** (spectrum(x, s, s + 0.4)[1] / 10))
    if not pre2:
        pre2.append(10 ** (spectrum(x, max(0.0, onset - 0.43), onset - 0.03)[1] / 10))
    dbr_pre = 10 * np.log10(np.mean(pre2, axis=0))
    band = np.flatnonzero((fr_ > 100) & (fr_ < 4000))
    ex = dbr[band] - dbr_pre[band]
    cand = []
    df = fr_[1] - fr_[0]
    w = max(1, int(3 / df))
    for j in range(w, len(band) - w):
        i = band[j]
        if ex[j] < 12 or dbr[i] < dbr[i - w : i + w + 1].max():
            continue
        loc = dbr[max(0, i - int(0.05 * fr_[i] / df)) : i + int(0.05 * fr_[i] / df)]
        if dbr[i] < np.median(loc) + 12:
            continue
        fi = fr_[i]
        r = fi / f0
        k_ = round(r)
        if k_ >= 1 and abs(r / k_ - 1) < 0.02:
            continue  # a harmonic of the note (within 2%)
        if ot1 and abs(fi / ot1 - 1) < 0.03 or ot2 and abs(fi / ot2 - 1) < 0.03:
            continue
        if cand and fi / cand[-1][0] < 1.03:
            if dbr[i] > cand[-1][1]:
                cand[-1] = (fi, dbr[i])
            continue
        cand.append((fi, dbr[i]))
    rings = []
    for fi, _ in cand:
        fi, _ = peak_near(fr_, dbr, fi * 0.995, fi * 1.005)
        Er = Env(x, onset, fi, bw_note(fi))
        tr, Lr = Er.peak(-0.02, 0.5)
        if Lr - Er.room < 8:
            continue
        reach = np.flatnonzero((Er.t >= -0.05) & (Er.L >= Lr - 3))
        gone = np.flatnonzero((Er.t > tr) & (Er.L < Er.room + 6))
        rings.append(
            {
                "hz": fi,
                "rel": Lr - E.at(tr),  # its peak against the fundamental at that moment
                "rel100": Er.at(0.1) - E.at(0.1) if Er.at(0.1) > Er.room + 6 else NAN,
                "ratio": fi / f0,
                "snr": Lr - Er.room,
                "tpeak": tr,
                "t3": float(Er.t[reach[0]]) if len(reach) else NAN,
                "rate": fit_rate(Er.t, Er.L, max(tr, 0.05), 2.5, Er.room, 8.0),
                "dur": float(Er.t[gone[0]]) if len(gone) else float(Er.tmax),
            }
        )
    out["ring"] = rings
    out["ring_n"] = len(rings)

    # ---- thump: the signal with the note's partials notched out, in bands, 5.8 ms frames
    y = x.copy()
    notch = [f0, 2 * f0, 3 * f0, 4 * f0] + [v for v in (ot1, ot2) if v] + [r["hz"] for r in rings]
    for fn in notch:
        if fn < 0.45 * SR:
            b, a_ = iirnotch(fn, fn / 20.0, SR)
            y = filtfilt(b, a_, y)
    bands = [(60, 150), (150, 400), (400, 1000), (1000, 2000), (2000, 4000), (4000, 8000), (8000, 16000)]
    n = 256
    tfr = (np.arange((len(y) - n) // 128) * 128 + n / 2) / SR - onset
    pw_bb = 0
    exc_lin = []
    for lo, hi in bands:
        sos = butter(4, [lo, hi], btype="band", fs=SR, output="sos")
        yb = sosfiltfilt(sos, y)
        fr = np.lib.stride_tricks.sliding_window_view(yb, n)[::128][: len(tfr)]
        p = np.mean(fr**2, axis=1)
        pre = (tfr >= -0.42) & (tfr <= -0.04) & (tfr + onset > 0.03)
        room = np.median(p[pre])
        win = (tfr >= -0.01) & (tfr <= 0.04)
        pk = p[win].max()
        out[f"thump_{lo}_{hi}"] = 10 * np.log10(pk / room)
        sus = (tfr >= 0.06) & (tfr <= 0.3)
        out[f"body_{lo}_{hi}"] = 10 * np.log10(np.median(p[sus]) / room)  # after the thump
        if hi <= 4000:
            pw_bb = pw_bb + p
            exc_lin.append(max(pk - room, 1e-30))
            if lo == 60:
                room_bb = room
            else:
                room_bb += room
    pk_bb = pw_bb[(tfr >= -0.01) & (tfr <= 0.04)].max()
    out["thump_bb_snr"] = 10 * np.log10(pk_bb / room_bb)
    out["thump_bb_dbfs"] = 10 * np.log10(pk_bb)
    out["thump_rel_f0"] = 10 * np.log10(pk_bb) - W.at(0.03)  # vs the fundamental at 30 ms
    after = np.flatnonzero((tfr > 0) & (pw_bb < room_bb * 10 ** 0.6))
    out["thump_dur"] = float(tfr[after[0]]) if len(after) else NAN
    cent = np.array([np.sqrt(lo * hi) for lo, hi in bands if hi <= 4000])
    wts = np.array(exc_lin)
    out["thump_centroid"] = float(np.exp(np.sum(wts * np.log(cent)) / wts.sum()))
    # ---- broadband levels
    sos = butter(4, [60, 4000], btype="band", fs=SR, output="sos")
    yb = sosfiltfilt(sos, x)
    pre = slice(max(int(0.03 * SR), int((onset - 0.42) * SR)), int((onset - 0.04) * SR))
    out["room_bb_dbfs"] = 10 * np.log10(np.mean(yb[pre] ** 2))
    out["room_full_dbfs"] = 10 * np.log10(np.mean(x[pre] ** 2))
    out["f0_over_room_bb"] = out["f0_L100"] - out["room_bb_dbfs"]
    return out
