"""Prototype note labeller for clean kalimba (plucked-tine) clips.

A tine's fundamental is one sine at a fixed frequency that starts abruptly and dies away. So:

1. STFT (186 ms Hann, 5.8 ms hop: 5.4 Hz bins, the lowest tines are 20 Hz apart). Two floors: the room (a low percentile over time per bin,
   smoothed over frequency) and, per frame, the spectrum around each bin (a low percentile
   over +-220 Hz: a click or a voice raises it, a few sines do not).
2. Spectral peaks well above the local floor, interpolated, are linked into tracks (a pluck's
   thump pulls the peak about for its first 50-90 ms, so linking is loose: 35 cents).
3. A track is cut where its level rises again and stays up (the tine was plucked again).
4. A candidate note: frequency steady once the thump is over, level well above the room,
   audible for a while, and decaying.
5. Candidates that start together are one pluck: its loudest tone is a note. Parts of it,
   not notes: the tine overtone (5-7.3x a tone that outlasts it), harmonics, and anything
   more than 22 dB under the loudest. A tone 6-22 dB under the loudest is "unsure": a softer
   second note of a chord and a neighbouring tine ringing along both land there.

Nothing about the instrument's tuning is used: a note is found wherever it is.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import median_filter, percentile_filter
from scipy.signal import stft

NFFT, HOP = 8192, 256
SR = 44100
FR = HOP / SR  # seconds per frame


def frames(seconds: float) -> int:
    return max(1, int(round(seconds / FR)))


@dataclass
class Track:
    frames: list[int] = field(default_factory=list)
    hz: list[float] = field(default_factory=list)
    db: list[float] = field(default_factory=list)
    prom: list[float] = field(default_factory=list)  # dB over the spectrum around it

    def cut(self, a: int, b: int) -> Track:
        return Track(self.frames[a:b], self.hz[a:b], self.db[a:b], self.prom[a:b])


@dataclass
class Note:
    onset: float  # s
    end: float  # s: back within `end_db` of the room floor, or the tine's next pluck
    hz: float
    level: float  # dB: just after the thump (0.06-0.14 s after the onset)
    peak: float  # dB: loudest frame (usually the thump)
    snr: float  # level over the room floor
    prom: float  # best level over the spectrum around it
    wobble: float = 0.0  # cents: spread of the frequency after the thump
    rate: float = 0.0  # dB per second of decay
    rel: float = 0.0  # dB relative to the loudest note of its pluck
    coarse: float = -1.0  # the onset as the long window gave it, when it was refined
    why: str = ""  # set on a rejected candidate


FMAX_HZ = 4000.0  # nothing above this is looked at (the top tine overtone seen is 3.6 kHz)


def spectrum(x: np.ndarray, sr: int):
    assert sr == SR
    f, t, Z = stft(x, sr, window="hann", nperseg=NFFT, noverlap=NFFT - HOP, boundary="zeros")
    keep = f <= FMAX_HZ + 500
    f, Z = f[keep], Z[keep]
    db = 20 * np.log10(np.abs(Z) + 1e-12)
    floor = median_filter(np.percentile(db, 10, axis=1), size=81, mode="nearest")
    local = np.maximum(percentile_filter(db, 25, size=(81, 1), mode="nearest"), floor[:, None])
    return f, t, db, floor, local


def find_tracks(f, db, local, *, fmin=100.0, fmax=FMAX_HZ, min_prom=14.0, cents=35.0, gap=4):
    lo, hi = np.searchsorted(f, [fmin, fmax])
    df = f[1] - f[0]
    tol = cents / 1200
    active: list[Track] = []
    ref: list[float] = []  # log2 of each active track's recent frequency
    done: list[Track] = []
    k = np.arange(max(lo, 1), hi)
    for i in range(db.shape[1]):
        col = db[:, i]
        is_pk = (col[k] > col[k - 1]) & (col[k] >= col[k + 1]) & (col[k] > local[k, i] + min_prom)
        j = k[is_pk]
        a, b, c = col[j - 1], col[j], col[j + 1]
        off = 0.5 * (a - c) / (a - 2 * b + c)
        hz, level, prom = f[j] + off * df, b - 0.25 * (a - c) * off, b - local[j, i]
        free = np.ones(len(active), bool)
        refs = np.array(ref)
        for q in np.argsort(-level):
            best = None
            if len(refs):
                d = np.abs(np.log2(hz[q]) - refs)
                d[~free] = np.inf
                best = int(np.argmin(d))
                if d[best] >= tol:
                    best = None
            if best is None:
                active.append(Track([i], [float(hz[q])], [float(level[q])], [float(prom[q])]))
                ref.append(float(np.log2(hz[q])))
            else:
                tr = active[best]
                tr.frames.append(i)
                tr.hz.append(float(hz[q]))
                tr.db.append(float(level[q]))
                tr.prom.append(float(prom[q]))
                ref[best] = float(np.log2(np.median(tr.hz[-8:])))
                free[best] = False
        alive = [n for n, tr in enumerate(active) if i - tr.frames[-1] <= gap]
        done += [tr for tr in active if i - tr.frames[-1] > gap]
        active = [active[n] for n in alive]
        ref = [ref[n] for n in alive]
    return done + active


def merge_fragments(tracks: list[Track], gap_s=0.1, cents=50.0) -> list[Track]:
    """A thump (the tine's own or a neighbour's) can break a track; join the pieces."""
    tracks = sorted(tracks, key=lambda tr: tr.frames[0])
    out: list[Track] = []
    for tr in tracks:
        hz = np.median(tr.hz[8:] if len(tr.hz) > 16 else tr.hz)
        best = None
        for o in out:
            gap = tr.frames[0] - o.frames[-1]
            if 0 < gap <= frames(gap_s) and abs(1200 * np.log2(hz / np.median(o.hz[-8:]))) < cents:
                if best is None or len(o.frames) > len(best.frames):
                    best = o
        if best is None:
            out.append(tr.cut(0, len(tr.frames)))
        else:
            best.frames += tr.frames
            best.hz += tr.hz
            best.db += tr.db
            best.prom += tr.prom
    return out


def split_replucks(tr: Track, rise_db=4.0) -> list[Track]:
    """Cut where the level, having decayed, comes back up and stays up: compare the 30 ms
    before a frame with 0.10-0.20 s after it (a neighbour's thump is over by then)."""
    d = np.array(tr.db)
    pre, a, b, hold = frames(0.03), frames(0.10), frames(0.20), frames(0.25)
    cuts = [0]
    i = hold
    while i + b < len(d):
        before = np.median(d[i - pre : i])
        if np.median(d[i + a : i + b]) - before >= rise_db and d[i : i + a].max() - before >= rise_db:
            j = i - pre + int(np.argmin(d[i - pre : i + 1]))
            cuts.append(j)
            i = j + hold
        else:
            i += 1
    cuts.append(len(d))
    return [tr.cut(a, b) for a, b in zip(cuts[:-1], cuts[1:], strict=True)]


def label(
    x: np.ndarray,
    sr: int,
    *,
    fmin=100.0,
    fmax=3000.0,
    min_snr=22.0,
    min_prom=24.0,
    min_s=0.15,
    note_snr=35.0,
    note_s=0.25,
    note_max_rate=160.0,
    group_s=0.08,
    late_s=0.25,
    sure_db=6.0,
    unsure_db=22.0,
    harmonic_db=10.0,
    usual_decay: tuple[float, float] | None = None,
    second_max=1.15,
    ring_min=1.5,
    end_db=8.0,
    max_wobble_cents=6.0,
    min_decay_db=3.0,
) -> tuple[list[Note], list[Note], list[Note]]:
    """-> (notes, unsure, the rest). Nothing about the instrument's tuning goes in.

    ``notes``: per pluck the loudest steady decaying tone, and any other within ``sure_db``
    of it. ``unsure``: tones that start with a pluck ``sure_db``-``unsure_db`` under its
    loudest: a softer second note of a chord or another tine ringing along, which loudness
    cannot tell apart. With ``usual_decay`` = (c, a), the decay of plucked notes as
    c * hz**a dB/s (``fit_decay`` over the notes of a first pass), such a tone is a note
    when it dies no faster than ``second_max`` times that and rings along when faster than
    ``ring_min`` times it: a tine that only rings along dies sooner. The rest are parts of a pluck (overtone, harmonics, quieter ringing)
    or not notes at all; ``why`` says which."""
    f, t, db, floor, local = spectrum(x, sr)
    cands: list[Note] = []
    thump, lv0, lv1 = frames(0.08), frames(0.06), frames(0.14)
    for whole in merge_fragments(find_tracks(f, db, local)):
        for tr in split_replucks(whole):
            d = np.array(tr.db)
            h = np.array(tr.hz)
            fr = np.array(tr.frames)
            if len(d) < frames(min_s) // 2:
                continue
            pk = int(np.argmax(d[: frames(0.15)]))
            rise = int(np.where(d[: pk + 1] >= d[pk] - 6.0)[0][0])
            body = slice(min(rise + thump, len(d) - 1), None)  # after the thump
            hz = float(np.median(h[body]))
            fl = float(np.interp(hz, f, floor))
            level = float(np.median(d[rise + lv0 : rise + lv1])) if len(d) > rise + lv0 else d[pk]
            above = np.where(d >= fl + end_db)[0]
            if not len(above):
                continue
            onset, end = float(t[fr[rise]]), float(t[fr[above[-1]]])
            n = Note(onset, end, hz, level, float(d.max()), level - fl, float(np.max(tr.prom)))
            if end - onset < min_s or n.snr < min_snr or n.prom < min_prom:
                continue
            cents = 1200 * np.log2(h[body] / hz)
            sel = d[body] > level - 20
            n.wobble = float(1.4826 * np.median(np.abs(cents[sel]))) if sel.sum() > 3 else 99.0
            stop = above[-1] + 1
            if stop - pk > 6:
                n.rate = float(-np.polyfit(t[fr[pk:stop]], d[pk:stop], 1)[0])
            tail = d[max(pk, stop - max(3, (stop - pk) // 5)) : stop]
            if tr.frames[rise] <= frames(0.05):
                n.why = "already sounding when the clip starts"
            elif n.wobble > max_wobble_cents:
                n.why = f"wobble {n.wobble:.0f} c"
            elif level - np.median(tail) < min_decay_db:
                n.why = "no decay"
            cands.append(n)
    cands.sort(key=lambda n: n.onset)
    kids: dict[int, list[Note]] = {}
    ok = [n for n in cands if not n.why]

    def together(n: Note, m: Note) -> bool:
        """Does n start with m? A partial far under m has a blurred start, so it may
        seem to come up to ``late_s`` after it."""
        late = late_s if n.level <= m.level - 20 else group_s
        return -group_s <= n.onset - m.onset <= late

    # the tine overtone: 5-7.3x a tone that starts with it and outlasts it (it can be the
    # louder of the two at first)
    for n in ok:
        for m in cands:  # an unsteady (muted) tone can still own an overtone
            r = n.hz / m.hz
            if m is not n and abs(m.onset - n.onset) <= group_s and 5.0 <= r <= 7.3:
                if n.end - n.onset < m.end - m.onset:
                    n.why = f"overtone {r:.2f}x of {m.hz:.0f} Hz"
                    kids.setdefault(id(m), []).append(n)
                    break
    # loudest first: each tone either starts with a louder note (and is then part of that
    # pluck, a second note of it, or unsure) or is a pluck of its own
    notes: list[Note] = []
    unsure: list[Note] = []
    for n in sorted((n for n in ok if not n.why), key=lambda n: -n.level):
        mates = [m for m in notes if together(n, m)]
        short = "" if fmin <= n.hz <= fmax else "out of range"
        if not short and n.snr < note_snr:
            short = "too weak for a note"
        if not short and n.end - n.onset < note_s:
            short = "too short for a note"
        if not short and n.rate > note_max_rate:
            short = "dies too fast for a note"
        if not mates:
            n.why = short
            if not short:
                notes.append(n)
            continue
        top = max(mates, key=lambda m: m.level)
        n.rel = n.level - top.level
        r = n.hz / top.hz
        if any(abs(r / k - 1) < 0.012 for k in (2, 3, 4)) and n.rel <= -harmonic_db:
            n.why = f"harmonic {r:.2f}x of {top.hz:.0f} Hz ({n.rel:.0f} dB)"
        elif n.rel < -unsure_db:
            n.why = f"rings along {n.rel:.0f} dB under {top.hz:.0f} Hz"
        elif short:
            n.why = short
        elif n.rel < -sure_db:
            x_usual = n.rate / (usual_decay[0] * n.hz ** usual_decay[1]) if usual_decay else 0.0
            if usual_decay and x_usual <= second_max:
                notes.append(n)
            elif usual_decay and x_usual >= ring_min:
                n.why = f"rings along {n.rel:.0f} dB under {top.hz:.0f} Hz, dies x{x_usual:.1f} as fast"
            else:
                unsure.append(n)
        else:
            notes.append(n)
        kids.setdefault(id(top), []).append(n)
    notes.sort(key=lambda n: n.onset)
    # The long window blurs the start by up to ~30 ms. Everything a pluck sets off starts at
    # the same instant (the note, its overtone, tines ringing along), so time the pluck as a
    # whole: where the energy near those frequencies rises fastest in a 23 ms window.
    # Partials above 1 kHz decide when there are any: lower down two tines share a band of
    # the short window and beat, which looks like a rise.
    f2, t2, Z2 = stft(x, sr, window="hann", nperseg=1024, noverlap=1024 - 128, boundary="zeros")
    p2 = np.abs(Z2) ** 2
    tt = t2[2:-2]

    def rise_of(hz: float) -> np.ndarray:
        b = int(np.floor(hz / f2[1]))
        e = 10 * np.log10(p2[b : b + 2].sum(0) + 1e-14)
        return e[4:] - e[:-4]

    plucks: list[list[Note]] = []
    for n in notes:
        if plucks and n.onset - plucks[-1][0].onset <= group_s:
            plucks[-1].append(n)
        else:
            plucks.append([n])
    for g in plucks:
        parts = g + [k for n in g for k in kids.get(id(n), []) if k not in g]
        sharp = [n for n in parts if abs(n.onset - g[0].onset) <= group_s]
        high = [n for n in sharp if n.hz >= 1000]
        use = high or sharp
        t0 = float(np.median([n.onset for n in use]))  # high partials start sharply
        score = np.median([rise_of(n.hz) for n in use], axis=0)
        w = (tt >= t0 - 0.045) & (tt <= t0 + 0.045)
        need = 6.0 if high or len(use) > 2 else 12.0
        t1 = float(tt[w][np.argmax(score[w])]) if w.any() and score[w].max() >= need else None
        for n in parts:
            if t1 is not None or n not in g:
                n.coarse, n.onset = n.onset, t1 if t1 is not None else g[0].onset
    unsure.sort(key=lambda n: n.onset)
    return notes, unsure, [n for n in cands if n.why]


def fit_decay(notes: list[Note]) -> tuple[float, float]:
    """(c, a) of decay = c * hz**a dB/s over plucked notes (a line in log-log)."""
    hz = np.array([n.hz for n in notes])
    rate = np.array([max(n.rate, 1.0) for n in notes])
    a, b = np.polyfit(np.log(hz), np.log(rate), 1)
    return float(np.exp(b)), float(a)


NAMES = "C C# D D# E F F# G G# A A# B".split()


def name(hz: float, ref=440.0) -> str:
    m = 69 + 12 * np.log2(hz / ref)
    r = int(round(m))
    return f"{NAMES[r % 12]}{r // 12 - 1}{(m - r) * 100:+.0f}c"
