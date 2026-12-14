"""Note auto-labels for clips of notes that ring (a kalimba tine, a plucked string).

The labeller for the `pluck` class, next to `peak_tracker` for whistles and pYIN for hums.
It reports notes (onset, end, pitch in Hz), several at once when they overlap, and **nothing
about the instrument goes in**: no note table, no scale, no reference pitch. A note is found
wherever it is. Worked out on the first kalimba clips (notebook
`2026-12-04-kalimba-labels.md`); not yet tried on a plucked string.

A plucked note's fundamental is one sine at a fixed frequency that starts abruptly and dies
away. So, per clip (`label_clip`):

1. STFT with a 186 ms window (5.4 Hz bins: the lowest tines are 20 Hz apart), 5.8 ms hop.
   Two floors: the room (a low percentile over time per bin, smoothed over frequency) and,
   per frame, the spectrum around each bin (a low percentile over +-220 Hz: a click or a
   voice raises it, a few sines do not).
2. Peaks well above the local floor are linked into tracks; pieces a pluck's thump broke
   apart are joined; a track is cut where its level comes back up and stays up (the same
   note plucked again).
3. A candidate tone is steady in frequency once the thump is over, decaying, well above the
   room, and not already sounding when the clip starts.
4. Loudest first, each tone either starts with a louder note or is a pluck of its own. A
   pluck of its own is a note from `note_snr` (35 dB) over the room, or from `owned_snr`
   (30 dB) when the tine overtone it set off (step 5) confirms that it was plucked and
   nothing louder started with it: soft plucks of the lowest tine measured 30-32 dB (5 of
   18 such clips, notebook `2026-12-07-low-c.md`). Kalimba-specific: a plucked string sets
   off no such overtone, so there the 35 dB holds.
5. A tone that starts with a louder note is the tine **overtone** (5-7.3x a tone that
   outlasts it), a **harmonic** (2x, 3x, 4x and well under), a **second note** (within
   `sure_db` of the loudest), one that only **rings along** (more than `unsure_db` under),
   or, in between, **unsure**: a softer second note of a chord and a neighbouring tine
   ringing along both land there, and loudness cannot tell them apart.
6. The onset is timed for the pluck as a whole, from all the partials it set off, where
   their energy rises fastest in a 23 ms window.

**Decay cue** (`fit_decay`, `apply_decay`): a tine that only rings along dies faster than a
plucked note of its pitch. Over many clips of one instrument the decay of the notes that are
certain is fitted as `c * hz**a` dB/s (two numbers, not a note table), and an unsure tone
that dies no faster than `second_max` times that becomes a note, one faster than `ring_min`
times it rings along. This is a property of one instrument and its limits were set on one
kalimba: `label_recordings` fits it over all recordings with the same label and only when
there are enough notes; otherwise the unsure tones stay unsure.

Known gap: a loud sound over a ringing note (a click, a shout) that hides it for more than
0.1 s cuts its track in two, and the second piece comes out as a note of its own. Joining
such pieces when the second is no louder than the first left off was tried and changed the
labels of 7 of the 58 kalimba clips (two chords lost), so it is not done.

**Hand corrections** (`apply_edits`, `edit_recording`): the tone starting within
`EDIT_ONSET_S` of an onset and `EDIT_CENTS` of a pitch is a note or is not, by hand. They
are stored in the recording's json (`Recording.pluck_edits`), never in the label cache, and
applied by `label_recordings` on top of the labeller's output, before the decay fit (a note
confirmed by hand counts in it; the cue never changes a tone set by hand). A `note` where
the labeller has no tone carries the tone `measure_tone` measured from the audio when it was
made. Tones set by hand have `by_hand`.

Labels per clip are cached in `data/cache/labels/pluck-<config>.json` before corrections and
the decay cue, which depends on the other clips and is cheap. Long recordings (a take of
minutes, `data/takes.py`) are labelled the same way: the spectrum is computed in blocks of
frames and the pluck timing only around each pluck, so time and memory grow linearly with
the length (`ensure_take_labels` labels one outside the lock that short clips are labelled
under). Needs only numpy / scipy, so it runs on the Pi.
"""

from __future__ import annotations

import bisect
import hashlib
import itertools
import json
import logging
import threading
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import median_filter, percentile_filter
from scipy.signal import stft

from whistle_house.audio.io import resample, to_mono_float
from whistle_house.data.store import PluckEdit, PluckTone, Recording, RecordingStore
from whistle_house.threads import limit_worker_threads

log = logging.getLogger(__name__)
_lock = threading.Lock()  # one labelling run at a time (the server answers in threads)

PLUCK_LABELS = ("pluck", "kalimba")  # recording labels that hold such clips
SR = 44100  # analysis rate; other rates are resampled
NFFT, HOP = 8192, 256
FRAME_S = HOP / SR
ANALYSIS_FMAX = 4000.0  # tracks are followed up to here (the top tine overtone seen: 3.6 kHz)


@dataclass(frozen=True)
class PluckLabelConfig:
    fmin: float = 100.0  # lowest / highest pitch a note may have (Hz)
    fmax: float = 3000.0
    # a candidate tone (anything a pluck sets off)
    min_snr: float = 22.0  # dB over the room just after the thump
    min_prom: float = 24.0  # dB over the spectrum around it, at its best
    min_s: float = 0.15  # audible this long
    max_wobble_cents: float = 6.0  # spread of the frequency after the thump
    min_decay_db: float = 3.0  # quieter at its end than just after the thump by this much
    end_db: float = 8.0  # a tone ends when it is back within this of the room
    # a note
    note_snr: float = 35.0
    # a soft pluck of its own down to this, when the tine overtone it set off (5-7.3x, see
    # step 5) confirms that it was plucked: 5 of 18 soft plucks of the lowest tine measured
    # 30-32 dB. Kalimba-specific: a plucked string sets off no such overtone.
    owned_snr: float = 30.0
    note_s: float = 0.25
    note_max_rate: float = 160.0  # dB/s: anything dying faster is a click or a muted pluck
    # tones of one pluck
    group_s: float = 0.08  # tones starting within this of each other started together
    late_s: float = 0.25  # ... a partial 20 dB under may seem to start this late
    sure_db: float = 6.0  # within this of the pluck's loudest: a second note
    unsure_db: float = 22.0  # more than this under it: rings along
    harmonic_db: float = 10.0  # at 2x, 3x, 4x and this far under: a harmonic
    # decay cue for the tones in between
    second_max: float = 1.15  # dies no faster than this x the usual decay: a second note
    ring_min: float = 1.5  # dies at least this x faster: rings along
    decay_min_notes: int = 20  # the usual decay is only fitted from this many notes
    decay_min_octaves: float = 1.0  # ... spread over at least this much pitch

    def key(self) -> str:
        return hashlib.sha1(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:12]


@dataclass
class Tone:
    """One steady decaying tone. A note, or with `why` set something that is not one."""

    onset: float  # s
    end: float  # s: back within `end_db` of the room, or the same note plucked again
    hz: float
    level: float  # dB just after the thump (0.06-0.14 s after the onset)
    snr: float  # level over the room
    rate: float = 0.0  # dB per second of decay
    rel: float = 0.0  # dB relative to the loudest note of its pluck (0 = it is that note)
    why: str = ""  # why it is not a note
    by_hand: bool = False  # set by a correction (`apply_edits`), not by the labeller

    def to_json(self) -> dict:
        d = asdict(self)
        for k, nd in (("onset", 4), ("end", 4), ("hz", 2), ("level", 1), ("snr", 1), ("rate", 1)):
            d[k] = round(float(d[k]), nd)
        d["rel"] = round(float(self.rel), 1)
        return d


@dataclass
class ClipLabels:
    notes: list[Tone] = field(default_factory=list)
    unsure: list[Tone] = field(default_factory=list)  # a second note or a tine ringing along
    rest: list[Tone] = field(default_factory=list)  # parts of a pluck and other non-notes

    def to_json(self) -> dict:
        return {k: [t.to_json() for t in getattr(self, k)] for k in ("notes", "unsure", "rest")}

    @classmethod
    def from_json(cls, d: dict) -> ClipLabels:
        return cls(*([Tone(**t) for t in d.get(k, [])] for k in ("notes", "unsure", "rest")))


# --------------------------------------------------------------------------- tracking


def _frames(seconds: float) -> int:
    return max(1, round(seconds / FRAME_S))


@dataclass
class _Track:
    frames: list[int] = field(default_factory=list)
    hz: list[float] = field(default_factory=list)
    db: list[float] = field(default_factory=list)
    prom: list[float] = field(default_factory=list)  # dB over the spectrum around it

    def cut(self, a: int, b: int) -> _Track:
        return _Track(self.frames[a:b], self.hz[a:b], self.db[a:b], self.prom[a:b])


@dataclass
class _Cand(Tone):
    prom: float = 0.0
    wobble: float = 0.0

    def tone(self) -> Tone:
        return Tone(
            self.onset, self.end, self.hz, self.level, self.snr, self.rate, self.rel, self.why
        )


def _n_frames(n: int, nperseg: int, hop: int) -> int:
    """Frames scipy's `stft(boundary="zeros", padded=True)` gives for n samples."""
    m = n + 2 * (nperseg // 2)
    m += (-(m - nperseg) % hop) % nperseg
    return (m - nperseg) // hop + 1


def _stft_frames(x: np.ndarray, nperseg: int, hop: int, k0: int, k1: int):
    """Frames k0..k1-1 of `stft(x, SR, "hann", nperseg, nperseg - hop, boundary="zeros")`,
    the same numbers, without computing (or holding) the others."""
    pad = nperseg // 2
    a, b = k0 * hop - pad, (k1 - 1) * hop + nperseg - pad  # in samples of x
    seg = x[max(a, 0) : min(b, len(x))]
    seg = np.pad(seg, (max(0, -a), max(0, b - len(x))))
    f, _, z = stft(
        seg, SR, window="hann", nperseg=nperseg, noverlap=nperseg - hop, boundary=None, padded=False
    )
    return f, z


def _spectrum(x: np.ndarray, block: int = 512):
    """dB spectrogram up to the analysis range, the room and the local floor. Computed in
    blocks (of frames, then of bins): a 5-minute take would otherwise hold its whole
    4097-bin STFT (5.4 GB peak; 0.5 GB like this)."""
    n = _n_frames(len(x), NFFT, HOP)
    t = np.arange(NFFT / 2, NFFT / 2 + n * HOP, HOP)[:n] / SR - (NFFT / 2) / SR  # as scipy
    f = np.fft.rfftfreq(NFFT, 1 / SR)
    keep = f <= ANALYSIS_FMAX + 500
    f = f[keep]
    db = np.empty((len(f), n), np.float32)
    for k0 in range(0, n, block):
        _, z = _stft_frames(x, NFFT, HOP, k0, min(n, k0 + block))
        db[:, k0 : k0 + z.shape[1]] = 20 * np.log10(np.abs(z[keep]) + 1e-12)
    p10 = np.concatenate([np.percentile(db[i : i + 64], 10, axis=1) for i in range(0, len(f), 64)])
    floor = median_filter(p10, size=81, mode="nearest")
    local = percentile_filter(db, 25, size=(81, 1), mode="nearest")
    np.maximum(local, floor[:, None], out=local)
    return f, t, db, floor, local


def _find_tracks(
    f: np.ndarray,
    db: np.ndarray,
    local: np.ndarray,
    fmin: float,
    min_prom: float = 14.0,
    cents: float = 35.0,
    gap: int = 4,
) -> list[_Track]:
    """Link spectral peaks into tracks. A pluck's thump pulls the peak about for its first
    50-90 ms, so linking is loose (35 cents) against the track's recent median frequency."""
    lo, hi = np.searchsorted(f, [fmin, ANALYSIS_FMAX])
    df = f[1] - f[0]
    tol = cents / 1200
    active: list[_Track] = []
    ref: list[float] = []  # log2 of each active track's recent frequency
    done: list[_Track] = []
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
                active.append(_Track([i], [float(hz[q])], [float(level[q])], [float(prom[q])]))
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


def _merge_fragments(tracks: list[_Track], gap_s: float = 0.1, cents: float = 50.0) -> list[_Track]:
    """A thump (the note's own or a neighbour's) can break a track; join the pieces."""
    out: list[_Track] = []
    recent: list[_Track] = []  # those of `out` that can still be joined (in `out`'s order)
    for tr in sorted(tracks, key=lambda tr: tr.frames[0]):
        hz = np.median(tr.hz[8:] if len(tr.hz) > 16 else tr.hz)
        # tracks come in order of their start, so one that ended more than the gap before
        # this one started can never be joined again: leave it out (a long take has many)
        recent = [o for o in recent if tr.frames[0] - o.frames[-1] <= _frames(gap_s)]
        best = None
        for o in recent:
            if not 0 < tr.frames[0] - o.frames[-1] <= _frames(gap_s):
                continue
            near = abs(1200 * np.log2(hz / np.median(o.hz[-8:]))) < cents
            if near and (best is None or len(o.hz) > len(best.hz)):
                best = o
        if best is None:
            out.append(tr.cut(0, len(tr.frames)))
            recent.append(out[-1])
        else:
            best.frames += tr.frames
            best.hz += tr.hz
            best.db += tr.db
            best.prom += tr.prom
    return out


def _split_replucks(tr: _Track, rise_db: float = 4.0) -> list[_Track]:
    """Cut where the level, having decayed, comes back up and stays up: compare the 30 ms
    before a frame with 0.10-0.20 s after it (a neighbour's thump is over by then)."""
    d = np.array(tr.db)
    pre, a, b, hold = _frames(0.03), _frames(0.10), _frames(0.20), _frames(0.25)
    cuts = [0]
    i = hold
    while i + b < len(d):
        before = np.median(d[i - pre : i])
        if (
            np.median(d[i + a : i + b]) - before >= rise_db
            and d[i : i + a].max() - before >= rise_db
        ):
            j = i - pre + int(np.argmin(d[i - pre : i + 1]))
            cuts.append(j)
            i = j + hold
        else:
            i += 1
    cuts.append(len(d))
    return [tr.cut(a, b) for a, b in itertools.pairwise(cuts)]


def _candidates(x: np.ndarray, cfg: PluckLabelConfig) -> list[_Cand]:
    """Every tone that lasts and stands out; `why` set on those that cannot be a pluck's."""
    f, t, db, floor, local = _spectrum(x)
    cands: list[_Cand] = []
    thump, lv0, lv1 = _frames(0.08), _frames(0.06), _frames(0.14)
    for whole in _merge_fragments(_find_tracks(f, db, local, cfg.fmin)):
        for tr in _split_replucks(whole):
            d, h, fr = np.array(tr.db), np.array(tr.hz), np.array(tr.frames)
            if len(d) < _frames(cfg.min_s) // 2:
                continue
            pk = int(np.argmax(d[: _frames(0.15)]))
            rise = int(np.where(d[: pk + 1] >= d[pk] - 6.0)[0][0])
            body = slice(min(rise + thump, len(d) - 1), None)  # after the thump
            hz = float(np.median(h[body]))
            room = float(np.interp(hz, f, floor))
            after = d[rise + lv0 : rise + lv1]
            level = float(np.median(after)) if len(after) else float(d[pk])
            above = np.where(d >= room + cfg.end_db)[0]
            if not len(above):
                continue
            onset, end = float(t[fr[rise]]), float(t[fr[above[-1]]])
            n = _Cand(onset, end, hz, level, level - room, prom=float(np.max(tr.prom)))
            if end - onset < cfg.min_s or n.snr < cfg.min_snr or n.prom < cfg.min_prom:
                continue
            cents = 1200 * np.log2(h[body] / hz)
            sel = d[body] > level - 20
            n.wobble = float(1.4826 * np.median(np.abs(cents[sel]))) if sel.sum() > 3 else 99.0
            stop = above[-1] + 1
            if stop - pk > 6:
                n.rate = float(-np.polyfit(t[fr[pk:stop]], d[pk:stop], 1)[0])
            tail = d[max(pk, stop - max(3, (stop - pk) // 5)) : stop]
            if tr.frames[rise] <= _frames(0.05):
                n.why = "already sounding when the clip starts"
            elif n.wobble > cfg.max_wobble_cents:
                n.why = f"unsteady pitch ({n.wobble:.0f} cents)"
            elif level - np.median(tail) < cfg.min_decay_db:
                n.why = "does not die away"
            cands.append(n)
    cands.sort(key=lambda n: n.onset)
    return cands


def _time_plucks(
    x: np.ndarray,
    notes: list[_Cand],
    unsure: list[_Cand],
    kids: dict[int, list[_Cand]],
    cfg: PluckLabelConfig,
) -> None:
    """The long window blurs a start by up to ~30 ms. Everything a pluck sets off starts at
    the same instant (the note, its overtone, quieter tones and theirs), so time the pluck as
    a whole: where the energy near those frequencies rises fastest in a 23 ms window. Partials
    above 1 kHz decide when there are any: lower down two tines share a band of the short
    window and beat, which looks like a rise."""
    plucks: list[list[_Cand]] = []
    for n in notes:
        if plucks and n.onset - plucks[-1][0].onset <= cfg.group_s:
            plucks[-1].append(n)
        else:
            plucks.append([n])
    for g in plucks:
        parts = list(g)
        for n in parts:  # ... and what those set off in turn (a quieter tone's overtone)
            parts += [k for k in kids.get(id(n), []) if k not in parts]
        # the loud tones start the pluck (a weak partial's start is blurred and late); the
        # unsure ones count, so that the time does not depend on what they turn out to be
        first = min(n.onset for n in parts if n in g or any(n is u for u in unsure))
        sharp = [n for n in parts if abs(n.onset - first) <= cfg.group_s]
        high = [n for n in sharp if n.hz >= 1000]
        use = high or sharp
        t0 = float(np.median([n.onset for n in use]))
        need = 6.0 if high or len(use) > 2 else 12.0
        t1 = _sharpest_rise(x, [n.hz for n in use], t0, need)
        for n in parts:
            if t1 is not None:
                n.onset = t1
            elif n not in g:
                n.onset = g[0].onset


_RISE_N, _RISE_HOP = 1024, 128


def _sharpest_rise(x: np.ndarray, hzs: list[float], t0: float, need: float) -> float | None:
    """Where the energy near these frequencies rises fastest (median over them, dB over a
    23 ms window of a 1024-point STFT, 128 hop) within 45 ms of t0, if it rises by `need`
    dB there. Only the frames around t0 are computed, so it costs the same in a long take."""
    n = _n_frames(len(x), _RISE_N, _RISE_HOP)
    # rise at frame j = e[j + 2] - e[j - 2], for the frames 2 .. n-3 whose time is near t0
    j0 = max(2, int(np.floor((t0 - 0.045) * SR / _RISE_HOP)) - 1)
    j1 = min(n - 3, int(np.ceil((t0 + 0.045) * SR / _RISE_HOP)) + 1)
    if j1 < j0:
        return None
    f2, z2 = _stft_frames(x, _RISE_N, _RISE_HOP, j0 - 2, j1 + 3)
    p2 = np.abs(z2) ** 2

    def rise_of(hz: float) -> np.ndarray:
        b = int(np.floor(hz / f2[1]))
        e = 10 * np.log10(p2[b : b + 2].sum(0) + 1e-14)
        return e[4:] - e[:-4]

    half = _RISE_N / 2
    tt = (half + np.arange(j0, j1 + 1) * _RISE_HOP) / SR - half / SR  # times as scipy gives them
    score = np.median([rise_of(h) for h in hzs], axis=0)
    w = (tt >= t0 - 0.045) & (tt <= t0 + 0.045)
    if not w.any() or score[w].max() < need:
        return None
    return float(tt[w][np.argmax(score[w])])


def label_clip(audio: np.ndarray, sr: int, cfg: PluckLabelConfig | None = None) -> ClipLabels:
    """Mono audio -> its notes, the tones loudness cannot decide, and the rest (with why)."""
    cfg = cfg or PluckLabelConfig()
    x = np.asarray(audio, np.float32)
    if sr != SR:
        x = resample(x, sr, SR)
    if len(x) < NFFT:
        return ClipLabels()
    cands = _candidates(x, cfg)
    kids: dict[int, list[_Cand]] = {}  # per note: the other tones its pluck set off
    ok = [n for n in cands if not n.why]

    def together(n: _Cand, m: _Cand) -> bool:
        """Does n start with m? A partial far under m has a blurred start, so it may seem
        to come up to `late_s` after it."""
        late = cfg.late_s if n.level <= m.level - 20 else cfg.group_s
        return -cfg.group_s <= n.onset - m.onset <= late

    # the tine overtone: 5-7.3x a tone that starts with it and outlasts it (it can be the
    # louder of the two at first; an unsteady, muted tone can still own one)
    starts = [m.onset for m in cands]  # sorted
    for n in ok:
        lo = bisect.bisect_left(starts, n.onset - 2 * cfg.group_s)
        hi = bisect.bisect_right(starts, n.onset + 2 * cfg.group_s)
        for m in cands[lo:hi]:  # (only these can start with it)
            r = n.hz / m.hz
            starts_with = m is not n and abs(m.onset - n.onset) <= cfg.group_s
            if starts_with and 5.0 <= r <= 7.3 and n.end - n.onset < m.end - m.onset:
                n.why = f"overtone ({r:.2f}x) of {m.hz:.0f} Hz"
                kids.setdefault(id(m), []).append(n)
                break
    # loudest first: each tone either starts with a louder note (and is then a part of that
    # pluck, a second note of it, or unsure) or is a pluck of its own
    notes: list[_Cand] = []
    unsure: list[_Cand] = []
    for n in sorted((n for n in ok if not n.why), key=lambda n: -n.level):
        mates = [m for m in notes if together(n, m)]
        short = "" if cfg.fmin <= n.hz <= cfg.fmax else "out of the pitch range"
        if not short and n.snr < cfg.note_snr:
            owned = any(k.why.startswith("overtone") for k in kids.get(id(n), []))
            if not (owned and n.snr >= cfg.owned_snr and not mates):
                short = "too weak for a note"
        if not short and n.end - n.onset < cfg.note_s:
            short = "too short for a note"
        if not short and n.rate > cfg.note_max_rate:
            short = "dies too fast for a note"
        if not mates:
            n.why = short
            if not short:
                notes.append(n)
            continue
        top = max(mates, key=lambda m: m.level)
        n.rel = n.level - top.level
        r = n.hz / top.hz
        if any(abs(r / k - 1) < 0.012 for k in (2, 3, 4)) and n.rel <= -cfg.harmonic_db:
            n.why = f"harmonic ({r:.2f}x) of {top.hz:.0f} Hz"
        elif n.rel < -cfg.unsure_db:
            n.why = f"rings along, {-n.rel:.0f} dB under {top.hz:.0f} Hz"
        elif short:
            n.why = short
        elif n.rel < -cfg.sure_db:
            unsure.append(n)
        else:
            notes.append(n)
        kids.setdefault(id(top), []).append(n)
    notes.sort(key=lambda n: n.onset)
    _time_plucks(x, notes, unsure, kids, cfg)
    unsure.sort(key=lambda n: n.onset)
    rest = sorted((n for n in cands if n.why), key=lambda n: n.onset)
    return ClipLabels(*([n.tone() for n in group] for group in (notes, unsure, rest)))


# --------------------------------------------------------------------------- decay cue


def fit_decay(notes: list[Tone], cfg: PluckLabelConfig | None = None) -> tuple[float, float] | None:
    """(c, a) of the usual decay c * hz**a dB/s of plucked notes (a line in log-log), or
    None when there are too few notes, or too little pitch range, to fit one."""
    cfg = cfg or PluckLabelConfig()
    if len(notes) < max(2, cfg.decay_min_notes):
        return None
    hz = np.array([n.hz for n in notes])
    if np.log2(hz.max() / hz.min()) < cfg.decay_min_octaves:
        return None
    rate = np.array([max(n.rate, 1.0) for n in notes])
    a, b = np.polyfit(np.log(hz), np.log(rate), 1)
    return float(np.exp(b)), float(a)


def apply_decay(
    labels: ClipLabels, decay: tuple[float, float] | None, cfg: PluckLabelConfig | None = None
) -> ClipLabels:
    """Settle the unsure tones that the usual decay (`fit_decay`) can settle."""
    if decay is None:
        return labels
    cfg = cfg or PluckLabelConfig()
    out = ClipLabels(list(labels.notes), [], list(labels.rest))
    for n in labels.unsure:
        if n.by_hand:  # (corrections never leave a tone unsure; never overrule one anyway)
            out.unsure.append(n)
            continue
        x_usual = n.rate / (decay[0] * n.hz ** decay[1])
        if x_usual <= cfg.second_max:
            out.notes.append(n)
        elif x_usual >= cfg.ring_min:
            why = f"rings along, {-n.rel:.0f} dB under its pluck, dies {x_usual:.1f}x as fast"
            out.rest.append(replace(n, why=why))
        else:
            out.unsure.append(n)
    out.notes.sort(key=lambda n: n.onset)
    out.rest.sort(key=lambda n: n.onset)
    return out


# --------------------------------------------------------------------------- corrections

EDIT_ONSET_S = 0.1  # a correction is about the tone starting within this of its onset ...
EDIT_CENTS = 50.0  # ... and within this of its pitch (neighbouring tines are 100+ apart)
HAND_REST_WHY = "not a note (set by hand)"
TAKE_REST_WHY = "rings along (as settled in its take)"
HAND_MIN_DB = 20.0  # a tone added by hand: at least this over the room and its surroundings
# (on synthetic tones at 17 dB the pitch was 12 cents and the onset 0.13 s off: noise)
HAND_MAX_WOBBLE_CENTS = 20.0  # ... and no less steady than this


def _edit_distance(t: Tone, onset: float, hz: float) -> float | None:
    """How far a tone is from a correction's (onset, hz), 0-2, or None if out of reach."""
    dt, dc = abs(t.onset - onset), abs(1200 * np.log2(t.hz / hz))
    if dt > EDIT_ONSET_S or dc > EDIT_CENTS:
        return None
    return dt / EDIT_ONSET_S + dc / EDIT_CENTS


def same_tone(edit: PluckEdit, onset: float, hz: float) -> bool:
    """Is (onset, hz) the tone this correction is about (its place, or the tone it added)?"""
    probe = Tone(onset, onset, hz, 0.0, 0.0)
    places = [(edit.onset, edit.hz)] + ([(edit.tone.onset, edit.tone.hz)] if edit.tone else [])
    return any(_edit_distance(probe, o, h) is not None for o, h in places)


def apply_edits(labels: ClipLabels, edits: list[PluckEdit]) -> tuple[ClipLabels, list[str]]:
    """Hand corrections on top of the labeller's output. A tone a correction is about (onset
    within `EDIT_ONSET_S`, pitch within `EDIT_CENTS`; the nearest) goes to `notes` or to
    `rest` and is flagged `by_hand`. A `note` correction where the labeller has no tone puts
    in the tone that was measured when it was made. Corrections with `by` = "take" (kept
    from the take a clip was cut from) do the same without flagging `by_hand`. Returns the
    labels and per correction
    what it did: `moved`, `agrees` (the labeller says the same), `inserted`, `no tone`."""
    groups = {k: list(getattr(labels, k)) for k in ("notes", "unsure", "rest")}
    effects = []
    for e in edits:
        best, where = None, None
        places = [(e.onset, e.hz)] + ([(e.tone.onset, e.tone.hz)] if e.tone else [])
        for k, tones in groups.items():
            for i, t in enumerate(tones):
                ds = [d for o, h in places if (d := _edit_distance(t, o, h)) is not None]
                if ds and (best is None or min(ds) < best[0]):
                    best, where = (min(ds), i), k
        hand = e.by == "hand"
        if best is None:
            if e.verdict == "note" and e.tone is not None:
                groups["notes"].append(Tone(**e.tone.model_dump(), by_hand=hand))
                effects.append("inserted")
            else:
                effects.append("no tone")
            continue
        t = groups[where].pop(best[1])
        target = "notes" if e.verdict == "note" else "rest"
        effects.append("agrees" if where == target else "moved")
        if target == "notes":
            t = replace(t, why="", by_hand=hand or t.by_hand)
        else:
            why = t.why if where == "rest" else HAND_REST_WHY if hand else TAKE_REST_WHY
            t = replace(t, why=why, by_hand=hand or t.by_hand)
        groups[target].append(t)
    for tones in groups.values():
        tones.sort(key=lambda t: t.onset)
    return ClipLabels(groups["notes"], groups["unsure"], groups["rest"]), effects


def measure_tone(
    audio: np.ndarray, sr: int, onset: float, hz: float, cfg: PluckLabelConfig | None = None
) -> Tone:
    """The tone that starts near `onset` (s) at about `hz`, measured from the audio the way
    the labeller measures one: for a correction that adds a note where the labeller found no
    tone. The pitch is the strongest peak within 50 cents of `hz` from 0.15 s before to
    0.3 s after `onset`; the onset is where it first comes within 6 dB of that peak, retimed
    by its sharpest rise in a short window; it ends where it stays back within `end_db` of
    the room. Raises ValueError when nothing tonal starts there: less than `HAND_MIN_DB`
    over the room (its level 0.06-0.14 s in, as the labeller measures it) or over the
    spectrum around it, a pitch that wanders more than
    `HAND_MAX_WOBBLE_CENTS`, shorter than `min_s`, or within 6 dB as loud 0.1-0.3 s before
    (a tone already sounding: it must be marked where it starts). Looser than the labeller (22 /
    24 dB, 6 cents), which is the point of adding a tone by hand. Starts, ends and decay
    are read off the energy of the three bins around the peak, smoothed over 40 ms."""
    cfg = cfg or PluckLabelConfig()
    x = np.asarray(audio, np.float32)
    if sr != SR:
        x = resample(x, sr, SR)
    a = max(0, int((onset - 5.0) * SR))  # room and floors from up to 25 s around it
    x = x[a : int((onset + 20.0) * SR)]
    t_off = a / SR
    if len(x) < NFFT:
        raise ValueError("the recording is too short to measure a tone")
    f, t, db, floor, local = _spectrum(x)
    t0 = onset - t_off
    near = np.where(np.abs(1200 * np.log2(np.maximum(f, 1.0) / hz)) <= 50)[0]
    frames = np.where((t >= t0 - 0.15) & (t <= t0 + 0.3))[0]
    if not len(near) or not len(frames):
        raise ValueError(f"nothing to measure near {hz:.0f} Hz at {onset:.2f} s")
    sub = db[np.ix_(near, frames)]
    bi, fi = np.unravel_index(int(np.argmax(sub)), sub.shape)
    b, pk = int(near[bi]), int(frames[fi])
    prom = float(db[b, pk] - local[b, pk])
    room = float(floor[b])
    if prom < HAND_MIN_DB or db[b, pk] - room < HAND_MIN_DB:
        raise ValueError(
            f"no tone near {hz:.0f} Hz at {onset:.2f} s: the strongest peak there is "
            f"{db[b, pk] - room:.0f} dB over the room and {prom:.0f} dB over the spectrum around it"
        )
    lo, hi = max(b - 1, 1), min(b + 2, len(f) - 1)
    # the energy of these three bins, smoothed over 7 frames (40 ms): a weak tone's level
    # frame by frame is mostly the noise's, so starts, ends and decay are read off this
    e = 10 * np.log10(np.sum(10 ** (db[lo:hi].astype(np.float64) / 10), axis=0))
    sm = median_filter(e, size=7, mode="nearest")
    room_e = float(np.percentile(e, 10))
    top = float(sm[max(0, pk - 8) : pk + 9].max())
    start = max(0, pk - _frames(0.15))
    rise = start + int(np.where(sm[start : pk + 1] >= top - 6.0)[0][0])
    before = sm[max(0, rise - _frames(0.3)) : max(0, rise - _frames(0.1))]
    if len(before) and before.max() > top - 6.0:
        raise ValueError(
            f"a tone near {hz:.0f} Hz is already sounding before {onset:.2f} s: "
            "mark it where it starts"
        )
    below = sm[pk:] < room_e + cfg.end_db
    run = np.convolve(below, np.ones(5), "valid") >= 5  # back near the room for 5 frames
    stop = pk + (int(np.argmax(run)) if run.any() else len(below))  # first frame back
    stop = max(stop, rise + 2)

    def peak(i: int) -> tuple[float, float]:  # level and pitch of the peak near bin b
        k = min(max(lo + int(np.argmax(db[lo:hi, i])), 1), len(f) - 2)
        p, q, r = db[k - 1, i], db[k, i], db[k + 1, i]
        den = p - 2 * q + r
        off = float(np.clip(0.5 * (p - r) / den, -0.5, 0.5)) if den < 0 else 0.0
        return float(q - 0.25 * (p - r) * off), float(f[k] + off * (f[1] - f[0]))

    strong = [i for i in range(rise + _frames(0.08), stop) if sm[i] >= top - 10.0]
    if len(strong) < 4:
        strong = list(range(rise, stop))
    hzs = np.array([peak(i)[1] for i in strong])
    hz_m = float(np.median(hzs))
    room = float(np.interp(hz_m, f, floor))
    after = [peak(i)[0] for i in range(rise + _frames(0.06), min(stop, rise + _frames(0.14)))]
    level = float(np.median(after)) if after else peak(rise)[0]
    t_on, end = float(t[rise]), float(t[min(stop - 1, len(t) - 1)])
    if level - room < HAND_MIN_DB:
        raise ValueError(
            f"no tone near {hz:.0f} Hz at {onset:.2f} s: {level - room:.0f} dB over the room "
            f"just after its start (at least {HAND_MIN_DB:.0f})"
        )
    if end - t_on < cfg.min_s:
        raise ValueError(
            f"no tone near {hz:.0f} Hz at {onset:.2f} s: it lasts {end - t_on:.2f} s "
            f"(at least {cfg.min_s:.2f} s)"
        )
    wobble = float(1.4826 * np.median(np.abs(1200 * np.log2(hzs / hz_m))))
    if wobble > HAND_MAX_WOBBLE_CENTS:
        raise ValueError(
            f"no tone near {hz:.0f} Hz at {onset:.2f} s: its pitch wanders by {wobble:.0f} cents"
        )
    rate = float(-np.polyfit(t[pk:stop], sm[pk:stop], 1)[0]) if stop - pk > 6 else 0.0
    t1 = _sharpest_rise(x, [hz_m], t_on, 12.0)
    return Tone(
        (t1 if t1 is not None else t_on) + t_off,
        end + t_off,
        hz_m,
        level,
        level - room,
        rate,
        by_hand=True,
    )


# --------------------------------------------------------------------------- recordings


TAKE_TAG = "take"  # a recording of many plucks in a row, to be cut into clips (data/takes.py)


def is_take(rec: Recording) -> bool:
    return TAKE_TAG in rec.tags


def _label_job(args: tuple[str, str, PluckLabelConfig]) -> tuple[str, dict]:
    rec_id, path, cfg = args
    audio, sr = sf.read(path, dtype="float32", always_2d=False)
    return rec_id, label_clip(to_mono_float(audio), sr, cfg).to_json()


def _pool(workers: int) -> ProcessPoolExecutor:
    from whistle_house.data.training import _mp_context

    return ProcessPoolExecutor(workers, mp_context=_mp_context(), initializer=limit_worker_threads)


class PluckLabelCache:
    """Labels per recording id as `label_clip` gives them, one json per config. Hand
    corrections are not in here: they live in each recording's json (`pluck_edits`)."""

    def __init__(self, directory: Path, cfg: PluckLabelConfig | None = None):
        self.cfg = cfg or PluckLabelConfig()
        self.path = directory / f"pluck-{self.cfg.key()}.json"
        self.labels: dict[str, dict] = {}
        if self.path.exists():
            self.labels = json.loads(self.path.read_text())

    def save(self, new: dict[str, dict]) -> None:
        """Add labels to the file, keeping what others wrote to it meanwhile (call under
        `_lock`)."""
        on_disk = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.labels = on_disk | self.labels | new
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp.json")
        tmp.write_text(json.dumps(self.labels))
        tmp.replace(self.path)

    def ensure(self, items: list[tuple[str, str]], workers: int = 0) -> dict[str, ClipLabels]:
        """Labels for (recording id, audio path) items, computing those not yet cached;
        in `workers` processes when > 0 (the server: keeps its own threads free)."""
        todo = [(i, p, self.cfg) for i, p in items if i not in self.labels]
        if todo:
            log.info("labelling the notes of %d clips -> %s", len(todo), self.path.name)
            if workers > 0:
                with _pool(min(workers, len(todo))) as pool:
                    new = dict(pool.map(_label_job, todo))
            else:
                new = dict(map(_label_job, todo))
            self.save(new)
        return {i: ClipLabels.from_json(self.labels[i]) for i, _ in items}


_take_lock = threading.Lock()  # one take at a time; short clips are not held up by it


def ensure_take_labels(
    store: RecordingStore,
    cache_dir: Path,
    rec_id: str,
    cfg: PluckLabelConfig | None = None,
    workers: int = 0,
) -> None:
    """Label a long recording (a take) and cache it, outside the lock that short clips
    are labelled under, so a take of minutes does not hold up every other clip."""
    cfg = cfg or PluckLabelConfig()
    with _take_lock:
        if rec_id in PluckLabelCache(cache_dir, cfg).labels:
            return
        job = (rec_id, str(store.audio_path(rec_id)), cfg)
        log.info("labelling the take %s", rec_id)
        if workers > 0:
            with _pool(1) as pool:
                new = dict(pool.map(_label_job, [job]))
        else:
            new = dict([_label_job(job)])
        with _lock:
            PluckLabelCache(cache_dir, cfg).save(new)


@dataclass
class RecordingLabels:
    clips: dict[str, ClipLabels]  # per recording id: corrections applied, then the decay cue
    decay: dict[str, tuple[float, float] | None]  # per recording label: the usual decay
    decay_notes: dict[str, int]  # ... and how many notes it was looked for in
    edits: dict[str, list[str]] = field(default_factory=dict)  # per id: what each correction did


def _needed(
    store: RecordingStore, rec_ids: list[str] | None
) -> tuple[list[Recording], dict[str, list[Recording]], dict[str, Recording]]:
    """(the recordings asked for, the recordings of their labels that the decay is fitted
    on (takes are not: their plucks are also in the clips cut from them), all to label)."""
    recs = store.list()
    wanted = [r for r in recs if (r.id in rec_ids if rec_ids else r.label in PLUCK_LABELS)]
    groups: dict[str, list[Recording]] = {}
    for r in recs:
        if r.label in PLUCK_LABELS and not is_take(r) and any(w.label == r.label for w in wanted):
            groups.setdefault(r.label, []).append(r)
    need = {r.id: r for g in groups.values() for r in g} | {r.id: r for r in wanted}
    return wanted, groups, need


def missing_labels(
    store: RecordingStore,
    cache_dir: Path,
    rec_ids: list[str],
    cfg: PluckLabelConfig | None = None,
) -> list[str]:
    """The recordings `label_recordings(rec_ids)` would still have to label."""
    have = PluckLabelCache(cache_dir, cfg).labels
    return [i for i in _needed(store, rec_ids)[2] if i not in have]


def label_recordings(
    store: RecordingStore,
    cache_dir: Path,
    rec_ids: list[str] | None = None,
    cfg: PluckLabelConfig | None = None,
    workers: int = 0,
) -> RecordingLabels:
    """Note labels of the given recordings (default: all with a label in `PLUCK_LABELS`),
    with their hand corrections (`pluck_edits`, `apply_edits`).

    The recordings of one label are taken to be one instrument: the usual decay is fitted
    over the certain notes (after corrections) of all of them but the takes, so asking for
    one clip labels (once, cached) every clip with its label. A recording with any other
    label is labelled on its own, by loudness only."""
    cfg = cfg or PluckLabelConfig()
    wanted, groups, need = _needed(store, rec_ids)
    for r in need.values():
        if is_take(r):
            ensure_take_labels(store, cache_dir, r.id, cfg, workers)
    with _lock:
        raw = PluckLabelCache(cache_dir, cfg).ensure(
            [(i, str(store.audio_path(i))) for i in need], workers=workers
        )
    out = RecordingLabels({}, {}, {})
    edited = {}
    for i, r in need.items():
        edited[i], out.edits[i] = apply_edits(raw[i], r.pluck_edits)
    for label, group in groups.items():
        notes = [n for r in group for n in edited[r.id].notes]
        out.decay[label] = fit_decay(notes, cfg)
        out.decay_notes[label] = len(notes)
    for r in wanted:
        out.clips[r.id] = apply_decay(edited[r.id], out.decay.get(r.label), cfg)
    out.edits = {r.id: out.edits[r.id] for r in wanted}
    return out


def edit_recording(
    store: RecordingStore,
    cache_dir: Path,
    rec_id: str,
    verdict: str,
    onset: float,
    hz: float,
    cfg: PluckLabelConfig | None = None,
    workers: int = 0,
) -> Recording:
    """Add or replace the correction for the tone at (onset, hz): `note`, `rest`, or `auto`
    (drop it: back to what the labeller says). A `note` where the labeller has no tone
    stores the tone measured from the audio; ValueError when there is none."""
    cfg = cfg or PluckLabelConfig()
    rec = store.get(rec_id)
    edits = [e for e in rec.pluck_edits if not same_tone(e, onset, hz)]
    if verdict == "auto":
        return store.set_pluck_edits(rec_id, edits)
    if verdict not in ("note", "rest"):
        raise ValueError(f"unknown verdict {verdict!r} (note, rest or auto)")
    edit = PluckEdit(verdict=verdict, onset=onset, hz=hz)
    if verdict == "note":
        if is_take(rec):
            ensure_take_labels(store, cache_dir, rec_id, cfg, workers)
        with _lock:
            raw = PluckLabelCache(cache_dir, cfg).ensure(
                [(rec_id, str(store.audio_path(rec_id)))], workers=workers
            )[rec_id]
        tones = raw.notes + raw.unsure + raw.rest
        if not any(_edit_distance(t, onset, hz) is not None for t in tones):
            audio, sr = store.load(rec_id)
            t = measure_tone(audio, sr, onset, hz, cfg)
            for o in tones:
                if o.onset < t.onset < o.end and abs(1200 * np.log2(o.hz / t.hz)) <= EDIT_CENTS:
                    raise ValueError(
                        f"{o.hz:.0f} Hz from {o.onset:.2f} s still sounds at {t.onset:.2f} s: "
                        "correct that tone instead"
                    )
            edit.tone = PluckTone(
                **{k: round(float(getattr(t, k)), 4) for k in PluckTone.model_fields}
            )
    return store.set_pluck_edits(rec_id, [*edits, edit])
