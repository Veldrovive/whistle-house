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
4. Loudest first, each tone either starts with a louder note or is a pluck of its own.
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

Labels per clip are cached in `data/cache/labels/pluck-<config>.json` before the decay cue,
which depends on the other clips and is cheap. Needs only numpy / scipy, so it runs on the
Pi.
"""

from __future__ import annotations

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
from whistle_house.data.store import Recording, RecordingStore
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


def _spectrum(x: np.ndarray):
    f, t, z = stft(x, SR, window="hann", nperseg=NFFT, noverlap=NFFT - HOP, boundary="zeros")
    keep = f <= ANALYSIS_FMAX + 500
    f, z = f[keep], z[keep]
    db = 20 * np.log10(np.abs(z) + 1e-12)
    floor = median_filter(np.percentile(db, 10, axis=1), size=81, mode="nearest")
    local = np.maximum(percentile_filter(db, 25, size=(81, 1), mode="nearest"), floor[:, None])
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
    for tr in sorted(tracks, key=lambda tr: tr.frames[0]):
        hz = np.median(tr.hz[8:] if len(tr.hz) > 16 else tr.hz)
        best = None
        for o in out:
            if not 0 < tr.frames[0] - o.frames[-1] <= _frames(gap_s):
                continue
            near = abs(1200 * np.log2(hz / np.median(o.hz[-8:]))) < cents
            if near and (best is None or len(o.hz) > len(best.hz)):
                best = o
        if best is None:
            out.append(tr.cut(0, len(tr.frames)))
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
    f2, t2, z2 = stft(x, SR, window="hann", nperseg=1024, noverlap=1024 - 128, boundary="zeros")
    p2 = np.abs(z2) ** 2
    tt = t2[2:-2]

    def rise_of(hz: float) -> np.ndarray:
        b = int(np.floor(hz / f2[1]))
        e = 10 * np.log10(p2[b : b + 2].sum(0) + 1e-14)
        return e[4:] - e[:-4]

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
        score = np.median([rise_of(n.hz) for n in use], axis=0)
        w = (tt >= t0 - 0.045) & (tt <= t0 + 0.045)
        need = 6.0 if high or len(use) > 2 else 12.0
        t1 = float(tt[w][np.argmax(score[w])]) if w.any() and score[w].max() >= need else None
        for n in parts:
            if t1 is not None:
                n.onset = t1
            elif n not in g:
                n.onset = g[0].onset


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
    for n in ok:
        for m in cands:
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


# --------------------------------------------------------------------------- recordings


def _label_job(args: tuple[str, str, PluckLabelConfig]) -> tuple[str, dict]:
    rec_id, path, cfg = args
    audio, sr = sf.read(path, dtype="float32", always_2d=False)
    return rec_id, label_clip(to_mono_float(audio), sr, cfg).to_json()


class PluckLabelCache:
    """Labels per recording id as `label_clip` gives them, one json per config."""

    def __init__(self, directory: Path, cfg: PluckLabelConfig | None = None):
        self.cfg = cfg or PluckLabelConfig()
        self.path = directory / f"pluck-{self.cfg.key()}.json"
        self.labels: dict[str, dict] = {}
        if self.path.exists():
            self.labels = json.loads(self.path.read_text())

    def ensure(self, items: list[tuple[str, str]], workers: int = 0) -> dict[str, ClipLabels]:
        """Labels for (recording id, audio path) items, computing those not yet cached;
        in `workers` processes when > 0 (the server: keeps its own threads free)."""
        todo = [(i, p, self.cfg) for i, p in items if i not in self.labels]
        if todo:
            log.info("labelling the notes of %d clips -> %s", len(todo), self.path.name)
            if workers > 0:
                from whistle_house.data.training import _mp_context

                with ProcessPoolExecutor(
                    min(workers, len(todo)),
                    mp_context=_mp_context(),
                    initializer=limit_worker_threads,
                ) as pool:
                    self.labels.update(pool.map(_label_job, todo))
            else:
                self.labels.update(map(_label_job, todo))
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp.json")
            tmp.write_text(json.dumps(self.labels))
            tmp.replace(self.path)
        return {i: ClipLabels.from_json(self.labels[i]) for i, _ in items}


@dataclass
class RecordingLabels:
    clips: dict[str, ClipLabels]  # per recording id, the decay cue applied where there is one
    decay: dict[str, tuple[float, float] | None]  # per recording label: the usual decay
    decay_notes: dict[str, int]  # ... and how many notes it was looked for in


def label_recordings(
    store: RecordingStore,
    cache_dir: Path,
    rec_ids: list[str] | None = None,
    cfg: PluckLabelConfig | None = None,
    workers: int = 0,
) -> RecordingLabels:
    """Note labels of the given recordings (default: all with a label in `PLUCK_LABELS`).

    The recordings of one label are taken to be one instrument: the usual decay is fitted
    over the certain notes of all of them, so asking for one clip labels (once, cached) every
    clip with its label. A recording with any other label is labelled on its own, by
    loudness only."""
    cfg = cfg or PluckLabelConfig()
    recs = store.list()
    wanted = [r for r in recs if (r.id in rec_ids if rec_ids else r.label in PLUCK_LABELS)]
    groups: dict[str, list[Recording]] = {}
    for r in recs:
        if r.label in PLUCK_LABELS and any(w.label == r.label for w in wanted):
            groups.setdefault(r.label, []).append(r)
    need = {r.id: r for g in groups.values() for r in g} | {r.id: r for r in wanted}
    with _lock:
        raw = PluckLabelCache(cache_dir, cfg).ensure(
            [(i, str(store.audio_path(i))) for i in need], workers=workers
        )
    out = RecordingLabels({}, {}, {})
    for label, group in groups.items():
        notes = [n for r in group for n in raw[r.id].notes]
        out.decay[label] = fit_decay(notes, cfg)
        out.decay_notes[label] = len(notes)
    for r in wanted:
        out.clips[r.id] = apply_decay(raw[r.id], out.decay.get(r.label), cfg)
    return out
