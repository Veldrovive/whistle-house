"""Takes: one recording of many plucked notes in a row, cut into one clip per pluck.

Recording one clip per note is slow, so the owner records a **take**: an ordinary recording
with the instrument's label (`kalimba`, `pluck`) and the tag `take`, many plucks, each left
to ring out. The labeller (`pluck_labels`) runs over the whole take, with its hand
corrections; its notes and unsure tones are grouped into **plucks** (tones starting within
`group_s` of each other, as the labeller groups them), and each pluck gets a status:

* `cuttable`: nothing of an earlier pluck still rings `MIN_LEAD_S` before it, and before
  the next pluck it has ended or died away by `MIN_DECAY_DB` (training counts a note as
  sounding until it has died by 15 dB and ignores its tail, so the cut stays inside what
  training uses). The clip starts `LEAD_S` before the pluck (later if an earlier note
  rings until then), ends `TAIL_S` after it ends or `GUARD_S` before the next pluck, with
  a short fade in and a longer fade out when it still rings there.
  Why `LEAD_S` = 0.5 s: the labeller drops a tone that starts in the first 0.05 s of a
  clip ("already sounding") and its long window blurs a start by up to 0.09 s; the room it
  measures (10th percentile of each bin over time, then a median over 81 bins) needs a
  share of quiet frames, which the lead-in and the tail give even at the note's own bin.
  The owner's own single-note clips start their pluck 0.6-1 s in. The start is put on the
  labeller's frame grid of the take (256 samples), so the clip's frames are the take's.
* `overlaps`: an earlier note still rings, or the next pluck comes too soon. Stays in the
  take only. A soft pluck the labeller did not take for a note ("too weak for a note") also
  counts here, ringing into a clip or starting in it.
* `edge`: too close to the start or the end of the take.
* `unsure`: the pluck has a tone the labeller cannot settle (a second note or a tine ringing
  along); a hand correction on the take settles it.
* `weak`: a soft pluck the labeller left "too weak for a note" (a pluck of its own). Its
  tone is listed as a candidate; once confirmed by a hand correction (`note`) it is a pluck
  like any other. Never cut until then.
* `added`: a clip cut from it exists (a recording with `parent_id` = the take, whose span
  holds this pluck's onset).

A pluck with two or more certain notes is a chord: it is cut too (chords are test material;
training only takes clips with exactly one certain note).

`commit` cuts the chosen plucks into new recordings (same label, `parent_id`,
`parent_offset`, `created` = the take's time + the offset, the take's corrections that fall
inside, shifted, and as corrections with `by` = "take" what the decay cue settled in the
clip at commit: the take is where its labels were reviewed, so a later refit of the cue
cannot change a committed clip). **Invariant:** a clip is stored only if, labelled on its own (`label_clip`,
its corrections, the label's decay cue), it comes out as exactly the pluck it was cut for:
the same number of certain notes, each within `CHECK_CENTS` and `CHECK_ONSET_S` of the
take's, and no unsure tone. Otherwise it is skipped with the reason. The take itself is
never changed. The cut clips are labelled in worker processes and their labels go into the
cache.

`coverage`: the single-note clips of a label grouped by pitch (clusters found in the data,
`CLUSTER_CENTS` apart; no note table) and by loudness (`SNR_BANDS` of the note's level over
the room), as counts.

Labelling a take of minutes is slow on the Pi, so `TakeJobs` runs it in the background
(itself in a worker process) and answers `working` until the labels are cached.
"""

from __future__ import annotations

import io
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import soundfile as sf

from whistle_house.data import pluck_labels as pl
from whistle_house.data.pluck_labels import ClipLabels, PluckLabelConfig, Tone
from whistle_house.data.store import PluckEdit, PluckTone, Recording, RecordingStore

LEAD_S = 0.5  # room before the pluck in a cut clip (see the module docstring)
MIN_LEAD_S = 0.3  # ... at least this, or the pluck is not cut
GUARD_S = 0.05  # a clip ends this long before the next pluck
TAIL_S = 0.5  # ... or this long after the pluck has rung out
FADE_IN_S = 0.01
FADE_OUT_S = 0.15  # when the pluck still rings at the end of the clip
MIN_DECAY_DB = 20.0  # a note still ringing at the cut has died away by at least this
CHECK_CENTS = 5.0  # a cut clip's note must be within this of the take's ...
CHECK_ONSET_S = 0.02  # ... and start within this of it
SNR_BANDS = (38.0, 50.0)  # dB over the room: soft < 38 <= medium < 50 <= loud
BAND_NAMES = ("soft", "medium", "loud")
CLUSTER_CENTS = 40.0  # single-note pitches further apart than this are different notes

_commit_lock = threading.Lock()


class NotReady(RuntimeError):
    """The take (or a clip its label needs) is not labelled yet."""


class NotATake(ValueError):
    pass


@dataclass
class Pluck:
    index: int
    onset: float
    end: float  # when its last note or unsure tone has rung out
    notes: list[Tone]
    unsure: list[Tone]
    weak: list[Tone] = field(default_factory=list)  # a soft pluck: candidate, not a note
    status: str = "cuttable"  # cuttable | overlaps | edge | unsure | weak | added
    reason: str = ""
    cut_start: float = 0.0
    cut_stop: float = 0.0
    child_id: str | None = None

    def to_json(self) -> dict:
        def tone(t: Tone, weak: bool = False) -> dict:
            d = {"hz": round(t.hz, 2), "snr": round(t.snr, 1), "by_hand": t.by_hand}
            return d | {"weak": weak}

        return {
            "index": self.index,
            "onset": round(self.onset, 4),
            "end": round(self.end, 4),
            "notes": [tone(t) for t in self.notes] + [tone(t, True) for t in self.weak],
            "unsure": [tone(t) for t in self.unsure],
            "status": self.status,
            "reason": self.reason,
            "cut_start": round(self.cut_start, 4),
            "cut_stop": round(self.cut_stop, 4),
            "child_id": self.child_id,
        }


def _children(store: RecordingStore, take_id: str) -> list[Recording]:
    return [r for r in store.list() if r.parent_id == take_id]


def _on_grid(t: float, not_before: float) -> float:
    """A clip starts on the labeller's frame grid of the take (a multiple of its hop): cut
    anywhere else, the same pluck was labelled up to 24 ms off, and once its fundamental
    was lost (both on the real take of check 3). Earlier, unless that is before
    `not_before`."""
    k = np.floor(t * pl.SR / pl.HOP)
    if k * pl.HOP / pl.SR < not_before:
        k += 1
    return float(k * pl.HOP / pl.SR)


def find_plucks(
    labels: ClipLabels,
    duration: float,
    children: list[Recording] | None = None,
    cfg: PluckLabelConfig | None = None,
) -> list[Pluck]:
    """The plucks of a take (labels with corrections and the decay cue applied), each
    with its status, reason and the span a clip of it would have."""
    cfg = cfg or PluckLabelConfig()
    # a soft pluck the labeller did not take for a note (a pluck of its own, "too weak"):
    # listed as a `weak` pluck for the owner to confirm, and it rings into other clips
    soft = [t for t in labels.rest if t.why == "too weak for a note" and t.rel == 0.0]
    tones = sorted(
        [(t, "notes") for t in labels.notes]
        + [(t, "unsure") for t in labels.unsure]
        + [(t, "weak") for t in soft],
        key=lambda x: x[0].onset,
    )
    groups: list[list[tuple[Tone, str]]] = []
    for t, kind in tones:
        if groups and t.onset - groups[-1][0][0].onset <= cfg.group_s:
            groups[-1].append((t, kind))
        else:
            groups.append([(t, kind)])
    plucks = [
        Pluck(
            i,
            min(t.onset for t, _ in g),
            max(t.end for t, _ in g),
            *([t for t, k in g if k == kind] for kind in ("notes", "unsure", "weak")),
        )
        for i, g in enumerate(groups)
    ]
    for p in plucks:
        earlier = [t for q in plucks[: p.index] for t in q.notes + q.unsure + q.weak]
        later = [q.onset for q in plucks[p.index + 1 :]]
        nxt = min(later) if later else None
        prev_end = max((t.end for t in earlier), default=0.0)
        p.cut_start = _on_grid(max(0.0, p.onset - LEAD_S, prev_end), prev_end)
        p.cut_stop = min(duration, p.end + TAIL_S, nxt - GUARD_S if nxt is not None else np.inf)
        child = next(
            (
                r
                for r in children or []
                if r.parent_offset is not None
                and r.parent_offset + 0.1 < p.onset < r.parent_offset + r.duration
            ),
            None,
        )
        ringing = [t for t in earlier if t.end > p.onset - MIN_LEAD_S]
        weak = [
            (t, t.rate * (p.cut_stop - t.onset))
            for t in p.notes + p.unsure + p.weak
            if t.end > p.cut_stop and t.rate * (p.cut_stop - t.onset) < MIN_DECAY_DB
        ]
        if child is not None:
            p.status, p.child_id, p.reason = "added", child.id, f"cut as {child.id}"
        elif ringing:
            t = max(ringing, key=lambda t: t.end)
            p.status = "overlaps"
            p.reason = f"{t.hz:.0f} Hz from {t.onset:.2f} s still rings until {t.end:.2f} s"
        elif p.onset - p.cut_start < MIN_LEAD_S:
            p.status = "edge"
            p.reason = f"only {p.onset - p.cut_start:.2f} s of the take before it"
        elif weak and nxt is None:
            t, db = weak[0]
            p.status = "edge"
            p.reason = f"the take ends when {t.hz:.0f} Hz has died away by only {db:.0f} dB"
        elif weak:
            t, db = weak[0]
            p.status = "overlaps"
            p.reason = f"the next pluck ({nxt:.2f} s) comes when {t.hz:.0f} Hz has died away by only {db:.0f} dB"
        elif p.unsure or not (p.notes or p.weak):
            p.status = "unsure"
            p.reason = "unsure: " + ", ".join(f"{t.hz:.0f} Hz" for t in p.unsure)
            p.reason += " (a second note or a tone ringing along: correct it by hand)"
        elif len(p.notes) > 1:
            p.reason = f"a chord of {len(p.notes)} notes"
        if p.weak and not p.notes and p.status != "added":
            # what it is once confirmed (the status above) goes in the reason
            t = max(p.weak, key=lambda t: t.snr)
            owned = any(
                o.why.startswith("overtone")
                and abs(o.onset - t.onset) <= cfg.group_s
                and 5.0 <= o.hz / t.hz <= 7.3
                for o in labels.rest
            )
            need = cfg.owned_snr if owned else cfg.note_snr
            then = "" if p.status == "cuttable" else f"; once confirmed: {p.status}, {p.reason}"
            p.status = "weak"
            p.reason = (
                f"too weak for a note ({t.snr:.1f} dB over the room, {need:.0f} needed): "
                f"mark it a note if it is one{then}"
            )
    return plucks


def cut(audio: np.ndarray, sr: int, p: Pluck) -> np.ndarray:
    """The clip of a pluck: its span of the take, faded in and out."""
    a, b = round(p.cut_start * sr), round(p.cut_stop * sr)
    seg = np.asarray(audio[a:b], np.float64).copy()
    k_in = min(len(seg), round(FADE_IN_S * sr))
    rings = any(t.end > p.cut_stop - 0.05 for t in p.notes + p.unsure)
    k_out = min(len(seg) - k_in, round((FADE_OUT_S if rings else FADE_IN_S) * sr))
    seg[:k_in] *= 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, k_in))
    if k_out > 0:
        seg[len(seg) - k_out :] *= 0.5 + 0.5 * np.cos(np.linspace(0, np.pi, k_out))
    return seg.astype(np.float32)


def carried_edits(edits: list[PluckEdit], start: float, stop: float) -> list[PluckEdit]:
    """The take's corrections that fall inside a clip [start, stop), in the clip's time."""
    out = []
    for e in edits:
        if not start <= e.onset < stop:
            continue
        tone = None
        if e.tone is not None:
            tone = PluckTone(
                **(
                    e.tone.model_dump()
                    | {"onset": e.tone.onset - start, "end": min(e.tone.end, stop) - start}
                )
            )
        out.append(PluckEdit(verdict=e.verdict, onset=e.onset - start, hz=e.hz, tone=tone))
    return out


def check(labels: ClipLabels, p: Pluck) -> str:
    """'' if a cut clip's own labels are exactly the pluck (in the clip's time), else why not."""
    if labels.unsure:
        return "the clip has unsure tones on its own: " + ", ".join(
            f"{t.hz:.0f} Hz" for t in labels.unsure
        )
    if len(labels.notes) != len(p.notes):
        found = ", ".join(f"{t.hz:.1f} Hz" for t in labels.notes) or "none"
        return f"the clip labels as {len(labels.notes)} notes ({found}), not {len(p.notes)}"
    for want in p.notes:
        on = want.onset - p.cut_start
        if not any(
            abs(1200 * np.log2(t.hz / want.hz)) <= CHECK_CENTS
            and abs(t.onset - on) <= CHECK_ONSET_S
            for t in labels.notes
        ):
            got = ", ".join(f"{t.hz:.1f} Hz at {t.onset:.3f} s" for t in labels.notes)
            return f"{want.hz:.1f} Hz at {on:.3f} s is not in the clip's labels ({got})"
    return ""


def settled_by_take(own: ClipLabels, settled: ClipLabels) -> list[PluckEdit]:
    """The tones the decay cue settled in a clip at commit, as `by: "take"` corrections,
    so that a later refit of the cue (more clips of the label) cannot unsettle them."""
    out = []
    for u in own.unsure:
        for verdict, group in (("note", settled.notes), ("rest", settled.rest)):
            if any(t.onset == u.onset and t.hz == u.hz for t in group):
                out.append(PluckEdit(verdict=verdict, onset=u.onset, hz=u.hz, by="take"))
    return out


def _pcm16(seg: np.ndarray, sr: int) -> np.ndarray:
    """The clip as it reads back from the 16-bit file it is stored as."""
    buf = io.BytesIO()
    sf.write(buf, seg, sr, format="WAV", subtype="PCM_16")
    buf.seek(0)
    return sf.read(buf, dtype="float32")[0]


def _label_seg(args: tuple[np.ndarray, int, PluckLabelConfig]) -> dict:
    seg, sr, cfg = args
    return pl.label_clip(seg, sr, cfg).to_json()


def _created(take: Recording, offset: float) -> str:
    try:
        t = datetime.fromisoformat(take.created) + timedelta(seconds=offset)
        return t.isoformat(timespec="seconds")
    except ValueError:
        return take.created


def _take(store: RecordingStore, take_id: str) -> Recording:
    take = store.get(take_id)
    if take.label not in pl.PLUCK_LABELS or not pl.is_take(take):
        raise NotATake(
            f"{take_id} is not a take: a recording labelled {' or '.join(pl.PLUCK_LABELS)} "
            f"with the tag '{pl.TAKE_TAG}'"
        )
    return take


def take_plucks(
    store: RecordingStore, cache_dir: Path, take_id: str, cfg: PluckLabelConfig | None = None
) -> tuple[Recording, pl.RecordingLabels, list[Pluck]]:
    """The take, the labels of it and of its label's clips, and its plucks. Raises
    NotReady unless everything is labelled already (labelling a take takes minutes)."""
    take = _take(store, take_id)
    if pl.missing_labels(store, cache_dir, [take_id], cfg):
        raise NotReady(f"the take {take_id} is not labelled yet")
    clips = [r.id for r in store.list(label=take.label) if not pl.is_take(r)]
    res = pl.label_recordings(store, cache_dir, [take_id, *clips], cfg)
    plucks = find_plucks(res.clips[take_id], take.duration, _children(store, take_id), cfg)
    return take, res, plucks


def commit(
    store: RecordingStore,
    cache_dir: Path,
    take_id: str,
    indices: list[int] | None = None,
    notes: str = "",
    cfg: PluckLabelConfig | None = None,
    workers: int = 0,
) -> dict:
    """Cut the chosen plucks (default: every cuttable one) into new recordings. Returns
    {"added": [Recording], "skipped": [{"index", "reason"}]}."""
    cfg = cfg or PluckLabelConfig()
    with _commit_lock:  # two commits at once would cut the same plucks twice
        take, res, plucks = take_plucks(store, cache_dir, take_id, cfg)
        if indices is None:
            indices = [p.index for p in plucks if p.status == "cuttable"]
        skipped, todo = [], []
        audio, sr = store.load(take_id)
        for i in dict.fromkeys(indices):
            if not 0 <= i < len(plucks):
                skipped.append({"index": i, "reason": "no such pluck"})
            elif plucks[i].status != "cuttable":
                skipped.append({"index": i, "reason": f"{plucks[i].status}: {plucks[i].reason}"})
            else:
                todo.append((plucks[i], _pcm16(cut(audio, sr, plucks[i]), sr)))
        jobs = [(seg, sr, cfg) for _, seg in todo]
        if workers > 0 and len(jobs) > 1:
            with pl._pool(min(workers, len(jobs))) as pool:
                raws = list(pool.map(_label_seg, jobs))
        else:
            raws = [_label_seg(j) for j in jobs]
        decay = res.decay.get(take.label)
        added, cache = [], {}
        for (p, seg), raw in zip(todo, raws, strict=True):
            edits = carried_edits(take.pluck_edits, p.cut_start, p.cut_stop)
            own, _ = pl.apply_edits(ClipLabels.from_json(raw), edits)
            settled = pl.apply_decay(own, decay, cfg)
            why = check(settled, p)
            if why:
                skipped.append({"index": p.index, "reason": why})
                continue
            edits += settled_by_take(own, settled)
            rec = store.add(
                seg,
                sr,
                label=take.label,
                created=_created(take, p.cut_start),
                source=take.source,
                device=take.device,
                notes=notes,
                pluck_edits=edits,
                parent_id=take.id,
                parent_offset=round(p.cut_start, 4),
            )
            added.append(rec)
            cache[rec.id] = raw
        if cache:
            with pl._lock:
                pl.PluckLabelCache(cache_dir, cfg).save(cache)
    return {"added": added, "skipped": sorted(skipped, key=lambda s: s["index"])}


# --------------------------------------------------------------------------- coverage


def band(snr: float) -> str:
    return BAND_NAMES[int(np.searchsorted(SNR_BANDS, snr, side="right"))]


def _coverage(tones: list[Tone]) -> list[dict]:
    """Single-note pitches clustered (a gap of more than `CLUSTER_CENTS` starts a new one),
    with counts per loudness band."""
    out: list[dict] = []
    members: list[list[Tone]] = []
    for t in sorted(tones, key=lambda t: t.hz):
        if members and 1200 * np.log2(t.hz / members[-1][-1].hz) <= CLUSTER_CENTS:
            members[-1].append(t)
        else:
            members.append([t])
    for m in members:
        row = {"hz": round(float(np.median([t.hz for t in m])), 1), "count": len(m)}
        row |= {b: sum(band(t.snr) == b for t in m) for b in BAND_NAMES}
        out.append(row)
    return out


def single_notes(res: pl.RecordingLabels, ids: list[str]) -> list[Tone]:
    """The note of each clip with exactly one certain note and no unsure tone (the rule
    training uses)."""
    return [c.notes[0] for i in ids if len((c := res.clips[i]).notes) == 1 and not c.unsure]


def coverage_json(label: str, tones: list[Tone]) -> dict:
    lo, hi = SNR_BANDS
    return {
        "label": label,
        "clips": len(tones),
        "bands": {"soft": [None, lo], "medium": [lo, hi], "loud": [hi, None]},
        "cluster_cents": CLUSTER_CENTS,
        "pitches": _coverage(tones),
    }


def coverage(
    store: RecordingStore,
    cache_dir: Path,
    label: str,
    cfg: PluckLabelConfig | None = None,
    workers: int = 0,
) -> dict:
    """What the single-note clips of a label cover, by pitch and loudness."""
    ids = [r.id for r in store.list(label=label) if not pl.is_take(r)]
    res = pl.label_recordings(store, cache_dir, ids, cfg, workers) if ids else None
    return coverage_json(label, single_notes(res, ids) if res else [])


def take_view(
    store: RecordingStore, cache_dir: Path, take_id: str, cfg: PluckLabelConfig | None = None
) -> dict:
    """Everything the manager shows of a take (labels must be cached: see `TakeJobs`)."""
    cfg = cfg or PluckLabelConfig()
    take, res, plucks = take_plucks(store, cache_dir, take_id, cfg)
    clips = [r.id for r in store.list(label=take.label) if not pl.is_take(r)]
    have = single_notes(res, clips)
    new = [p.notes[0] for p in plucks if p.status == "cuttable" and len(p.notes) == 1]
    counts = {s: 0 for s in ("cuttable", "overlaps", "edge", "unsure", "weak", "added")}
    for p in plucks:
        counts[p.status] += 1
    decay = res.decay.get(take.label)
    return {
        "state": "ready",
        "id": take_id,
        "label": take.label,
        "duration": take.duration,
        **res.clips[take_id].to_json(),
        "edits": edits_json(take, res.edits.get(take_id, [])),
        "decay": None if decay is None else {"c": decay[0], "a": decay[1]},
        "plucks": [p.to_json() for p in plucks],
        "counts": counts,
        "coverage": coverage_json(take.label, have),
        "coverage_with_take": coverage_json(take.label, have + new),
    }


def edits_json(rec: Recording, effects: list[str]) -> list[dict]:
    return [
        e.model_dump(mode="json") | {"effect": eff}
        for e, eff in zip(rec.pluck_edits, effects, strict=False)
    ]


@dataclass
class TakeJobs:
    """Labels takes in the background, one at a time (the labelling itself runs in a
    worker process), so a request never waits minutes for one."""

    workers: int = 1
    _jobs: dict[str, tuple[Future, float]] = field(default_factory=dict)
    _pool: ThreadPoolExecutor = field(default_factory=lambda: ThreadPoolExecutor(1))
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def view(
        self,
        store: RecordingStore,
        cache_dir: Path,
        take_id: str,
        cfg: PluckLabelConfig | None = None,
    ) -> dict:
        """`take_view` when the labels are there, else {"state": "working", "seconds"}
        (a labelling job is started if none runs), or once {"state": "error", "error"}
        when the last job failed (asking again retries)."""
        _take(store, take_id)
        with self._lock:
            job = self._jobs.get(take_id)
            if job is not None and not job[0].done():
                return self._working(take_id, job[1])
            if job is not None:
                del self._jobs[take_id]
                if (err := job[0].exception()) is not None:
                    return {"state": "error", "id": take_id, "error": str(err)}
            if pl.missing_labels(store, cache_dir, [take_id], cfg):
                fut = self._pool.submit(
                    pl.label_recordings, store, cache_dir, [take_id], cfg, self.workers
                )
                self._jobs[take_id] = (fut, time.monotonic())
                return self._working(take_id, self._jobs[take_id][1])
        return take_view(store, cache_dir, take_id, cfg)

    @staticmethod
    def _working(take_id: str, since: float) -> dict:
        return {"state": "working", "id": take_id, "seconds": round(time.monotonic() - since, 1)}

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
