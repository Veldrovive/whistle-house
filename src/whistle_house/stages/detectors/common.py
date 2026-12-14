"""Shared building blocks for whistle detectors."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from whistle_house.types import ContourPoint, FrequencyAxis, WhistleEvent


def semitones(a_hz: float, b_hz: float) -> float:
    return 12.0 * float(np.log2(max(a_hz, 1e-6) / max(b_hz, 1e-6)))


def refine_peak(values: np.ndarray, idx: int) -> float:
    """Parabolic interpolation of a spectral peak -> fractional bin index."""
    if idx <= 0 or idx >= len(values) - 1:
        return float(idx)
    a, b, c = values[idx - 1], values[idx], values[idx + 1]
    denom = a - 2 * b + c
    if denom == 0:
        return float(idx)
    return float(idx + 0.5 * (a - c) / denom)


def drop_harmonics(
    peaks: list[tuple[float, float]], tolerance_semitones: float = 0.5, max_harmonic: int = 5
) -> list[bool]:
    """Which spectral peaks of one frame are fundamentals (True) rather than harmonics (False).

    ``peaks`` is ``(hz, level)`` for every prominent peak in the frame. A peak is a harmonic
    when another peak sits at its frequency divided by 2..``max_harmonic`` (within the
    tolerance) and is at least as loud: a whistle's overtones are far weaker than its
    fundamental, so the quieter upper peak is the overtone. A louder upper peak is kept (it is
    a sound of its own, not an overtone of the quiet one below).
    """
    keep = []
    for hz, level in peaks:
        harmonic = any(
            lo_level >= level
            and any(
                abs(semitones(hz, k * lo_hz)) <= tolerance_semitones
                for k in range(2, max_harmonic + 1)
            )
            for lo_hz, lo_level in peaks
            if lo_hz < hz
        )
        keep.append(not harmonic)
    return keep


@dataclass
class _Track:
    points: list[ContourPoint] = field(default_factory=list)
    missed: int = 0

    @property
    def last_hz(self) -> float:
        return self.points[-1].hz


class ContourTracker:
    """Links per-frame pitch candidates into continuous contours (whistle notes).

    Each frame supplies a list of (hz, strength) candidates. Candidates are matched 1-to-1 to
    live tracks (closest pitch first, within ``max_jump_semitones``); unmatched candidates start
    new tracks; tracks unmatched for more than ``max_gap_frames`` end and become events if they
    lasted at least ``min_duration_s``.
    """

    def __init__(
        self,
        max_jump_semitones: float = 1.0,
        max_gap_frames: int = 3,
        min_duration_s: float = 0.08,
        min_points_active: int = 3,
        kind: str = "whistle",
    ):
        self.kind = kind  # stamped on the events this tracker produces
        self.max_jump = max_jump_semitones
        self.max_gap = max_gap_frames
        self.min_duration = min_duration_s
        self.min_points_active = min_points_active
        self.reset()

    def reset(self) -> None:
        self.tracks: list[_Track] = []

    def _finish(self, tr: _Track) -> WhistleEvent | None:
        if not tr.points or tr.points[-1].t - tr.points[0].t < self.min_duration:
            return None
        strengths = [p.strength for p in tr.points]
        return WhistleEvent(
            start=tr.points[0].t,
            end=tr.points[-1].t,
            contour=list(tr.points),
            confidence=float(np.mean(strengths)),
            kind=self.kind,
        )

    def step(self, t: float, candidates: list[tuple[float, float]]) -> list[WhistleEvent]:
        pairs = []
        for ci, (hz, _) in enumerate(candidates):
            for ti, tr in enumerate(self.tracks):
                d = abs(semitones(hz, tr.last_hz))
                if d <= self.max_jump:
                    pairs.append((d, ci, ti))
        pairs.sort()
        used_c, used_t = set(), set()
        for _, ci, ti in pairs:
            if ci in used_c or ti in used_t:
                continue
            used_c.add(ci)
            used_t.add(ti)
            hz, s = candidates[ci]
            self.tracks[ti].points.append(ContourPoint(t, hz, s))
            self.tracks[ti].missed = 0

        finished: list[WhistleEvent] = []
        alive: list[_Track] = []
        for ti, tr in enumerate(self.tracks):
            if ti not in used_t:
                tr.missed += 1
                if tr.missed > self.max_gap:
                    ev = self._finish(tr)
                    if ev:
                        finished.append(ev)
                    continue
            alive.append(tr)
        for ci, (hz, s) in enumerate(candidates):
            if ci not in used_c:
                alive.append(_Track([ContourPoint(t, hz, s)]))
        self.tracks = alive
        return finished

    def flush(self) -> list[WhistleEvent]:
        out = [ev for tr in self.tracks if (ev := self._finish(tr))]
        self.tracks = []
        return out

    def active(self) -> list[WhistleEvent]:
        return [
            WhistleEvent(tr.points[0].t, tr.points[-1].t, list(tr.points), kind=self.kind)
            for tr in self.tracks
            if len(tr.points) >= self.min_points_active
        ]


def salience_candidates(
    frame: np.ndarray, axis: FrequencyAxis, threshold: float, max_candidates: int
) -> list[tuple[float, float]]:
    """Local maxima of a per-bin salience frame above ``threshold`` -> (hz, value) list."""
    if frame.size < 3:
        return []
    interior = (frame[1:-1] > frame[:-2]) & (frame[1:-1] >= frame[2:]) & (frame[1:-1] >= threshold)
    idx = np.flatnonzero(interior) + 1
    idx = idx[np.argsort(frame[idx])[::-1][:max_candidates]]
    return [(axis.bin_to_hz(refine_peak(frame, int(i))), float(frame[i])) for i in idx]


# Kinds whose notes ring: several pitches at once, each note one pitch from its onset on
# (data/training.POLY_CLASSES are the classes trained that way).
RINGING_KINDS = ("pluck",)


class RingingTracker:
    """Notes that ring (kind ``pluck``): several at once, each at one pitch, each started
    by an onset.

    Per frame it takes the pitch candidates of the frame and the pitches at which a note
    starts in it (the model's onset output). A candidate continues the live note at its
    pitch (within ``same_semitones``); one at a free pitch starts a note, with
    ``needs_onset`` only when an onset was seen at that pitch in this frame or the
    ``onset_wait`` frames before. An onset at the pitch of a live note that has lasted
    ``refractory`` frames ends it and starts the next one: the same note plucked again.
    An event starts at its onset (also when its pitch only showed frames later) and ends
    when the pitch has been gone for more than ``max_gap_frames``; notes shorter than
    ``min_duration_s`` are dropped.

    An onset fires for a few frames in a row; that run is one onset, timed by its first
    frame. With a long ``onset_wait`` an onset can still be waiting when its pitch is
    plucked again: an onset at that pitch after a gap, once the waiting one is more than
    ``ONSET_RUN`` frames old, replaces it (the new pluck is timed from its own onset). With
    ``onset_wait`` <= ``ONSET_RUN`` no onset waits that long, so nothing changes there."""

    ONSET_RUN = 4  # frames; longer waits than this are where a waiting onset is replaced

    def __init__(
        self,
        same_semitones: float = 0.7,
        max_gap_frames: int = 3,
        min_duration_s: float = 0.08,
        needs_onset: bool = True,
        onset_wait: int = 4,
        refractory: int = 5,
        min_points_active: int = 3,
        kind: str = "pluck",
    ):
        self.kind = kind
        self.same = same_semitones
        self.max_gap = max_gap_frames
        self.min_duration = min_duration_s
        self.needs_onset = needs_onset
        self.onset_wait = onset_wait
        self.refractory = refractory
        self.min_points_active = min_points_active
        self.reset()

    def reset(self) -> None:
        self.tracks: list[_Track] = []
        self._age: list[int] = []  # frames since each track began
        # onsets not yet used: [hz, time, frames waited, frames since the onset last fired]
        self._pending: list[list] = []

    def _finish(self, tr: _Track) -> WhistleEvent | None:
        if tr.points[-1].t - tr.points[0].t < self.min_duration:
            return None
        return WhistleEvent(
            start=tr.points[0].t,
            end=tr.points[-1].t,
            contour=list(tr.points),
            confidence=float(np.mean([p.strength for p in tr.points])),
            kind=self.kind,
        )

    def step(
        self, t: float, candidates: list[tuple[float, float]], onsets: list[float]
    ) -> list[WhistleEvent]:
        finished: list[WhistleEvent] = []
        near = lambda a, b: abs(semitones(a, b)) <= self.same
        for hz in onsets:
            old = next((o for o in self._pending if near(hz, o[0])), None)
            if old is None:
                self._pending.append([hz, t, 0, 0])
            elif old[2] > self.ONSET_RUN and old[3] > 1:  # a new pluck while one still waits
                old[:] = [hz, t, 0, 0]
            else:  # one onset lasts a few frames
                old[3] = 0
        # the same note plucked again: an onset at the pitch of a note that is not new
        for i, tr in enumerate(self.tracks):
            hit = next((o for o in self._pending if o[2] == 0 and near(o[0], tr.last_hz)), None)
            if hit is not None and self._age[i] >= self.refractory:
                if ev := self._finish(tr):
                    finished.append(ev)
                self.tracks[i], self._age[i] = _Track([]), 0
            elif hit is not None:
                self._pending.remove(hit)  # still the onset this note began with
        used: set[int] = set()
        alive, ages = [], []
        for tr, age in zip(self.tracks, self._age, strict=True):
            ref = tr.last_hz if tr.points else None
            best = None
            for ci, (hz, _) in enumerate(candidates):
                if ci in used or ref is None or not near(hz, ref):
                    continue
                if best is None or abs(semitones(hz, ref)) < abs(
                    semitones(candidates[best][0], ref)
                ):
                    best = ci
            if ref is None:
                continue  # ended by a new pluck: its successor starts below
            if best is None:
                tr.missed += 1
                if tr.missed > self.max_gap:
                    if ev := self._finish(tr):
                        finished.append(ev)
                    continue
            else:
                used.add(best)
                tr.points.append(ContourPoint(t, *candidates[best]))
                tr.missed = 0
            alive.append(tr)
            ages.append(age + 1)
        for ci, (hz, strength) in enumerate(candidates):
            if ci in used:
                continue
            hit = next((o for o in self._pending if near(o[0], hz)), None)
            if hit is None and self.needs_onset:
                continue
            start = [ContourPoint(hit[1], hz, strength)] if hit is not None and hit[1] < t else []
            if hit is not None:
                self._pending.remove(hit)
            alive.append(_Track([*start, ContourPoint(t, hz, strength)]))
            ages.append(0)
        self.tracks, self._age = alive, ages
        for o in self._pending:
            o[2] += 1
            o[3] += 1
        self._pending = [o for o in self._pending if o[2] <= self.onset_wait]
        return finished

    def flush(self) -> list[WhistleEvent]:
        out = [ev for tr in self.tracks if (ev := self._finish(tr))]
        self.reset()
        return out

    def active(self) -> list[WhistleEvent]:
        return [
            WhistleEvent(tr.points[0].t, tr.points[-1].t, list(tr.points), kind=self.kind)
            for tr in self.tracks
            if len(tr.points) >= self.min_points_active
        ]
