"""Match written tunes against notes that ring: a plucked string, a kalimba tine, a chime.

A whistled or hummed note lasts as long as it is written and slides into the next, so
``score_align`` aligns the score to the pitch curve. A plucked or struck note is different in
every way that matters there: it is one pitch from start to finish, it rings on while the
next one is played (so notes overlap), several can start together (a chord), and how long
each rings says nothing about the tune. So here only the **starts** count:

1. **Onsets.** Every note event is one onset: its start time and its pitch (the median of
   the first ``PITCH_WINDOW_S`` of its contour, so a note still ringing has the pitch it
   will have when it has ended).
2. **Chords.** Onsets that start within ``chord_window_s`` of the first of them are one group
   (a strummed chord is not quite simultaneous).
3. **Match.** The last N groups are compared with the N written notes, one to one (no
   missing or extra notes). Pitch: every written pitch of a note must be among the group's
   pitches, at the tune's key; each pitch the group sounds beyond the written ones costs
   ``extra_pitch_cost``. Timing: the time from each onset to the next against the written
   beats, at a tempo fitted to the performance. The last note has no timing.
4. **Key** is free unless the score asks for its exact pitch, as in ``score_align``.

These are the functions; ``ScoreAlignRecognizer`` holds the streaming state and decides when
a match has had its quiet (see its ``onset_kinds``).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from whistle_house.types import WhistleEvent

PITCH_WINDOW_S = 0.25  # an onset's pitch is taken from this much of the start of its note


def _hz_to_midi(hz: float) -> float:
    return float(69.0 + 12.0 * np.log2(max(hz, 1e-6) / 440.0))


@dataclass
class Onset:
    """One note that started: when, at what pitch (MIDI scale), and the event it came from."""

    t: float
    pitch: float
    event: WhistleEvent

    @staticmethod
    def of(event: WhistleEvent) -> Onset:
        early = [p.hz for p in event.contour if p.t <= event.start + PITCH_WINDOW_S]
        return Onset(event.start, _hz_to_midi(float(np.median(early))), event)


@dataclass
class Group:
    """Onsets that started together: a single note or a chord."""

    t: float  # start of the first of them
    onsets: list[Onset] = field(default_factory=list)

    @property
    def pitches(self) -> list[float]:
        return sorted(o.pitch for o in self.onsets)


def group_onsets(onsets: list[Onset], window_s: float) -> list[Group]:
    """Onsets in time order -> groups; an onset joins a group within ``window_s`` of its
    first onset."""
    groups: list[Group] = []
    for o in sorted(onsets, key=lambda o: (o.t, o.pitch)):
        if groups and o.t - groups[-1].t <= window_s:
            groups[-1].onsets.append(o)
        else:
            groups.append(Group(o.t, [o]))
    return groups


@dataclass
class OnsetMatch:
    cost: float  # mean cost per written note
    score: float  # exp(-cost)
    key: float  # semitones: performed - written
    seconds_per_beat: float
    start: float  # first onset
    end: float  # last onset
    first_s: float  # written length of the first and of the last note at this tempo: how
    last_s: float  # long a note before the tune, and the tune's last note, are taken to last
    extra: int  # sounded pitches that are not in the score
    # per written note: (onset time, [(written pitch, the onset that sounded it), ...])
    notes: list[tuple[float, list[tuple[float, Onset]]]] = field(default_factory=list)


def _pair(
    written: tuple[float, ...], group: Group, key: float, tolerance: float, cap: float, on: float
) -> tuple[float, list[Onset]] | None:
    """Cheapest way to find every written pitch among the group's onsets at ``key``:
    (mean pitch cost, the onset chosen for each written pitch). None when one is missing
    (more than ``on`` semitones from every candidate)."""
    sounded = sorted(group.onsets, key=lambda o: o.pitch)
    if len(sounded) < len(written):
        return None
    best: tuple[float, list[Onset]] | None = None
    # both are ascending and a key change keeps the order, so only ordered choices matter
    for chosen in itertools.combinations(sounded, len(written)):
        devs = [abs(o.pitch - (w + key)) for o, w in zip(chosen, written, strict=True)]
        if max(devs) > on:
            continue
        cost = float(np.mean([min(0.5 * (d / tolerance) ** 2, cap) for d in devs]))
        if best is None or cost < best[0]:
            best = (cost, list(chosen))
    return best


def match_onsets(
    chords: tuple[tuple[float, ...], ...],
    beats: tuple[float, ...],
    written_spb: float,
    groups: list[Group],
    *,
    keys: np.ndarray | None,
    key_limit: float | None,
    pitch_tolerance: float,
    on_pitch: float,
    off_pitch_cost: float,
    timing_tolerance: float,
    length_ratio_limit: float,
    min_tempo_ratio: float,
    max_tempo_ratio: float,
    extra_pitch_cost: float,
) -> OnsetMatch | None:
    """Compare ``groups`` (exactly one per written note) with the score. ``chords`` are the
    written pitches of each note, ascending; ``beats`` the written time from each note's
    start to the next one's. ``keys``: the keys to try (None = any: taken from the first
    group); ``key_limit``: an exact-pitch score's hard limit on the measured key."""
    n = len(chords)
    if len(groups) != n or n == 0:
        return None

    # timing: onset to onset against the written beats, at the tempo that fits best
    spb = written_spb
    timing = 0.0
    gaps = np.diff([g.t for g in groups])
    if n > 1:
        fast, slow = written_spb / max_tempo_ratio, written_spb / min_tempo_ratio
        logs = np.log(np.maximum(gaps, 1e-3) / np.array(beats[:-1]))
        spb = float(np.clip(np.exp(np.mean(logs)), fast, slow))
        ratio = logs - np.log(spb)
        if np.any(np.abs(ratio) > np.log(length_ratio_limit)):
            return None
        timing = float(np.sum(0.5 * np.square(ratio / timing_tolerance)))

    def pitch_cost(key: float) -> tuple[float, list[list[Onset]]] | None:
        total, chosen = 0.0, []
        for written, group in zip(chords, groups, strict=True):
            pair = _pair(written, group, key, pitch_tolerance, off_pitch_cost, on_pitch)
            if pair is None:
                return None
            total += pair[0] + extra_pitch_cost * (len(group.onsets) - len(written))
            chosen.append(pair[1])
        return total, chosen

    if keys is None:  # any key: one of the first group's pitches is the first written one
        keys = np.array([o.pitch - w for o in groups[0].onsets for w in chords[0]])
    best: tuple[float, float, list[list[Onset]]] | None = None
    for key in keys:
        found = pitch_cost(float(key))
        if found is not None and (best is None or found[0] < best[0]):
            best = (found[0], float(key), found[1])
    if best is None:
        return None
    # refit the key to the pitches that were chosen (their median offset) and keep the better
    devs = [
        o.pitch - w
        for written, chosen in zip(chords, best[2], strict=True)
        for w, o in zip(written, chosen, strict=True)
    ]
    measured = float(np.median(devs))
    if key_limit is not None and abs(measured) > key_limit + 1e-6:
        return None
    refit = pitch_cost(measured)
    if refit is not None and refit[0] <= best[0]:
        best = (refit[0], measured, refit[1])

    pitch_total, key, chosen = best
    cost = (pitch_total + timing) / n
    return OnsetMatch(
        cost=cost,
        score=float(np.exp(-cost)),
        key=key,
        seconds_per_beat=spb,
        start=groups[0].t,
        end=groups[-1].t,
        first_s=beats[0] * spb,
        last_s=beats[-1] * spb,
        extra=sum(len(g.onsets) - len(w) for g, w in zip(groups, chords, strict=True)),
        notes=[
            (g.t, list(zip(written, picked, strict=True)))
            for g, written, picked in zip(groups, chords, chosen, strict=True)
        ],
    )
