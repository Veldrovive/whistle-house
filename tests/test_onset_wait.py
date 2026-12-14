"""`onset_wait`: how long an onset of a kind whose notes ring waits for its pitch.

A soft pluck's presence output reaches its threshold 100-250 ms after the model's onset, so
its pitch only becomes a candidate many frames after the onset (notebook 2026-12-07-low-c).
RingingTracker unit tests, and the `learned` detector streaming with a long wait."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from whistle_house.pipeline import Pipeline, PipelineSpec, StageSpec
from whistle_house.stages.detectors import learned
from whistle_house.stages.detectors.common import RingingTracker

DT = 0.01


def feed(tracker, frames):
    """frames: per frame (pitches sounding, pitches starting) -> events, in order."""
    events = []
    for i, (cands, onsets) in enumerate(frames):
        events += tracker.step(DT * i, [(hz, 0.9) for hz in cands], list(onsets))
    return sorted(events + tracker.flush(), key=lambda e: (e.start, e.median_hz()))


def key(evs):
    return [(round(e.start, 2), round(e.end, 2), round(e.median_hz())) for e in evs]


def late(n, onset_frames=(0, 1, 2), length=40, hz=300.0):
    """An onset over `onset_frames`, its pitch a candidate from frame n on."""
    return [((hz,) if i >= n else (), (hz,) if i in onset_frames else ()) for i in range(length)]


@pytest.mark.parametrize("n", [3, 4, 5, 12, 25, 26])
@pytest.mark.parametrize("wait", [4, 25])
def test_late_candidate_found_within_the_wait_and_starts_at_the_onset(n, wait):
    evs = feed(RingingTracker(onset_wait=wait), late(n))
    if n <= wait:
        assert key(evs) == [(0.0, 0.39, 300)]  # timed from the onset, not from frame n
    else:
        assert evs == []


def test_an_onset_with_no_pitch_expires_and_onsets_do_not_pile_up():
    tr = RingingTracker(onset_wait=25)
    frames = [((), (300.0,) if i % 7 == 0 else ()) for i in range(200)]
    for i, (c, o) in enumerate(frames):
        tr.step(DT * i, [], list(o))
        assert len(tr._pending) <= 1
    for i in range(200, 227):
        tr.step(DT * i, [], [])
    assert tr._pending == []
    # and a pitch after it is no note
    assert (
        feed(
            RingingTracker(onset_wait=25),
            [((), (300.0,))] + [((), ())] * 26 + [((300.0,), ())] * 10,
        )
        == []
    )


def test_an_onset_starts_one_note_at_its_own_pitch():
    # a candidate at another pitch arrives first: it does not take the 300 Hz onset
    frames = [
        (
            ((400.0,) if 2 <= i < 30 else ()) + ((300.0,) if i >= 10 else ()),
            (300.0,) if i == 0 else (),
        )
        for i in range(40)
    ]
    assert key(feed(RingingTracker(onset_wait=25), frames)) == [(0.0, 0.39, 300)]
    # the note's pitch goes away and comes back without an onset: no second note
    gone = [
        ((300.0,) if (5 <= i < 15 or 25 <= i < 40) else (), (300.0,) if i == 0 else ())
        for i in range(40)
    ]
    assert key(feed(RingingTracker(onset_wait=25), gone)) == [(0.0, 0.14, 300)]


def test_plucked_again_with_a_long_wait():
    # a ringing note plucked again: two events, the second from its own onset
    again = [((300.0,), (300.0,) if i in (0, 1, 30, 31) else ()) for i in range(60)]
    want = [(0.0, 0.29, 300), (0.3, 0.59, 300)]
    assert key(feed(RingingTracker(onset_wait=4), again)) == want
    assert key(feed(RingingTracker(onset_wait=25), again)) == want
    # an onset still waiting (its pitch never confirmed) when the tine is plucked again:
    # the note is timed from the second onset, not the first
    stale = [
        ((300.0,) if i >= 15 else (), (300.0,) if i in (0, 1, 10, 11) else ()) for i in range(40)
    ]
    assert key(feed(RingingTracker(onset_wait=25), stale)) == [(0.1, 0.39, 300)]
    # one onset firing over many frames stays one onset, timed by its first frame
    long_run = late(12, onset_frames=tuple(range(9)))
    assert key(feed(RingingTracker(onset_wait=25), long_run)) == [(0.0, 0.39, 300)]


class _SlowPresence:
    """A stand-in model for the `pluck` class with the soft-pluck problem: onset map at the
    loudest bin in the first loud frame but one, pitch map there while loud, presence only after 15
    loud frames in a row. Its state carries over between calls, as forward_stream's does."""

    def __init__(self, path: Path):
        self.norm = {"mean": 0.0, "std": 1.0}
        self.frontend: dict = {}
        self.classes, self.aux, self.onsets = ("pluck",), (), ("pluck",)
        self.lookahead, self.n_bins = 0, 146

    def init_state(self):
        return [0]

    def stream(self, x, state):
        run = state[0]
        x = x[0]
        pres = np.zeros((len(x), 1), np.float32)
        sal = np.zeros((len(x), 2, x.shape[1]), np.float32)
        for i, frame in enumerate(x):
            run = run + 1 if frame.max() - np.median(frame) > 30 else 0
            b = 1 + int(np.argmax(frame[1:-1]))
            if run:
                sal[i, 0, b] = 0.9
                pres[i, 0] = 0.9 if run >= 15 else 0.1
            if run == 2:
                sal[i, 1, b] = 0.9
        return pres, sal, [run]


def test_detector_onset_wait_streams_in_any_chunk_size(tmp_path, monkeypatch):
    monkeypatch.setattr(learned, "_TorchBackend", _SlowPresence)
    (tmp_path / "fake.pt").write_bytes(b"")
    sr = 44100
    t = np.arange(int(0.6 * sr)) / sr
    audio = np.concatenate(
        [np.zeros(sr // 4)]
        + [
            np.concatenate([0.3 * np.sin(2 * np.pi * hz * t), np.zeros(sr // 4)])
            for hz in (300, 500, 300)
        ]
    ).astype(np.float32)

    def run(chunk, wait):
        det = {"checkpoint": str(tmp_path / "fake.pt"), "onset_wait": wait}
        spec = PipelineSpec(
            transform=StageSpec(name="stft_log"),
            detector=StageSpec(name="learned", params=det),
            chunk_size=chunk,
        )
        evs = Pipeline(spec, data_dir=tmp_path).analyze(audio).events
        return [(round(e.start, 4), round(e.end, 4), round(e.median_hz())) for e in evs]

    assert run(4096, 4) == []  # presence 15 frames late: the default wait misses every note
    got = run(4096, 25)
    assert len(got) == 3
    for (_, _, hz), want in zip(got, (300, 500, 300), strict=True):
        assert abs(hz / want - 1) < 0.03
    # each note starts where the sound starts (the onset), not 15 frames later
    starts = [s for s, _, _ in got]
    for s, want in zip(starts, (0.25, 1.1, 1.95), strict=True):
        assert abs(s - want) < 0.06
    for chunk in (1, 700, 5000):
        assert run(chunk, 25) == got
