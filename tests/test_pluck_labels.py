"""Note labeller for plucked notes: finds notes wherever they are (no tuning goes in), keeps
the parts of a pluck apart from its notes, caches, serves via the API."""

import io

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from whistle_house.data import pluck_labels as pl
from whistle_house.data.pluck_labels import (
    ClipLabels,
    PluckLabelConfig,
    Tone,
    apply_decay,
    fit_decay,
    label_clip,
    label_recordings,
)
from whistle_house.data.store import RecordingStore
from whistle_house.server.app import create_app
from whistle_house.settings import Paths

SR = 44100
USUAL = (0.0056, 1.37)  # decay of a plucked note in dB/s = c * hz**a, as on the first kalimba


def _usual(hz: float) -> float:
    return USUAL[0] * hz ** USUAL[1]


def _tone(n: int, hz: float, t0: float, db: float, rate: float) -> np.ndarray:
    """A sine that starts at t0 (2 ms attack) and dies away at `rate` dB/s."""
    t = np.arange(n) / SR - t0
    env = 10 ** (-rate * np.clip(t, 0, None) / 20) * np.clip(t / 0.002, 0, 1)
    return 10 ** (db / 20) * env * np.sin(2 * np.pi * hz * t)


def _pluck(
    n: int,
    hz: float,
    t0: float,
    db: float = -25.0,
    rate: float | None = None,
    overtone_db: float | None = -6.0,
    seed: int = 0,
) -> np.ndarray:
    """A plucked tine: fundamental, its short overtone at 6.5x, and the thump."""
    x = _tone(n, hz, t0, db, rate or _usual(hz))
    if overtone_db is not None:
        x += _tone(n, 6.5 * hz, t0, db + overtone_db, 90.0)
    t = np.arange(n) / SR - t0
    thump = np.random.default_rng(seed).standard_normal(n) * np.exp(-np.clip(t, 0, None) / 0.012)
    return x + 10 ** ((db - 12) / 20) * thump * (t >= 0)


def _clip(seconds: float, *parts: np.ndarray, seed: int = 1) -> np.ndarray:
    n = int(seconds * SR)
    room = 3.5e-4 * np.random.default_rng(seed).standard_normal(n)  # about -69 dBFS
    return (room + sum(parts)).astype(np.float32)


def _n(seconds: float) -> int:
    return int(seconds * SR)


def _cents(a: float, b: float) -> float:
    return abs(1200 * np.log2(a / b))


@pytest.mark.parametrize("hz", [233.1, 311.7, 547.3, 902.4, 1361.0])
def test_single_note_wherever_it_is(hz):
    """Pitches on no scale: one note each, its pitch and onset measured."""
    lab = label_clip(_clip(2.5, _pluck(_n(2.5), hz, 0.6)), SR)
    assert len(lab.notes) == 1 and not lab.unsure
    assert _cents(lab.notes[0].hz, hz) < 3
    assert abs(lab.notes[0].onset - 0.6) < 0.015
    assert lab.notes[0].end > 0.6 + 0.25


@pytest.mark.parametrize("shift", [1.0, 1.037, 0.94])
def test_melody_of_overlapping_notes_in_any_tuning(shift):
    """Notes that ring over one another, the whole instrument shifted by odd amounts."""
    hzs = [297.0, 353.0, 446.0, 531.0, 398.0]
    n = _n(4.0)
    lab = label_clip(
        _clip(4.0, *[_pluck(n, h * shift, 0.5 + 0.55 * i, seed=i) for i, h in enumerate(hzs)]), SR
    )
    assert len(lab.notes) == len(hzs) and not lab.unsure
    for i, (note, h) in enumerate(zip(lab.notes, hzs, strict=True)):
        assert _cents(note.hz, h * shift) < 3
        assert abs(note.onset - (0.5 + 0.55 * i)) < 0.02


def test_a_note_plucked_again_while_it_rings_is_two_notes():
    n = _n(3.5)
    lab = label_clip(_clip(3.5, _pluck(n, 333.0, 0.5), _pluck(n, 333.0, 1.7, seed=3)), SR)
    assert [round(t.onset, 1) for t in lab.notes] == [0.5, 1.7]
    assert lab.notes[0].end <= lab.notes[1].onset + 0.05


def test_chord_of_two_notes_about_as_loud():
    n = _n(2.5)
    lab = label_clip(_clip(2.5, _pluck(n, 398.0, 0.6), _pluck(n, 531.0, 0.6, db=-28, seed=2)), SR)
    assert sorted(round(t.hz) for t in lab.notes) == [398, 531] and not lab.unsure
    assert all(abs(t.onset - 0.6) < 0.015 for t in lab.notes)


def test_parts_of_a_pluck_are_not_notes():
    """The overtone (louder than the fundamental at first), a harmonic, a quiet tone that
    rings along: one note, and the rest say what they are."""
    n = _n(2.5)
    lab = label_clip(
        _clip(
            2.5,
            _pluck(n, 297.0, 0.6, overtone_db=4.0),
            _tone(n, 2 * 297.0, 0.6, -25 - 16, _usual(594.0)),
            _tone(n, 446.0, 0.6, -25 - 30, 2 * _usual(446.0)),
        ),
        SR,
    )
    assert [round(t.hz) for t in lab.notes] == [297] and not lab.unsure
    why = {round(t.hz): t.why for t in lab.rest}
    assert why[round(6.5 * 297)].startswith("overtone")
    assert why[594].startswith("harmonic")
    assert why[446].startswith("rings along")


@pytest.mark.parametrize(
    ("db", "overtone_db", "is_note"),
    [(-77.0, 4.0, True), (-77.0, None, False), (-82.0, 4.0, False), (-70.0, None, True)],
)
def test_a_soft_pluck_is_a_note_when_its_overtone_confirms_it(db, overtone_db, is_note):
    """Under `note_snr` (35 dB) a tone of its own is a note only from `owned_snr` (30 dB)
    up, and only with the tine overtone it set off: -77 dB = 33 dB over the room, -82 dB =
    28 dB, -70 dB = 40 dB (a note without an overtone)."""
    lab = label_clip(_clip(2.5, _pluck(_n(2.5), 300.0, 0.6, db=db, overtone_db=overtone_db)), SR)
    assert [round(t.hz) for t in lab.notes] == ([300] if is_note else [])
    if not is_note:
        assert [t.why for t in lab.rest if round(t.hz) == 300] == ["too weak for a note"]


def test_a_soft_tone_with_a_louder_note_is_not_owned():
    """The overtone only vouches for a pluck of its own: a soft tone that starts with a
    louder note stays what loudness makes it."""
    n = _n(2.5)
    lab = label_clip(
        _clip(2.5, _pluck(n, 531.0, 0.6, db=-40.0), _pluck(n, 300.0, 0.6, db=-77.0, seed=4)), SR
    )
    assert [round(t.hz) for t in lab.notes] == [531]
    assert 300 not in [round(t.hz) for t in lab.unsure]


def _chord_with_quieter_tone(rate_x: float) -> np.ndarray:
    n = _n(3.0)
    return _clip(
        3.0,
        _pluck(n, 398.0, 0.6),
        _tone(n, 531.0, 0.6, -25 - 12, rate_x * _usual(531.0)),
    )


@pytest.mark.parametrize(("rate_x", "is_a"), [(0.9, "note"), (1.3, "unsure"), (2.2, "rings along")])
def test_quieter_tone_is_unsure_until_its_decay_decides(rate_x, is_a):
    """12 dB under the pluck's note: a second note or a tine ringing along, by loudness
    nobody can say. With the instrument's usual decay, how fast it dies decides."""
    lab = label_clip(_chord_with_quieter_tone(rate_x), SR)
    assert [round(t.hz) for t in lab.notes] == [398]
    assert [round(t.hz) for t in lab.unsure] == [531]
    assert -18 < lab.unsure[0].rel < -10  # measured 0.1 s in: a fast one has lost some
    assert abs(lab.unsure[0].onset - 0.6) < 0.015
    assert apply_decay(lab, None) is lab
    out = apply_decay(lab, USUAL)
    assert len(out.notes) == (2 if is_a == "note" else 1)
    assert len(out.unsure) == (1 if is_a == "unsure" else 0)
    if is_a == "rings along":
        assert [t.why[:11] for t in out.rest if round(t.hz) == 531] == ["rings along"]
    assert len(lab.unsure) == 1  # the labels that went in are not changed


def test_steady_tones_and_noise_are_not_notes():
    """A tone that does not die away (a whistle, mains hum), one that was sounding before
    the clip, a click, the room. (A loud click *over* a ringing note is a known gap: see
    the module docstring of pluck_labels.)"""
    n = _n(3.0)
    t = np.arange(n) / SR
    steady = 0.03 * np.sin(2 * np.pi * 700.0 * t) * np.clip((t - 0.8) / 0.05, 0, 1)
    ringing_before = _tone(n, 450.0, -0.3, -25, _usual(450.0))
    lab = label_clip(_clip(3.0, steady, ringing_before), SR)
    assert not lab.notes and not lab.unsure
    why = {round(t.hz): t.why for t in lab.rest}
    assert why[700] == "does not die away"
    assert why[450].startswith("already sounding")
    click = np.zeros(n)
    click[_n(1.5) : _n(1.5) + 200] = 0.2 * np.random.default_rng(5).standard_normal(200)
    lab = label_clip(_clip(3.0, click), SR)
    assert not lab.notes and not lab.unsure
    assert label_clip(_clip(0.1), SR) == ClipLabels()  # shorter than the analysis window


def test_other_sample_rates_are_resampled():
    n = int(2.5 * 48000)
    t = np.arange(n) / 48000 - 0.6
    x = 0.056 * 10 ** (-20 * np.clip(t, 0, None) / 20) * np.sin(2 * np.pi * 512.3 * t) * (t >= 0)
    x += 3.5e-4 * np.random.default_rng(0).standard_normal(n)
    lab = label_clip(x.astype(np.float32), 48000)
    assert len(lab.notes) == 1 and _cents(lab.notes[0].hz, 512.3) < 3
    assert abs(lab.notes[0].onset - 0.6) < 0.015


def test_fit_decay_needs_enough_notes_and_range():
    def notes(hzs):
        return [Tone(0.0, 1.0, h, -30.0, 60.0, rate=_usual(h)) for h in hzs]

    c, a = fit_decay(notes(np.geomspace(260, 1300, 24)))
    assert c == pytest.approx(USUAL[0], rel=1e-3) and a == pytest.approx(USUAL[1], rel=1e-3)
    assert fit_decay(notes(np.geomspace(260, 1300, 8))) is None  # too few
    assert fit_decay(notes(np.geomspace(400, 500, 24))) is None  # all within a third
    assert fit_decay(notes(np.geomspace(260, 1300, 8)), PluckLabelConfig(decay_min_notes=8))


def test_label_recordings_one_instrument_per_label_and_cache(tmp_path, monkeypatch):
    """The usual decay comes from all clips of a label; a label with few clips gets
    loudness only. Labels are computed once."""
    store = RecordingStore(tmp_path / "recordings")
    hzs = np.geomspace(250.0, 1100.0, 20)
    for k in range(4):  # 4 clips x 5 notes: the instrument's certain notes
        n = _n(3.8)
        parts = [_pluck(n, h, 0.5 + 0.55 * i, seed=i) for i, h in enumerate(hzs[k::4])]
        store.add(_clip(3.8, *parts, seed=k), SR, label="kalimba")
    chord = _chord_with_quieter_tone(0.9)
    in_group = store.add(chord, SR, label="kalimba")
    alone = store.add(chord, SR, label="pluck")
    other = store.add(chord, SR, label="noise")

    res = label_recordings(store, tmp_path / "cache")
    assert set(res.clips) == {r.id for r in store.list() if r.label in pl.PLUCK_LABELS}
    assert res.decay["pluck"] is None and res.decay_notes == {"kalimba": 21, "pluck": 1}
    c, a = res.decay["kalimba"]
    assert c * 500**a == pytest.approx(_usual(500.0), rel=0.15)
    assert len(res.clips[in_group.id].notes) == 2 and not res.clips[in_group.id].unsure
    assert len(res.clips[alone.id].notes) == 1 and len(res.clips[alone.id].unsure) == 1

    # cached: nothing is labelled again, also when one clip is asked for (its whole label
    # is needed for the decay); another label is labelled on its own
    files = list((tmp_path / "cache").glob("pluck-*.json"))
    assert len(files) == 1
    calls = []
    real = pl.label_clip
    monkeypatch.setattr(pl, "label_clip", lambda *a, **k: calls.append(1) or real(*a, **k))
    one = label_recordings(store, tmp_path / "cache", [in_group.id])
    assert list(one.clips) == [in_group.id] and len(one.clips[in_group.id].notes) == 2
    assert not calls
    res = label_recordings(store, tmp_path / "cache", [other.id])
    assert len(calls) == 1 and len(res.clips[other.id].unsure) == 1 and not res.decay
    # a changed config is another cache file
    label_recordings(store, tmp_path / "cache", [alone.id], PluckLabelConfig(note_snr=30.0))
    assert len(list((tmp_path / "cache").glob("pluck-*.json"))) == 2


def test_pluck_notes_api(tmp_path):
    buf = io.BytesIO()
    sf.write(buf, _chord_with_quieter_tone(0.9), SR, format="WAV")
    with TestClient(create_app(Paths(tmp_path), live=False)) as c:
        rec = c.post(
            "/api/recordings/upload",
            files={"file": ("a.wav", buf.getvalue(), "audio/wav")},
            data={"label": "kalimba"},
        ).json()
        res = c.get(f"/api/recordings/{rec['id']}/pluck-notes").json()
        assert [round(t["hz"]) for t in res["notes"]] == [398]
        assert [round(t["hz"]) for t in res["unsure"]] == [531]
        assert res["decay"] is None and res["decay_notes"] == 1 and res["decay_min_notes"] == 20
        assert all(t["why"] for t in res["rest"])
        assert c.get("/api/recordings/nope/pluck-notes").status_code == 404
