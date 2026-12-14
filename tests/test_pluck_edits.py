"""Hand corrections of the plucked-note labels: stored in the recording, applied on top of
the labeller's output (before the decay fit), surviving a relabelling, reaching training,
and served by the API."""

import io
import json

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient
from test_pluck_labels import SR, _chord_with_quieter_tone, _clip, _n, _pluck

from whistle_house.data import pluck_labels as pl
from whistle_house.data.pluck_labels import (
    HAND_REST_WHY,
    ClipLabels,
    Tone,
    apply_edits,
    edit_recording,
    label_recordings,
    measure_tone,
)
from whistle_house.data.store import PluckEdit, PluckTone, Recording, RecordingStore
from whistle_house.data.training import _mic_plucks
from whistle_house.server.app import create_app
from whistle_house.settings import Paths


def _cents(a: float, b: float) -> float:
    return abs(1200 * np.log2(a / b))


def _labels() -> ClipLabels:
    return ClipLabels(
        notes=[Tone(0.5, 1.5, 400.0, -40.0, 50.0, 20.0)],
        unsure=[Tone(0.5, 1.2, 530.0, -52.0, 38.0, 30.0, rel=-12.0)],
        rest=[Tone(1.0, 1.3, 300.0, -70.0, 31.0, 20.0, why="too weak for a note")],
    )


def test_apply_edits_moves_inserts_and_flags():
    tone = PluckTone(onset=2.0, end=2.6, hz=700.0, level=-50.0, snr=40.0, rate=25.0)
    edits = [
        PluckEdit(verdict="rest", onset=0.52, hz=401.0),  # the note: not one
        PluckEdit(verdict="note", onset=0.45, hz=532.0),  # the unsure tone: a note
        PluckEdit(verdict="note", onset=1.06, hz=298.0),  # too weak, by hand a note
        PluckEdit(verdict="note", onset=2.0, hz=700.0, tone=tone),  # nothing there: added
        PluckEdit(verdict="rest", onset=3.0, hz=900.0),  # nothing there, nothing to do
        PluckEdit(verdict="note", onset=0.8, hz=400.0),  # 0.3 s off any tone: no tone
    ]
    out, effects = apply_edits(_labels(), edits)
    assert effects == ["moved", "moved", "moved", "inserted", "no tone", "no tone"]
    assert [(round(t.hz), t.by_hand) for t in out.notes] == [(530, True), (300, True), (700, True)]
    assert not out.unsure
    assert [(round(t.hz), t.why, t.by_hand) for t in out.rest] == [(400, HAND_REST_WHY, True)]
    assert all(t.why == "" for t in out.notes)
    # a correction the labeller agrees with changes nothing but the flag
    same, eff = apply_edits(_labels(), [PluckEdit(verdict="note", onset=0.5, hz=400.0)])
    assert eff == ["agrees"] and same.notes[0].by_hand and len(same.notes) == 1
    same, eff = apply_edits(_labels(), [PluckEdit(verdict="rest", onset=1.0, hz=300.0)])
    assert eff == ["agrees"] and same.rest[0].why == "too weak for a note"
    assert apply_edits(_labels(), [])[0] == _labels()


def test_old_recording_json_loads_without_the_new_fields(tmp_path):
    old = {"id": "abc", "label": "kalimba", "sample_rate": 44100, "duration": 1.0}
    rec = Recording.model_validate_json(json.dumps(old))
    assert rec.pluck_edits == [] and rec.parent_id is None and rec.parent_offset is None


def _soft_pluck_clip() -> np.ndarray:
    """A pluck about 22 dB over the room, not standing out enough for the labeller to see
    at all."""
    return _clip(2.5, _pluck(_n(2.5), 612.0, 0.8, db=-85.0, overtone_db=None))


def test_measure_tone_finds_a_quiet_pluck_and_refuses_nothing():
    x = _soft_pluck_clip()
    assert not label_clip_tones(x)
    t = measure_tone(x, SR, 0.85, 600.0)
    assert _cents(t.hz, 612.0) < 3 and abs(t.onset - 0.8) < 0.02 and t.by_hand
    assert 20 < t.snr < 25 and t.end > 1.0 and t.rate > 0
    with pytest.raises(ValueError, match="no tone"):
        measure_tone(x, SR, 1.9, 1500.0)  # the room only
    with pytest.raises(ValueError, match="already sounding"):
        measure_tone(_clip(3.0, _pluck(_n(3.0), 400.0, 0.5, db=-30.0)), SR, 1.2, 400.0)


def label_clip_tones(x: np.ndarray) -> list:
    lab = pl.label_clip(x, SR)
    return lab.notes + lab.unsure + lab.rest


def _store_with_instrument(tmp_path) -> RecordingStore:
    """4 clips x 5 notes: enough certain notes over enough range for the decay fit."""
    store = RecordingStore(tmp_path / "recordings")
    hzs = np.geomspace(250.0, 1100.0, 20)
    for k in range(4):
        n = _n(3.8)
        parts = [_pluck(n, h, 0.5 + 0.55 * i, seed=i) for i, h in enumerate(hzs[k::4])]
        store.add(_clip(3.8, *parts, seed=k), SR, label="kalimba")
    return store


def test_corrections_survive_relabelling_count_in_the_fit_and_beat_the_decay(tmp_path):
    store = _store_with_instrument(tmp_path)
    cache = tmp_path / "cache"
    chord = store.add(_chord_with_quieter_tone(0.9), SR, label="kalimba")
    soft = store.add(_soft_pluck_clip(), SR, label="kalimba")
    res = label_recordings(store, cache)
    assert len(res.clips[chord.id].notes) == 2  # the decay cue made the 531 Hz tone a note
    assert not res.clips[soft.id].notes
    n_fit = res.decay_notes["kalimba"]

    # by hand: the 531 Hz tone is not a note (the cue must not overrule it), the quiet
    # pluck is one (measured, stored with the correction)
    edit_recording(store, cache, chord.id, "rest", 0.6, 531.0)
    edit_recording(store, cache, soft.id, "note", 0.8, 612.0)
    stored = json.loads(store._meta_path(soft.id).read_text())["pluck_edits"]
    assert stored[0]["tone"] and _cents(stored[0]["tone"]["hz"], 612.0) < 3

    def check():
        res = label_recordings(store, cache)
        c = res.clips[chord.id]
        assert [round(t.hz) for t in c.notes] == [398]
        assert [(round(t.hz), t.why, t.by_hand) for t in c.rest if round(t.hz) == 531] == [
            (531, HAND_REST_WHY, True)
        ]
        s = res.clips[soft.id]
        assert len(s.notes) == 1 and s.notes[0].by_hand and _cents(s.notes[0].hz, 612.0) < 3
        # the fit counts certain notes before the cue: + the 612 Hz note by hand (the
        # 531 Hz tone was unsure there, so its removal does not count)
        assert res.decay_notes["kalimba"] == n_fit + 1
        assert res.edits[soft.id] == ["inserted"] and res.edits[chord.id] == ["moved"]

    check()
    for f in cache.glob("pluck-*.json"):  # the labeller is run again from scratch
        f.unlink()
    check()

    # the same tone again replaces the correction; auto drops it
    edit_recording(store, cache, chord.id, "note", 0.61, 530.0)
    assert [e.verdict for e in store.get(chord.id).pluck_edits] == ["note"]
    edit_recording(store, cache, chord.id, "auto", 0.6, 531.0)
    edit_recording(store, cache, soft.id, "auto", 0.8, 612.0)
    assert not store.get(chord.id).pluck_edits and not store.get(soft.id).pluck_edits
    res = label_recordings(store, cache)
    assert len(res.clips[chord.id].notes) == 2 and not res.clips[soft.id].notes
    with pytest.raises(ValueError, match="no tone"):
        edit_recording(store, cache, soft.id, "note", 2.0, 1500.0)
    assert not store.get(soft.id).pluck_edits


def test_a_tone_removed_by_hand_is_left_out_of_the_loss(tmp_path):
    """A clip whose second (unsure) tone is set "not a note" becomes a single-note training
    clip, and that tone is among the ones the loss ignores, not called silence."""
    store = RecordingStore(tmp_path / "recordings")
    rec = store.add(_chord_with_quieter_tone(1.3), SR, label="pluck", split="train")
    cache = tmp_path / "cache"
    splits = ("train", "val", "test")
    assert not _mic_plucks(store, splits, cache, 0)  # unsure tone: not a training clip
    edit_recording(store, cache, rec.id, "rest", 0.6, 531.0)
    clips = _mic_plucks(store, splits, cache, 0)
    assert len(clips) == 1 and round(clips[0].hz) == 398
    assert [round(h) for h, _, _ in clips[0].ignore] == [531]
    # takes are never training clips themselves
    store.add(_chord_with_quieter_tone(0.9), SR, label="pluck", split="train", tags=["take"])
    assert len(_mic_plucks(store, splits, cache, 0)) == 1


def _upload(c: TestClient, audio: np.ndarray, label: str) -> dict:
    buf = io.BytesIO()
    sf.write(buf, audio, SR, format="WAV")
    files = {"file": ("a.wav", buf.getvalue(), "audio/wav")}
    return c.post("/api/recordings/upload", files=files, data={"label": label}).json()


def test_pluck_edits_api(tmp_path):
    with TestClient(create_app(Paths(tmp_path), live=False)) as c:
        rec = _upload(c, _chord_with_quieter_tone(0.9), "kalimba")
        url = f"/api/recordings/{rec['id']}/pluck-edits"
        res = c.get(f"/api/recordings/{rec['id']}/pluck-notes").json()
        assert res["edits"] == [] and not any(t["by_hand"] for t in res["notes"] + res["rest"])
        u = res["unsure"][0]
        res = c.post(url, json={"verdict": "note", "onset": u["onset"], "hz": u["hz"]}).json()
        assert sorted(round(t["hz"]) for t in res["notes"]) == [398, 531] and not res["unsure"]
        assert [t["by_hand"] for t in res["notes"]] == [False, True] or [
            t["by_hand"] for t in res["notes"]
        ] == [True, False]
        assert res["edits"] == [
            {
                "verdict": "note",
                "onset": u["onset"],
                "hz": u["hz"],
                "tone": None,
                "by": "hand",
                "effect": "moved",
            }
        ]
        assert c.get(f"/api/recordings/{rec['id']}").json()["pluck_edits"][0]["verdict"] == "note"
        r = c.post(url, json={"verdict": "note", "onset": 2.3, "hz": 1500.0})
        assert r.status_code == 422 and "no tone" in r.json()["detail"]
        assert c.post(url, json={"verdict": "maybe", "onset": 1, "hz": 1}).status_code == 422
        res = c.delete(url).json()
        assert res["edits"] == [] and len(res["unsure"]) == 1
        other = _upload(c, _chord_with_quieter_tone(0.9), "noise")
        body = {"verdict": "rest", "onset": 0.6, "hz": 398.0}
        assert c.post(f"/api/recordings/{other['id']}/pluck-edits", json=body).status_code == 400
        assert c.post("/api/recordings/nope/pluck-edits", json=body).status_code == 404
