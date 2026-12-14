"""Takes: many plucks in one recording, cut into one clip per pluck. Statuses, the invariant
(a clip is stored only if it labels on its own as the pluck it was cut for), no duplicates,
the take left as it was, coverage, and the API."""

import io
import time

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient
from test_pluck_labels import SR, _clip, _n, _pluck, _tone, _usual

from whistle_house.data import pluck_labels as pl
from whistle_house.data import takes
from whistle_house.data.pluck_labels import ClipLabels, Tone
from whistle_house.data.store import RecordingStore
from whistle_house.server.app import create_app
from whistle_house.settings import Paths

# (onset, Hz): plucks of an instrument tuned to nothing in particular
SINGLES = [(0.8, 612.0), (2.8, 703.0), (4.8, 811.0)]
OVERLAP = [(6.8, 655.0), (7.15, 905.0)]  # the second while the first still rings
CHORD = (9.0, (598.0, 760.0))
UNSURE = (11.0, 840.0)  # with a tone 12 dB under it that dies 1.3x as fast as usual
LAST = (13.0, 950.0)
SECONDS = 15.0
DB = -45.0  # about 60 dB over the room: rings for about 1.5 s


def _take_audio() -> np.ndarray:
    n = _n(SECONDS)
    parts = [_pluck(n, h, t, DB, seed=i) for i, (t, h) in enumerate(SINGLES + OVERLAP)]
    parts += [_pluck(n, h, CHORD[0], DB - 2 * k, seed=10 + k) for k, h in enumerate(CHORD[1])]
    parts += [
        _pluck(n, UNSURE[1], UNSURE[0], DB, seed=20),
        _tone(n, 1093.0, UNSURE[0], DB - 12, 1.3 * _usual(1093.0)),
        _pluck(n, LAST[1], LAST[0], DB, seed=21),
    ]
    return _clip(SECONDS, *parts)


def _store(tmp_path) -> tuple[RecordingStore, str]:
    store = RecordingStore(tmp_path / "recordings")
    take = store.add(_take_audio(), SR, label="kalimba", tags=["take"], device="mic-x")
    return store, take.id


def _plucks(store, cache, take_id):
    pl.label_recordings(store, cache, [take_id])
    return takes.take_plucks(store, cache, take_id)[2]


def test_plucks_and_their_statuses(tmp_path):
    store, take_id = _store(tmp_path)
    plucks = _plucks(store, tmp_path / "cache", take_id)
    got = [(round(p.onset, 1), sorted(round(t.hz) for t in p.notes), p.status) for p in plucks]
    assert got == [
        (0.8, [612], "cuttable"),
        (2.8, [703], "cuttable"),
        (4.8, [811], "cuttable"),
        (6.8, [655], "overlaps"),  # the next pluck comes before it has died away
        (7.1, [905], "overlaps"),  # 655 Hz still rings
        (9.0, [598, 760], "cuttable"),  # a chord
        (11.0, [840], "unsure"),
        (13.0, [950], "cuttable"),
    ]
    p = plucks[0]
    assert p.onset - p.cut_start == pytest.approx(takes.LEAD_S, abs=pl.HOP / SR)  # on the grid
    assert p.cut_stop <= plucks[1].onset - takes.GUARD_S
    assert "655 Hz" in plucks[4].reason and "still rings" in plucks[4].reason
    assert plucks[5].reason == "a chord of 2 notes"
    assert [round(t.hz) for t in plucks[6].unsure] == [1093]


def test_commit_cuts_clips_that_label_as_their_pluck_once(tmp_path):
    store, take_id = _store(tmp_path)
    cache = tmp_path / "cache"
    take_file = store.audio_path(take_id).read_bytes()
    take_meta = store._meta_path(take_id).read_text()
    plucks = _plucks(store, cache, take_id)
    out = takes.commit(store, cache, take_id, notes="from a take")
    added = {r.parent_offset: r for r in out["added"]}
    assert len(added) == 5 and [s["index"] for s in out["skipped"]] == []
    calls = []
    real = pl.label_clip
    for p in (p for p in plucks if p.status == "cuttable"):
        rec = added[round(p.cut_start, 4)]
        assert rec.label == "kalimba" and rec.parent_id == take_id and rec.device == "mic-x"
        assert rec.notes == "from a take" and "take" not in rec.tags
        assert rec.duration == pytest.approx(p.cut_stop - p.cut_start, abs=1e-3)
        # labelled on its own (from the stored file, not the cache) it is the pluck
        audio, sr = store.load(rec.id)
        own = real(audio, sr)
        assert len(own.notes) == len(p.notes) and not own.unsure
        by_hz = lambda ts: sorted(ts, key=lambda t: t.hz)
        for want, got in zip(by_hz(p.notes), by_hz(own.notes), strict=True):
            assert abs(1200 * np.log2(got.hz / want.hz)) < 3
            assert abs(got.onset - (want.onset - p.cut_start)) < 0.02
    # the clips' labels went into the cache: asking for them labels nothing again
    pl_label = pl.label_clip
    try:
        pl.label_clip = lambda *a, **k: calls.append(1) or real(*a, **k)
        res = pl.label_recordings(store, cache, [r.id for r in out["added"]])
    finally:
        pl.label_clip = pl_label
    assert not calls and all(len(c.notes) >= 1 for c in res.clips.values())
    # again: nothing new, every cut pluck is "added", the take is as it was
    again = takes.commit(store, cache, take_id)
    assert again["added"] == [] and again["skipped"] == []
    plucks = takes.take_plucks(store, cache, take_id)[2]
    assert [p.status for p in plucks].count("added") == 5
    assert {p.child_id for p in plucks if p.child_id} == {r.id for r in out["added"]}
    forced = takes.commit(store, cache, take_id, [0, 3, 99])
    assert forced["added"] == []
    assert [(s["index"], s["reason"].split(":")[0]) for s in forced["skipped"]] == [
        (0, "added"),
        (3, "overlaps"),
        (99, "no such pluck"),
    ]
    assert store.audio_path(take_id).read_bytes() == take_file
    assert store._meta_path(take_id).read_text() == take_meta
    # the take never counts in the decay fit, and is no training clip
    assert len(store.list(label="kalimba")) == 6


def test_a_clip_that_does_not_label_as_its_pluck_is_not_stored(tmp_path, monkeypatch):
    store, take_id = _store(tmp_path)
    cache = tmp_path / "cache"
    _plucks(store, cache, take_id)
    real = takes._label_seg

    def wrong(args):  # every cut clip seems to hold a second note
        d = real(args)
        d["notes"].append(d["notes"][0] | {"hz": d["notes"][0]["hz"] * 1.5})
        return d

    monkeypatch.setattr(takes, "_label_seg", wrong)
    out = takes.commit(store, cache, take_id)
    assert out["added"] == [] and len(out["skipped"]) == 5
    assert all("the clip labels as" in s["reason"] for s in out["skipped"])
    assert len(store.list()) == 1


def test_check_compares_pitch_onset_and_unsure():
    p = takes.Pluck(0, 1.0, 2.0, [Tone(1.0, 2.0, 500.0, -30, 50)], [], cut_start=0.5)
    ok = ClipLabels([Tone(0.505, 1.5, 500.5, -30, 50)])
    assert takes.check(ok, p) == ""
    assert "not in the clip" in takes.check(ClipLabels([Tone(0.5, 1.5, 504.0, -30, 50)]), p)
    assert "not in the clip" in takes.check(ClipLabels([Tone(0.56, 1.5, 500.0, -30, 50)]), p)
    unsure = ClipLabels(ok.notes, [Tone(0.5, 1.0, 700.0, -40, 40)])
    assert "unsure" in takes.check(unsure, p)


def test_corrections_of_the_take_settle_a_pluck_and_go_with_its_clip(tmp_path):
    store, take_id = _store(tmp_path)
    cache = tmp_path / "cache"
    _plucks(store, cache, take_id)
    pl.edit_recording(store, cache, take_id, "rest", UNSURE[0], 1093.0)
    plucks = takes.take_plucks(store, cache, take_id)[2]
    p = next(p for p in plucks if round(p.onset, 1) == UNSURE[0])
    assert p.status == "cuttable" and not p.unsure
    out = takes.commit(store, cache, take_id, [p.index])
    (rec,) = out["added"]
    (e,) = rec.pluck_edits
    assert e.verdict == "rest" and e.onset == pytest.approx(UNSURE[0] - p.cut_start)
    c = pl.label_recordings(store, cache, [rec.id]).clips[rec.id]
    assert [round(t.hz) for t in c.notes] == [840] and not c.unsure


def test_coverage_counts_single_notes_by_pitch_and_loudness():
    def note(hz, snr):
        return Tone(0, 1, hz, -30, snr)

    rows = takes._coverage([note(400, 30), note(401, 45), note(399.5, 60), note(450, 51)])
    assert rows == [
        {"hz": 400.0, "count": 3, "soft": 1, "medium": 1, "loud": 1},
        {"hz": 450.0, "count": 1, "soft": 0, "medium": 0, "loud": 1},
    ]
    assert takes.band(37.9) == "soft" and takes.band(38) == "medium" and takes.band(50) == "loud"


def test_take_api(tmp_path):
    buf = io.BytesIO()
    sf.write(buf, _take_audio(), SR, format="WAV")
    with TestClient(create_app(Paths(tmp_path), live=False)) as c:
        rec = c.post(
            "/api/recordings/upload",
            files={"file": ("take.wav", buf.getvalue(), "audio/wav")},
            data={"label": "kalimba"},
        ).json()
        url = f"/api/recordings/{rec['id']}/take"
        assert c.get(url).status_code == 400  # not tagged a take yet
        c.patch(f"/api/recordings/{rec['id']}", json={"tags": ["take"]})
        assert c.post(f"{url}/commit", json={}).status_code == 409  # not labelled yet
        assert c.get(f"/api/recordings/{rec['id']}/pluck-notes").status_code == 409
        res = c.get(url).json()
        for _ in range(300):
            if res["state"] != "working":
                break
            time.sleep(0.1)
            res = c.get(url).json()
        assert res["state"] == "ready", res
        assert [p["status"] for p in res["plucks"]].count("cuttable") == 5
        assert res["counts"] == {
            "cuttable": 5,
            "overlaps": 2,
            "edge": 0,
            "unsure": 1,
            "weak": 0,
            "added": 0,
        }
        assert set(res["plucks"][0]) >= {"index", "onset", "notes", "status", "cut_start"}
        assert res["coverage"]["clips"] == 0 and res["coverage_with_take"]["clips"] == 4
        assert len(res["notes"]) >= 9 and "edits" in res
        out = c.post(f"{url}/commit", json={"notes": "cut"}).json()
        assert len(out["added"]) == 5 and out["added"][0]["parent_id"] == rec["id"]
        assert c.post(f"{url}/commit", json={}).json() == {"added": [], "skipped": []}
        res = c.get(url).json()
        assert res["counts"]["added"] == 5 and res["coverage"]["clips"] == 4
        cov = c.get("/api/pluck-coverage", params={"label": "kalimba"}).json()
        assert cov["clips"] == 4 and sum(r["count"] for r in cov["pitches"]) == 4
        assert c.get("/api/pluck-coverage", params={"label": "hum"}).status_code == 400
        assert c.get("/api/recordings/nope/take").status_code == 404


def test_a_soft_pluck_is_listed_weak_until_confirmed_by_hand(tmp_path):
    """33 dB over the room and no overtone: "too weak for a note" (35 needed). Listed as a
    `weak` pluck, never cut by a plain commit; confirmed by hand, cut as a single note."""
    store = RecordingStore(tmp_path / "recordings")
    n = _n(6.0)
    audio = _clip(6.0, _pluck(n, 612.0, 0.8, DB), _pluck(n, 300.0, 3.0, -77.0, None, seed=3))
    take_id = store.add(audio, SR, label="kalimba", tags=["take"]).id
    cache = tmp_path / "cache"
    plucks = _plucks(store, cache, take_id)
    assert [p.status for p in plucks] == ["cuttable", "weak"]
    weak = plucks[1]
    assert not weak.notes and [round(t.hz) for t in weak.weak] == [300]
    assert weak.reason.startswith("too weak for a note (") and "35 needed" in weak.reason
    assert weak.onset - weak.cut_start >= takes.MIN_LEAD_S and weak.cut_stop > weak.onset
    (js,) = weak.to_json()["notes"]
    assert js["weak"] is True and round(js["hz"]) == 300 and js["by_hand"] is False
    out = takes.commit(store, cache, take_id)
    assert len(out["added"]) == 1 and out["skipped"] == []
    assert takes.commit(store, cache, take_id, [1])["skipped"][0]["reason"].startswith("weak:")

    pl.edit_recording(store, cache, take_id, "note", weak.weak[0].onset, weak.weak[0].hz)
    plucks = takes.take_plucks(store, cache, take_id)[2]
    assert [p.status for p in plucks] == ["added", "cuttable"]
    assert plucks[1].notes[0].by_hand and not plucks[1].weak
    (rec,) = takes.commit(store, cache, take_id)["added"]
    c = pl.label_recordings(store, cache, [rec.id]).clips[rec.id]
    assert [round(t.hz) for t in c.notes] == [300] and not c.unsure and c.notes[0].by_hand
    assert [e.by for e in rec.pluck_edits] == ["hand"]


def test_a_committed_clip_keeps_its_labels_when_the_decay_fit_moves(tmp_path):
    """The cue settles a tone at commit (a tone 12 dB under the note, dying 1.6x as fast as
    usual: rings along); the clip keeps that as a `by: "take"` correction, so when clips
    added later move the fit, its labels stay what they were."""
    from test_pluck_edits import _store_with_instrument

    store = _store_with_instrument(tmp_path)  # 20 notes of the usual decay: a fit
    cache = tmp_path / "cache"
    n = _n(4.0)
    audio = _clip(
        4.0, _pluck(n, 840.0, 0.8, DB, seed=1), _tone(n, 1093.0, 0.8, DB - 12, 1.6 * _usual(1093))
    )
    take_id = store.add(audio, SR, label="kalimba", tags=["take"]).id
    (p,) = _plucks(store, cache, take_id)
    assert p.status == "cuttable"
    (rec,) = takes.commit(store, cache, take_id)["added"]
    (e,) = rec.pluck_edits
    assert (e.verdict, e.by, round(e.hz)) == ("rest", "take", 1093)
    before = pl.label_recordings(store, cache, [rec.id])
    lab = before.clips[rec.id]
    assert [round(t.hz) for t in lab.notes] == [840] and not lab.unsure
    assert [(t.why, t.by_hand) for t in lab.rest if round(t.hz) == 1093] == [
        (pl.TAKE_REST_WHY, False)
    ]

    # clips whose notes die 2.5x as fast as usual move the fit far enough that, without
    # the correction, the cue would now call the 1093 Hz tone a second note
    hzs = np.geomspace(250.0, 1100.0, 40)
    for k in range(8):
        parts = [
            _pluck(n, h, 0.5 + 0.6 * i, rate=2.5 * _usual(h), seed=i)
            for i, h in enumerate(hzs[k::8])
        ]
        store.add(_clip(4.0, *parts, seed=k), SR, label="kalimba")
    after = pl.label_recordings(store, cache, [rec.id])
    assert after.decay["kalimba"] != before.decay["kalimba"]
    assert after.clips[rec.id] == lab
    bare = pl.apply_decay(
        pl.PluckLabelCache(cache).ensure([(rec.id, str(store.audio_path(rec.id)))])[rec.id],
        after.decay["kalimba"],
    )
    assert bare != lab  # (the correction is what kept it)
