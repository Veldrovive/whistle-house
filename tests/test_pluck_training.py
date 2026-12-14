"""The `pluck` class: synthetic notes, labels with several pitches per frame, the model's
onset output, its targets and metrics, and the detector that reads chords and plucks."""

import json

import numpy as np
import pytest

from whistle_house.data.augment import synth_pluck
from whistle_house.data.store import RecordingStore
from whistle_house.data.training import (
    POLY_CLASSES,
    POLY_IGNORE,
    POLY_NOTES,
    POLY_WIDTH,
    ExampleGenerator,
    TrainingSources,
    collect_sources,
    config_for_mix,
    label_width,
    poly_columns,
    poly_labels,
)
from whistle_house.pipeline import Pipeline, PipelineSpec, StageSpec
from whistle_house.settings import Paths
from whistle_house.stages.detectors.common import RINGING_KINDS, RingingTracker

SR = 44100
LOG_SPEC = PipelineSpec(transform=StageSpec(name="stft_log"), filters=[])
FE = LOG_SPEC.frontend_dict()
CLASSES = ("whistle", "hum", "pluck")


def _level_db(x: np.ndarray, hz: float, t0: float, t1: float) -> float:
    seg = x[int(t0 * SR) : int(t1 * SR)]
    t = np.arange(len(seg)) / SR
    return 20 * np.log10(abs(np.dot(seg, np.exp(-2j * np.pi * hz * t))) / len(seg) + 1e-12)


@pytest.mark.parametrize("family", ["tine", "string"])
def test_synth_pluck_is_a_note_at_its_pitch_that_dies_at_its_rate(family):
    note = synth_pluck(SR, np.random.default_rng(3), 437.0, 30.0, family)
    x = note.audio.astype(np.float64)
    assert note.hz == 437.0 and note.rate == 30.0 and len(x) / SR == pytest.approx(2.05, abs=0.01)
    early, late = _level_db(x, 437.0, 0.1, 0.3), _level_db(x, 437.0, 0.6, 0.8)
    assert early - late == pytest.approx(15.0, abs=1.5)  # 0.5 s at 30 dB/s
    assert early > _level_db(x, 437.0 * 1.3, 0.1, 0.3) + 20  # a tone, not noise
    with pytest.raises(ValueError):
        synth_pluck(SR, np.random.default_rng(0), 300.0, 30.0, "reed")


def test_poly_labels_one_column_per_sounding_note():
    t = np.arange(100) * 0.01
    notes = [(0.203, 0.40, 0.70, 300.0), (0.21, 0.50, 0.50, 400.0), (0.60, 0.80, 0.90, 300.0)]
    state, cols = poly_labels(t, notes, [(555.0, 0.15, 0.30)])
    hz, on, ig = cols[:, :POLY_NOTES], cols[:, POLY_NOTES : 2 * POLY_NOTES], cols[:, -POLY_IGNORE:]
    assert cols.shape == (100, POLY_WIDTH)
    assert sorted(hz[30][hz[30] > 0]) == [300.0, 400.0]  # the chord
    assert sorted(hz[45][hz[45] > 0]) == [400.0] and not hz[55].any()
    # one flag per note, on the frame nearest its start, which counts as sounding
    assert [int(i) for i in np.flatnonzero(on.any(1))] == [20, 21, 60]
    assert hz[20][on[20] > 0] == [300.0] and hz[21][on[21] > 0] == [400.0]
    # the dying tail of the first note and the tone to ignore
    assert 300.0 in ig[55] and 555.0 in ig[20] and not ig[95].any()
    assert state[30] == 1 and state[55] == -1 and state[5] == 0 and state[95] == 0
    # more notes at once than there are columns: the extra ones are ignored, not lost
    many = [(0.1, 0.5, 0.5, 200.0 + 50 * k) for k in range(POLY_NOTES + 2)]
    _, cols = poly_labels(t, many, [])
    assert (cols[30, :POLY_NOTES] > 0).sum() == POLY_NOTES
    assert (cols[30, -POLY_IGNORE:] > 0).sum() == 2


def test_mixes_give_pluck_an_equal_share_and_leave_the_others_alone():
    assert set(POLY_CLASSES) == set(RINGING_KINDS) == {"pluck"}
    old = config_for_mix("finetune", ("whistle", "hum"), "room")
    new = config_for_mix("finetune", CLASSES, "room")
    assert old.p_mic_pluck == old.p_synth_pluck == old.p_pluck_shift == 0
    share = old.p_mic_whistle + old.p_ext_whistle + old.p_synth_whistle
    share += old.p_mic_hum + old.p_ext_hum + old.p_synth_hum
    assert new.p_mic_pluck + new.p_synth_pluck == pytest.approx(share / 3)
    assert new.p_ext_whistle == pytest.approx(old.p_ext_whistle * 2 / 3)
    assert new.p_pluck_shift > 0 and new.eval_config().p_pluck_shift == 0
    assert label_width(("whistle", "hum"), ("speech",)) == 3
    assert label_width(CLASSES, ("speech",)) == 4 + POLY_WIDTH
    notes, flags, ignore = poly_columns(CLASSES, ("speech",), "pluck")
    assert (notes.start, flags.start, ignore.start, ignore.stop) == (4, 12, 20, 32)


def _only_pluck(**kw):
    quiet = {"p_interferer": 0.0, "p_reverb": 0.0, "p_eq": 0.0, "p_saturate": 0.0}
    none = {f"p_{s}_{c}": 0.0 for s in ("mic", "ext", "synth") for c in ("whistle", "hum")}
    return config_for_mix("mic", CLASSES, **{**quiet, **none, **kw})


def test_pluck_example_labels_follow_the_audio():
    """Synthetic notes: where the labels say a note starts, the spectrogram has a peak at
    that pitch; chords and notes plucked again are in there; nothing is on a scale."""
    cfg = _only_pluck(p_mic_pluck=0.0, p_synth_pluck=1.0, p_pluck_again=0.4)
    gen = ExampleGenerator(FE, TrainingSources(), cfg)
    freqs = gen.axis.freqs
    notes_c, flags_c, _ = poly_columns(cfg.classes, cfg.aux, "pluck")
    rng = np.random.default_rng(0)
    n_onsets, chords, pitches = 0, 0, []
    for _ in range(8):
        x, y = gen.example(rng)
        assert y.shape == (len(x), label_width(cfg.classes)) and not y[:, :2].any()
        assert set(np.unique(y[:, 2])) <= {-1.0, 0.0, 1.0}
        assert ((y[:, notes_c] > 0).any(1) == (y[:, 2] == 1)).all()
        starts = np.argwhere(y[:, flags_c] > 0)
        chords += sum(np.bincount(starts[:, 0]) > 1) if len(starts) else 0
        for f, k in starts:
            hz = y[f, notes_c][k]
            assert hz > 0
            pitches.append(hz)
            if f + 6 >= len(x):
                continue
            b = int(np.argmin(np.abs(freqs - hz)))
            after = x[f + 2 : f + 6, max(b - 1, 0) : b + 2].max()
            assert after > np.median(x[f + 2 : f + 6]) + 15, (f, hz)
            n_onsets += 1
    assert n_onsets > 20
    cents = 1200 * np.log2(np.array(pitches) / 440.0) % 100
    assert np.std(np.minimum(cents, 100 - cents)) > 8  # not on the equal-tempered grid
    # the same note again while it rings: its earlier column ends where the new one starts
    assert len(pitches) > len({round(p, 1) for p in pitches})


def _kalimba_store(tmp_path):
    """Three single-note clips and a chord of two equally loud notes, labelled `kalimba`."""
    paths = Paths(tmp_path).ensure()
    store = RecordingStore(paths.recordings)
    rng = np.random.default_rng(1)

    def clip(*hzs):
        n = int(2.5 * SR)
        x = 3.5e-4 * rng.standard_normal(n)
        for hz in hzs:
            note = synth_pluck(SR, rng, hz, 0.0056 * hz**1.37, "tine").audio
            x[int(0.6 * SR) : int(0.6 * SR) + len(note)] += 0.05 * note[: n - int(0.6 * SR)]
        return x.astype(np.float32)

    singles = [311.0, 467.0, 698.0]
    for hz in singles:
        store.add(clip(hz), SR, label="kalimba", split="train")
    store.add(clip(350.0, 520.0), SR, label="kalimba", split="train")
    return paths, store, singles


def test_mic_single_note_clips_are_the_pluck_positives(tmp_path):
    paths, store, singles = _kalimba_store(tmp_path)
    cfg = _only_pluck(p_mic_pluck=1.0, p_synth_pluck=0.0, p_pluck_shift=1.0)
    src = collect_sources(FE, ("train",), store, paths.label_cache, config=cfg, workers=0)
    assert sorted(round(c.hz) for c in src.mic_plucks) == singles  # the chord is not used
    assert src.summary()["mic_pluck_notes"] == 3 and src.has_positives()
    # a model without the class does not look at these recordings at all
    plain = config_for_mix("mic", ("whistle", "hum"))
    other = collect_sources(FE, ("train",), store, paths.label_cache, config=plain, workers=0)
    assert not other.mic_plucks and "mic_pluck_notes" not in other.summary()

    # every note of an example is played at the same other speed: the instrument is another
    # one, still in tune with itself
    gen = ExampleGenerator(FE, src, cfg, paths.root)
    notes_c, flags_c, _ = poly_columns(cfg.classes, cfg.aux, "pluck")
    rng = np.random.default_rng(2)
    shifts = []
    for _ in range(4):
        _, y = gen.example(rng)
        hz = y[:, notes_c][y[:, flags_c] > 0]
        # one ratio fits all of them: each labelled pitch is some single note times it
        best = None
        for s in singles:
            r = hz[0] / s
            if all(min(abs(np.log(h / (q * r))) for q in singles) < 0.002 for h in hz):
                best = r
        assert best is not None, hz
        shifts.append(best)
    assert len({round(s, 3) for s in shifts}) > 1  # and it differs from example to example
    assert all(2 ** (-7.01 / 12) <= s <= 2 ** (7.01 / 12) for s in shifts)


# --------------------------------------------------------------------------- model + training

torch = pytest.importorskip("torch")


def test_targets_hold_several_pitches_and_the_onsets():
    from whistle_house.ml.train import _all_targets, _targets

    freqs = ExampleGenerator(FE, TrainingSources(), _only_pluck()).axis.freqs
    y = np.zeros((1, 40, label_width(CLASSES)), np.float32)
    notes_c, flags_c, ignore_c = poly_columns(CLASSES, (), "pluck")
    a, b, c = float(freqs[40]), float(freqs[60]), float(freqs[90])
    y[0, 10:30, notes_c.start], y[0, 10:25, notes_c.start + 1] = a, b
    y[0, 10, flags_c.start] = y[0, 10, flags_c.start + 1] = 1
    y[0, 8:20, ignore_c.start] = c
    y[0, 10:30, 2], y[0, 30:36, 2] = 1, -1
    y[0, 0:5, 0] = float(freqs[20])  # a whistle earlier in the same example
    assert "onset" not in _all_targets(y, CLASSES, (), freqs)
    t = _all_targets(y, CLASSES, (), freqs, ("pluck",))
    pres, sal = _targets(y[..., :3], freqs)
    np.testing.assert_array_equal(t["pres"][..., :2], pres[..., :2])  # the other classes: as ever
    np.testing.assert_array_equal(t["sal"][..., :2, :], sal[..., :2, :])
    assert t["pres"][0, 12, 2] == 1 and t["pres_w"][0, 32, 2] == 0 and t["pres_w"][0, 5, 2] == 1
    assert t["sal"][0, 12, 2, 40] == t["sal"][0, 12, 2, 60] == 1.0  # two bumps in one frame
    assert t["sal"][0, 27, 2, 60] == 0 and t["sal"][0, 27, 2, 40] == 1.0
    assert t["sal_w"][0, 12, 2, 90] == 0 and t["sal_w"][0, 12, 2, 50] == 1  # ignored / judged
    assert not t["sal_w"][0, 5, 2].any()  # no note sounding: the pitch map is not judged
    assert t["onset"].shape == (1, 40, 1, len(freqs))
    assert t["onset"][0, 10, 0, 40] == t["onset"][0, 10, 0, 60] == 1.0
    assert t["onset"][0, 9, 0, 40] == t["onset"][0, 11, 0, 40] == 0.5
    assert t["onset"][0, 13, 0].max() == 0 and t["onset_w"][0, 13, 0, 40] == 1
    assert t["onset_w"][0, 9, 0, 90] == 0  # where the ignored tone begins
    assert t["onset_w"][0, 5, 0].all()  # every other frame is judged: a start comes from nothing


def test_onset_targets_of_a_whistle_or_hum_are_where_an_event_would_start():
    from whistle_house.ml.train import _all_targets, _mono_onsets

    freqs = ExampleGenerator(FE, TrainingSources(), _only_pluck()).axis.freqs
    a, b = float(freqs[40]), float(freqs[60])
    f0 = np.zeros((1, 60), np.float32)
    f0[0, 0:5] = a  # already sounding when the window starts: not a start, not judged
    f0[0, 10:20] = a  # a note after silence
    f0[0, 20:30] = b  # the pitch jumps: the tracker starts a new event
    f0[0, 31:35] = b  # back after one frame: the tracker bridges it, so no start
    f0[0, 45:50] = a * 1.02  # a small step is the same note ...
    f0[0, 50:55] = a
    t = _mono_onsets(f0, freqs)
    starts = np.argwhere(~np.isnan(t["onset_bins"][0, :, 0]))[:, 0]
    assert list(starts) == [10, 20, 45]
    assert t["onset"][0, 10, 40] == 1.0 and t["onset"][0, 20, 60] == 1.0
    assert t["onset"][0, 9, 40] == t["onset"][0, 11, 40] == 0.5
    assert t["onset_w"][0, 0, 40] == 0 and t["onset_w"][0, 31, 60] == 0
    assert t["onset_w"][0, 12].all() and t["onset"][0, 31].max() == 0
    # in the label array: one onset map per class asked for, in the classes' order
    y = np.zeros((1, 60, label_width(CLASSES)), np.float32)
    y[0, :, 0] = f0[0]
    both = _all_targets(y, CLASSES, (), freqs, ("whistle", "pluck"))
    assert both["onset"].shape == (1, 60, 2, len(freqs))
    np.testing.assert_array_equal(both["onset"][:, :, 0], t["onset"])
    assert both["onset"][:, :, 1].max() == 0


def _net(classes=("whistle", "hum"), onsets=()):
    from whistle_house.ml.model import ARCHS, WhistleNet, WhistleNetConfig, log_bins_per_octave

    freqs = ExampleGenerator(FE, TrainingSources(), _only_pluck()).axis.freqs
    arch = {**ARCHS["harmonic"], "classes": classes, "onsets": onsets}
    torch.manual_seed(0)
    cfg = WhistleNetConfig(n_bins=len(freqs), bins_per_octave=log_bins_per_octave(freqs), **arch)
    return WhistleNet(cfg).eval()


def test_onset_output_is_added_without_changing_what_a_model_had():
    from whistle_house.ml.model import add_classes

    old = _net()
    new = add_classes(old, CLASSES, ("pluck",))
    assert new.cfg.classes == CLASSES and new.cfg.onsets == ("pluck",)
    assert add_classes(new, CLASSES, ("pluck",)) is new
    x = torch.randn(1, 50, old.cfg.n_bins)
    with torch.no_grad():
        (p0, s0), (p1, s1) = old(x), new(x)
    assert p1.shape[-1] == 3 and s1.shape[2] == 4  # three pitch maps, then the onset map
    torch.testing.assert_close(p1[..., :2], p0)
    torch.testing.assert_close(s1[:, :, :2], s0)
    assert torch.sigmoid(s1[:, :, 3]).max() < 0.2  # onsets start from "no"
    with pytest.raises(ValueError, match="go after"):
        add_classes(old, ("pluck", "whistle", "hum"), ("pluck",))
    # streaming in pieces == one pass, with the extra map
    with torch.no_grad():
        full_p, full_s = new.forward_causal(x)
        state, parts = new.init_state(), []
        for chunk in torch.split(x, [7, 1, 20, 22], dim=1):
            p, s, state = new.forward_stream(chunk, state)
            parts.append((p, s))
    torch.testing.assert_close(torch.cat([p for p, _ in parts], 1), full_p, atol=1e-5, rtol=0)
    torch.testing.assert_close(torch.cat([s for _, s in parts], 1), full_s, atol=1e-5, rtol=0)


def _feed(tracker, frames):
    """frames: per frame (pitches sounding, pitches starting) -> the events, in order."""
    events = []
    for i, (cands, onsets) in enumerate(frames):
        events += tracker.step(0.01 * i, [(hz, 0.9) for hz in cands], list(onsets))
    return sorted(events + tracker.flush(), key=lambda e: (e.start, e.median_hz()))


def test_ringing_tracker_chords_and_notes_plucked_again():
    key = lambda evs: [(round(e.start, 2), round(e.end, 2), round(e.median_hz())) for e in evs]
    # a chord: two notes from the same pluck, each its own event from its onset
    chord = [((300.0, 400.0), (300.0, 400.0) if i in (2, 3) else ()) for i in range(40)]
    evs = _feed(RingingTracker(), chord + [((), ())] * 6)
    assert key(evs) == [(0.02, 0.39, 300), (0.02, 0.39, 400)] and evs[0].kind == "pluck"
    # the same pitch rings on and is plucked again: two events, the second from its onset
    again = [((300.0,), (300.0,) if i in (1, 2, 30, 31) else ()) for i in range(60)]
    assert key(_feed(RingingTracker(), again)) == [(0.01, 0.29, 300), (0.3, 0.59, 300)]
    # an onset one frame before the pitch shows: the note starts at the onset
    early = [((), (500.0,))] + [((500.0,), ())] * 20
    assert key(_feed(RingingTracker(), early)) == [(0.0, 0.2, 500)]
    # a pitch that was never plucked is no note (a whistle, a tone that rings along) ...
    steady = [((300.0,), ())] * 40
    assert _feed(RingingTracker(), steady) == []
    # ... unless the checkpoint has no onset output to ask
    assert key(_feed(RingingTracker(needs_onset=False), steady)) == [(0.0, 0.39, 300)]
    # an onset with no pitch after it is forgotten; too short a note is dropped
    assert _feed(RingingTracker(), [((), (300.0,))] + [((), ())] * 8 + steady) == []
    assert _feed(RingingTracker(), [((300.0,), (300.0,))] * 3 + [((), ())] * 8) == []
    # notes still sounding are reported as active, for a recognizer that fires on a tail
    tr = RingingTracker()
    for i, (cands, onsets) in enumerate(chord[:20]):
        tr.step(0.01 * i, [(hz, 0.9) for hz in cands], list(onsets))
    assert sorted(round(e.median_hz()) for e in tr.active()) == [300, 400]


def test_train_pluck_class_then_detect_and_export(tmp_path):
    """A (barely) trained model with the class: metrics, a fine-tune that adds the class to
    a checkpoint without it, events the same in any chunk size, and the ONNX export."""
    from whistle_house.ml.model import load_checkpoint, save_checkpoint
    from whistle_house.ml.train import TrainConfig, train

    paths, _, _ = _kalimba_store(tmp_path)
    tiny = {"epochs": 1, "steps_per_epoch": 2, "batch_size": 2, "val_examples": 4, "device": "cpu"}
    cfg = TrainConfig(**tiny, arch="harmonic", add_classes=["pluck"], onsets=["all"], workers=0)
    train(LOG_SPEC, paths, "pl", cfg)
    status = json.loads((paths.models / "pl.json").read_text())
    assert status["classes"] == list(CLASSES) and status["data"]["train"]["mic_pluck_notes"] == 3
    assert status["onsets"] == list(CLASSES)  # asked for all; pluck would have one anyway
    last = status["history"][-1]
    assert {"f1", "pluck_f1", "pluck_recall", "pluck_onset_f1", "pluck_overtone_rate"} <= set(last)
    assert {"mic_train_pluck_f1", "whistle_f1", "hum_false_positive_rate"} <= set(last)
    assert {"whistle_onset_f1", "hum_onset_recall"} <= set(last) and "onset_f1" not in last
    model, ck = load_checkpoint(paths.models / "pl.pt")
    assert model.cfg.onsets == CLASSES

    # a checkpoint without the class gets it added, and is validated first as it is
    train(LOG_SPEC, paths, "wh", TrainConfig(**tiny, arch="harmonic", workers=0))
    grown = TrainConfig(**tiny, init_from="wh", add_classes=["pluck"], workers=0)
    train(LOG_SPEC, paths, "wh-pl", grown)
    status = json.loads((paths.models / "wh-pl.json").read_text())
    assert status["classes"] == list(CLASSES) and status["history"][0]["epoch"] == 0
    assert load_checkpoint(paths.models / "wh-pl.pt")[0].cfg.onsets == ("pluck",)
    with pytest.raises(ValueError, match="not classes"):
        train(
            LOG_SPEC, paths, "bad", TrainConfig(**tiny, arch="harmonic", onsets=["song"], workers=0)
        )

    # Detection: make the untrained outputs fire, then compare chunk sizes and backends
    with torch.no_grad():
        model.presence.bias.fill_(0.6)
        model.presence.weight[2].zero_()
        model.presence.bias[2] = 3.0
        model.salience.bias[2:] = 1.0  # the pluck pitch map and the three onset maps
    save_checkpoint(paths.models / "pl.pt", model, (ck["norm"]["mean"], ck["norm"]["std"]), FE, {})
    rng = np.random.default_rng(5)
    audio = 3.5e-4 * rng.standard_normal(3 * SR)
    for t0, hz in ((0.5, 330.0), (0.5, 440.0), (1.4, 330.0)):
        note = 0.05 * synth_pluck(SR, rng, hz, 20.0, "tine").audio
        audio[int(t0 * SR) : int(t0 * SR) + len(note)] += note[: len(audio) - int(t0 * SR)]
    audio = audio.astype(np.float32)

    def run(chunk, **params):
        det = StageSpec(name="learned", params={"checkpoint": "pl.pt", **params})
        spec = LOG_SPEC.model_copy(update={"chunk_size": chunk, "detector": det})
        return Pipeline(spec, data_dir=paths.root).analyze(audio)

    def key(r):
        return sorted((e.kind, round(e.start, 3), round(e.end, 3), e.median_hz()) for e in r.events)

    def same(x, y):  # the same events, pitches to float round-off
        kinds = [e[:3] for e in x] == [e[:3] for e in y]
        return kinds and np.allclose([e[3] for e in x], [e[3] for e in y], rtol=1e-4)

    a, b = run(4096), run(700)
    assert same(key(a), key(b)) and "pluck" in {e.kind for e in a.events}
    assert set(a.kind_scores) == set(CLASSES)
    # the onset output of every kind is reported for display, the same in any chunk size
    assert set(a.onsets) == set(CLASSES) and all(a.onsets[k] for k in CLASSES)

    def sure(r, k):  # to float round-off: leave out the peaks that sit on the threshold
        return [(round(t, 3), hz) for t, hz, prob in r.onsets[k] if prob > 0.52]

    def same_onsets(x, y):  # pitches to float round-off (a peak can sit on a .5 Hz boundary)
        return [t for t, _ in x] == [t for t, _ in y] and np.allclose(
            [hz for _, hz in x], [hz for _, hz in y], rtol=1e-4
        )

    assert all(same_onsets(sure(a, k), sure(b, k)) for k in CLASSES)
    t, hz, prob = a.onsets["whistle"][0]
    assert -0.1 <= t <= 3 and 60 <= hz <= 4000 and 0.5 <= prob <= 1
    assert not same(key(run(4096, needs_onset=False)), key(a))
    assert {e.kind for e in run(4096, kinds=["whistle", "hum"]).events} <= {"whistle", "hum"}

    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from whistle_house.ml.export import OnnxStream, export_onnx

    out = export_onnx(paths.models / "pl.pt")
    assert OnnxStream(out).onsets == CLASSES
    assert same(key(run(4096, backend="onnx")), key(a))
