"""Synthetic plucked notes, v2 (``augment.PluckVoice``; 2026-12-14): one voice per example,
slower attacks, a thump that shrinks less than the note, a tine overtone that dies by its own
frequency; ``voice=None`` / ``pluck_synth="v1"`` is the synthesiser of 2026-12-04 unchanged."""

from dataclasses import replace

import numpy as np
import pytest

from whistle_house.data import training
from whistle_house.data.augment import (
    PluckVoice,
    draw_pluck_voice,
    synth_pluck,
    thump_gain,
    thump_level_db,
)
from whistle_house.data.training import (
    ExampleGenerator,
    GeneratorConfig,
    TrainingSources,
    config_for_mix,
    poly_columns,
)
from whistle_house.pipeline import PipelineSpec, StageSpec

SR = 44100
FE = PipelineSpec(transform=StageSpec(name="stft_log"), filters=[]).frontend_dict()
CLASSES = ("whistle", "hum", "pluck")


def _level_db(x: np.ndarray, hz: float, t0: float, t1: float) -> float:
    seg = x[int(t0 * SR) : int(t1 * SR)]
    t = np.arange(len(seg)) / SR
    return 20 * np.log10(abs(np.dot(seg, np.exp(-2j * np.pi * hz * t))) / len(seg) + 1e-12)


def _voices(n: int, seed: int = 0) -> list[PluckVoice]:
    rng = np.random.default_rng(seed)
    return [draw_pluck_voice(rng) for _ in range(n)]


def test_v1_is_unchanged():
    """No voice: the same numbers as before v2 existed (pinned from the code of 2026-12-04),
    and soft_db changes nothing."""
    for family, total in (("tine", 12583.038), ("string", 13417.165)):
        rng_a, rng_b = np.random.default_rng(0), np.random.default_rng(0)
        a = synth_pluck(SR, rng_a, 300.0, 20.0, family).audio
        b = synth_pluck(SR, rng_b, 300.0, 20.0, family, voice=None, soft_db=9.0).audio
        np.testing.assert_array_equal(a, b)
        assert rng_a.random() == rng_b.random()  # the same random numbers consumed
        assert float(np.abs(a).sum()) == pytest.approx(total, rel=1e-6)


@pytest.mark.parametrize("family", ["tine", "string"])
def test_v2_note_is_at_its_pitch_dies_at_its_rate_and_starts_at_the_pluck(family):
    hz, rate = 300.0, 15.0
    for k, voice in enumerate(_voices(6, seed=4)):
        note = synth_pluck(SR, np.random.default_rng(k), hz, rate, family, voice=voice)
        x = note.audio.astype(np.float64)
        assert note.hz == hz and note.rate == rate and len(x) == 4 * SR
        early, late = _level_db(x, hz, 0.2, 0.4), _level_db(x, hz, 1.2, 1.4)
        assert early - late == pytest.approx(15.0, abs=1.5)  # 1 s at 15 dB/s
        # the strongest tone that lasts is the fundamental
        tail = x[int(1.5 * SR) : int(2.0 * SR)] * np.hanning(int(0.5 * SR))
        f = np.fft.rfftfreq(len(tail), 1 / SR)
        assert abs(f[np.argmax(np.abs(np.fft.rfft(tail)))] - hz) < 4
        # sample 0 is the pluck: sound from the first millisecond
        assert np.abs(x[: int(0.001 * SR)]).max() > 1e-3 * np.abs(x).max()
    with pytest.raises(ValueError):
        synth_pluck(SR, np.random.default_rng(0), 300.0, 30.0, "reed", voice=_voices(1)[0])


def test_v2_partials_rise_slower_than_v1():
    """With a slow voice the fundamental is still well under its envelope 5 ms in."""
    voice = replace(_voices(1)[0], rise_s=0.04, thump_db=-60.0, thump_slope=1.0)
    x = synth_pluck(SR, np.random.default_rng(0), 400.0, 10.0, "tine", voice=voice).audio
    assert _level_db(x, 400.0, 0.0, 0.01) < _level_db(x, 400.0, 0.1, 0.11) - 4


def test_soft_db_makes_the_thump_relatively_louder_and_it_is_short():
    voice = replace(_voices(1)[0], thump_db=-20.0, thump_slope=0.5, thump_tau_s=0.01)
    assert thump_level_db(voice, 10.0) == pytest.approx(-15.0)
    assert thump_level_db(voice, 80.0) == 18.0  # at most +18 dB over the fundamental
    loud = synth_pluck(SR, np.random.default_rng(1), 300.0, 20.0, "tine", voice=voice)
    soft = synth_pluck(SR, np.random.default_rng(1), 300.0, 20.0, "tine", voice=voice, soft_db=10)
    d = soft.audio.astype(np.float64) - loud.audio  # only the thump differs: 10^(-15/20) - ...
    assert np.abs(d).max() == pytest.approx(10 ** (-15 / 20) - 10 ** (-20 / 20), rel=1e-3)
    energy = np.cumsum(d**2) / np.sum(d**2)
    assert np.searchsorted(energy, 0.99) / SR < 0.010 + 5 * 0.01  # attack + 5 time constants


def test_voice_draws_cover_the_ranges():
    """Centred on the one kalimba measured (2026-12-14, probe/RESULTS.md "thump and rise
    recentred"), with the wide ends kept for instruments and players never heard."""
    vs = _voices(400)
    db = np.array([v.thump_db for v in vs])
    tau = np.array([v.thump_tau_s for v in vs])
    slope = np.array([v.thump_slope for v in vs])
    # thump: -32..+12 dB re the fundamental, most of it -15..+8 (the kalimba's thump is
    # about level with its fundamental), but quiet thumps still occur
    assert -32 <= db.min() < -26 and 8 < db.max() <= 12
    assert -7 < np.median(db) < 0 and np.mean(db < -20) > 0.05
    assert 0.003 <= tau.min() < 0.004 and 0.025 < tau.max() <= 0.03
    # how much the thump falls per dB of note: real 0.36-0.55 near the middle, 0.1-1 drawn
    assert 0.1 <= slope.min() < 0.2 and 0.9 < slope.max() <= 1.0
    assert 0.4 < np.median(slope) < 0.6
    rise = np.array([v.rise_s for v in vs])
    assert 0.002 <= rise.min() < 0.003 and 0.03 < rise.max() <= 0.04
    # the overtone's rise: real ~16 ms to -1 dB near the middle; fast (2 ms) and slow ends
    ot = np.array([v.overtone_rise_s for v in vs])
    assert 0.002 <= ot.min() < 0.004 and 0.05 < ot.max() <= 0.08
    assert 0.012 < np.median(ot) < 0.024
    assert 0.35 < np.mean([v.high_ratio > 0 for v in vs]) < 0.65
    assert 0.6 < np.mean([v.harmonics for v in vs]) < 0.8
    # the thump runs from a thud to a click: its centroid within 60 Hz-4 kHz
    f = np.fft.rfftfreq(8192, 1 / SR)
    band = (f >= 60) & (f <= 4000)
    gains = [thump_gain(SR, 8192, v)[band] ** 2 for v in vs]
    cent = np.array([float((f[band] * g).sum() / g.sum()) for g in gains])
    assert np.mean(cent < 350) > 0.02 and np.percentile(cent, 95) > 2500
    assert 1000 < np.median(cent) < 2000
    # ... and a bright one reaches 8 kHz: share of its 60 Hz-8 kHz energy above 4 kHz
    wide, top = (f >= 60) & (f <= 8000), (f > 4000) & (f <= 8000)
    hi = np.array(
        [
            (thump_gain(SR, 8192, v)[top] ** 2).sum() / (thump_gain(SR, 8192, v)[wide] ** 2).sum()
            for v in vs
        ]
    )
    assert np.percentile(hi, 90) > 0.3 and np.percentile(hi, 10) < 0.05


def test_v2_rise_is_half_way_at_about_half_its_time():
    """(1 - exp(-t / tau))^2: -6 dB at 0.43 of the time to -1 dB (real notes ~0.5; the plain
    1 - exp rise was at 0.31). Measured on the fundamental alone, no thump."""
    voice = replace(
        _voices(1)[0],
        rise_s=0.02,
        thump_db=-200.0,
        thump_slope=1.0,
        harmonics=False,
        high_ratio=0.0,
    )
    hz = 1000.0
    x = synth_pluck(SR, np.random.default_rng(2), hz, 1.0, "tine", max_s=0.2, voice=voice).audio
    # the fundamental's envelope: |analytic signal| of the band hz +- 300 Hz (the overtone
    # is 4 kHz away), zero-padded on both sides so the filter cannot wrap around
    pad = SR // 2
    y = np.concatenate([np.zeros(pad), x.astype(np.float64), np.zeros(pad)])
    Y = np.fft.fft(y)
    f = np.fft.fftfreq(len(y), 1 / SR)
    Y[np.abs(f - hz) > 300] = 0  # keeps the positive side only: the analytic signal / 2
    env = 2 * np.abs(np.fft.ifft(Y))[pad : pad + len(x)]
    peak = env[int(0.06 * SR) : int(0.08 * SR)].max()
    t6 = np.flatnonzero(env >= peak / 2)[0] / SR
    t1 = np.flatnonzero(env >= peak * 10 ** (-1 / 20))[0] / SR
    assert 0.35 < t6 / t1 < 0.5
    assert 0.012 < t1 < 0.032  # rise_s 20 ms x U(0.7, 1.4)


def _overtone(x: np.ndarray, hz: float) -> tuple[float, float]:
    """(level of the strongest partial at 5.2-7x hz re the fundamental, extrapolated to the
    pluck, dB; its decay, dB/s), from 10 ms windows 45-95 ms after the pluck."""
    times = np.arange(0.045, 0.1, 0.01)
    n = int(0.01 * SR)
    win = np.hanning(n)
    f = np.fft.rfftfreq(n, 1 / SR)
    sel = (f > 5.2 * hz) & (f < 7.0 * hz)
    ot, f0 = [], []
    for t0 in times:
        spec = np.abs(np.fft.rfft(x[int(t0 * SR) : int(t0 * SR) + n] * win))
        ot.append(20 * np.log10(spec[sel].max() + 1e-12))
        f0.append(20 * np.log10(spec[np.argmin(abs(f - hz))] + 1e-12))
    slope, at0 = np.polyfit(times + 0.005, ot, 1)
    _, f_at0 = np.polyfit(times + 0.005, f0, 1)
    return float(at0 - f_at0), float(-slope)


def test_tine_overtone_is_often_as_loud_as_the_note_and_dies_by_its_frequency():
    rng = np.random.default_rng(3)
    level, decay = {200.0: [], 500.0: []}, {200.0: [], 500.0: []}
    for k, voice in enumerate(_voices(300, seed=7)):
        # fast rises, so that the windows 45-95 ms in see the decay and not the rise
        voice = replace(
            voice,
            thump_db=-80.0,
            thump_slope=1.0,
            harmonics=False,
            high_ratio=0.0,
            rise_s=0.004,
            overtone_rise_s=0.004,
        )
        hz = 200.0 if k % 2 else 500.0
        x = synth_pluck(SR, rng, hz, 15.0, "tine", max_s=0.2, voice=voice).audio
        db, r = _overtone(x.astype(np.float64), hz)
        level[hz].append(db)
        decay[hz].append(r)
    both = np.concatenate([level[200.0], level[500.0]])
    assert np.mean(both >= -3) >= 0.25  # real low tines: -3..+2 dB at the start
    # dB/s per kHz of its own frequency: 2.5x the frequency, about 2.5x the decay
    assert np.median(decay[500.0]) > 1.8 * np.median(decay[200.0])
    assert 30 <= np.percentile(decay[200.0], 5) and np.percentile(decay[500.0], 95) < 900


# --------------------------------------------------------------------------- generator


def _only_pluck(**kw):
    quiet = {"p_interferer": 0.0, "p_reverb": 0.0, "p_eq": 0.0, "p_saturate": 0.0}
    none = {f"p_{s}_{c}": 0.0 for s in ("mic", "ext", "synth") for c in ("whistle", "hum")}
    return config_for_mix("mic", CLASSES, **{**quiet, **none, **kw})


def test_pluck_synth_is_checked_and_kept_for_validation():
    assert GeneratorConfig().pluck_synth == "v2"
    with pytest.raises(ValueError, match="pluck_synth"):
        GeneratorConfig(pluck_synth="v3")
    with pytest.raises(ValueError, match="pluck_synth"):
        config_for_mix("pretrain", CLASSES, "room", pluck_synth="kalimba")
    cfg = config_for_mix("finetune", CLASSES, "room", pluck_synth="v1")
    assert cfg.eval_config().pluck_synth == "v1"


def test_v1_and_v2_differ_only_in_pluck_examples():
    v1 = config_for_mix("pretrain", CLASSES, "room", pluck_synth="v1")
    v2 = config_for_mix("pretrain", CLASSES, "room", pluck_synth="v2")
    g1, g2 = (
        ExampleGenerator(FE, TrainingSources(), v1),
        ExampleGenerator(FE, TrainingSources(), v2),
    )
    same = differ = 0
    for seed in range(40):
        x1, y1 = g1.example(np.random.default_rng(seed))
        x2, y2 = g2.example(np.random.default_rng(seed))
        if np.array_equal(x1, x2) and np.array_equal(y1, y2):
            same += 1
            continue
        differ += 1
        assert (y1[:, 2] != 0).any() and (y2[:, 2] != 0).any(), seed  # both pluck examples
    assert same > 10 and differ > 3
    # recipes without the class never look at the setting
    a = config_for_mix("pretrain", ("whistle", "hum"), "room", pluck_synth="v1")
    b = config_for_mix("pretrain", ("whistle", "hum"), "room", pluck_synth="v2")
    ga, gb = ExampleGenerator(FE, TrainingSources(), a), ExampleGenerator(FE, TrainingSources(), b)
    for seed in range(5):
        xa, ya = ga.example(np.random.default_rng(seed))
        xb, yb = gb.example(np.random.default_rng(seed))
        assert np.array_equal(xa, xb) and np.array_equal(ya, yb)


def test_v2_labels_follow_the_audio():
    """As test_pluck_training's example-level check, on v2 notes (louder thumps, slower
    rises, ring-along tones that die slowly)."""
    cfg = _only_pluck(p_mic_pluck=0.0, p_synth_pluck=1.0, p_pluck_again=0.4, pluck_synth="v2")
    gen = ExampleGenerator(FE, TrainingSources(), cfg)
    freqs = gen.axis.freqs
    notes_c, flags_c, _ = poly_columns(cfg.classes, cfg.aux, "pluck")
    rng = np.random.default_rng(0)
    n_onsets = 0
    for _ in range(8):
        x, y = gen.example(rng)
        assert set(np.unique(y[:, 2])) <= {-1.0, 0.0, 1.0}
        assert ((y[:, notes_c] > 0).any(1) == (y[:, 2] == 1)).all()
        for f, k in np.argwhere(y[:, flags_c] > 0):
            hz = y[f, notes_c][k]
            if f + 6 >= len(x):
                continue
            b = int(np.argmin(np.abs(freqs - hz)))
            after = x[f + 2 : f + 6, max(b - 1, 0) : b + 2].max()
            assert after > np.median(x[f + 2 : f + 6]) + 15, (f, hz)
            n_onsets += 1
    assert n_onsets > 20


def test_v2_chords_hold_no_note_on_another_ones_overtone(monkeypatch):
    seen: dict = {}
    real_voice, real_synth = training.draw_pluck_voice, training.synth_pluck

    def voice(rng):
        seen["voice"] = real_voice(rng)
        return seen["voice"]

    def synth(*a, **kw):
        seen["family"] = a[4] if len(a) > 4 else kw.get("family", "tine")
        return real_synth(*a, **kw)

    monkeypatch.setattr(training, "draw_pluck_voice", voice)
    monkeypatch.setattr(training, "synth_pluck", synth)
    cfg = _only_pluck(p_synth_pluck=1.0, pluck_chord=(0.0, 0.3, 0.7), pluck_synth="v2")
    gen = ExampleGenerator(FE, TrainingSources(), cfg)
    rng = np.random.default_rng(0)
    chords = 0
    for _ in range(60):
        _, notes, _ = gen._pluck_notes(gen.sr * 4, rng, mic=False)
        if seen["family"] != "tine":
            continue
        ratio = seen["voice"].overtone_ratio
        notes = sorted(notes)
        groups, cur = [], [notes[0]]
        for nt in notes[1:]:  # a pluck's notes start within pluck_strum_s, plucks 0.12 s apart
            if nt[0] - cur[0][0] <= cfg.pluck_strum_s + 1e-9:
                cur.append(nt)
            else:
                groups.append(cur)
                cur = [nt]
        groups.append(cur)
        for g in groups:
            chords += len(g) > 1
            for a in g:
                for b in g:
                    if a is not b:
                        assert abs(12 * np.log2(a[3] / (b[3] * ratio))) >= 0.8, (a, b, ratio)
    assert chords > 30
