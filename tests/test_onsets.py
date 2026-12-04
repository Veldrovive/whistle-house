"""score_align on notes that ring (plucked strings, kalimba): onsets, chords, exact pitch.

Performances come from ``data/perform.perform_plucked``: one event per note, one pitch each,
ringing on over the next notes, chords started together or strummed.
"""

import numpy as np
import pytest

from whistle_house.data.perform import (
    FRAME_S,
    Style,
    detect_curve,
    perform,
    perform_plucked,
    stream_events,
)
from whistle_house.stages.base import StageContext
from whistle_house.stages.recognizers.onsets import Onset, group_onsets
from whistle_house.stages.recognizers.score_align import ScoreAlignRecognizer, prepare_score
from whistle_house.tunes import Score, ScoreNote, Tune, TuneLibrary

SR = 44100


def score(notes, bpm=100.0, exact=None) -> Score:
    """[(pitch, beats) or ((pitch, pitch, ...), beats) for a chord or (None, beats), ...]"""
    out = []
    for p, b in notes:
        if isinstance(p, tuple):
            out.append(ScoreNote(pitch=p[0], chord=list(p[1:]), beats=b))
        else:
            out.append(ScoreNote(pitch=p, beats=b))
    sc = Score(tempo_bpm=bpm, notes=out)
    if exact is not None:
        sc = sc.model_copy(update={"exact_pitch": True, "exact_tolerance": exact})
    return sc


ARPEGGIO = score([(60, 1), (64, 1), (67, 1), (72, 2)])
KNOCK = score([(67, 0.5), (67, 0.5), (67, 0.5), (63, 2)])
CADENCE = score([((60, 64, 67), 1), ((60, 65, 69), 1), ((59, 62, 67), 1), ((60, 64, 67), 2)])
STOPS = score([((62, 69), 1), (66, 0.5), ((57, 64), 1.5)])  # double stops round one note
TUNES = {"arpeggio": ARPEGGIO, "knock": KNOCK, "cadence": CADENCE, "stops": STOPS}


def recognizer(tmp_path, tunes=None, **params) -> ScoreAlignRecognizer:
    lib = TuneLibrary(tmp_path / f"tunes-{len(list(tmp_path.iterdir()))}.json")
    for name, sc in (tunes or TUNES).items():
        lib.put(Tune(name=name, score=sc))
    return ScoreAlignRecognizer(ScoreAlignRecognizer.Config(**params), StageContext(SR, tunes=lib))


def play(rec, events, chunk_s=8 * FRAME_S, flush=True):
    rec.reset()
    matches, now = [], 0.0
    for now, finished, active in stream_events(events, chunk_s):
        matches += rec.process(finished, now, active)
    return matches + (rec.flush(now) if flush else [])


def pluck(rec, sc, style=None, seed=0, **how):
    return play(rec, perform_plucked(sc, style or Style(), np.random.default_rng(seed), **how))


def names(matches):
    return [m.tune_name for m in matches]


# --------------------------------------------------------------------------- pieces


def test_chord_pitches_are_tidied():
    n = ScoreNote(pitch=64, chord=[67, 60, 64, 67])
    assert n.chord == [60, 67] and n.pitches() == [60, 64, 67]
    assert ScoreNote(pitch=None, chord=[60]).chord == []
    assert ScoreNote(pitch=60).pitches() == [60]
    with pytest.raises(ValueError):
        ScoreNote(pitch=60, chord=[200])
    prep = prepare_score(STOPS)
    assert prep.chords == ((62.0, 69.0), (66.0,), (57.0, 64.0)) and prep.has_chords
    assert not prepare_score(ARPEGGIO).has_chords
    old = Score.model_validate({"notes": [{"pitch": 60, "beats": 1}]})  # stored before chords
    assert old.notes[0].chord == [] and not old.has_chords


def test_onsets_that_start_together_are_one_group():
    events = perform_plucked(STOPS, Style(), np.random.default_rng(0), strum_s=0.03)
    groups = group_onsets([Onset.of(e) for e in events], 0.08)
    assert [len(g.onsets) for g in groups] == [2, 1, 2]
    assert groups[0].pitches == pytest.approx([62, 69], abs=0.1)
    assert [len(g.onsets) for g in group_onsets([Onset.of(e) for e in events], 0.01)] == [1] * 5


# --------------------------------------------------------------------------- melodies


@pytest.mark.parametrize("tempo", [0.55, 1.0, 1.9])
@pytest.mark.parametrize("transpose", [-5.3, 0.0, 14.6])
def test_plucked_tunes_match_in_any_key_and_tempo(tmp_path, tempo, transpose):
    rec = recognizer(tmp_path)
    for name, sc in TUNES.items():
        style = Style(tempo_scale=tempo, transpose=transpose)
        (m,) = pluck(rec, sc, style, ring_s=1.5, strum_s=0.02)
        assert (m.tune_name, m.kind) == (name, "pluck") and m.score > 0.8
        assert m.meta["key"] == pytest.approx(transpose, abs=0.15)
        assert m.meta["tempo_bpm"] == pytest.approx(100 * tempo, rel=0.05)
        assert len(m.meta["notes"]) == sum(len(n.pitches()) for n in sc.notes)


def test_fires_while_the_last_note_still_rings(tmp_path):
    rec = recognizer(tmp_path, tunes={"arpeggio": ARPEGGIO})
    events = perform_plucked(ARPEGGIO, Style(), np.random.default_rng(0), ring_s=4.0)
    (m,) = play(rec, events, flush=False)
    last = max(e.start for e in events)
    # the last note's written length (1.2 s) + quiet_after_s + settle_s, plus a chunk
    assert last + 1.95 <= m.time < last + 2.1 < events[-1].end


def test_sloppy_plucking_is_recognised_and_other_melodies_are_not(tmp_path):
    rec = recognizer(tmp_path)
    rng = np.random.default_rng(1)
    hits = total = 0
    for _ in range(25):
        for name, sc in TUNES.items():
            style = Style(
                tempo_scale=float(np.exp(rng.uniform(np.log(0.6), np.log(1.7)))),
                transpose=float(rng.uniform(-7, 12)),
                intonation_sd=0.15,
                timing_sd=0.1,
            )
            events = perform_plucked(
                sc, style, rng, ring_s=1.0, strum_s=float(rng.uniform(0, 0.03))
            )
            hits += names(play(rec, events)) == [name]
            total += 1
    assert hits >= 0.95 * total
    false = 0
    for _ in range(200):
        n = int(rng.integers(3, 8))
        melody = score(
            [
                (int(p), float(b))
                for p, b in zip(rng.integers(55, 80, n), rng.choice([0.5, 1, 2], n))
            ]
        )
        false += bool(play(rec, perform_plucked(melody, Style(), rng)))
    assert false <= 4


@pytest.mark.parametrize(
    "variant",
    [
        [(60, 1), (63, 1), (67, 1), (72, 2)],  # one note a semitone off ... twice over
        [(60, 1), (65, 1), (67, 1), (72, 2)],
        [(60, 1), (64, 1), (67, 1)],  # a note short
        [(60, 1), (64, 1), (67, 1), (72, 1), (76, 1)],  # a note more
        [(60, 2), (64, 0.5), (67, 2), (72, 2)],  # the rhythm of something else
    ],
)
def test_near_misses_are_rejected(tmp_path, variant):
    rec = recognizer(tmp_path, tunes={"arpeggio": ARPEGGIO}, pitch_tolerance=0.4)
    assert pluck(rec, score(variant)) == []
    assert names(pluck(rec, ARPEGGIO)) == ["arpeggio"]


def test_a_tune_inside_a_longer_melody_does_not_fire(tmp_path):
    arp = [(n.pitch, n.beats) for n in ARPEGGIO.notes]
    intro, outro = [(65, 1), (62, 1)], [(77, 1), (74, 2)]
    rec = recognizer(tmp_path, tunes={"arpeggio": ARPEGGIO})
    for longer in (score(intro + arp), score(arp + outro), score(intro + arp + outro)):
        assert pluck(rec, longer) == []
    anywhere = recognizer(tmp_path, tunes={"arpeggio": ARPEGGIO}, quiet_before_s=0, quiet_after_s=0)
    for longer in (score(intro + arp), score(arp + outro), score(intro + arp + outro)):
        assert names(pluck(anywhere, longer)) == ["arpeggio"]


def test_two_performances_fire_twice_and_chunking_does_not_matter(tmp_path):
    rng = np.random.default_rng(0)
    first = perform_plucked(ARPEGGIO, Style(), rng)
    gap = max(e.start for e in first) + 2.5
    second = perform_plucked(STOPS, Style(lead_s=gap, transpose=3), rng, strum_s=0.02)
    rec = recognizer(tmp_path)
    reference = None
    for chunk in (FRAME_S, 8 * FRAME_S, 0.2):
        got = play(rec, first + second, chunk_s=chunk, flush=False)
        assert names(got) == ["arpeggio", "stops"]
        summary = [(m.tune_name, round(m.score, 6), round(m.meta["key"], 6)) for m in got]
        reference = reference or summary
        assert summary == reference


# --------------------------------------------------------------------------- chords


def test_a_chord_needs_all_of_its_notes(tmp_path):
    rec = recognizer(tmp_path, tunes={"stops": STOPS})
    assert names(pluck(rec, STOPS, strum_s=0.04)) == ["stops"]
    top_line = score([(69, 1), (66, 0.5), (64, 1.5)])
    assert pluck(rec, top_line) == []  # the melody alone is not the chords
    one_missing = score([((62, 69), 1), (66, 0.5), (64, 1.5)])
    assert pluck(rec, one_missing) == []
    wrong = score([((62, 69), 1), (66, 0.5), ((57, 65), 1.5)])
    strict = recognizer(tmp_path, tunes={"stops": STOPS}, pitch_tolerance=0.4)
    assert pluck(strict, wrong) == []
    # strummed slower than the chord window, the chord falls apart into single notes
    assert pluck(rec, STOPS, strum_s=0.2) == []


def test_a_plain_melody_is_not_matched_by_its_chords_and_the_other_way_round(tmp_path):
    top_line = score([(69, 1), (66, 0.5), (64, 1.5)])
    rec = recognizer(tmp_path, tunes={"stops": STOPS, "line": top_line})
    assert names(pluck(rec, STOPS, strum_s=0.02)) == ["stops"]  # extra notes cost the line
    assert names(pluck(rec, top_line)) == ["line"]
    lenient = recognizer(tmp_path, tunes={"line": top_line}, extra_pitch_cost=0.1)
    assert names(pluck(lenient, STOPS)) == ["line"]


def test_chords_cannot_be_whistled(tmp_path):
    """A curve kind is one pitch at a time: a tune with chords is left to the ringing kinds,
    and a plain tune is matched in either."""
    rec = recognizer(tmp_path)
    rng = np.random.default_rng(0)

    def whistle(sc):
        rec.reset()
        out, now = [], 0.0
        for now, finished, active in detect_curve(*perform(sc, Style(), rng)):
            out += rec.process(finished, now, active)
        return names(out + rec.flush(now))

    lead = score([(n.pitch, n.beats) for n in CADENCE.notes])
    assert whistle(lead) == []
    assert whistle(ARPEGGIO) == ["arpeggio"]
    assert names(pluck(rec, ARPEGGIO)) == ["arpeggio"]
    # a kind is only matched on onsets when the recognizer is told that it rings
    curve_only = recognizer(tmp_path, onset_kinds=[])
    assert names(pluck(curve_only, CADENCE, strum_s=0.02)) == []


# --------------------------------------------------------------------------- exact pitch


def test_tuned_strings_one_note_each_and_a_double_stop(tmp_path):
    """The light-switch case: each open string is a tune, and so are two of them together."""
    tunes = {
        "d": score([(62, 0.5)], exact=0.3),
        "a": score([(69, 0.5)], exact=0.3),
        "d+a": score([((62, 69), 0.5)], exact=0.3),
    }
    rec = recognizer(tmp_path, tunes=tunes)
    for off in (-0.2, 0.0, 0.25):
        style = Style(transpose=off)
        assert names(pluck(rec, score([(69, 1)]), style)) == ["a"]
        assert names(pluck(rec, score([(62, 1)]), style)) == ["d"]
        assert names(pluck(rec, score([((62, 69), 1)]), style, strum_s=0.03)) == ["d+a"]
    for pitch in (57, 61, 63, 68, 70, 74, 81):
        assert pluck(rec, score([(pitch, 1)])) == []
    for off in (-12, -0.5, 0.5, 1, 12):
        assert pluck(rec, score([((62, 69), 1)]), Style(transpose=off)) == []
    assert pluck(rec, score([((62, 67), 1)])) == []  # d with the wrong partner
    # it fires the written length (an eighth: 0.3 s) + quiet_after_s + settle_s after the
    # pluck, while the string still rings
    events = perform_plucked(score([(69, 1)]), Style(), np.random.default_rng(0), ring_s=3.0)
    (m,) = play(rec, events, flush=False)
    assert 1.05 <= m.time - events[0].start < 1.2
    # two strings one after the other are two tunes, if there is quiet between them
    both = score([(62, 2), (69, 2)], bpm=60)
    assert names(pluck(rec, both)) == ["d", "a"]
    assert pluck(rec, score([(62, 0.5), (69, 0.5)], bpm=120)) == []  # 0.25 s apart: neither


def test_exact_melody_on_onsets(tmp_path):
    rec = recognizer(tmp_path, tunes={"arp": ARPEGGIO.model_copy(update={"exact_pitch": True})})
    assert names(pluck(rec, ARPEGGIO, Style(transpose=0.3, tempo_scale=1.5))) == ["arp"]
    for off in (-12, -2, -0.8, 0.8, 7):
        assert pluck(rec, ARPEGGIO, Style(transpose=off)) == []
