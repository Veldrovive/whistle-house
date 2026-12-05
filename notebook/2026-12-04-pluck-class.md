# 2026-12-04: the `pluck` class (several pitches per frame, an onset output)

Follows `2026-12-04-kalimba-labels.md`. The owner's requirements: nothing may rely on an
instrument's exact notes, the detector must work on a kalimba it has never heard, and chords
must be recognisable on any instrument. This entry is the code for a third class, `pluck`,
and a first smoke test of it. No model here is meant for use.

## 1. What was built

- **Labels with several pitches per frame** (`data/training.py`). A class whose notes ring
  (`POLY_CLASSES`) has 1 / 0 / -1 in its own label column (a note sounds / nothing / only
  things that are neither) and 28 more columns at the end of the label array: 8 note
  pitches in Hz, a flag per pitch on the frame its note starts, and 12 pitches to leave out
  of the loss. A note counts as sounding until it has died away by 15 dB (at least 0.15 s);
  its tail after that, and every tone that only rings along with a pluck, is "ignore".
  Recipes without the class make the examples they made before (the label array has no
  extra columns and no random number is drawn differently).
- **Pluck examples** (`ExampleGenerator._pluck_notes`): a run of plucks, each one note
  (65%), two (25%) or three (10%) starting within 30 ms, the others up to 20 dB quieter
  than the first, 0.12-1.5 s from pluck to pluck, 15% of them on a note that is still
  ringing (it is stopped over 15 ms first, as a finger does). The notes come from
  - the mic clips with exactly one certain note (`pluck_labels`; chords and melodies are
    not used: they are the test), all played at one other speed per example (+-7
    semitones), so the instrument is another one but in tune with itself; or
  - `augment.synth_pluck` on an instrument invented per example: 5-12 pitches 1-4
    semitones apart and on no grid, its own decay against pitch, tines (fundamental + an
    overtone at 5.3-6.9x, weak harmonics) or strings (harmonics that die faster the higher
    they are), half the time with quieter tones ringing along.
  The run then goes through the same reverb, channel, interferers and levels as a whistle.
- **Onset output** (`ml/model.py`): `WhistleNetConfig.onsets` names classes that get one
  more map over the bins after the pitch maps (same 1x1 convolution, bias started at -4).
  The network is otherwise unchanged, and `add_classes` puts the class on a checkpoint
  without changing its other outputs (tested).
- **Targets and losses** (`ml/train.py`): pitch target = a bump per sounding note, judged
  only in frames where a note sounds and not near an ignored pitch; onset target = a bump
  at the pitch in the frame a note starts and half of one either side, judged in every
  frame (per frame, summed over the bins, a missed onset costing 3x a false one) except
  where an ignored tone begins. Presence is not judged where only ignored tones sound.
- **Metrics**: `pluck_precision / recall / f1` count pitch peaks per frame against the
  labelled notes (1.5 bins), `pluck_overtone_rate` is the share of false peaks on an
  overtone or harmonic of a note, `pluck_onset_*` the note starts (3 frames, 2 bins).
- **Decoder** (`detectors/common.RingingTracker`, used by `learned` for `pluck`): every
  peak of the pitch map over `note_threshold` is a candidate; a note starts only at an
  onset (`needs_onset`), lasts while its pitch is there, and an onset at the pitch of a
  note that has lasted 5 frames ends it and starts the next. One event per note, which is
  what `score_align`'s onset matching expects.
- CLI `--add-classes pluck`, the "plucked notes" box on the Models page, ONNX export
  (the onset map is one more channel of the salience output), `pluck` colours.

Not done: external plucked-note datasets, the model report (`inspect-model`) and the
fixed-point simulation on a model with the class (neither tried), a `pluck` example with
a whistle or hum in it (the classes are still one per example), and anything on dirk.
