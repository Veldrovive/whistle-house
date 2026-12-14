# 2026-12-14: the synthetic plucked notes against the new kalimba recordings (`pluck_synth` v2)

The owner asked whether the new kalimba recordings (2026-12-08: 18 "C Test" clips and 31
clips cut from two takes, almost all of the three lowest tines, many soft) can improve the
synthetic notes the `pluck` class is pretrained on. They can. The synthesiser has a second
version, `pluck_synth` v2, the default for new training runs. No model has been trained
with it yet: everything below is acoustic comparison and a probe of the existing models.

Result in short:

- **After the first 50 ms a real note was already inside what the old synthesiser (v1)
  made**, for every tine and loudness, in the front end's picture. The gap was the pluck
  itself: a click that is louder, longer and brighter than v1's and hardly shrinks on soft
  plucks, and partials that rise over 15 ms where v1's were there after 1-6 ms.
- **That gap is what makes the models late on real notes.** Stand-ins made with v1 at the
  real notes' pitch, level, decay and overtone gave the deployed model a presence lag of
  1.0 frames; the real clips 5.2. Swapping bands between a real clip and its stand-in put
  the difference in the first 100 ms outside the fundamental's band.
- **Overtone events are not a realism gap.** They happen on synthetic notes as often as on
  real ones once the overtone is as loud and long as on this kalimba's low tines (about
  -3 to +2 dB against the fundamental at the start). v1 drew such overtones rarely.
- **v2** has the slower rise, the louder / brighter click tied loosely to how softly a note
  is played, a stronger overtone whose decay follows its own frequency, weak partials at
  7-10x, weaker harmonics and wider ring-along tones. With it, stand-ins are about as
  hard for the deployed model as the real clips (lag 4.5 frames against 5.2).
- **Not the synthesiser, and not changed:** a third of the real clips are quieter than any
  training example (level range -65 to -10 dBFS; 32 of 92 clips under it).

Machine: the Mac, on `data/` (identical to dirk's for all 175 recordings there). Three Opus
subagents: acoustic measurement (`notebook/scripts/2026-12-14-synth-pluck/measure/`), model
probe (`.../probe/`), implementation. Each folder has a `RESULTS.md` with every table; the
numbers here are taken from those, one run each. Bulky outputs were in a scratch folder and
are not kept.

## 1. Material

92 clips with exactly one certain note and no unsure tone (`label_recordings` over the 107
kalimba clips that are not takes):

| tine | n | soft / medium / loud | 2026-12-04 / 2026-12-08 |
|---|---|---|---|
| C4 265.6 Hz | 21 | 9 / 11 / 1 | 3 / 18 |
| D4 296.6 Hz | 19 | 7 / 10 / 2 | 2 / 17 |
| E4 333.8 Hz | 16 | 0 / 3 / 13 | 2 / 14 |
| 14 higher tines | 36 | 0 / 2 / 34 | 36 / 0 |

Soft < 38 dB over the room <= medium < 50 <= loud (the labeller's `snr`). **Pitch, loudness
and date are confounded**: every soft note is C4 or D4 of 2026-12-08, every higher tine is
loud and of 2026-12-04. Only 7 of the 56 low clips were in the fine-tune of `pluck-add-ft`.

## 2. Real notes against v1 (`measure/`)

One analysis code on real and synthetic notes. Per real note 16 `tine` notes drawn as
`_pluck_notes` invents an instrument, 16 more with the `room` augmentations, each scaled
to the real fundamental's level 0.1 s after the onset and laid over the 2026-12-08 silence
take EQ'd to the clip's own room. "Outside" = outside the 1-99% range of the raw synthetic
notes of the note's group. Model's eye = the `hum-log` front end, frequency re-indexed to
the note's bin, real median against the synthetic 5-95% band per cell.

| | real | v1 | real notes outside v1 |
|---|---|---|---|
| click over the room at matched note level, soft / medium / loud | 10.0 / 15.1 / 22.0 dB | 4.4 / 6.9 / 18.2 | |
| click against the fundamental 30 ms after the pluck | D4 +5.8 dB | -3.1 | 39 of 92 |
| click growth per dB of note level | 0.36-0.55 dB | 0.84-0.94 | |
| click length, loud notes | 66 ms | 33 | 17 of 50 |
| click energy at 4-8 kHz over the room, C4 / D4 / E4 | 8.4 / 18.3 / 23.0 dB | 2.0 / 1.9 / 5.1 | 31 of 56 |
| fundamental: 10-90% rise, loud notes | 22 ms | 10 | 24 of 50 |
| overtone against the fundamental at 0.1 s, C4 / D4 / E4 | -10.5 / -5.2 / -9.6 dB | -22 / -20 / -19.5 | 6 of 56 |
| overtone decay, higher tines | 286 dB/s | 150 | 23 of 32 |
| partials at 7-10x (D4 7.48x; E4 7.55x, 8.54x) | in 5 of 35 notes | none | |
| 2nd harmonic: level / decay against the fundamental's | -32.9 dB / 2.3x | -25.8 / 1.4x | 5 of 51 / 4 of 18 |
| ring-along tones: decay against a plucked note of that pitch | 1.34x (0.53-2.56) | 1.79x (1.2-2.9) | 4 of 25 |

The overtone's decay is close to a constant times its own frequency on all 17 tines
(median 60 dB/s per kHz); v1 drew 60-250 dB/s whatever the frequency. Inside v1's range:
the fundamental's decay and its law over pitch (`0.0185 * hz^1.19` with the new notes),
the overtone's ratio (6.47-6.55), no box resonance, no change of the note itself with
pluck strength. In the model's eye the only region where the real median left v1's band
was the onset row (-0.05 to +0.05 s), between and above the harmonics.

**Level** (`trainex.py`, 1000 pretrain-recipe pluck examples): the real clips' active level
is -71.4 to -39.8 dBFS (median -62.9), training's -65 to -10; 32 of 92 clips are under
training's 1st percentile. A steady floor closer than 31 dB to the note at its own pitch
is rare in pretrain (5% of examples) and true of 30 of the 92 real notes.

## 3. The models on real clips and on stand-ins (`probe/`)

`pluck-add-ft` (deployed; onnx) and `pluck-add-pretrain` (only ever heard v1 notes), with
no filter and behind the deployed seven-profile gate, `onset_wait` 25, the streaming path
of `Pipeline.analyze`. Stand-ins: the clip's own room before the pluck, looped, plus a
synthetic note at the labelled onset, pitch, decay and fundamental level (matched to
+0.0 dB; 5 draws per clip). S0 = v1 as it draws; S1 = v1 with the overtone's ratio, level
and decay set to the real clip's. C4 / D4 / E4 clips, deployed model behind the gate:

| | real | S0 | S1 |
|---|---|---|---|
| note found | 98% | 97% | 100% |
| clips with an overtone event | 32% | 24% | 50% |
| presence lag: mean frames / share over 4 frames | 5.2 / 27% | 4.2 / 15% | 1.0 / 6% |

- **Overtone events** follow the overtone's level and decay (sweep on S1): 2% of clips at
  -20 dB, 12% at -10, 50% as measured, 89% at +10; 8% when it dies twice as fast, 62% when
  half as fast. v1's own draws (S0) have it 6-11 dB weaker than this kalimba's low tines.
  The real clips give fewer events than S1 because the real overtone rises more slowly
  (S1's attack put into the real clips: 32% -> 45%).
- **Late presence**: the real clips are later than their own stand-ins in 47 of 55 clips,
  and behave like stand-ins 5 dB softer. Band swaps between a real clip and its S1: the
  fundamental's band changes nothing (5.5 / 24%); the first 100 ms of the overtone band
  from S1 gives 2.6 / 7%, of the rest of the spectrum 3.9 / 16%; later parts nothing. In
  the real clips the region at 2-4x the fundamental rises 23 dB over the room at the
  pluck (S1: 11) and the band above the overtone 17 dB (S1: 3).
- **Weak onset**: barely there on the deployed model (0.85 against 0.87); on the pretrain
  model behind the gate 0.65 against 0.80, carried by the same parts as the lag.
- Ring-along tones as v1 adds them change nothing measurable.

## 4. v2

`augment.PluckVoice` / `draw_pluck_voice` (one per training example: the instrument and
how it is played) and `synth_pluck(..., voice=, soft_db=)`; `GeneratorConfig.pluck_synth`,
`train-detector --pluck-synth {v1,v2}` (default v2), a select on the Models page. Without
a voice `synth_pluck` is v1 bit for bit, and with `pluck_synth="v1"` the generator returns
the arrays it did before (55 saved outputs compared, 0 differ). Ranges are wider than this
kalimba on purpose: the detector has to work on instruments it has not heard.

| | v1 | v2 |
|---|---|---|
| rise of the partials | linear ramp, 1-6 ms | `(1 - exp(-t/tau))^2`; within 1 dB after 2-40 ms (fundamental), 2-80 ms, mostly near 25 (overtone and other inharmonic partials) |
| click level against the fundamental | -35 to -8 dB | -32 to +12 dB for the example's loudest pluck (mostly near +6), falling 0.1-1.0 dB per dB a note is played softer; at most +18 |
| click length | gone in 5-25 ms | 0.5-10 ms attack, then a time constant of 3-30 ms |
| click spectrum | low-passed noise | a band centred 150-4000 Hz over a broad part flat up to 300-8000 Hz |
| overtone level at the start | -20 to +6 dB | -25 to +12 dB, mostly near 0 |
| overtone decay | 60-250 dB/s | 30-150 dB/s per kHz of its own frequency |
| overtone ratio | 5.3-6.9 per note | 5.3-6.9 per instrument, +-1% per note |
| partials at 7-10x | none | one or two on half of the notes, -35 to -10 dB |
| high partial (16.5-18.5x) | -40 to -15 dB | -40 to -5 dB |
| harmonics 2x, 3x | -45 to -14 dB, dying 1-2x the fundamental's rate | -60 to -14 dB, 1-4x |
| ring-along tones (`_pluck_notes`) | -40 to -12 dB, dying 1.2-2.9x faster, at the pluck | -50 to -12 dB, 0.5-2.9x, 0-25 ms after it |
| chords of tines | any two pitches 1.5 semitones apart | also never a note within 80 cents of another note's overtone |

The first v2 ("intermediate" in the result files) had the click centred at -14 dB with a
duller spectrum and a `1 - exp` rise: it fixed the rise of the fundamental and the
overtone's level but left the click's typical level where v1 had it, and stand-ins were
still easy (lag 2.6 frames). Swapping one ingredient at a time (`probe/diag.py`): the
shortfall at 2-4x was the click's level, above the overtone its level and brightness
together, in the timing the rise's shape and a too-fast overtone rise; not the click's
length. The recentred values are in the table.

### 4.1 Real notes against v2 (`measure/`, section "v2, final")

Real notes outside the synthetic 1-99% range, v1 -> v2: click against the fundamental 39
-> 2 of 92; click energy at 4-8 kHz 31 -> 3 of 56; rise of the fundamental (loud notes) 24
-> 4 of 50; time of the overtone's peak 39 -> 3 of 56; overtone decay (higher tines) 23 ->
0 of 32; 18x partial 34 -> 16 of 56. Model's eye, onset row, share of cells with the real
median outside the 5-95% band: C4 13% -> 1%, D4 26% -> 7%, E4 14% -> 0%, higher tines 23%
-> 0%; medium D4 plucks 44% -> 14%. No region where the real median is under v2's band.

Still off:

- The click of soft and medium plucks sits at v2's 86th-88th percentile (loud: 55th), and
  8 of 26 medium clicks last longer than v2's 99th percentile (46 ms).
- 3.5% of v2 notes have a click more than 37 dB over the room (the real maximum), up to
  58 dB; 0.2% a click longer than 0.15 s.
- Ring-along tones that could be measured are still about 7 dB louder in v2 than real.
- The labeller (`label_clip`) finds exactly one certain note in 178 of 200 v2 notes (v1:
  185; the extra failures are slow ring-along tones filed as unsure) and times 10 of 200
  more than 10 ms off (v1: 1). Synthetic training labels do not come from the labeller.

### 4.2 The models on v2 stand-ins (`probe/`, section "v2, thump and rise recentred")

V0 = v2 as training draws it, V1 = v2 with the real clip's overtone. C4 / D4 / E4,
found % / clips with an overtone event % / lag (mean frames, share over 4):

| | real | S1 (v1) | V0 | V1 |
|---|---|---|---|---|
| deployed, gate | 98 / 32 / 5.2, 27% | 100 / 50 / 1.0, 6% | 98 / 31 / 4.5, 22% | 100 / 30 / 3.2, 16% |
| deployed, no filter | 100 / 12 / 1.9, 11% | 100 / 12 / -0.8, 2% | 100 / 8 / 1.3, 9% | 100 / 5 / 0.2, 5% |
| pretrain, gate | 91 / 38 / 8.3, 64% | 99 / 60 / 2.5, 16% | 88 / 29 / 8.9, 57% | 89 / 31 / 5.7, 46% |
| pretrain, no filter | 95 / 43 / 8.2, 27% | 100 / 41 / 1.0, 10% | 94 / 21 / 7.3, 28% | 97 / 27 / 4.6, 20% |

Onset value at the note, pretrain behind the gate: real 0.65, S1 0.80, V0 0.74. Attack
measures (medians, real / S1 / V0): overtone within 6 / 1 dB of its peak after 8 / 16, 2 /
3, 5 / 12 ms; rise over the room at 2-4x 23, 11, 14 dB; above the overtone 17, 3, 9 dB.
So v2 notes are now about as hard for these models as the real low notes, not harder, and
the click is still somewhat under the real one. No pluck event at the click or at the
7-10x partials on V0.

**What this shows and what it does not.** v2 contains what makes real low notes hard for
a model trained on v1. That a model trained on v2 handles them is the expectation, not a
result: it needs a pretrain. The overtone events in particular depend on the model
learning that a loud, long tone at 5.3-6.9x of a note that started with it is not a note;
v2 gives far more such examples (49% of tine notes have the overtone within 3 dB of the
fundamental or louder at the start), nothing more.

## 5. Not done, not checked

- **No training.** Next: on lgn9 the class added to `humnet-long-room-pretrain` as on
  2026-12-04 but with v2, then the mic fine-tune, scored with
  `notebook/scripts/2026-12-04-pluck-class/eval_recordings.py` and `probe/` (overtone
  events and lag on the 56 low clips, of which the fine-tune should leave some out), and
  on MUSAN music (12 pluck events a minute with v1; a louder click in training could move
  that either way).
- **Level** (section 2): pluck examples down to about -80 dBFS and a steady, bass-heavy
  background 15-40 dB under the note were not built. Lowering the level for one class only
  would let a model read the class off the loudness, which the `room` recipe exists to
  prevent, so it is a change to the level of every example and needs its own run. The
  backgrounds exist (`--augment room-gate`); the pluck pretrain of 2026-12-04 used `room`.
- One kalimba, one room, one microphone. "Wide enough for other instruments" is judgement
  from the literature's ranges, not data. Chords, re-plucks and damped notes were not
  measured; strings got the new rise and click without any string recording to compare.
- The gate: all acoustic comparisons are ungated.
- Unexplained (probe): for the pretrain model behind the gate, giving a real clip its
  stand-in's later spectrum raised misses from 10 to 27 of 112 without changing the lag.
- The existing test `test_train_pluck_class_then_detect_and_export` compared onset pitches
  after `round(hz)`; with v2 examples one peak landed at 1774.5 Hz and float round-off
  decided the result. It now compares them with a relative tolerance of 1e-4.
