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

## 2. Onset outputs for whistles and hums, and the display (same day)

Asked for by the owner: every class gets an onset output and the manager shows it.

- `--onsets whistle,hum` / `--onsets all` (`TrainConfig.onsets`; "onset outputs" on the
  Models page). For a class with one pitch per frame the target is where the tracker would
  start an event: the sound comes in after 3 frames without it, or the pitch jumps by more
  than 1.5 semitones between two frames (`_mono_onsets`). A return after a shorter gap and
  a sound already on in the first frame are left out of the loss. `whistle_onset_f1` etc.
  are reported outside the mean that picks a checkpoint.
- The `learned` detector reports the peaks of every onset map over `onset_threshold` as
  (time, Hz, probability) in `DetectorOutput.onsets`; it uses them only for `pluck`.
- Data and Live pages: a short vertical tick per peak on the filtered spectrogram, in a
  pale shade of the kind's colour, brighter the surer; the heading above the spectrogram
  counts them per kind.

## 3. What has been run

Nothing to the end. I started a 30-epoch run on synthetic notes only on the Mac (`--mix
pretrain`, no external data, `harmonic` arch, 100 steps an epoch); the owner stopped it:
training, smoke runs included, belongs on lgn9. What it showed before that:

- First start (onset output for `pluck` only), 7 epochs: val `pluck_f1` 0.00, 0.00, 0.20,
  0.41, 0.43, ..., onset F1 0.42 at epoch 5, loss 3.6 -> 0.57. It learns; where it ends up
  is not known.
- Second start (`--onsets all`), 3 epochs: used only to look at the display. With the
  detector's thresholds turned down (onset 0.03, note 0.2) it reported two `pluck` events
  on chord `cf611e345691` at 295 and 393 Hz starting at 1.23 s (labelled: 296.4 and
  397.6 Hz at 1.19 s), and 23 onset peaks at 1.17-1.21 s near 403 Hz, all under 0.25.
  One clip of an instrument it never heard, thresholds chosen after looking: an anecdote.

## 4. The runs on lgn9 (2026-12-04 23:08 to 2026-12-05 04:41)

Machine: lgn9, GPU 0, tmux window `pluck-chain` of session `whistle-house`; chain script
`scratch/pluck/chain.sh` there (not in the repo), log `scratch/pluck/chain.log`, one log
per run next to it, scores in `scratch/pluck/score-<name>.txt`. Code at `b461304`. The 58
kalimba clips were copied into lgn9's `data/recordings` (161 recordings there now; 30
single-note clips in the train split, 7 in val). All four runs: pipeline `hum-log`
(`stft_log`, no filters), `--external all`, batch 32, 512 validation examples, whistle +
hum + pluck with an onset output each and the speech output.

| run | from | recipe |
|---|---|---|
| `pluck-pretrain` | scratch, `harmonic_long` | `--mix pretrain --augment room`, 60 x 500 steps |
| `pluck-ft` | `pluck-pretrain` | `--mix finetune --augment room-mic-gate --keep last --lr 5e-4`, 40 x 100 steps |
| `pluck-add-pretrain` | `humnet-long-room-pretrain` (the pretrain behind the deployed model), class and outputs added | the pretrain recipe, `--lr 1e-3`, 30 x 500 steps |
| `pluck-add-ft` | `pluck-add-pretrain` | as `pluck-ft` |

The two lines run side by side; each pretrain is scored on the kalimba recordings before
its fine-tune (`eval_recordings.py`), each fine-tune after. In the pretrain mix every pluck
example is synthetic, so the pretrains never hear the owner's kalimba: their score on it
is the test of "an instrument never heard". The fine-tunes use the single-note clips of
the train split; chords, melodies and the held-out single notes are the test there.

Trade-offs taken: both lines on one GPU (an epoch is about 190 s with the machine's load
at 130; the earlier `harmonic_long` pretrain took 95 s alone), no gate in the pretrain
(as for the deployed model, whose gated examples came in the fine-tune), one seed.

**What went wrong on the way.** The first start took 10 min an epoch with the GPU idle:
the new target maps (bumps and masks over the bins for every note, onset and ignored
tone) were built in numpy on the training process, 1.0 s a batch against 0.035 s for the
old targets. They are now built in torch on the training device (0.09 s a batch on the
H100, `b461304`). Restarting, I killed the processes by a pattern that also matched the
`train-forever.sh` wrappers, so the chain went on to score and fine-tune 1-epoch
checkpoints; I stopped it, removed those scores and started the chain again from
scratch. `scratch/pluck/chain-aborted-1.log` is that first attempt.

## 5. Results (2026-12-05)

All four runs finished (`scratch/pluck/chain.log`). An epoch took about 200 s for either
pretrain with both on one GPU; the chain 5.5 h, of which 2.7 h was the scoring on CPU.

**Validation at the end of the pretrains** (512 examples; synthetic plucked notes, external
whistles / hums / speech):

| F1 | `pluck-pretrain` (60 epochs) | `pluck-add-pretrain` (30 epochs) | before the class was added |
|---|---|---|---|
| plucked notes (precision / recall) | 0.91 (0.95 / 0.87) | 0.85 (0.90 / 0.80) | |
| pluck onsets | 0.89 | 0.84 | |
| whistle | 0.90 | 0.90 | 0.88 |
| hum | 0.91 | 0.90 | 0.88 |
| speech output | 0.90 | 0.88 | (none) |
| whistle onsets | 0.61 | 0.59 | |
| hum onsets | 0.40 | 0.38 | |

16-22% of the false pitch peaks sit on an overtone or harmonic of a note
(`pluck_overtone_rate`). The onset outputs of whistle and hum are much weaker than the
pluck one; their labels are whatever the pitch auto-labels do at note boundaries, and
nothing uses them yet.

**On the owner's kalimba recordings** (`eval_recordings.py`, detector defaults, no filter;
an event is a labelled note within 50 cents and 60 ms). 42 clips with one certain note, 12
chords with 23 labelled notes, 4 longer clips with 27. The pretrains have never heard this
instrument: every plucked note they trained on was synthetic.

| | `pluck-pretrain` | `pluck-add-pretrain` | `pluck-ft` | `pluck-add-ft` |
|---|---|---|---|---|
| heard the kalimba | no | no | 30 single-note clips | 30 single-note clips |
| single notes found, of 42 | 38 | 42 | 42 | 42 |
| ... clips with that note and nothing else | 35 | 40 | 32 | 37 |
| chord notes found, of 23 | 21 | 21 | 21 | 20 |
| ... chord clips exactly right, of 12 | 6 | 7 | 6 | 7 |
| notes found in the longer clips, of 27 | 22 | 25 | 23 | 24 |
| other events: at an unsure / ringing tone | 11 | 5 | 11 | 6 |
| ... at an overtone or harmonic | 0 | 1 | 0 | 1 |
| ... a note's pitch a second time | 5 | 1 | 7 | 2 |
| ... anywhere else | 4 | 0 | 6 | 1 |
| event start - labelled onset, median (5-95%) | -3 ms (-15..+17) | -3 ms (-12..+15) | -9 ms (-22..+3) | -9 ms (-23..+3) |
| whistle / hum events on the 58 clips | 1 | 0 | 0 | 0 |

- **An instrument it never heard works.** `pluck-add-pretrain` finds all 42 single notes, 21
  of 23 chord notes and 25 of 27 notes in the longer clips, with 7 other events on 58
  clips, none of them away from a tone the labeller also saw.
- **Not an independent test.** `synth_pluck` was written after measuring this kalimba: its
  overtone range (5.3-6.9x) and its decay law are centred on what this instrument does
  (with scatter, and with strings and other pitches mixed in). The model has not heard
  the instrument, but its teacher was shaped by it. A second instrument is the real test.
- **The fine-tune on the owner's clips does not help the class**: the same notes found, a
  few more other events, onsets 6 ms earlier. (It is still what adapts whistle, hum and
  speech to the mic.)
- **Adding the class to a trained model beats training it from scratch** here, with half
  the epochs: fewer missed single notes and far fewer other events. One seed each.
- **Chords:** both notes are found in 9-10 of the 11 chords with two certain notes; what
  keeps chord clips from being "exactly right" is an event at a tone the labeller called
  unsure or ringing along (3-5 in 12 clips). One of those is the C4 of the F5 + C4 chord,
  which is most likely a real note. Whether the others are notes nobody knows; the model
  was never trained on them either way (they are left out of the loss).
- **A pitch reported twice** in the longer clips (1-7 events): the model's onset output
  fired again on a ringing note, or the labeller missed a second pluck. Not looked at.
- **Kalimba notes no longer come out as whistles or hums:** 0-1 events of those kinds on
  the 58 clips. The deployed model, without the class, reported 32 of the 92 notes as
  whistle or hum events.
- Whistle and hum validation F1 are where they were, or a little up, with the class added.

## 6. Next to the deployed model on whistles, hums and speech (2026-12-05)

`scratch/svh/e10_fixed.py` on lgn9 (the scoring used for the fixed-point models; its
`summarize` got a `pluck` count, in the scratch copy only), output
`scratch/pluck/e10_pluck.txt`, results `scratch/svh/results/e10_pluck.pkl`. Every model
plain and behind the six-profile `adaptive_gate`, with and without the 1 s speech hold.
Below: behind the gate, as on dirk. `humnet-long-gate-ft` is the deployed model;
`pluck-add-ft` is the same recipe with the class (same pretrain, same fine-tune).

| behind the gate | `humnet-long-gate-ft` | `pluck-add-ft` | `pluck-ft` | `pluck-add-pretrain` |
|---|---|---|---|---|
| owner's speech (6.5 min): hum events / min | 0.77 | 0.92 | 1.22 | 0.77 |
| ... with the 1 s speech hold | 0.0 | 0.0 | 0.15 | 0.0 |
| owner's speech: speech output on, % of frames | 88 | 82 | 83 | 85 |
| MUSAN speech (20 min): hum events / min, with hold | 0.1 | 0.0 | 0.05 | 0.0 |
| Fifine hums (21 clips): % of voiced frames found | 91.6 | 90.1 | 92.2 | 89.9 |
| ... the 6 held-out hum clips | 83.2 | 78.5 | 82.4 | 81.7 |
| hummed tune clips matched | 9 / 9 | 9 / 9 | 9 / 9 | 8 / 9 |
| Fifine whistles (11 clips): % of frames | 57.4 | 58.9 | 54.1 | 51.6 |
| whistled tune clips matched | 3 / 3 | 2 / 3 | 2 / 3 | 2 / 3 |
| kalimba clips (3.6 min): hum events / min | 6.3 | 0.0 | 0.0 | 0.0 |
| kalimba clips: whistle events / min | 5.0 | 0.0 | 0.3 | 0.0 |
| kalimba clips: pluck events / min | - | 25.6 | 28.9 | 22.9 |
| pluck events / min on speech, hums, whistles, silence | - | 0.0 | 0.0 (0.05 on MUSAN speech) | 0.0 |
| MUSAN music (10 min): pluck events / min | - | 12.1 | 7.3 | 6.9 |
| MUSAN music: hum events / min | 4.4 | 4.9 | 13.5 | 3.6 |
| MUSAN noise (7 min): pluck events / min | - | 1.4 | 3.8 | 0.6 |

- **`pluck-add-ft` holds the deployed model's ground on speech, hums and whistles**: no hum
  event on the owner's speech with the hold (both), hums within 1.5 points (5 on the six
  held-out clips), whistles the same, one whistled tune clip fewer (2 of 3 against 3 of 3,
  which earlier runs showed to be within the noise of this set). Its speech output is on a
  little less often (82% against 88% of the owner's speech frames).
- **It stops calling the kalimba a hum or a whistle** (11 events a minute for the deployed
  model, none now) and reports 26 pluck events a minute there instead.
- **Plucked notes are never reported on speech, hums, whistles or silence.**
- **Music is where pluck events come from that nobody asked for: 12 a minute on MUSAN
  music** (7 for the from-scratch line). Music is full of plucked and struck notes
  (piano, guitar), so many of these are right as notes; for a house with music playing
  they are still events that can line up into a tune. Hum events on music: 4-5 a minute
  for the deployed model and this one alike.
- `pluck-ft` (from scratch) is worse on music (13.5 hum events a minute) and leaves one
  hum event on the owner's speech with the hold.
- One tune match on the kalimba clips for `pluck-add-ft` behind the gate (0.28 a minute =
  one in 3.6 min): the three tunes on dirk are written in relative pitch and `pluck` is an
  onset kind, so a kalimba melody can now fire them. Which clip and tune: not looked at.

So `pluck-add-ft` is the candidate to try on dirk. Not done: ONNX export of it, the cost on
the Pi, a real tune played on the kalimba, a second instrument, a threshold or a
music-specific measure for the pluck events on music.

## 7. On dirk as a second pipeline (2026-12-06)

The owner asked to try `pluck-add-ft` on dirk next to the active pipeline.

- `export-onnx pluck-add-ft` on lgn9: 402 kB, matches PyTorch (the export's own check);
  the onset maps are three more channels of the salience output. `.onnx`, `.pt` and the
  status `.json` copied to dirk's `data/models/`.
- dirk's checkout moved from `3b37c58` to `219e743` (the pluck class, onset display),
  manager rebuilt, service restarted at 21:28; it came back `running` on
  `humnet-long-gate-ft` with the mic open.
- Pipeline `pluck-add-ft` saved through the API: a copy of `humnet-long-gate-ft` (seven
  profile `adaptive_gate`, 1 s speech hold, the same `score_align` settings) with the
  checkpoint swapped and `kinds` empty (all three). **Not active**: the active pipeline is
  still `humnet-long-gate-ft`.

Checked on dirk, offline next to the running service (one thread per library, 4096-sample
chunks, the owner's five tunes loaded):

| | `humnet-long-gate-ft` | `pluck-add-ft` |
|---|---|---|
| ms per chunk on 10 recordings: median / 95% / worst | 16.0 / 20.1 / 31.1 | 16.6 / 20.8 / 36.4 |

The class and the three onset maps cost 0.6 ms a chunk (93 ms of audio).

The saved pipeline over the 58 kalimba clips, behind dirk's gate (the scores of section 5
were without a filter): 42 of 42 single notes (39 clips with nothing else), 20 of 23 chord
notes (8 of 12 chord clips exact), 24 of 27 notes in the longer clips; 8 other pluck
events; no whistle or hum event; no tune matched. Event starts 9 ms before the labelled
onset in the median (5-95%: -17 to +9 ms). So the gate does not cost the class anything.

Not done: the pipeline has not run live (it is not active), so nothing is known about a
real kalimba in the room, about music playing, or about a tune written for the kalimba.

