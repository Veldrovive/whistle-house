# 2026-12-14 probe: do the pluck detector's failures on the kalimba happen on synthetic notes too?

Machine: the Mac, repo `data/` (read only; the label cache was read, not rebuilt). Nothing
under `src/`, `tests/`, `manager/` changed; no training. Scripts in this folder; bulky
outputs (stand-in audio, maps of the real clips, per-clip results as jsonl) in
`/private/tmp/claude-501/s/624920792947/scratchpad/probe/` (`res/<set>.<config>.jsonl`).
Every number below is from one run of these scripts.

## Set-up

* **Clips**: the 92 `kalimba` clips (takes skipped) with exactly one certain note and no
  unsure tone (`common.clips()`, `label_recordings` from the cache). C4 21, D4 19, E4 16,
  14 higher tines 36 (2-4 each). 43 from 2026-12-04, 49 from 2026-12-08; of the 56
  C4/D4/E4 clips only 7 are from 2026-12-04, i.e. only those 7 low clips were in the
  fine-tune's training data. Loudness band = the labeller's `snr` of the note.
* **Configs** (`common.CONFIGS`; `Pipeline.step` over 4096-sample chunks + flush, fresh
  state per clip, as `Pipeline.analyze`; detector settings of `data/pipelines/pluck-add-ft.json`
  with `onset_wait` 25):
  `ft-gate` = `pluck-add-ft`, onnx, the seven-profile `adaptive_gate` (as deployed);
  `ft-none` = the same without filter; `pre-gate` / `pre-none` = `pluck-add-pretrain`
  (torch backend, no export), same front ends.
* **Per clip** (`common.score`): found = a `pluck` event within 50 cents whose start is within
  0.1 s of the labelled onset; overtone events = `pluck` events at 5-7.5x the note; other
  pluck events by class (h2/h3 = within 50 cents of 2x/3x; x17 = 16-19x; known = within 50
  cents of a tone the labeller lists in `rest` (real) or of a tone put in (stand-in);
  nothing); pitch@f0 / onset@f0 = peak of the pluck pitch / onset map at the note's two
  bins (onset: +-2 bins) in [onset - 20 (50) ms, onset + 0.3 s]; pitch@ov / onset@ov = the
  same over all bins in 5-7.5x f0 (none for tines above ~615 Hz, whose overtone is over
  4 kHz: those cells are ~0); lag = frames (11.6 ms) from the labelled onset to the first
  frame with pluck presence >= `on_threshold` (0.6); "lag > 4" counts clips that never get
  there within 0.6 s too.
* **Stand-ins** (`measure.py`, `build.py`): same length as the real clip, note placed with
  its sample 0 at the labelled onset, over the clip's own room: its stretch from 0.02 s to
  onset - 0.05 s looped with 50 ms equal-power cross-fades (not the `ce153ea8cb0d` silence).
  Fundamental at the real note's pitch and the labeller's decay rate, its amplitude at the
  onset matched to the real one (single-bin Hann DFT at f0, 4096 window, 0.06-0.6 s after
  the onset, extrapolated with the decay rate). 5 draws per clip per variant.
  - **S0**: `augment.synth_pluck(sr, rng, hz, rate, "tine")` as it is.
  - **S1**: the same code (copied as `build.tine`) with the overtone's ratio, its amplitude
    at the onset against the fundamental and its decay set to the real clip's (measured
    with a 8192-sample spectrum for the frequency and a 1024-sample single-bin envelope,
    straight-line fit from its peak until 25 dB down; extrapolated to the onset).
    Measurable in 91 of 92 clips (all 56 C4/D4/E4); the one higher tine without it has no
    overtone in its S1. 17.5x partial, 2x/3x harmonics, release (1-6 ms) and thump as drawn.
  - **S2**: S0 + 1-3 ring-along tones as `_pluck_notes` adds them (always, not with p 0.5).
* **How well they match** (`check_match.py`; stand-in minus real; labeller = `label_clip`
  on the stand-in alone):

  | | S0 | S1 | S2 |
  |---|---|---|---|
  | fundamental amplitude (own measure), median (5-95%) dB | +0.01 (-0.2..+0.3) | +0.02 (-0.2..+0.3) | +0.01 (-0.2..+0.3) |
  | labeller `level`, dB | +0.35 (-1.6..+3.9) | +0.36 (-1.6..+3.9) | +0.41 (-1.5..+3.9) |
  | labeller `snr`, dB | +0.13 (-2.4..+3.6) | +0.18 (-2.4..+3.5) | +0.18 (-2.5..+3.6) |
  | labeller onset, ms | -2.9 (-5.8..0.0) | -2.9 (-5.8..0.0) | -2.9 (-5.8..0.0) |
  | labeller decay rate, ratio | 0.97 | 0.97 | 0.98 |
  | labelled as the one certain note, no unsure | 440 / 460 | 451 / 460 | 367 / 460 |
  | overtone level at onset re f0, median abs diff C4 / D4 / E4 | 8.2 / 9.0 / 11.0 dB | 0.2 / 0.2 / 0.0 dB | 7.7 / 7.3 / 8.5 dB |

  S0's overtone on these three tines is weaker than the real one: median at the onset
  -7.4 / -6.0 / -5.6 dB re the fundamental (C4 / D4 / E4) against real -2.8 / +2.2 / +0.6;
  real decay 144 / 99 / 123 dB/s, S0 ~150. Real overtone ratios 6.50-6.54 (C4),
  6.47-6.48 (D4), 6.54-6.55 (E4); level at onset -15 to +29 dB re f0.
  The labeller files 17 S0, 6 S1, 11 S2 stand-ins' notes as "too weak for a note" (all
  near its 30-35 dB rule), so its levels match but its decisions near the threshold
  flip. What was **not** matched: the attack. Measured per band (`attack.py`, S1 draw 0,
  56 low clips, median ms from the labelled onset to -6 dB / -1 dB of the band's peak):
  fundamental real 7 / 14, S1 2 / 7; overtone real 8 / 16, S1 2 / 3; and the 2-4x region
  (Emid) and the band above the overtone (Ehigh) rise 23 and 17 dB over the room at the
  pluck in the real clips against 11 and 3 dB in S1: the real thump / click is much stronger
  between and above the tones than `synth_pluck`'s thump.

## Conclusions

Short: **all three failures also happen on synthetic stand-ins**, so the synthesiser cannot
be "missing" the thing that causes them; but the real clips are **worse than their matched
stand-ins on presence lag and onset strength**, and **better on overtone events**, and the
band swaps put both differences in the **first ~100 ms of the pluck outside the fundamental**:
the attack of the overtone and the attack between/above the tones (the real thump/click),
which `synth_pluck` makes faster and weaker than the real kalimba. Level against the room
and the overtone's level against the fundamental are what the failures depend on otherwise.

### 1. Overtone events: reproduced on synthetic; depend on the overtone's level and decay

* C4/D4/E4 clips with an overtone event (real vs S1, matched overtone): ft-gate 32% vs 50%,
  ft-none 12% vs 9%, pre-none 43% vs 38%, pre-gate 38% vs 61% (pair.py: 18 real vs 28.2
  expected from the stand-ins over 56 clips behind the deployed gate). Matched synthetic
  notes give **as many or more** overtone events than the real ones. None on the higher
  tines (overtone over 4 kHz) in either.
* S0 (the trained distribution's own overtone draw) gives fewer (ft-gate 35 / 21 / 14% of C4 / D4 / E4 stand-ins)
  because its overtone is 6-11 dB weaker than this kalimba's lowest three tines: the real
  overtones sit in the upper part of the range the synthesiser draws (U(-20, +6) dB).
* Dependence (sweep on S1, 112 stand-ins, ft-gate): overtone -20 dB → 2% of clips, -10 →
  12%, -5 → 22%, as measured → 50%, +5 → 75%, +10 → 89%; overtone decaying twice as fast
  → 8%, half as fast → 62%. Note level against the room matters little and not
  monotonically (lev -15..+15 dB: 27-47%). The gate raises it for every set (ft: 9-12% →
  32-50%), consistent with notebook 2026-12-07 §3.3 (the gate lifts the overtone against the
  fundamental).
* Why real gives fewer than S1: the overtone's **attack**. Real overtone band, first 100 ms
  replaced by S1's (R-Oatk): 32% → 45% (ft-gate); S1 with the real overtone attack (S+Oatk):
  50% → 35%. The real overtone reaches -1 dB of its peak ~16 ms after the onset, S1's after
  ~3 ms; S1 with all tones rising over 20 ms (S1slow) gives 19%.

### 2. Late presence: reproduced on synthetic in kind, but the real clips are later; the attack outside the fundamental carries the difference

* Presence lag, C4/D4/E4 (mean frames / share > 4 frames): ft-gate real 5.2 / 27% vs S1 1.0 /
  7%; pre-none 8.2 / 27% vs 0.9 / 10%; pre-gate 8.3 / 64% vs 2.3 / 16%. Real later than the
  mean of its own stand-ins in 47 of 55 clips (ft-gate), 52 of 55 (pre-gate).
* Synthetic notes do show it when they are soft: S1 lowered by 5 / 10 / 15 dB (ft-gate):
  lag > 4 in 15 / 29 / 50%, notes missed 10 / 27 / 48 of 112. **The real clips behave like
  their stand-ins about 5 dB softer** (lev-5: 5.0 frames / 15% ft-gate; 8.6 / 22% pre-none;
  8.0 / 26% pre-gate).
* Band swaps (H_S1, 2 draws x 56 clips; RRR = the real clip, identical results to the real
  run in 112/112): the fundamental band does not matter (SRR = synthetic fundamental: lag
  5.5 / 24% vs RRR 5.2 / 27%, ft-gate). Swapping the overtone band (RSR) or the rest (RRS)
  each takes about half of the gap away, both together (RSS) all of it (0.8 / 7%). One level
  down (H2): the **attack** of each: R-Oatk (real but the overtone band's first 100 ms from
  S1) 2.6 / 7%, R-Eatk 3.9 / 16%, while replacing the later part changes nothing (R-Oaft
  5.4 / 29%, R-Eaft 5.2 / 26%). In E, the 2-4x region (Emid: harmonics, other tines, the
  thump's middle) carries more than the click band above the overtone or the room below
  the fundamental (R-Emid 3.8 / 20%, R-Ehigh 4.7 / 27%, R-Elow 5.2 / 25%; pre-gate 5.8 /
  39%, 7.6 / 58%, 8.4 / 67% against 8.3 / 64%). The reverse swaps (S+part) move S1 the
  other way less (S+Oatk 3.2 / 16%, S+Eatk 1.8 / 10%): neither part alone makes a stand-in
  as late as the real clip.
* Named property, as far as the evidence goes: **a slower rise of the tones** (real
  overtone -1 dB at ~16 ms vs 3 ms; fundamental 14 vs 7 ms) **and a stronger, longer
  attack transient between the fundamental and the overtone** (Emid +23 dB over the room at
  the pluck vs +11 dB). S1slow (only the rise slowed to 20 ms) reproduces part of the lag
  (ft-gate 2.2 / 13%, pre-gate 4.7 / 35%) but not all. Whether the Emid effect is the
  thump itself or the 2x/3x harmonics / tines ringing along was not separated.

### 3. Weak onset: synthetic notes have it only when soft; on real notes the attack outside the fundamental lowers it

* onset@f0 median, C4/D4/E4: ft-gate real 0.85 vs S1 0.87 (essentially level; < 0.5 in 1 of
  56 real clips vs 0 of 112); pre-none 0.81 vs 0.90; pre-gate 0.65 vs 0.80 (< 0.5 in 5 of 56
  real vs 0.2 expected). For the deployed model the "weak onset" failure barely shows on
  these clips (1 clip). It is a pretrain-model and gate effect.
* On S1 it comes with level: lev -10 / -15 dB → onset@f0 < 0.5 in 15-28% / 36-58% of clips.
* Band swaps (pre-gate): fundamental band irrelevant (SRR 0.63 vs RRR 0.65); synthetic E
  (RRS) 0.79, its attack alone (R-Eatk) 0.77, Emid alone (R-Emid) 0.76; synthetic overtone
  attack (R-Oatk) 0.70. S1slow 0.70. Same parts as the lag.
* Higher tines (rest, 36 clips), pre-gate only: real 78% found, onset@f0 < 0.5 in 22%, lag
  > 4 in 47%, against S0/S1 99-100%, 0%, 0-1%. Not decomposed (the hybrids cover C4/D4/E4
  only); the deployed model finds all 36 with or without the gate.

### 4. Ring-along tones (S2)

S2 behaves like S0 on every measure (ft-gate C4/D4/E4: overtone events 13.4 vs 13.6 expected
clips of 56, lag > 4 9.6 vs 8.4, misses 2.0 vs 1.8). Tones ringing along at -40..-12 dB
change nothing measurable here.

## Not checked

* Which part of Emid (thump energy vs 2x/3x harmonics vs other tines) carries the lag and
  onset effect; a stand-in with a recorded thump; a stand-in with a stronger synthetic
  thump. The time-gated swap uses a fixed 100 ms window (onset - 20 ms to + 80 ms).
* The labelled onset is used as the reference for both real and stand-in. The labeller
  puts stand-in onsets ~3 ms before the placed sample 0, and the real fundamental reaches
  -6 dB ~5 ms later than S1's; a few ms of reference error is < 1 frame and cannot make
  the 2-4 frame gap, but onset timing per se was not swept.
* Higher tines' failures with the pretrain model behind the gate (not decomposed).
* Room from `ce153ea8cb0d` instead of each clip's own pre-pluck room; re-plucks, chords,
  music; the adaptive gate in a live-like (warmed-up) state; `onset_wait` other than 25.
* One run each; S1 sweeps and hybrids use 2 draws per clip. Small cells (n < 5): C4 >= 50 dB
  (1 real clip), D4 >= 50 (2), rest 38-50 (2), each higher tine (2-4).
* Odd result left unexplained: R-Eaft (real clip with E outside the attack window from S1,
  which includes the pre-onset room loop) raises misses behind the gate for the pretrain
  model (pre-gate 27 of 112 vs 10 for RRR) without changing the lag; the adaptive gate's
  state from the first frames may differ. Not followed up.

## Scripts

`common.py` (clips, configs, run, score), `manifest_real.py`, `run.py` (any manifest x
configs, parallel), `measure.py` (fundamental and overtone of the real clips), `build.py`
(S0/S1/S2/S1slow), `check_match.py`, `summarize.py`, `pair.py` (real vs stand-ins per clip),
`hybrid.py` + `hybrid_table.py` (8 band combinations), `attack.py` (attack per band),
`hybrid2.py` (one part swapped), `sweep_build.py` + `sweep_table.py` (step 4 and the H2
table). Order: manifest_real, run real --maps, measure, build, check_match, run S0/S1/S2,
hybrid S1 2, run H_S1, sweep_build, build S1slow (in python: `build("S1slow", draws=2,
groups=("C4","D4","E4"))`), hybrid2, run the rest.

## Tables

### A. Real vs S0 / S1 / S2, by tine group and by loudness band (all 92 clips; n = clips x draws)

**ft-gate**, by group

| cell | set | n | found % | ov events/clip (clips with one) | pitch@f0 | onset@f0 | pitch@ov band | onset@ov band | lag med / >4 | onset@f0 < 0.5 | other pluck events |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C4 | real | 21 | 95 | 0.48 (48%) | 0.93 | 0.82 | 0.56 | 0.59 | 5 / 57% | 5% | - |
| C4 | S0 | 105 | 94 | 0.35 (35%) | 0.93 | 0.86 | 0.51 | 0.37 | 3 / 31% | 4% | h3 5 |
| C4 | S1 | 105 | 100 | 0.61 (61%) | 0.94 | 0.87 | 0.65 | 0.59 | 2 / 16% | 0% | h2 1 |
| C4 | S2 | 105 | 95 | 0.32 (32%) | 0.93 | 0.87 | 0.51 | 0.35 | 3 / 33% | 4% | h3 2 |
| D4 | real | 19 | 100 | 0.37 (37%) | 0.92 | 0.85 | 0.66 | 0.46 | 2 / 16% | 0% | - |
| D4 | S0 | 95 | 100 | 0.21 (21%) | 0.93 | 0.87 | 0.43 | 0.26 | 0 / 5% | 0% | - |
| D4 | S1 | 95 | 100 | 0.56 (56%) | 0.93 | 0.86 | 0.83 | 0.55 | 0 / 0% | 0% | - |
| D4 | S2 | 95 | 100 | 0.23 (23%) | 0.92 | 0.88 | 0.47 | 0.28 | 0 / 7% | 0% | known 1 |
| E4 | real | 16 | 100 | 0.06 (6%) | 0.95 | 0.92 | 0.55 | 0.32 | 1 / 0% | 0% | - |
| E4 | S0 | 80 | 96 | 0.14 (14%) | 0.94 | 0.87 | 0.41 | 0.21 | 0 / 5% | 2% | hum 2 |
| E4 | S1 | 80 | 100 | 0.30 (30%) | 0.94 | 0.87 | 0.68 | 0.41 | -1 / 0% | 0% | - |
| E4 | S2 | 80 | 94 | 0.14 (14%) | 0.94 | 0.87 | 0.40 | 0.23 | 0 / 8% | 6% | hum 4, known 12 |
| rest | real | 36 | 100 | 0.00 (0%) | 0.93 | 0.81 | 0.04 | 0.01 | 2 / 8% | 0% | known 3 |
| rest | S0 | 180 | 100 | 0.02 (2%) | 0.95 | 0.84 | 0.26 | 0.10 | 0 / 0% | 0% | hum 1, nothing 4 |
| rest | S1 | 180 | 100 | 0.00 (0%) | 0.94 | 0.83 | 0.11 | 0.04 | 0 / 0% | 0% | nothing 2 |
| rest | S2 | 180 | 100 | 0.03 (3%) | 0.94 | 0.85 | 0.29 | 0.11 | 0 / 0% | 0% | known 24, nothing 5 |
| all | real | 92 | 99 | 0.20 (20%) | 0.93 | 0.84 | 0.48 | 0.31 | 2 / 20% | 1% | known 3 |
| all | S0 | 460 | 98 | 0.16 (16%) | 0.94 | 0.86 | 0.38 | 0.18 | 0 / 9% | 1% | h3 5, hum 3, nothing 4 |
| all | S1 | 460 | 100 | 0.31 (31%) | 0.94 | 0.85 | 0.62 | 0.39 | 0 / 4% | 0% | h2 1, nothing 2 |
| all | S2 | 460 | 98 | 0.16 (16%) | 0.93 | 0.86 | 0.41 | 0.21 | 0 / 10% | 2% | h3 2, hum 4, known 37, nothing 5 |

**ft-gate**, by band

| cell | set | n | found % | ov events/clip (clips with one) | pitch@f0 | onset@f0 | pitch@ov band | onset@ov band | lag med / >4 | onset@f0 < 0.5 | other pluck events |
|---|---|---|---|---|---|---|---|---|---|---|---|
| <38 | real | 16 | 94 | 0.44 (44%) | 0.90 | 0.82 | 0.53 | 0.56 | 4 / 50% | 6% | - |
| <38 | S0 | 80 | 92 | 0.23 (22%) | 0.91 | 0.83 | 0.47 | 0.16 | 3 / 36% | 5% | h3 2 |
| <38 | S1 | 80 | 100 | 0.55 (55%) | 0.92 | 0.85 | 0.69 | 0.56 | 2 / 19% | 0% | h2 1 |
| <38 | S2 | 80 | 94 | 0.26 (26%) | 0.91 | 0.84 | 0.48 | 0.19 | 3 / 40% | 5% | - |
| 38-50 | real | 26 | 100 | 0.42 (42%) | 0.93 | 0.83 | 0.66 | 0.49 | 2 / 27% | 0% | - |
| 38-50 | S0 | 130 | 98 | 0.28 (28%) | 0.93 | 0.88 | 0.43 | 0.31 | 1 / 10% | 2% | h3 3, hum 2 |
| 38-50 | S1 | 130 | 100 | 0.58 (58%) | 0.94 | 0.87 | 0.72 | 0.59 | 0 / 2% | 0% | - |
| 38-50 | S2 | 130 | 96 | 0.25 (25%) | 0.93 | 0.88 | 0.47 | 0.32 | 1 / 11% | 4% | h3 2, hum 4, known 1 |
| >=50 | real | 50 | 100 | 0.00 (0%) | 0.94 | 0.86 | 0.18 | 0.06 | 2 / 6% | 0% | known 3 |
| >=50 | S0 | 250 | 100 | 0.07 (7%) | 0.95 | 0.85 | 0.32 | 0.16 | 0 / 0% | 0% | hum 1, nothing 4 |
| >=50 | S1 | 250 | 100 | 0.08 (8%) | 0.94 | 0.85 | 0.35 | 0.17 | 0 / 0% | 0% | nothing 2 |
| >=50 | S2 | 250 | 100 | 0.07 (7%) | 0.94 | 0.86 | 0.34 | 0.15 | 0 / 1% | 0% | known 36, nothing 5 |

**ft-none**, by group

| cell | set | n | found % | ov events/clip (clips with one) | pitch@f0 | onset@f0 | pitch@ov band | onset@ov band | lag med / >4 | onset@f0 < 0.5 | other pluck events |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C4 | real | 21 | 100 | 0.14 (14%) | 0.95 | 0.90 | 0.41 | 0.27 | 2 / 24% | 5% | - |
| C4 | S0 | 105 | 99 | 0.06 (6%) | 0.95 | 0.90 | 0.31 | 0.16 | 0 / 15% | 0% | h2 1, h3 1 |
| C4 | S1 | 105 | 100 | 0.06 (6%) | 0.96 | 0.91 | 0.45 | 0.26 | 0 / 5% | 0% | - |
| C4 | S2 | 105 | 100 | 0.05 (5%) | 0.95 | 0.90 | 0.27 | 0.13 | 1 / 11% | 0% | h2 1, known 2 |
| D4 | real | 19 | 100 | 0.16 (16%) | 0.92 | 0.85 | 0.60 | 0.36 | 0 / 5% | 0% | - |
| D4 | S0 | 95 | 100 | 0.03 (3%) | 0.93 | 0.90 | 0.27 | 0.12 | -1 / 4% | 0% | - |
| D4 | S1 | 95 | 100 | 0.19 (19%) | 0.94 | 0.90 | 0.68 | 0.31 | -1 / 0% | 0% | - |
| D4 | S2 | 95 | 100 | 0.05 (5%) | 0.93 | 0.91 | 0.35 | 0.14 | -1 / 6% | 0% | known 1 |
| E4 | real | 16 | 100 | 0.06 (6%) | 0.94 | 0.88 | 0.55 | 0.28 | 0 / 0% | 0% | - |
| E4 | S0 | 80 | 100 | 0.04 (4%) | 0.94 | 0.88 | 0.28 | 0.11 | -1 / 5% | 0% | - |
| E4 | S1 | 80 | 100 | 0.11 (11%) | 0.94 | 0.90 | 0.56 | 0.27 | -1 / 0% | 0% | - |
| E4 | S2 | 80 | 100 | 0.04 (4%) | 0.94 | 0.87 | 0.31 | 0.14 | -1 / 6% | 0% | known 14 |
| rest | real | 36 | 100 | 0.00 (0%) | 0.95 | 0.85 | 0.01 | 0.00 | 0 / 0% | 0% | known 3, nothing 2 |
| rest | S0 | 180 | 100 | 0.02 (2%) | 0.95 | 0.90 | 0.10 | 0.06 | -1 / 0% | 0% | - |
| rest | S1 | 180 | 100 | 0.00 (0%) | 0.95 | 0.90 | 0.03 | 0.02 | -1 / 0% | 0% | - |
| rest | S2 | 180 | 100 | 0.02 (2%) | 0.95 | 0.91 | 0.12 | 0.07 | -1 / 0% | 0% | known 40 |
| all | real | 92 | 100 | 0.08 (8%) | 0.94 | 0.87 | 0.39 | 0.22 | 0 / 7% | 1% | known 3, nothing 2 |
| all | S0 | 460 | 100 | 0.03 (3%) | 0.95 | 0.90 | 0.20 | 0.10 | -1 / 5% | 0% | h2 1, h3 1 |
| all | S1 | 460 | 100 | 0.07 (7%) | 0.95 | 0.90 | 0.44 | 0.22 | -1 / 1% | 0% | - |
| all | S2 | 460 | 100 | 0.04 (4%) | 0.94 | 0.90 | 0.24 | 0.11 | -1 / 5% | 0% | h2 1, known 57 |

**ft-none**, by band

| cell | set | n | found % | ov events/clip (clips with one) | pitch@f0 | onset@f0 | pitch@ov band | onset@ov band | lag med / >4 | onset@f0 < 0.5 | other pluck events |
|---|---|---|---|---|---|---|---|---|---|---|---|
| <38 | real | 16 | 100 | 0.06 (6%) | 0.92 | 0.88 | 0.39 | 0.25 | 2 / 19% | 0% | - |
| <38 | S0 | 80 | 99 | 0.04 (4%) | 0.94 | 0.88 | 0.19 | 0.09 | 2 / 22% | 0% | - |
| <38 | S1 | 80 | 100 | 0.07 (8%) | 0.94 | 0.89 | 0.50 | 0.25 | -1 / 6% | 0% | - |
| <38 | S2 | 80 | 100 | 0.04 (4%) | 0.94 | 0.89 | 0.29 | 0.11 | 0 / 22% | 0% | - |
| 38-50 | real | 26 | 100 | 0.23 (23%) | 0.94 | 0.86 | 0.54 | 0.35 | 0 / 12% | 4% | - |
| 38-50 | S0 | 130 | 100 | 0.02 (2%) | 0.94 | 0.90 | 0.30 | 0.12 | -1 / 5% | 0% | h2 1 |
| 38-50 | S1 | 130 | 100 | 0.17 (17%) | 0.95 | 0.91 | 0.53 | 0.29 | -1 / 0% | 0% | - |
| 38-50 | S2 | 130 | 100 | 0.05 (5%) | 0.95 | 0.91 | 0.27 | 0.14 | -1 / 4% | 0% | h2 1, known 3 |
| >=50 | real | 50 | 100 | 0.00 (0%) | 0.95 | 0.87 | 0.13 | 0.03 | 0 / 0% | 0% | known 3, nothing 2 |
| >=50 | S0 | 250 | 100 | 0.04 (4%) | 0.95 | 0.90 | 0.16 | 0.09 | -1 / 0% | 0% | h3 1 |
| >=50 | S1 | 250 | 100 | 0.02 (2%) | 0.95 | 0.90 | 0.18 | 0.10 | -1 / 0% | 0% | - |
| >=50 | S2 | 250 | 100 | 0.03 (3%) | 0.95 | 0.90 | 0.18 | 0.09 | -1 / 0% | 0% | known 54 |

**pre-none**, by group

| cell | set | n | found % | ov events/clip (clips with one) | pitch@f0 | onset@f0 | pitch@ov band | onset@ov band | lag med / >4 | onset@f0 < 0.5 | other pluck events |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C4 | real | 21 | 86 | 0.52 (52%) | 0.93 | 0.87 | 0.67 | 0.57 | 4 / 33% | 14% | - |
| C4 | S0 | 105 | 94 | 0.28 (28%) | 0.95 | 0.91 | 0.50 | 0.34 | 1 / 25% | 0% | h3 2 |
| C4 | S1 | 105 | 100 | 0.44 (44%) | 0.95 | 0.93 | 0.65 | 0.53 | 1 / 11% | 0% | h3 1 |
| C4 | S2 | 105 | 96 | 0.26 (26%) | 0.95 | 0.92 | 0.48 | 0.33 | 1 / 23% | 0% | known 1 |
| D4 | real | 19 | 100 | 0.58 (58%) | 0.91 | 0.77 | 0.77 | 0.54 | 2 / 42% | 0% | - |
| D4 | S0 | 95 | 92 | 0.18 (18%) | 0.93 | 0.89 | 0.44 | 0.25 | 1 / 33% | 2% | - |
| D4 | S1 | 95 | 100 | 0.60 (60%) | 0.92 | 0.90 | 0.83 | 0.56 | 0 / 17% | 0% | - |
| D4 | S2 | 95 | 94 | 0.19 (19%) | 0.92 | 0.90 | 0.52 | 0.30 | 1 / 23% | 0% | known 1 |
| E4 | real | 16 | 100 | 0.12 (12%) | 0.93 | 0.78 | 0.61 | 0.35 | 0 / 0% | 0% | - |
| E4 | S0 | 80 | 98 | 0.06 (6%) | 0.93 | 0.87 | 0.41 | 0.23 | 0 / 5% | 0% | - |
| E4 | S1 | 80 | 100 | 0.15 (15%) | 0.93 | 0.88 | 0.61 | 0.37 | -1 / 0% | 0% | - |
| E4 | S2 | 80 | 94 | 0.07 (8%) | 0.93 | 0.86 | 0.38 | 0.18 | 0 / 9% | 1% | known 10 |
| rest | real | 36 | 100 | 0.00 (0%) | 0.93 | 0.81 | 0.03 | 0.01 | 2 / 11% | 0% | known 1, nothing 1 |
| rest | S0 | 180 | 100 | 0.01 (1%) | 0.94 | 0.90 | 0.17 | 0.09 | -1 / 0% | 0% | - |
| rest | S1 | 180 | 100 | 0.00 (0%) | 0.94 | 0.90 | 0.06 | 0.05 | -1 / 0% | 0% | - |
| rest | S2 | 180 | 100 | 0.02 (2%) | 0.94 | 0.91 | 0.18 | 0.12 | -1 / 0% | 0% | known 31 |
| all | real | 92 | 97 | 0.26 (26%) | 0.93 | 0.81 | 0.57 | 0.35 | 2 / 21% | 3% | known 1, nothing 1 |
| all | S0 | 460 | 97 | 0.11 (11%) | 0.94 | 0.89 | 0.35 | 0.20 | 0 / 13% | 0% | h3 2 |
| all | S1 | 460 | 100 | 0.25 (25%) | 0.94 | 0.90 | 0.60 | 0.39 | 0 / 6% | 0% | h3 1 |
| all | S2 | 460 | 97 | 0.12 (12%) | 0.94 | 0.90 | 0.36 | 0.20 | 0 / 12% | 0% | known 43 |

**pre-none**, by band

| cell | set | n | found % | ov events/clip (clips with one) | pitch@f0 | onset@f0 | pitch@ov band | onset@ov band | lag med / >4 | onset@f0 < 0.5 | other pluck events |
|---|---|---|---|---|---|---|---|---|---|---|---|
| <38 | real | 16 | 81 | 0.50 (50%) | 0.89 | 0.79 | 0.67 | 0.54 | 5 / 62% | 19% | - |
| <38 | S0 | 80 | 84 | 0.21 (21%) | 0.92 | 0.85 | 0.39 | 0.18 | 6 / 60% | 2% | - |
| <38 | S1 | 80 | 100 | 0.47 (48%) | 0.92 | 0.89 | 0.73 | 0.54 | 1 / 35% | 0% | - |
| <38 | S2 | 80 | 89 | 0.23 (22%) | 0.92 | 0.87 | 0.52 | 0.24 | 4 / 48% | 0% | - |
| 38-50 | real | 26 | 100 | 0.58 (58%) | 0.93 | 0.82 | 0.72 | 0.53 | 2 / 23% | 0% | - |
| 38-50 | S0 | 130 | 98 | 0.22 (22%) | 0.94 | 0.91 | 0.49 | 0.30 | 1 / 10% | 0% | h3 2 |
| 38-50 | S1 | 130 | 100 | 0.55 (55%) | 0.94 | 0.92 | 0.69 | 0.53 | 0 / 0% | 0% | h3 1 |
| 38-50 | S2 | 130 | 95 | 0.22 (22%) | 0.94 | 0.92 | 0.48 | 0.35 | 1 / 12% | 1% | known 2 |
| >=50 | real | 50 | 100 | 0.02 (2%) | 0.93 | 0.81 | 0.19 | 0.11 | 2 / 6% | 0% | known 1, nothing 1 |
| >=50 | S0 | 250 | 100 | 0.02 (2%) | 0.94 | 0.89 | 0.24 | 0.15 | -1 / 0% | 0% | - |
| >=50 | S1 | 250 | 100 | 0.02 (2%) | 0.94 | 0.90 | 0.30 | 0.17 | -1 / 0% | 0% | - |
| >=50 | S2 | 250 | 100 | 0.04 (4%) | 0.94 | 0.90 | 0.26 | 0.13 | -1 / 0% | 0% | known 41 |

**pre-gate**, by group

| cell | set | n | found % | ov events/clip (clips with one) | pitch@f0 | onset@f0 | pitch@ov band | onset@ov band | lag med / >4 | onset@f0 < 0.5 | other pluck events |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C4 | real | 21 | 95 | 0.71 (71%) | 0.93 | 0.77 | 0.75 | 0.72 | 6 / 67% | 5% | - |
| C4 | S0 | 105 | 95 | 0.44 (44%) | 0.95 | 0.87 | 0.63 | 0.49 | 4 / 42% | 3% | h3 8 |
| C4 | S1 | 105 | 99 | 0.81 (81%) | 0.95 | 0.88 | 0.82 | 0.73 | 2 / 24% | 1% | h3 2 |
| C4 | S2 | 105 | 95 | 0.48 (48%) | 0.95 | 0.88 | 0.68 | 0.51 | 4 / 39% | 4% | h2 1, h3 3, known 1 |
| D4 | real | 19 | 79 | 0.21 (21%) | 0.92 | 0.64 | 0.81 | 0.39 | 6 / 84% | 21% | - |
| D4 | S0 | 95 | 99 | 0.27 (27%) | 0.93 | 0.81 | 0.55 | 0.28 | 4 / 45% | 0% | - |
| D4 | S1 | 95 | 100 | 0.62 (62%) | 0.93 | 0.81 | 0.89 | 0.64 | 1 / 19% | 0% | - |
| D4 | S2 | 95 | 99 | 0.31 (31%) | 0.93 | 0.81 | 0.57 | 0.29 | 4 / 37% | 0% | - |
| E4 | real | 16 | 100 | 0.12 (12%) | 0.91 | 0.62 | 0.60 | 0.29 | 4 / 38% | 0% | - |
| E4 | S0 | 80 | 88 | 0.14 (14%) | 0.92 | 0.71 | 0.39 | 0.18 | 3 / 15% | 1% | hum 1 |
| E4 | S1 | 80 | 99 | 0.31 (31%) | 0.92 | 0.72 | 0.64 | 0.41 | 2 / 1% | 0% | - |
| E4 | S2 | 80 | 90 | 0.16 (16%) | 0.92 | 0.74 | 0.35 | 0.17 | 3 / 11% | 4% | hum 1, known 7 |
| rest | real | 36 | 78 | 0.00 (0%) | 0.93 | 0.66 | 0.05 | 0.02 | 4 / 47% | 22% | nothing 1 |
| rest | S0 | 180 | 99 | 0.07 (7%) | 0.95 | 0.80 | 0.26 | 0.16 | 2 / 1% | 0% | nothing 3 |
| rest | S1 | 180 | 100 | 0.00 (0%) | 0.94 | 0.79 | 0.12 | 0.08 | 2 / 1% | 0% | nothing 2 |
| rest | S2 | 180 | 100 | 0.04 (4%) | 0.94 | 0.80 | 0.29 | 0.18 | 1 / 1% | 0% | known 26, nothing 5 |
| all | real | 92 | 86 | 0.23 (23%) | 0.92 | 0.66 | 0.58 | 0.29 | 5 / 58% | 14% | nothing 1 |
| all | S0 | 460 | 96 | 0.21 (21%) | 0.94 | 0.80 | 0.41 | 0.23 | 2 / 22% | 1% | h3 8, hum 1, nothing 3 |
| all | S1 | 460 | 100 | 0.37 (37%) | 0.94 | 0.79 | 0.68 | 0.44 | 2 / 10% | 0% | h3 2, nothing 2 |
| all | S2 | 460 | 97 | 0.22 (22%) | 0.93 | 0.81 | 0.46 | 0.24 | 2 / 19% | 2% | h2 1, h3 3, hum 1, known 34, nothing 5 |

**pre-gate**, by band

| cell | set | n | found % | ov events/clip (clips with one) | pitch@f0 | onset@f0 | pitch@ov band | onset@ov band | lag med / >4 | onset@f0 < 0.5 | other pluck events |
|---|---|---|---|---|---|---|---|---|---|---|---|
| <38 | real | 16 | 94 | 0.50 (50%) | 0.91 | 0.71 | 0.73 | 0.51 | 7 / 88% | 6% | - |
| <38 | S0 | 80 | 92 | 0.26 (26%) | 0.92 | 0.78 | 0.58 | 0.24 | 6 / 68% | 4% | h3 4 |
| <38 | S1 | 80 | 99 | 0.64 (64%) | 0.92 | 0.81 | 0.83 | 0.70 | 3 / 44% | 1% | h3 1 |
| <38 | S2 | 80 | 95 | 0.34 (34%) | 0.92 | 0.79 | 0.58 | 0.20 | 5 / 57% | 5% | - |
| 38-50 | real | 26 | 81 | 0.50 (50%) | 0.93 | 0.66 | 0.82 | 0.53 | 5 / 65% | 19% | - |
| 38-50 | S0 | 130 | 97 | 0.38 (38%) | 0.94 | 0.85 | 0.56 | 0.34 | 3 / 29% | 1% | h3 4, hum 1 |
| 38-50 | S1 | 130 | 100 | 0.72 (72%) | 0.94 | 0.83 | 0.85 | 0.69 | 2 / 7% | 0% | h3 1 |
| 38-50 | S2 | 130 | 96 | 0.39 (39%) | 0.94 | 0.85 | 0.58 | 0.40 | 3 / 28% | 2% | h2 1, h3 3, hum 1 |
| >=50 | real | 50 | 86 | 0.00 (0%) | 0.92 | 0.64 | 0.14 | 0.09 | 4 / 44% | 14% | nothing 1 |
| >=50 | S0 | 250 | 97 | 0.10 (10%) | 0.94 | 0.79 | 0.33 | 0.20 | 2 / 3% | 0% | nothing 3 |
| >=50 | S1 | 250 | 100 | 0.10 (10%) | 0.94 | 0.77 | 0.37 | 0.23 | 2 / 0% | 0% | nothing 2 |
| >=50 | S2 | 250 | 98 | 0.08 (8%) | 0.94 | 0.80 | 0.33 | 0.18 | 2 / 2% | 0% | known 34, nothing 5 |

### B. Band swaps, real clip x S1 (draws 0-1), all 8 combinations (F O E: source of the fundamental band, overtone band, rest)

**ft-none** (H_S1; RRR identical to the real clip in lag, overtone events, found and onset@f0: 112/112)

| F O E | group | n | ov event % | lag mean | lag > 4 % | onset@f0 median | onset@f0 < 0.5 % | onset@ov | pitch@ov | missed |
|---|---|---|---|---|---|---|---|---|---|---|
| R R R | low3 | 112 | 12 | 1.9 | 11 | 0.87 | 2 | 0.29 | 0.54 | 0 |
| S R R | low3 | 112 | 20 | 1.1 | 5 | 0.87 | 0 | 0.37 | 0.55 | 0 |
| R S R | low3 | 112 | 6 | 0.5 | 5 | 0.89 | 2 | 0.21 | 0.54 | 1 |
| R R S | low3 | 112 | 9 | 0.4 | 5 | 0.90 | 1 | 0.29 | 0.53 | 0 |
| R S S | low3 | 112 | 7 | -0.6 | 2 | 0.91 | 0 | 0.25 | 0.54 | 0 |
| S R S | low3 | 112 | 13 | 0.2 | 5 | 0.89 | 0 | 0.35 | 0.54 | 0 |
| S S R | low3 | 112 | 5 | 0.1 | 4 | 0.89 | 0 | 0.25 | 0.53 | 0 |
| S S S | low3 | 112 | 9 | -0.8 | 2 | 0.90 | 0 | 0.29 | 0.53 | 0 |
| R R R | C4 | 42 | 14 | 5.0 | 24 | 0.90 | 5 | 0.27 | 0.41 | 0 |
| S R R | C4 | 42 | 17 | 3.3 | 14 | 0.88 | 0 | 0.29 | 0.44 | 0 |
| R S R | C4 | 42 | 10 | 2.8 | 14 | 0.91 | 5 | 0.27 | 0.44 | 1 |
| R R S | C4 | 42 | 5 | 2.4 | 14 | 0.91 | 2 | 0.28 | 0.41 | 0 |
| R S S | C4 | 42 | 7 | 0.2 | 5 | 0.91 | 0 | 0.29 | 0.47 | 0 |
| S R S | C4 | 42 | 12 | 1.8 | 14 | 0.89 | 0 | 0.30 | 0.46 | 0 |
| S S R | C4 | 42 | 2 | 1.8 | 10 | 0.90 | 0 | 0.26 | 0.45 | 0 |
| S S S | C4 | 42 | 5 | -0.1 | 5 | 0.91 | 0 | 0.27 | 0.46 | 0 |
| R R R | D4 | 38 | 16 | 0.5 | 5 | 0.85 | 0 | 0.36 | 0.60 | 0 |
| S R R | D4 | 38 | 21 | 0.0 | 0 | 0.85 | 0 | 0.40 | 0.62 | 0 |
| R S R | D4 | 38 | 5 | -0.7 | 0 | 0.88 | 0 | 0.23 | 0.64 | 0 |
| R R S | D4 | 38 | 16 | -0.8 | 0 | 0.90 | 0 | 0.35 | 0.64 | 0 |
| R S S | D4 | 38 | 8 | -1.3 | 0 | 0.91 | 0 | 0.25 | 0.66 | 0 |
| S R S | D4 | 38 | 18 | -1.0 | 0 | 0.89 | 0 | 0.40 | 0.67 | 0 |
| S S R | D4 | 38 | 8 | -0.9 | 0 | 0.89 | 0 | 0.27 | 0.62 | 0 |
| S S S | D4 | 38 | 16 | -1.5 | 0 | 0.91 | 0 | 0.28 | 0.67 | 0 |
| R R R | E4 | 32 | 6 | -0.3 | 0 | 0.88 | 0 | 0.28 | 0.55 | 0 |
| S R R | E4 | 32 | 22 | -0.6 | 0 | 0.87 | 0 | 0.40 | 0.54 | 0 |
| R S R | E4 | 32 | 3 | -1.0 | 0 | 0.88 | 0 | 0.15 | 0.58 | 0 |
| R R S | E4 | 32 | 6 | -0.7 | 0 | 0.89 | 0 | 0.25 | 0.57 | 0 |
| R S S | E4 | 32 | 6 | -0.9 | 0 | 0.90 | 0 | 0.22 | 0.58 | 0 |
| S R S | E4 | 32 | 9 | -0.5 | 0 | 0.90 | 0 | 0.35 | 0.55 | 0 |
| S S R | E4 | 32 | 6 | -0.8 | 0 | 0.88 | 0 | 0.19 | 0.55 | 0 |
| S S S | E4 | 32 | 6 | -0.9 | 0 | 0.90 | 0 | 0.29 | 0.58 | 0 |

**ft-gate** (H_S1; RRR identical to the real clip in lag, overtone events, found and onset@f0: 112/112)

| F O E | group | n | ov event % | lag mean | lag > 4 % | onset@f0 median | onset@f0 < 0.5 % | onset@ov | pitch@ov | missed |
|---|---|---|---|---|---|---|---|---|---|---|
| R R R | low3 | 112 | 32 | 5.2 | 27 | 0.85 | 2 | 0.43 | 0.58 | 2 |
| S R R | low3 | 112 | 33 | 5.5 | 24 | 0.82 | 2 | 0.43 | 0.57 | 2 |
| R S R | low3 | 112 | 45 | 2.5 | 7 | 0.86 | 4 | 0.49 | 0.68 | 5 |
| R R S | low3 | 112 | 35 | 3.6 | 18 | 0.88 | 1 | 0.47 | 0.63 | 1 |
| R S S | low3 | 112 | 49 | 0.8 | 7 | 0.87 | 0 | 0.52 | 0.70 | 0 |
| S R S | low3 | 112 | 35 | 3.5 | 12 | 0.87 | 0 | 0.45 | 0.64 | 1 |
| S S R | low3 | 112 | 42 | 2.1 | 9 | 0.85 | 2 | 0.46 | 0.67 | 2 |
| S S S | low3 | 112 | 50 | 1.0 | 7 | 0.87 | 0 | 0.51 | 0.70 | 0 |
| R R R | C4 | 42 | 48 | 10.5 | 57 | 0.82 | 5 | 0.59 | 0.56 | 2 |
| S R R | C4 | 42 | 43 | 10.1 | 50 | 0.82 | 5 | 0.57 | 0.54 | 2 |
| R S R | C4 | 42 | 64 | 6.7 | 19 | 0.84 | 10 | 0.66 | 0.68 | 5 |
| R R S | C4 | 42 | 43 | 8.3 | 48 | 0.87 | 2 | 0.53 | 0.57 | 1 |
| R S S | C4 | 42 | 67 | 3.3 | 19 | 0.87 | 0 | 0.62 | 0.67 | 0 |
| S R S | C4 | 42 | 38 | 7.8 | 33 | 0.86 | 0 | 0.51 | 0.58 | 1 |
| S S R | C4 | 42 | 62 | 5.0 | 21 | 0.85 | 5 | 0.65 | 0.68 | 2 |
| S S S | C4 | 42 | 64 | 3.0 | 19 | 0.86 | 0 | 0.60 | 0.65 | 0 |
| R R R | D4 | 38 | 37 | 2.8 | 16 | 0.85 | 0 | 0.46 | 0.66 | 0 |
| S R R | D4 | 38 | 39 | 4.5 | 16 | 0.79 | 0 | 0.43 | 0.66 | 0 |
| R S R | D4 | 38 | 50 | 0.2 | 0 | 0.86 | 0 | 0.50 | 0.76 | 0 |
| R R S | D4 | 38 | 47 | 1.3 | 0 | 0.89 | 0 | 0.49 | 0.74 | 0 |
| R S S | D4 | 38 | 50 | -0.5 | 0 | 0.88 | 0 | 0.51 | 0.79 | 0 |
| S R S | D4 | 38 | 47 | 1.4 | 0 | 0.85 | 0 | 0.50 | 0.76 | 0 |
| S S R | D4 | 38 | 47 | 1.0 | 3 | 0.84 | 0 | 0.49 | 0.74 | 0 |
| S S S | D4 | 38 | 53 | 0.2 | 0 | 0.86 | 0 | 0.51 | 0.80 | 0 |
| R R R | E4 | 32 | 6 | 0.9 | 0 | 0.92 | 0 | 0.32 | 0.55 | 0 |
| S R R | E4 | 32 | 12 | 0.7 | 0 | 0.91 | 0 | 0.38 | 0.55 | 0 |
| R S R | E4 | 32 | 12 | -0.2 | 0 | 0.88 | 0 | 0.31 | 0.59 | 0 |
| R R S | E4 | 32 | 9 | 0.1 | 0 | 0.90 | 0 | 0.31 | 0.60 | 0 |
| R S S | E4 | 32 | 25 | -0.9 | 0 | 0.86 | 0 | 0.41 | 0.69 | 0 |
| S R S | E4 | 32 | 16 | 0.2 | 0 | 0.89 | 0 | 0.38 | 0.64 | 0 |
| S S R | E4 | 32 | 9 | -0.4 | 0 | 0.87 | 0 | 0.32 | 0.59 | 0 |
| S S S | E4 | 32 | 28 | -0.6 | 0 | 0.87 | 0 | 0.41 | 0.67 | 0 |

**pre-none** (H_S1; RRR identical to the real clip in lag, overtone events, found and onset@f0: 112/112)

| F O E | group | n | ov event % | lag mean | lag > 4 % | onset@f0 median | onset@f0 < 0.5 % | onset@ov | pitch@ov | missed |
|---|---|---|---|---|---|---|---|---|---|---|
| R R R | low3 | 112 | 43 | 8.2 | 27 | 0.81 | 5 | 0.48 | 0.66 | 6 |
| S R R | low3 | 112 | 46 | 7.9 | 26 | 0.80 | 2 | 0.50 | 0.68 | 8 |
| R S R | low3 | 112 | 33 | 6.8 | 18 | 0.84 | 4 | 0.44 | 0.70 | 14 |
| R R S | low3 | 112 | 38 | 4.0 | 16 | 0.86 | 0 | 0.46 | 0.64 | 2 |
| R S S | low3 | 112 | 41 | 1.3 | 9 | 0.89 | 0 | 0.49 | 0.67 | 0 |
| S R S | low3 | 112 | 44 | 3.1 | 14 | 0.87 | 0 | 0.50 | 0.66 | 1 |
| S S R | low3 | 112 | 38 | 5.1 | 16 | 0.87 | 1 | 0.43 | 0.70 | 8 |
| S S S | low3 | 112 | 38 | 0.9 | 10 | 0.90 | 0 | 0.45 | 0.67 | 0 |
| R R R | C4 | 42 | 52 | 11.8 | 33 | 0.87 | 14 | 0.57 | 0.67 | 6 |
| S R R | C4 | 42 | 50 | 11.0 | 33 | 0.86 | 2 | 0.52 | 0.67 | 6 |
| R S R | C4 | 42 | 48 | 9.3 | 19 | 0.91 | 10 | 0.55 | 0.70 | 9 |
| R R S | C4 | 42 | 45 | 6.5 | 19 | 0.91 | 0 | 0.52 | 0.65 | 2 |
| R S S | C4 | 42 | 52 | 2.1 | 12 | 0.93 | 0 | 0.53 | 0.67 | 0 |
| S R S | C4 | 42 | 48 | 4.9 | 17 | 0.90 | 0 | 0.57 | 0.64 | 1 |
| S S R | C4 | 42 | 45 | 6.7 | 19 | 0.91 | 0 | 0.52 | 0.70 | 4 |
| S S S | C4 | 42 | 40 | 1.4 | 12 | 0.93 | 0 | 0.51 | 0.64 | 0 |
| R R R | D4 | 38 | 58 | 10.6 | 42 | 0.77 | 0 | 0.54 | 0.77 | 0 |
| S R R | D4 | 38 | 58 | 10.8 | 39 | 0.78 | 3 | 0.57 | 0.78 | 2 |
| R S R | D4 | 38 | 42 | 10.0 | 32 | 0.83 | 0 | 0.49 | 0.80 | 3 |
| R R S | D4 | 38 | 55 | 4.6 | 26 | 0.85 | 0 | 0.55 | 0.78 | 0 |
| R S S | D4 | 38 | 53 | 2.0 | 13 | 0.89 | 0 | 0.52 | 0.83 | 0 |
| S R S | D4 | 38 | 55 | 3.9 | 24 | 0.84 | 0 | 0.62 | 0.80 | 0 |
| S S R | D4 | 38 | 55 | 8.3 | 26 | 0.85 | 3 | 0.52 | 0.81 | 2 |
| S S S | D4 | 38 | 55 | 1.6 | 16 | 0.90 | 0 | 0.52 | 0.84 | 0 |
| R R R | E4 | 32 | 12 | 0.6 | 0 | 0.78 | 0 | 0.35 | 0.61 | 0 |
| S R R | E4 | 32 | 25 | 0.3 | 0 | 0.80 | 0 | 0.45 | 0.62 | 0 |
| R S R | E4 | 32 | 3 | -0.4 | 0 | 0.82 | 0 | 0.26 | 0.61 | 2 |
| R R S | E4 | 32 | 9 | 0.1 | 0 | 0.84 | 0 | 0.33 | 0.60 | 0 |
| R S S | E4 | 32 | 12 | -0.6 | 0 | 0.87 | 0 | 0.31 | 0.60 | 0 |
| S R S | E4 | 32 | 25 | -0.4 | 0 | 0.85 | 0 | 0.45 | 0.63 | 0 |
| S S R | E4 | 32 | 9 | -0.7 | 0 | 0.83 | 0 | 0.30 | 0.61 | 2 |
| S S S | E4 | 32 | 12 | -0.7 | 0 | 0.89 | 0 | 0.38 | 0.61 | 0 |

**pre-gate** (H_S1; RRR identical to the real clip in lag, overtone events, found and onset@f0: 112/112)

| F O E | group | n | ov event % | lag mean | lag > 4 % | onset@f0 median | onset@f0 < 0.5 % | onset@ov | pitch@ov | missed |
|---|---|---|---|---|---|---|---|---|---|---|
| R R R | low3 | 112 | 38 | 8.3 | 64 | 0.65 | 9 | 0.42 | 0.71 | 10 |
| S R R | low3 | 112 | 38 | 9.7 | 71 | 0.63 | 21 | 0.42 | 0.70 | 25 |
| R S R | low3 | 112 | 53 | 4.0 | 21 | 0.73 | 8 | 0.54 | 0.78 | 9 |
| R R S | low3 | 112 | 54 | 5.4 | 32 | 0.79 | 1 | 0.56 | 0.74 | 1 |
| R S S | low3 | 112 | 63 | 2.2 | 12 | 0.79 | 3 | 0.60 | 0.81 | 3 |
| S R S | low3 | 112 | 54 | 5.6 | 34 | 0.79 | 1 | 0.58 | 0.74 | 3 |
| S S R | low3 | 112 | 51 | 4.7 | 25 | 0.72 | 4 | 0.55 | 0.77 | 5 |
| S S S | low3 | 112 | 61 | 2.3 | 16 | 0.80 | 0 | 0.58 | 0.80 | 0 |
| R R R | C4 | 42 | 71 | 12.0 | 67 | 0.77 | 5 | 0.72 | 0.75 | 2 |
| S R R | C4 | 42 | 71 | 11.5 | 64 | 0.80 | 7 | 0.73 | 0.73 | 4 |
| R S R | C4 | 42 | 76 | 5.2 | 21 | 0.83 | 14 | 0.77 | 0.84 | 6 |
| R R S | C4 | 42 | 76 | 8.6 | 52 | 0.88 | 2 | 0.70 | 0.77 | 1 |
| R S S | C4 | 42 | 86 | 3.3 | 21 | 0.88 | 7 | 0.76 | 0.84 | 3 |
| S R S | C4 | 42 | 71 | 8.4 | 52 | 0.87 | 2 | 0.71 | 0.76 | 2 |
| S S R | C4 | 42 | 74 | 4.4 | 33 | 0.84 | 5 | 0.75 | 0.83 | 2 |
| S S S | C4 | 42 | 81 | 3.0 | 24 | 0.87 | 0 | 0.73 | 0.82 | 0 |
| R R R | D4 | 38 | 21 | 7.8 | 84 | 0.64 | 21 | 0.39 | 0.81 | 8 |
| S R R | D4 | 38 | 24 | 11.9 | 84 | 0.57 | 32 | 0.38 | 0.78 | 12 |
| R S R | D4 | 38 | 55 | 4.2 | 32 | 0.71 | 8 | 0.55 | 0.83 | 3 |
| R R S | D4 | 38 | 58 | 3.7 | 26 | 0.79 | 0 | 0.59 | 0.87 | 0 |
| R S S | D4 | 38 | 61 | 1.3 | 5 | 0.81 | 0 | 0.61 | 0.88 | 0 |
| S R S | D4 | 38 | 61 | 4.4 | 34 | 0.79 | 0 | 0.62 | 0.87 | 0 |
| S S R | D4 | 38 | 55 | 6.7 | 32 | 0.72 | 5 | 0.55 | 0.80 | 2 |
| S S S | D4 | 38 | 61 | 2.2 | 21 | 0.81 | 0 | 0.64 | 0.88 | 0 |
| R R R | E4 | 32 | 12 | 4.2 | 38 | 0.62 | 0 | 0.29 | 0.60 | 0 |
| S R R | E4 | 32 | 12 | 4.7 | 62 | 0.57 | 28 | 0.30 | 0.53 | 9 |
| R S R | E4 | 32 | 19 | 2.1 | 6 | 0.71 | 0 | 0.39 | 0.58 | 0 |
| R R S | E4 | 32 | 19 | 3.2 | 12 | 0.71 | 0 | 0.33 | 0.59 | 0 |
| R S S | E4 | 32 | 38 | 1.8 | 6 | 0.74 | 0 | 0.45 | 0.66 | 0 |
| S R S | E4 | 32 | 25 | 3.4 | 9 | 0.72 | 0 | 0.42 | 0.62 | 1 |
| S S R | E4 | 32 | 16 | 2.5 | 6 | 0.64 | 3 | 0.29 | 0.57 | 1 |
| S S S | E4 | 32 | 34 | 1.7 | 0 | 0.71 | 0 | 0.40 | 0.64 | 0 |

### C. Step 4 sweeps on S1, S1slow, and single-part swaps (C4 + D4 + E4)

**ft-none** (C4 + D4 + E4)

| stand-in | n | ov event % | pitch@ov | onset@ov | lag mean | lag > 4 % | onset@f0 | onset@f0 < 0.5 % | missed |
|---|---|---|---|---|---|---|---|---|---|
| real clips | 56 | 12 | 0.54 | 0.29 | 1.9 | 11 | 0.87 | 2 | 0 |
| S1 (as matched) | 112 | 9 | 0.53 | 0.29 | -0.8 | 2 | 0.90 | 0 | 0 |
| lev-15 | 112 | 11 | 0.47 | 0.18 | 24.0 | 46 | 0.78 | 36 | 47 |
| lev-10 | 112 | 11 | 0.50 | 0.24 | 10.5 | 28 | 0.87 | 15 | 20 |
| lev-5 | 112 | 7 | 0.52 | 0.27 | 1.1 | 12 | 0.89 | 0 | 0 |
| lev+5 | 112 | 12 | 0.55 | 0.30 | -1.0 | 0 | 0.91 | 0 | 0 |
| lev+10 | 112 | 16 | 0.56 | 0.32 | -1.0 | 0 | 0.91 | 0 | 0 |
| lev+15 | 112 | 16 | 0.59 | 0.35 | -0.9 | 0 | 0.92 | 0 | 0 |
| ovdb-20 | 112 | 1 | 0.04 | 0.02 | 2.8 | 15 | 0.88 | 0 | 0 |
| ovdb-10 | 112 | 3 | 0.26 | 0.10 | 0.5 | 8 | 0.89 | 0 | 0 |
| ovdb-5 | 112 | 4 | 0.38 | 0.18 | -0.4 | 4 | 0.90 | 0 | 0 |
| ovdb+5 | 112 | 25 | 0.65 | 0.40 | -1.2 | 0 | 0.91 | 0 | 0 |
| ovdb+10 | 112 | 54 | 0.74 | 0.52 | -1.5 | 0 | 0.92 | 0 | 1 |
| ovr0.5 | 112 | 12 | 0.69 | 0.31 | -1.2 | 0 | 0.92 | 0 | 0 |
| ovr2.0 | 112 | 4 | 0.18 | 0.11 | -0.0 | 6 | 0.88 | 0 | 0 |
| S1slow (tones rise over 20 ms) | 112 | 1 | 0.51 | 0.17 | -0.4 | 4 | 0.87 | 0 | 0 |

**ft-none**: one part swapped (hybrid2.py; R- = real clip with that part from S1, S+ = S1 with that part real)

| hybrid | n | ov event % | pitch@ov | onset@ov | lag mean | lag > 4 % | onset@f0 | onset@f0 < 0.5 % | missed |
|---|---|---|---|---|---|---|---|---|---|
| RRR (real) | 112 | 12 | 0.54 | 0.29 | 1.9 | 11 | 0.87 | 2 | 0 |
| SSS (S1) | 112 | 9 | 0.53 | 0.29 | -0.8 | 2 | 0.90 | 0 | 0 |
| R-Elow | 112 | 12 | 0.52 | 0.29 | 2.0 | 10 | 0.88 | 0 | 0 |
| R-Emid | 112 | 10 | 0.50 | 0.29 | 0.6 | 7 | 0.89 | 1 | 0 |
| R-Ehigh | 112 | 12 | 0.58 | 0.29 | 1.7 | 5 | 0.89 | 3 | 1 |
| R-Eatk | 112 | 11 | 0.57 | 0.29 | 1.0 | 5 | 0.89 | 0 | 0 |
| R-Eaft | 112 | 12 | 0.50 | 0.30 | 1.8 | 11 | 0.86 | 2 | 0 |
| R-Oatk | 112 | 7 | 0.52 | 0.18 | 0.6 | 5 | 0.89 | 3 | 1 |
| R-Oaft | 112 | 9 | 0.57 | 0.30 | 1.8 | 11 | 0.88 | 2 | 0 |
| S+Elow | 112 | 9 | 0.55 | 0.26 | -0.8 | 2 | 0.91 | 0 | 0 |
| S+Emid | 112 | 7 | 0.55 | 0.26 | -0.6 | 4 | 0.90 | 0 | 0 |
| S+Ehigh | 112 | 9 | 0.50 | 0.24 | -0.8 | 2 | 0.90 | 0 | 0 |
| S+Eatk | 112 | 7 | 0.52 | 0.24 | -0.6 | 3 | 0.88 | 0 | 0 |
| S+Eaft | 112 | 10 | 0.57 | 0.28 | -0.7 | 2 | 0.90 | 0 | 0 |
| S+Oatk | 112 | 14 | 0.53 | 0.33 | -0.1 | 5 | 0.90 | 0 | 0 |
| S+Oaft | 112 | 10 | 0.52 | 0.25 | -0.9 | 4 | 0.90 | 0 | 0 |

**ft-gate** (C4 + D4 + E4)

| stand-in | n | ov event % | pitch@ov | onset@ov | lag mean | lag > 4 % | onset@f0 | onset@f0 < 0.5 % | missed |
|---|---|---|---|---|---|---|---|---|---|
| real clips | 56 | 32 | 0.58 | 0.43 | 5.2 | 27 | 0.85 | 2 | 1 |
| S1 (as matched) | 112 | 50 | 0.70 | 0.51 | 1.0 | 7 | 0.87 | 0 | 0 |
| lev-15 | 112 | 27 | 0.69 | 0.38 | 23.0 | 50 | 0.60 | 41 | 48 |
| lev-10 | 112 | 39 | 0.68 | 0.45 | 13.0 | 29 | 0.82 | 22 | 27 |
| lev-5 | 112 | 46 | 0.69 | 0.49 | 5.0 | 15 | 0.85 | 8 | 10 |
| lev+5 | 112 | 47 | 0.70 | 0.49 | 0.2 | 2 | 0.87 | 0 | 0 |
| lev+10 | 112 | 38 | 0.71 | 0.46 | 0.0 | 0 | 0.88 | 0 | 0 |
| lev+15 | 112 | 38 | 0.72 | 0.45 | -0.0 | 0 | 0.88 | 0 | 0 |
| ovdb-20 | 112 | 2 | 0.10 | 0.03 | 6.2 | 28 | 0.87 | 3 | 3 |
| ovdb-10 | 112 | 12 | 0.39 | 0.19 | 4.2 | 18 | 0.87 | 3 | 3 |
| ovdb-5 | 112 | 22 | 0.55 | 0.36 | 2.8 | 9 | 0.87 | 0 | 0 |
| ovdb+5 | 112 | 75 | 0.79 | 0.64 | -0.0 | 2 | 0.87 | 0 | 0 |
| ovdb+10 | 112 | 89 | 0.85 | 0.73 | -0.3 | 2 | 0.87 | 0 | 0 |
| ovr0.5 | 112 | 62 | 0.85 | 0.57 | -0.1 | 2 | 0.87 | 0 | 0 |
| ovr2.0 | 112 | 8 | 0.39 | 0.21 | 3.3 | 15 | 0.85 | 0 | 0 |
| S1slow (tones rise over 20 ms) | 112 | 19 | 0.68 | 0.35 | 2.2 | 13 | 0.84 | 0 | 0 |

**ft-gate**: one part swapped (hybrid2.py; R- = real clip with that part from S1, S+ = S1 with that part real)

| hybrid | n | ov event % | pitch@ov | onset@ov | lag mean | lag > 4 % | onset@f0 | onset@f0 < 0.5 % | missed |
|---|---|---|---|---|---|---|---|---|---|
| RRR (real) | 112 | 32 | 0.58 | 0.43 | 5.2 | 27 | 0.85 | 2 | 2 |
| SSS (S1) | 112 | 50 | 0.70 | 0.51 | 1.0 | 7 | 0.87 | 0 | 0 |
| R-Elow | 112 | 34 | 0.57 | 0.43 | 5.2 | 25 | 0.85 | 2 | 2 |
| R-Emid | 112 | 32 | 0.58 | 0.44 | 3.8 | 20 | 0.87 | 1 | 1 |
| R-Ehigh | 112 | 36 | 0.63 | 0.46 | 4.7 | 27 | 0.86 | 2 | 2 |
| R-Eatk | 112 | 38 | 0.66 | 0.45 | 3.9 | 16 | 0.88 | 2 | 2 |
| R-Eaft | 112 | 30 | 0.57 | 0.41 | 5.2 | 26 | 0.82 | 2 | 2 |
| R-Oatk | 112 | 45 | 0.64 | 0.46 | 2.6 | 7 | 0.85 | 2 | 2 |
| R-Oaft | 112 | 28 | 0.59 | 0.43 | 5.4 | 29 | 0.85 | 3 | 3 |
| S+Elow | 112 | 49 | 0.70 | 0.50 | 1.0 | 7 | 0.86 | 0 | 0 |
| S+Emid | 112 | 45 | 0.69 | 0.50 | 1.4 | 8 | 0.86 | 1 | 1 |
| S+Ehigh | 112 | 47 | 0.65 | 0.50 | 1.2 | 8 | 0.86 | 0 | 0 |
| S+Eatk | 112 | 43 | 0.67 | 0.45 | 1.8 | 10 | 0.83 | 1 | 1 |
| S+Eaft | 112 | 50 | 0.72 | 0.52 | 0.9 | 6 | 0.86 | 0 | 0 |
| S+Oatk | 112 | 35 | 0.64 | 0.44 | 3.2 | 16 | 0.87 | 0 | 0 |
| S+Oaft | 112 | 47 | 0.66 | 0.48 | 1.5 | 10 | 0.87 | 0 | 0 |

**pre-none** (C4 + D4 + E4)

| stand-in | n | ov event % | pitch@ov | onset@ov | lag mean | lag > 4 % | onset@f0 | onset@f0 < 0.5 % | missed |
|---|---|---|---|---|---|---|---|---|---|
| real clips | 56 | 43 | 0.66 | 0.48 | 8.2 | 27 | 0.81 | 5 | 3 |
| S1 (as matched) | 112 | 38 | 0.67 | 0.45 | 0.9 | 10 | 0.90 | 0 | 0 |
| lev-15 | 112 | 31 | 0.65 | 0.34 | 31.5 | 60 | 0.61 | 48 | 63 |
| lev-10 | 112 | 38 | 0.70 | 0.45 | 19.5 | 38 | 0.86 | 23 | 37 |
| lev-5 | 112 | 42 | 0.69 | 0.47 | 8.6 | 22 | 0.89 | 7 | 16 |
| lev+5 | 112 | 30 | 0.63 | 0.43 | -0.2 | 0 | 0.91 | 0 | 0 |
| lev+10 | 112 | 20 | 0.58 | 0.42 | -0.4 | 0 | 0.91 | 0 | 0 |
| lev+15 | 112 | 14 | 0.57 | 0.41 | -0.5 | 0 | 0.91 | 0 | 0 |
| ovdb-20 | 112 | 2 | 0.08 | 0.04 | 11.8 | 40 | 0.84 | 3 | 12 |
| ovdb-10 | 112 | 10 | 0.38 | 0.21 | 6.8 | 21 | 0.88 | 2 | 8 |
| ovdb-5 | 112 | 17 | 0.54 | 0.32 | 3.3 | 13 | 0.89 | 0 | 1 |
| ovdb+5 | 112 | 62 | 0.76 | 0.57 | -0.3 | 2 | 0.91 | 0 | 2 |
| ovdb+10 | 112 | 81 | 0.80 | 0.65 | -0.9 | 1 | 0.91 | 0 | 1 |
| ovr0.5 | 112 | 41 | 0.77 | 0.43 | -0.1 | 4 | 0.90 | 0 | 2 |
| ovr2.0 | 112 | 11 | 0.35 | 0.24 | 5.4 | 14 | 0.89 | 0 | 5 |
| S1slow (tones rise over 20 ms) | 112 | 10 | 0.65 | 0.31 | 3.1 | 15 | 0.87 | 0 | 1 |

**pre-none**: one part swapped (hybrid2.py; R- = real clip with that part from S1, S+ = S1 with that part real)

| hybrid | n | ov event % | pitch@ov | onset@ov | lag mean | lag > 4 % | onset@f0 | onset@f0 < 0.5 % | missed |
|---|---|---|---|---|---|---|---|---|---|
| RRR (real) | 112 | 43 | 0.66 | 0.48 | 8.2 | 27 | 0.81 | 5 | 6 |
| SSS (S1) | 112 | 38 | 0.67 | 0.45 | 0.9 | 10 | 0.90 | 0 | 0 |
| R-Elow | 112 | 39 | 0.65 | 0.44 | 7.3 | 25 | 0.82 | 5 | 6 |
| R-Emid | 112 | 41 | 0.62 | 0.46 | 4.9 | 20 | 0.85 | 0 | 5 |
| R-Ehigh | 112 | 46 | 0.69 | 0.47 | 7.4 | 25 | 0.83 | 3 | 8 |
| R-Eatk | 112 | 44 | 0.68 | 0.49 | 4.9 | 20 | 0.86 | 0 | 5 |
| R-Eaft | 112 | 38 | 0.64 | 0.45 | 8.0 | 27 | 0.79 | 4 | 7 |
| R-Oatk | 112 | 34 | 0.69 | 0.39 | 8.0 | 20 | 0.84 | 3 | 13 |
| R-Oaft | 112 | 39 | 0.67 | 0.45 | 7.6 | 28 | 0.79 | 5 | 9 |
| S+Elow | 112 | 38 | 0.68 | 0.46 | 1.3 | 9 | 0.90 | 0 | 1 |
| S+Emid | 112 | 43 | 0.72 | 0.46 | 2.2 | 12 | 0.88 | 1 | 6 |
| S+Ehigh | 112 | 28 | 0.64 | 0.42 | 1.2 | 9 | 0.90 | 0 | 0 |
| S+Eatk | 112 | 34 | 0.69 | 0.41 | 3.5 | 18 | 0.86 | 0 | 3 |
| S+Eaft | 112 | 42 | 0.72 | 0.46 | 1.3 | 10 | 0.90 | 0 | 1 |
| S+Oatk | 112 | 37 | 0.64 | 0.49 | 2.5 | 13 | 0.87 | 0 | 0 |
| S+Oaft | 112 | 38 | 0.69 | 0.44 | 1.2 | 12 | 0.89 | 0 | 1 |

**pre-gate** (C4 + D4 + E4)

| stand-in | n | ov event % | pitch@ov | onset@ov | lag mean | lag > 4 % | onset@f0 | onset@f0 < 0.5 % | missed |
|---|---|---|---|---|---|---|---|---|---|
| real clips | 56 | 38 | 0.71 | 0.42 | 8.3 | 64 | 0.65 | 9 | 5 |
| S1 (as matched) | 112 | 61 | 0.80 | 0.58 | 2.3 | 16 | 0.80 | 0 | 0 |
| lev-15 | 112 | 38 | 0.74 | 0.39 | 25.5 | 60 | 0.42 | 58 | 66 |
| lev-10 | 112 | 49 | 0.75 | 0.49 | 15.1 | 37 | 0.73 | 28 | 31 |
| lev-5 | 112 | 59 | 0.77 | 0.59 | 8.0 | 26 | 0.78 | 11 | 12 |
| lev+5 | 112 | 56 | 0.78 | 0.55 | 1.9 | 3 | 0.82 | 0 | 1 |
| lev+10 | 112 | 54 | 0.77 | 0.54 | 1.7 | 1 | 0.82 | 0 | 0 |
| lev+15 | 112 | 53 | 0.75 | 0.54 | 1.6 | 1 | 0.82 | 0 | 0 |
| ovdb-20 | 112 | 2 | 0.07 | 0.02 | 11.3 | 72 | 0.75 | 4 | 17 |
| ovdb-10 | 112 | 15 | 0.39 | 0.19 | 6.9 | 41 | 0.79 | 3 | 7 |
| ovdb-5 | 112 | 36 | 0.63 | 0.37 | 5.0 | 28 | 0.80 | 0 | 3 |
| ovdb+5 | 112 | 81 | 0.88 | 0.74 | 1.4 | 2 | 0.81 | 0 | 0 |
| ovdb+10 | 112 | 91 | 0.92 | 0.78 | 1.0 | 2 | 0.79 | 0 | 3 |
| ovr0.5 | 112 | 52 | 0.89 | 0.52 | 2.0 | 6 | 0.78 | 1 | 4 |
| ovr2.0 | 112 | 21 | 0.47 | 0.26 | 6.2 | 32 | 0.79 | 2 | 5 |
| S1slow (tones rise over 20 ms) | 112 | 26 | 0.74 | 0.27 | 4.7 | 35 | 0.70 | 9 | 12 |

**pre-gate**: one part swapped (hybrid2.py; R- = real clip with that part from S1, S+ = S1 with that part real)

| hybrid | n | ov event % | pitch@ov | onset@ov | lag mean | lag > 4 % | onset@f0 | onset@f0 < 0.5 % | missed |
|---|---|---|---|---|---|---|---|---|---|
| RRR (real) | 112 | 38 | 0.71 | 0.42 | 8.3 | 64 | 0.65 | 9 | 10 |
| SSS (S1) | 112 | 61 | 0.80 | 0.58 | 2.3 | 16 | 0.80 | 0 | 0 |
| R-Elow | 112 | 39 | 0.70 | 0.42 | 8.4 | 67 | 0.66 | 8 | 9 |
| R-Emid | 112 | 49 | 0.70 | 0.52 | 5.8 | 39 | 0.76 | 1 | 1 |
| R-Ehigh | 112 | 44 | 0.74 | 0.45 | 7.6 | 58 | 0.67 | 4 | 4 |
| R-Eatk | 112 | 54 | 0.76 | 0.56 | 6.1 | 34 | 0.77 | 2 | 2 |
| R-Eaft | 112 | 39 | 0.67 | 0.39 | 8.2 | 71 | 0.63 | 24 | 27 |
| R-Oatk | 112 | 50 | 0.78 | 0.51 | 5.4 | 23 | 0.70 | 10 | 11 |
| R-Oaft | 112 | 36 | 0.73 | 0.42 | 8.1 | 60 | 0.64 | 9 | 10 |
| S+Elow | 112 | 59 | 0.81 | 0.57 | 2.4 | 17 | 0.80 | 0 | 1 |
| S+Emid | 112 | 61 | 0.79 | 0.60 | 3.6 | 21 | 0.74 | 4 | 4 |
| S+Ehigh | 112 | 54 | 0.76 | 0.54 | 2.8 | 17 | 0.79 | 0 | 1 |
| S+Eatk | 112 | 51 | 0.76 | 0.55 | 5.5 | 24 | 0.71 | 11 | 12 |
| S+Eaft | 112 | 62 | 0.81 | 0.59 | 2.4 | 15 | 0.80 | 0 | 0 |
| S+Oatk | 112 | 51 | 0.73 | 0.54 | 5.2 | 33 | 0.80 | 1 | 2 |
| S+Oaft | 112 | 58 | 0.80 | 0.58 | 3.3 | 20 | 0.77 | 1 | 3 |

## v2 stand-ins (2026-12-14)

Follow-up: the new synthesiser version (`synth_pluck(..., voice=draw_pluck_voice(rng), soft_db=...)`,
"v2") scored as stand-ins through the same four configs. The models are unchanged (trained on
v1). Same clips, room, timing and fundamental-amplitude matching as S0 / S1, 5 draws per clip,
all 92 clips.

* **V0**: `synth_pluck(SR, rng, hz, rate, "tine", voice=draw_pluck_voice(rng), soft_db=s)`, a
  fresh voice per stand-in, `s` ~ U(0, 12) dB (a single note of a training example is played
  at gain U(-12, 0) dB under the example's loudest; `_pluck_notes` passes
  `-20 log10(gain)`), no ring-along tones.
* **V1**: `synth_v2.py`, a copy of `augment._synth_pluck_v2` (bit-identical to `synth_pluck`
  with a voice when no switch is set: largest difference 0.0 over 30 test notes) with the
  overtone's ratio, amplitude at the onset (the asymptote of its 1 - exp rise) and decay set
  to the real clip's as in S1 (no per-note spread, no decay law). The one higher-tine clip
  without a measurable overtone keeps the drawn one.
* `common.score` got two more classes for other pluck events: `x7.5-10` (7.5-10.5x the
  note) and `nothing@pluck` (unrelated pitch, start within 50 ms of the onset). The real
  clips were re-run with it (lag, found and overtone events identical to before); S0 / S1 /
  S2 / hybrid results were not re-run, so their "nothing" still includes "at the pluck".

**Match** (`check_match.py V0 V1`; stand-in minus real): fundamental amplitude +0.01 dB
(5-95% -0.2..+0.3) for both; labeller level +0.33 / +0.28 dB, snr +0.03 / +0.08 dB, onset
-2.9 ms; one certain note and no unsure tone in 435 / 442 of 460 (13 / 9 "too weak for a
note"). Overtone at the onset re the fundamental: V1 within 0.1-0.3 dB of the real one
(median per tine); V0 -4.2 / -4.4 / -4.9 dB (C4 / D4 / E4) against real -2.8 / +2.2 / +0.6,
median absolute difference ~8 dB, decay 93 / 114 / 139 dB/s against 144 / 99 / 123.

**Attack** (`attack.py S1 V0 V1`, draw 0, the 56 C4/D4/E4 clips; median (10..90%)):

| band | measure | real | S1 | V0 | V1 |
|---|---|---|---|---|---|
| F | t -6 dB, ms | 7 (2..11) | 2 (1..3) | 4 (1..10) | 4 (1..11) |
| F | t -1 dB, ms | 14 (9..39) | 7 (5..15) | 14 (5..51) | 12 (6..36) |
| O | t -6 dB, ms | 8 (5..12) | 2 (1..3) | 2 (1..4) | 2 (1..4) |
| O | t -1 dB, ms | 16 (8..37) | 3 (2..5) | 6 (3..14) | 6 (2..12) |
| Emid | rise over room, dB | 23 (14..29) | 11 (7..24) | 11 (7..23) | 12 (7..26) |
| Ehigh | rise over room, dB | 17 (4..32) | 3 (2..12) | 3 (2..19) | 4 (2..18) |
| Elow | rise over room, dB | 9 (7..12) | 9 (7..12) | 8 (6..12) | 9 (6..13) |

**Detector** (`v2_table.py`; low3 = C4 + D4 + E4, n = clips x draws; "higher" = the 36
higher-tine clips; other pluck events per clip over all 92 clips x draws):

**ft-none**

| set | n low3 | found % | overtone event % | lag mean / > 4 % | onset@f0 median / < 0.5 % | n higher | higher found % | other pluck events per clip (all tines) |
|---|---|---|---|---|---|---|---|---|
| real | 56 | 100 | 12 | 1.9 / 11 | 0.87 / 2 | 36 | 100 | known 0.03, nothing@pluck 0.02 |
| S0 | 280 | 100 | 4 | 0.5 / 9 | 0.90 / 0 | 180 | 100 | h2 0.00, h3 0.00 |
| S1 | 280 | 100 | 12 | -0.8 / 2 | 0.90 / 0 | 180 | 100 | - |
| V0 | 280 | 99 | 9 | 0.6 / 7 | 0.89 / 0 | 180 | 100 | - |
| V1 | 280 | 100 | 6 | -0.5 / 4 | 0.90 / 0 | 180 | 100 | - |

**ft-gate**

| set | n low3 | found % | overtone event % | lag mean / > 4 % | onset@f0 median / < 0.5 % | n higher | higher found % | other pluck events per clip (all tines) |
|---|---|---|---|---|---|---|---|---|
| real | 56 | 98 | 32 | 5.2 / 27 | 0.85 / 2 | 36 | 100 | known 0.03 |
| S0 | 280 | 97 | 24 | 4.2 / 15 | 0.87 / 2 | 180 | 100 | h3 0.01, hum 0.01, nothing 0.01 |
| S1 | 280 | 100 | 50 | 1.0 / 6 | 0.86 / 0 | 180 | 100 | h2 0.00, nothing 0.00 |
| V0 | 280 | 98 | 38 | 2.6 / 12 | 0.86 / 1 | 180 | 100 | h3 0.00, hum 0.00, nothing 0.01 |
| V1 | 280 | 100 | 41 | 1.6 / 9 | 0.86 / 0 | 180 | 100 | hum 0.00, nothing 0.01 |

**pre-none**

| set | n low3 | found % | overtone event % | lag mean / > 4 % | onset@f0 median / < 0.5 % | n higher | higher found % | other pluck events per clip (all tines) |
|---|---|---|---|---|---|---|---|---|
| real | 56 | 95 | 43 | 8.2 / 27 | 0.81 / 5 | 36 | 100 | known 0.01, nothing@pluck 0.01 |
| S0 | 280 | 94 | 18 | 7.1 / 22 | 0.89 / 1 | 180 | 100 | h3 0.00 |
| S1 | 280 | 100 | 41 | 1.0 / 10 | 0.90 / 0 | 180 | 100 | h3 0.00 |
| V0 | 280 | 94 | 28 | 5.3 / 18 | 0.88 / 1 | 180 | 100 | whistle 0.00 |
| V1 | 280 | 100 | 38 | 2.5 / 15 | 0.89 / 0 | 180 | 100 | - |

**pre-gate**

| set | n low3 | found % | overtone event % | lag mean / > 4 % | onset@f0 median / < 0.5 % | n higher | higher found % | other pluck events per clip (all tines) |
|---|---|---|---|---|---|---|---|---|
| real | 56 | 91 | 38 | 8.3 / 64 | 0.65 / 9 | 36 | 78 | nothing@pluck 0.01 |
| S0 | 280 | 94 | 30 | 6.9 / 35 | 0.80 / 1 | 180 | 99 | h3 0.02, hum 0.00, nothing 0.01 |
| S1 | 280 | 99 | 60 | 2.5 / 16 | 0.80 / 0 | 180 | 100 | h3 0.00, nothing 0.00 |
| V0 | 280 | 90 | 36 | 7.0 / 34 | 0.76 / 6 | 180 | 94 | h3 0.00, nothing 0.01, whistle 0.00 |
| V1 | 280 | 95 | 50 | 3.8 / 25 | 0.76 / 5 | 180 | 96 | h3 0.00, nothing 0.01 |

**Reading.**

* The v2 stand-ins are **harder than S1 but still easier than the real clips** on presence lag
  and onset; not harder than real anywhere, so the ingredient ablation (switch one v2 part
  back to v1) was not run (the switches are in `synth_v2.py`).
  Lag mean / > 4 frames, C4/D4/E4: ft-gate real 5.2 / 27%, S1 1.0 / 6%, V1 1.6 / 9%,
  V0 2.6 / 12%; pre-gate real 8.3 / 64%, S1 2.5 / 16%, V1 3.8 / 25%, V0 7.0 / 34%; pre-none
  real 8.2 / 27%, S1 1.0 / 10%, V1 2.5 / 15%, V0 5.3 / 18%. V0 is close to S0 in lag (it
  shares S0's weaker overtone, which also lengthens the lag, step-4 sweep).
* Onset@f0 median (pre-gate): real 0.65, S1 0.80, V0 / V1 0.76; share < 0.5: 9% / 0% / 6% / 5%.
  ft-gate: 0.85 / 0.86 / 0.86 / 0.86 (no difference on the deployed model).
* Overtone events (C4/D4/E4 clips with one), ft-gate: real 32%, S1 50%, V1 41%, V0 38%;
  pre-gate 38 / 60 / 50 / 36%. With the overtone matched, v2's slower overtone rise takes
  some of S1's surplus away, as the band swaps predicted; still more than real.
* Found: low tines ft-gate 98 / 100 / 98 / 100% (real / S1 / V0 / V1); pre-gate 91 / 99 /
  90 / 95%; higher tines pre-gate real 78%, V0 94%, V1 96%, S1 100% (the only place v2 moves
  toward the real failure on the higher tines).
* Other pluck events: none at 7.5-10x and none at the pluck on V0 or V1 in any config (0 of
  460 clips each); real: `nothing@pluck` 2 / 92 (ft-none), 1 / 92 (pre-none, pre-gate),
  plus a few at labelled `rest` tones.
* Why v2 still falls short, from the attack table: the overtone still rises much faster than
  the real one (to -1 dB: V 6 ms vs real 16; to -6 dB: 2 vs 8), and at the matched
  fundamental level the thump still lifts the 2-4x region only 11-12 dB over the room (real
  23) and the band above the overtone 3-4 dB (real 17). Those are the two parts the band
  swaps tied to the lag and onset gap. The fundamental's rise is now real-like (to -1 dB:
  V 12-14 ms vs real 14), and the fundamental band was not part of the gap anyway.
* Not checked: the ingredient ablation (not needed by the rule above); v2 with S2's
  ring-along tones; whether the median v2 thump is weak because of its level, its band
  (centre 150-3000 Hz log-uniform) or its soft_db slope.

## v2, thump and rise recentred (2026-12-14)

`src/whistle_house/data/augment.py` (v2 parts only) and `tests/test_synth_pluck_v2.py` changed;
the previous file is saved as `augment.before-recentre.py` in the scratchpad. Targets were the
acoustic attack measures, never the models' outputs.

**1. What made the shortfall** (`diag.py`: V0-style draws with one ingredient changed, 56 low
clips x 8 draws, no detector; `synth_v2_old.py` = frozen copy of v2 before this change).
Percentile of the real median in each pool:

| variant | F t-6 | F t-1 | O t-6 | O t-1 | 2-4x rise | above-ov rise |
|---|---|---|---|---|---|---|
| old v2 | p81 | p52 | p100 | p94 | p82 | p87 |
| thump_db +10 dB | p83 | p55 | p99 | p96 | p64 | p74 |
| thump_db +20 dB | p83 | p58 | p99 | p96 | p46 | p64 |
| flat (broad to 8 kHz) spectrum, same level | p80 | p52 | p100 | p93 | p91 | p79 |
| flat spectrum + 10 dB | p80 | p51 | p99 | p94 | p82 | p59 |
| thump tau x3 | p80 | p52 | p99 | p93 | p83 | p88 |
| rise (1-exp)^2 | p69 | p52 | p93 | p87 | p83 | p88 |
| overtone rise x2 | p80 | p51 | p94 | p78 | p83 | p89 |
| overtone rise x2 + (1-exp)^2 | p69 | p52 | p77 | p70 | p83 | p89 |
| v1 1-6 ms linear ramps on all partials | p99 | p85 | p100 | p100 | p78 | p87 |

So: the 2-4x shortfall is the thump's **level** (spectrum alone moves energy out of it);
the band above the overtone needs **level and a brighter spectrum**; length (tau) changes
none of these measures; v1's linear ramp adds only ~2 dB of splatter in 2-4x (reading (c)
does not account for it); the overtone and fundamental timings are the **rise shape** and
the **overtone rise** being centred too fast. Real thump grows less than the note from soft
to loud (2-4x rise 16 / 25 / 26 dB soft / medium / loud), so the stand-ins for this check use
`soft_db` = (loudest real snr of the tine) - (this note's snr), 0-24 dB.

**2-3. Implemented** (v2 only):
- rise shape `(1 - exp(-t/tau))^2`, tau set so -1 dB still comes at `rise_s` (-6 dB at 0.43
  of it; was 0.31); `rise_s` unchanged (LU 2-40 ms);
- `overtone_rise_s`: log-triangular 2 ms .. mode 25 ms .. 80 ms (median ~17 ms; was LU 2-30, median 7.7);
- `thump_db`: triangular(-32, +6, +12), median about -3.5 (was U(-32, 4), median -14);
  `thump_slope`: triangular(0.1, 0.4, 1.0), median ~0.48 (was U(0.3, 1)); cap +18 dB (was 12);
- thump spectrum: band centre LU 150-4000 Hz (was 150-3000), broad part `thump_flat_db`
  U(0, 30) dB under it (was 0-20), flat up to a new voice field `thump_corner_hz` LU
  300-8000 Hz then -6 dB/oct (was: falling above the band centre). Gain centroid in
  60 Hz-4 kHz over 400 voices: 5/50/95% 393 / 1396 / 2845 Hz (was 278 / 971 / 2487), 4% under 350 Hz;
- thump attack per note LU 0.5-10 ms (was U 0.5-3 ms).

Real medians in the new v2 pool (`diag.py v2 --src`; all 56 | soft / medium / loud):
F t-6 p69 | 52/78/73; F t-1 p53 | 30/55/98; O t-6 p85 | 88/83/91; O t-1 p78 | 78/76/78;
2-4x rise p59 | 56/76/45; above-overtone rise p61 | 42/69/55. With `soft_db` U(0, 12) as
training draws a single note: 2-4x p71, above-overtone p67. Not reached: the overtone's
-6 dB time (p85) and the thump's own -6 dB time in 2-4x / above the overtone (real 5 / 7 ms
after the labelled onset, at p94 / p98 of v2). The labeller times stand-ins ~2.9 ms before
their sample 0; if it is as early on the real notes, part of these timing gaps is the
reference, not the sound. Not chased further.

Checks: `ref.py check` (v1 path and `pluck_synth="v1"` generator examples): 55 items
compared, 0 differ. `pytest -q` (whole suite): 299 passed, 3 skipped. `ruff format src
tests`: 79 files unchanged; `ruff check src tests`: all checks passed. Test changes: cap 18,
attack up to 10 ms; ranges test rewritten for the new draws (medians and both ends); a new
test that the rise is half-way at 0.35-0.5 of its time to -1 dB; the overtone-level / decay
test now sets fast rises so its 45-95 ms windows see the decay, not the rise.

**4. Re-scored** (V0n / V1n from the changed `synth_pluck`; `synth_v2.py` updated, equal to
`synth_pluck` with no switch: largest difference 0.0 over 30 notes; same seeds, room,
timing, level as V0 / V1; `soft_db` U(0, 12)). Match: fundamental +0.01 dB; labeller level
+0.33 / +0.27 dB, snr -0.04 / +0.07 dB, onset -2.9 ms; one certain note and no unsure tone
in 445 / 432 of 460 (old V0 / V1: 435 / 442); V1n overtone within 0.2-0.6 dB.


**ft-none**

| set | n low3 | found % | overtone event % | lag mean / > 4 % | onset@f0 median / < 0.5 % | n higher | higher found % | other pluck events per clip (all tines) |
|---|---|---|---|---|---|---|---|---|
| real | 56 | 100 | 12 | 1.9 / 11 | 0.87 / 2 | 36 | 100 | known 0.03, nothing@pluck 0.02 |
| S1 | 280 | 100 | 12 | -0.8 / 2 | 0.90 / 0 | 180 | 100 | - |
| V0 | 280 | 99 | 9 | 0.6 / 7 | 0.89 / 0 | 180 | 100 | - |
| V1 | 280 | 100 | 6 | -0.5 / 4 | 0.90 / 0 | 180 | 100 | - |
| V0n | 280 | 100 | 8 | 1.3 / 9 | 0.88 / 0 | 180 | 100 | h2 0.00 |
| V1n | 280 | 100 | 5 | 0.2 / 5 | 0.89 / 0 | 180 | 100 | - |

**ft-gate**

| set | n low3 | found % | overtone event % | lag mean / > 4 % | onset@f0 median / < 0.5 % | n higher | higher found % | other pluck events per clip (all tines) |
|---|---|---|---|---|---|---|---|---|
| real | 56 | 98 | 32 | 5.2 / 27 | 0.85 / 2 | 36 | 100 | known 0.03 |
| S1 | 280 | 100 | 50 | 1.0 / 6 | 0.86 / 0 | 180 | 100 | h2 0.00, nothing 0.00 |
| V0 | 280 | 98 | 38 | 2.6 / 12 | 0.86 / 1 | 180 | 100 | h3 0.00, hum 0.00, nothing 0.01 |
| V1 | 280 | 100 | 41 | 1.6 / 9 | 0.86 / 0 | 180 | 100 | hum 0.00, nothing 0.01 |
| V0n | 280 | 98 | 31 | 4.5 / 22 | 0.84 / 1 | 180 | 100 | hum 0.00, nothing 0.01 |
| V1n | 280 | 100 | 30 | 3.2 / 16 | 0.85 / 0 | 180 | 99 | h2 0.00, h3 0.00, hum 0.00, nothing 0.01, x7.5-10 0.00 |

**pre-none**

| set | n low3 | found % | overtone event % | lag mean / > 4 % | onset@f0 median / < 0.5 % | n higher | higher found % | other pluck events per clip (all tines) |
|---|---|---|---|---|---|---|---|---|
| real | 56 | 95 | 43 | 8.2 / 27 | 0.81 / 5 | 36 | 100 | known 0.01, nothing@pluck 0.01 |
| S1 | 280 | 100 | 41 | 1.0 / 10 | 0.90 / 0 | 180 | 100 | h3 0.00 |
| V0 | 280 | 94 | 28 | 5.3 / 18 | 0.88 / 1 | 180 | 100 | whistle 0.00 |
| V1 | 280 | 100 | 38 | 2.5 / 15 | 0.89 / 0 | 180 | 100 | - |
| V0n | 280 | 94 | 21 | 7.3 / 28 | 0.85 / 1 | 180 | 100 | whistle 0.00 |
| V1n | 280 | 97 | 27 | 4.6 / 20 | 0.87 / 1 | 180 | 99 | - |

**pre-gate**

| set | n low3 | found % | overtone event % | lag mean / > 4 % | onset@f0 median / < 0.5 % | n higher | higher found % | other pluck events per clip (all tines) |
|---|---|---|---|---|---|---|---|---|
| real | 56 | 91 | 38 | 8.3 / 64 | 0.65 / 9 | 36 | 78 | nothing@pluck 0.01 |
| S1 | 280 | 99 | 60 | 2.5 / 16 | 0.80 / 0 | 180 | 100 | h3 0.00, nothing 0.00 |
| V0 | 280 | 90 | 36 | 7.0 / 34 | 0.76 / 6 | 180 | 94 | h3 0.00, nothing 0.01, whistle 0.00 |
| V1 | 280 | 95 | 50 | 3.8 / 25 | 0.76 / 5 | 180 | 96 | h3 0.00, nothing 0.01 |
| V0n | 280 | 88 | 29 | 8.9 / 57 | 0.74 / 9 | 180 | 88 | nothing 0.01 |
| V1n | 280 | 89 | 31 | 5.7 / 46 | 0.72 / 11 | 180 | 86 | h2 0.00, nothing 0.01, whistle 0.00, x7.5-10 0.00 |

Reading: the recentred stand-ins now come close to the real clips on the deployed config
(ft-gate lag 4.5 / 22% V0n, 3.2 / 16% V1n against real 5.2 / 27%; overtone events 31 / 30%
against 32%) and on pre-none (V0n 7.3 / 28% vs real 8.2 / 27%). Behind the gate with the
pretrain model V0n is about as hard as real (lag 8.9 / 57% vs 8.3 / 64%, onset 0.74 vs
0.65, found 88% vs 91%, higher tines 88% vs 78%); not clearly harder than real anywhere,
so no ingredient was singled out and nothing was retuned a second time. Other pluck
events: at 7.5-10x 1 in 460 V1n clips (ft-gate, pre-gate), 0 on V0n; at the pluck
(`nothing@pluck`) 0 on both; "nothing" 0.01 per clip (ft-gate / pre-gate) as on old V0.
Attack (`attack.py S1 V0 V1 V0n V1n`, draw 0, 56 low clips, median (10..90%); with `soft_db`
U(0, 12) the 2-4x and above-overtone rises stay under real at their median, by 7-9 dB,
because loudness is not tied to softness here; tied as in diag.py they reach p59 / p61):

| band | measure | real | S1 | V0 | V1 | V0n | V1n |
|---|---|---|---|---|---|---|---|
| F | t -6 dB, ms | 7 (2..11) | 2 (1..3) | 4 (1..10) | 4 (1..11) | 5 (1..15) | 5 (1..13) |
| F | t -1 dB, ms | 14 (9..39) | 7 (5..15) | 14 (5..51) | 12 (6..36) | 15 (6..47) | 12 (5..36) |
| O | t -6 dB, ms | 8 (5..12) | 2 (1..3) | 2 (1..4) | 2 (1..4) | 5 (1..10) | 4 (1..10) |
| O | t -1 dB, ms | 16 (8..37) | 3 (2..5) | 6 (3..14) | 6 (2..12) | 12 (4..22) | 9 (3..23) |
| Emid | rise over room, dB | 23 (14..29) | 11 (7..24) | 11 (7..23) | 12 (7..26) | 14 (7..32) | 16 (8..34) |
| Ehigh | rise over room, dB | 17 (4..32) | 3 (2..12) | 3 (2..19) | 4 (2..18) | 9 (3..24) | 10 (2..24) |
| Elow | rise over room, dB | 9 (7..12) | 9 (7..12) | 8 (6..12) | 9 (6..13) | 8 (6..14) | 9 (6..15) |
