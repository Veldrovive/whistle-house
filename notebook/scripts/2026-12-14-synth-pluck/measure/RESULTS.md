# 2026-12-14: real kalimba notes against `synth_pluck`, as this microphone hears them

Measurement only. Nothing in `src/`, `tests/`, `manager/` or `data/recordings/` changed; no
training. Machine: the Mac (heavily loaded by another job during the runs; only run time
was affected). Code at the working tree of 2026-12-14 (`synth_pluck` and
`ExampleGenerator._pluck_notes` as read that day).

## What was compared

* **Real:** the 92 kalimba clips with exactly one certain note and no unsure tone
  (`select.py`: `label_recordings` over the 107 non-take kalimba clips). Groups by measured
  pitch: C4 (265.6 Hz, n=21), D4 (296.6, n=19), E4 (333.8, n=16), rest (14 tines 350-1346 Hz,
  n=36). Bands by the labeller's `snr`: soft < 38 <= medium < 50 <= loud.

  | group | soft | medium | loud | 2026-12-04 | 2026-12-08 | cut from a take |
  |---|---|---|---|---|---|---|
  | C4 | 9 | 11 | 1 | 3 | 18 | 0 |
  | D4 | 7 | 10 | 2 | 2 | 17 | 17 |
  | E4 | 0 | 3 | 13 | 2 | 14 | 14 |
  | rest | 0 | 2 | 34 | 36 | 0 | 0 |

  **Pitch, loudness and date are confounded**: every soft note is C4 or D4 and from
  2026-12-08; every "rest" note is loud and from 2026-12-04. Section "Note or recording
  set?" says what can still be separated.
* **Synthetic** (`synth.py`, `run.py`): per real note, 16 `tine` notes drawn exactly as
  `_pluck_notes` invents an instrument (5-12 pitches, decay `scale * hz^power`,
  `synth_pluck(..., "tine")`, ring-along tones with `p_pluck_ring` 0.5), the instrument moved
  so one of its pitches is the real note's; 16 more with the clean-signal augmentations of
  the `room` pretrain applied to the note (saturate 0.25, room_reverb 0.5, random_channel
  0.8, random_eq 0.5, random_channel 0.4: "tine-aug"); 6 `string` notes with them
  ("string-aug", for reference: 40% of synthetic examples are strings). Each scaled so its
  fundamental 0.1 s after onset has the real note's level (dBFS), added to a 3.6 s stretch
  of the `silence` take `ce153ea8cb0d` EQ'd in third-octave bands to the real clip's own
  room before its pluck (room at f0 and broadband then match within ~1 dB in median). 1472
  tine, 1472 tine-aug, 552 string-aug notes.
* **One analysis code** for both (`feat.py`): complex demodulation at each partial
  (zero-phase 4th-order Butterworth; 4% of f within 8-25 Hz for levels and decays, 40 Hz
  for attack, overtones and glides; 5 ms steps), long-window spectra for finding partials,
  partial-notched band energies in 5.8 ms frames for the thump. Real onsets are the
  labeller's, synthetic ones exact; on 60 synthetic notes the labeller's onset is 4.4 ms
  early in the median (5-95%: -4.4..+1.4 ms; `onsetcheck.py`), below the 5 ms step.
* **Model's eye** (`run.py` patch, `analyze.py eyes`): the `hum-log` front end over each
  note, cut -0.15..1.2 s around the onset, frequency re-indexed to the note's own bin
  (-48..+96 bins, 24/octave), levels relative to the f0 bin at 0.1 s. Real median against
  the synthetic 5-95% band per cell, by group and band.
* **Training levels** (`trainex.py`): 1000 pretrain-recipe examples (`config_for_mix(
  "pretrain", (whistle, hum, pluck), "room", aux=(speech,), window_s=4.5)` with every share
  but `p_synth_pluck` set to 0 so all are synthetic pluck examples), `example()` redone step
  by step to keep notes, interferer and floor apart. Interferers here: the train-split mic
  negatives and pseudo-speech (lgn9 also had MUSAN etc.; the interferer's level is set by a
  broadband SNR against the clean signal either way).

"Outside" = a real note outside the 1-99% range of the synthetic pool of its group. The
tine-aug range is always wider; a feature is only a gap of the synthesiser itself when it
is outside the raw `tine` range, and only a gap of training when also outside tine-aug.

## Ranked: what the synthesiser cannot produce today

1. **The level of the whole example is too high for this mic (training, not
   `synth_pluck`).** Example level (`active_level_db`) in training is uniform -65..-10 dBFS
   (measured p1 -64.4); the real clips' active level is -71.4..-39.8 dBFS (median -62.9):
   **32 of 92 below the training p1, 49 below p5**. Room before the pluck -74.9..-69.2 dBFS
   full band, against a white training floor of -95..-60 (median -81). At the note's own
   pitch in the front end the real note sits 17.5-65.7 dB over the room (C4 17.5-39.6, D4
   20.1-43.0); training notes over everything under them 6.9 / 16.1 / 41.3 / 70.4 / 89.6
   (p1/p5/p50/p95/p99, 10948 notes) - inside; but over the *steady floor alone* training is
   30.8 dB at p5, and 30 of 92 real notes are below that: a steady room within 20-30 dB of
   a note at its own pitch occurs in pretrain only via interferers. Proposal: extend
   `level_dbfs` down to about -80 for pluck examples (or for all), and in pluck examples
   put a steady coloured background (`synth_background` / silence takes, as `p_background`
   does in the gate presets) 15-40 dB under the note *at the note's pitch*, heavier at low
   frequencies (this room is ~9 dB louder at 266 Hz than at 1.7 kHz).

2. **The thump: longer, broader, and it does not scale with the note.** Partial-notched
   energy 60 Hz-4 kHz, peak 5.8 ms frame over the room, real vs tine at matched f0 level
   (median per band): soft 10.0 vs 4.4, medium 15.1 vs 6.9, loud 22.0 vs 18.2 dB. Thump
   excess against f0 level: slope 0.44-0.55 dB per dB in every group (C4 0.55, D4 0.50,
   E4 0.36, rest 0.51; r 0.43-0.69), synthetic 0.84-0.94 (its thump is a fixed fraction of
   the note). So **soft plucks carry a relatively louder click** (D4 soft/medium thump - f0
   at 30 ms +6.3 / +5.8 dB, tine p95 4.2 / -0.8; D4: 14 of 19 above tine p99). Duration
   (until within 6 dB of the room): real loud 57-67 ms median, tine 31-34 ms (p95
   0.04-0.057); medium 31-60 ms vs 2 ms. Energy reaches 4-8 kHz far more (C4/D4/E4 medians
   8.4 / 18.3 / 23.0 dB over room vs tine 2.0 / 1.9 / 5.1; 31 of 56 low-tine notes over
   tine p99) and has a higher centroid (low tines 461-1008 Hz vs 210-346). **Model's eye:
   this is the only region where the real median leaves the synthetic 5-95% band**: the
   onset frames (-0.05..0.05 s) between and above the harmonics, +3 to +8 dB beyond p95 over
   25-74% of cells for C4/D4 medium and soft, D4 at 4f0 +6..+12, rest at 3-4f0 +3..+5
   (fig_eyes_*.png). Tine-aug covers most of it in single features (channel/reverb), not
   jointly. Proposal: thump level drawn relative to the note with an exponent: `thump_db =
   t0 + k * (note_db - ref)`, k in 0.3-1.0, so quiet notes get relatively louder clicks
   (range -35..+10 dB re f0 instead of -35..-8); duration 5-80 ms; spectrum from flat to
   high-passed (a click, a nail, a finger: centroid 200-2500 Hz and energy to 8 kHz), not
   only low-passed noise. A string synth should get the same.

3. **The low tines' overtone is relatively stronger and longer than typical synthetic
   draws, and its decay follows its own frequency.** Overtone ratio 6.47-6.55 (inside
   5.3-6.9). Overtone - f0 at 0.1 s: C4 -10.5, D4 -5.2, E4 -9.6 dB (median), tine
   median -22.0 / -20.0 / -19.5, p99 -3.2 / -0.9 / -1.3: real at the top edge (2/21, 3/19,
   1/16 above p99). Audible 0.23 / 0.37 / 0.36 s vs tine median 0.16-0.27. Model's eye:
   the 6-7x column at 0.05-0.3 s is +2 (C4), +7..+8 (D4), +6..+7 (E4) dB over the synthetic
   median, inside the band. Its decay per kHz of its own frequency is near constant across
   all 17 tines (median 60 dB/s/kHz, groups 50-83, n=88): 96-144 dB/s for the low tines
   (inside U(60, 250)), 286 dB/s median for the rest (23 of 32 above tine p99 249, but
   above 4 kHz there). Not dependent on pluck strength (rho -0.04..-0.06). Proposal: draw
   the overtone level at onset from about -20..+10 dB re f0 with the mass shifted up, and
   its decay as `rate_ot = c * f_ot` with c ~ 30-150 dB/s/kHz (covering other kalimbas)
   instead of a pitch-independent 60-250. This is the overtone the model calls a note
   (notebook 2026-12-07 3.2): more training mass where it is loud and long matters more
   than a new range.

4. **Extra inharmonic partials at 7.5x and 8.5x.** D4: 2216 Hz = 7.48 f0 in 3 of 19
   notes, -12..-15 dB re f0 at 0.1 s, lasting > 0.15 s, decaying 0.7-0.9x the decay law
   at its frequency; E4: 2519 Hz (7.55x) and 2851 Hz (8.54x) in 2 of 16, -27..-29 dB.
   Visible under 4 kHz for tines under ~530 Hz. `synth_pluck` has nothing between 6.9x and
   16.5x. Proposal: 0-2 more weak partials at random ratios 7-10x (-35..-10 dB), decaying
   like the overtone. And the high partial: 17.9-18.5x at -15..-18 dB re f0 peak for the
   low tines (tine -31..-38 median; 11-12 of each low group above tine p99), but at
   4.9-6.1 kHz, invisible here; it would be visible on an instrument with f0 < 220 Hz.
   Widen its level to -40..-5.

5. **Ring-along tones: quieter but slower than generated.** On the 36 loud higher-tine
   notes, 25 have 1-3 new tones at other tines' pitches (mostly 0.67-0.84x and 1.2x f0,
   i.e. the neighbouring tines): loudest -27.8 dB re f0 at 0.1 s (-48.5..-11.5), tine draws
   -20.1 median (-43..-9 p1-p99); their decay against the decay law at their pitch 1.34
   median (0.53-2.56), **12 of 34 tones at or under 1.1**, while the generator uses
   1.2-2.9 (measured p50 1.79). Start: within 3 dB of their maximum 5-25 ms after the pluck
   (synthetic 7-10 ms). Low tines: none detected on C4, D4/E4 only the 7.5x partials above
   (the G4 that rings 21-25 dB under the soft C4s, notebook 2026-12-07, is under this
   detector's 12 dB-over-room threshold). Proposal: ring-along level -50..-12 dB and decay
   factor 0.5-2.9 (some ringing tones decay like a pluck: that is what makes the labeller's
   "unsure" class hard), onset delay 0-25 ms.

6. **Harmonics are weaker and die faster.** 2nd harmonic at 0.1 s over the room in only
   51 of 92 notes (C4 2 of 21); where measurable D4 -23.4, E4 -35.9, rest -36.8 dB re f0
   (tine -20.5 / -27.2 / -29.0, p1 -41..-47); 3rd harmonic measurable in 19 of 92, -38 dB
   median. 2nd-harmonic decay 2.3x the fundamental's (E4 3.15, range 1.09-4.29, n=18) vs
   `rate * U(1, 2)` (measured 1.38): 4 of 18 above tine p99. In the model's eye the 2f0 and
   3f0 columns sit 3-9 dB under the synthetic median, inside the band. Proposal: harmonic
   levels -60..-14 dB, decay factor 1-4.

7. **Slower attack of the fundamental.** On loud notes the f0 envelope (40 Hz) peaks
   30-50 ms after onset (rest 0.030, E4 0.045), tine 0.015 with p95 0.015; 10-90% rise
   20-30 ms vs 10 ms (rest: 35 of 36 outside tine p1-p99). In the model's eye the f0 bin at
   the onset frame is 1-4 dB under the synthetic median (E4: -5 beyond p5 just under f0).
   Synthetic release is 1-6 ms. Proposal: release / build-up time 1-40 ms. Low priority:
   about two frames.

8. **Small things, inside or below what the front end resolves.** Two-rate decay: D4/E4
   decay faster early (late/early 0.83 / 0.88), C4 the other way (1.20); higher tines
   0.65-1.38 against single-rate tine 0.88-1.07 (17 of 22 outside raw, 0 outside tine-aug,
   reverb does it). Envelope wobble std 0.7 dB vs tine 0.6 (inside). Pitch glide in the
   first 10-50 ms: D4 medium -9 cents (synthetic 5-95% -4.6..+6.0), others within ±15 cents:
   invisible in 50-cent bins. A synthesiser could add an optional second decay stage
   (late/early 0.6-1.4) and a +-20 cent settling glide for completeness.

**Comfortably inside the synthetic range:** fundamental decay (C4 12.9-23.0, D4 13.4-23.1,
E4 13.8-20.3 dB/s; 0 of 91 outside), the decay law over pitch (real `0.0185 * hz^1.189`,
22.9 dB/s at 400 Hz, scatter sigma 0.18; synthetic power 1.0-1.6, 6.4/20.6/66 dB/s at 400
Hz p1/p50/p99), decay independent of pluck strength (C4/D4/E4 rho -0.21/-0.03/+0.12, n.s.),
overtone ratio, overtone onset timing (lead 0 ± 0.02 s), 2nd harmonic tuning (0 ± 18 cents),
low-frequency body after the thump (60-400 Hz residual 0.06-0.3 s within ±1 dB of the room
in median; no box resonance or table thud found), and every region after 50 ms in the
model's-eye comparison.

## Model's-eye findings (figures fig_eyes_tine.png, fig_eyes_tine-aug.png)

Against raw `tine` (16 draws per real note) and against tine-aug the picture is the same:
after 0.05 s **no region** has 25% or more of its cells with the real median outside the
synthetic 5-95% band, in any group or band. Differences of the medians that stay inside:
6-7x overtone +2..+13 dB (largest at the onset, +7..+8 dB for D4/E4 at 0.05-0.3 s),
2f0/3f0 -3..-9 dB, f0 late (0.7-1.2 s) -2..-4 dB for C4 (synthetic decay laws are slower at
266 Hz on average). Outside the band: only the onset row (-0.05..+0.05 s), real above p95
between and above the harmonics (C4 medium: f0-2f0 +4 [49% of cells], 2-3f0 +7 [74%],
3-4f0 +7 [43%], 4f0 +4 [48%]; D4 medium/soft: 2-3f0 +3..+5, 4f0 +6..+12; rest: 3-4f0 and
4f0 +3..+5) = the thump of item 2; and E4 just under f0 at the onset -5 dB below p5 = the
slower attack of item 7. Full per-region tables are in `analyze.py eyes` output (appendix B).

## Note or recording set?

* **Thump not scaling with the note** (item 2): the slope 0.4-0.55 holds within each group
  separately, including "rest" (all 2026-12-04, all loud, not cut from takes) and C4 (mostly
  "C Test" clips): a property of plucking, not of one session. Its absolute size (soft and
  medium notes = 2026-12-08 C4/D4) cannot be separated from the session.
* **Overtone strength** depends on the tine (C4/D4 strongest relative to f0, rest's mostly
  above 4 kHz) and not on pluck strength (rho ~0). C4 medium 2026-12-04 vs 12-08:
  -3.2 vs -8.3 dB at 30 ms (n=2 vs 9): not distinguishable.
* **Level and room** (item 1): the room before the pluck is -74.9..-69.2 dBFS in both sessions
  (12-04 median -73.3, 12-08 -73.7 full band); the room at f0 is ~7 dB higher on 12-08 at the
  low tines (-92.3 vs -99.6 dBFS in the f0 band, partly the different tines). The low
  headroom of soft C4/D4 is both the room's low-frequency weight (a property of this room
  and mic) and soft playing (12-08 only).
* **Dependence on pluck strength** (Spearman with the labeller's snr over C4/D4/E4, tine
  medians removed; appendix C): real and synthetic correlate alike for every feature that
  is significant (f0 rise, overtone duration and snr, thump energy) - measurement effects of
  level, not of the note - except the thump slope above. Nothing found that changes with
  pluck strength in the note itself (decay, overtone ratio and level, harmonics).
* **Clips cut from takes** (31 of D4/E4): their room estimate can include a previous
  pluck still ringing ("already sounding" in 14 labeller tones); not separated.

## What was not checked

* Other kalimbas: all of this is one instrument; "wide enough for others" is judgement,
  using the literature ranges in AGENTS.md (overtone 5.3-6.9x), not data.
* Chords, melodies, re-plucks, damped notes (only single-note clips used).
* Strings: `string` draws are listed for reference only.
* The thump's fine structure (< 5 ms) and anything above 4 kHz beyond counting it.
* The gate: all comparisons are ungated (the gate's effects are in notebook 2026-12-07).
* Training levels with lgn9's external interferers (MUSAN etc.), and the `mic` / `finetune`
  pluck paths (mic clips, pitch shift).
* The G4 ringing along under soft C4s: under this detector's threshold, so ring-along
  statistics are from loud higher tines.
* h4 for D4 (1186 Hz) is probably the D6 tine (1202 Hz, 24 cents away) ringing, not a
  harmonic (its level falls with pluck strength, rho -0.86); h4 numbers are not used.

## Files

Scripts (this folder): `select.py` (real clips), `feat.py` (features), `synth.py`
(synthetic notes as training draws them), `run.py` (features + patches, real and
synthetic: `run.py 16 6 6`), `trainex.py` (`trainex.py 1000`), `onsetcheck.py`,
`analyze.py` (tables, figures, notes.json; needs matplotlib, run from a separate venv).
`notes.json`: per real clip id, hz, snr, band, group, date, cut_from_take, the labeller's
values and every feature (incl. the list of ring-along tones).
Bulky outputs (not committed): `/private/tmp/claude-501/s/624920792947/scratchpad/measure/`
(`features.json`, `patches.npz`, `trainex.json`, `fig_eyes_tine.png`,
`fig_eyes_tine-aug.png`, `fig_features_vs_pitch.png`, `all.md` = full analyze output).

## Appendix A: feature tables

Cells "soft / medium / loud" give real median (n) / tine median of the draws matched to
those notes. Source: `analyze.py tables` on run.py's output (92 real, 1472 tine, 1472
tine-aug, 552 string-aug notes).

**f0_snr**: f0 0.1 s after onset over the room in its band (dB)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 21/21 | 24.8 (16.4..38.6) | 18.2 (9) / 20.9 | 28.1 (11) / 28.5 | 38.6 (1) / 37.2 | 14.4/26.1/37.8 | 14.2/25.9/38.2 | 25.7 | 1/21 | 1/21 |
| D4 | 19/19 | 29.6 (19.3..41.3) | 20.7 (7) / 22.9 | 29.9 (10) / 30.4 | 39.8 (2) / 39.4 | 18.1/29.3/40.9 | 18.4/29.3/40.7 | 29.5 | 1/19 | 1/19 |
| E4 | 16/16 | 38.3 (19.3..42.0) |  | 24.3 (3) / 23.4 | 39.3 (13) / 39.2 | 18.8/38.1/44.1 | 18.6/38.2/44.9 | 38.6 | 0/16 | 0/16 |
| rest | 36/36 | 46.3 (33.8..63.2) |  | 34.4 (2) / 34.0 | 47.5 (34) / 45.6 | 33.3/45.3/57.6 | 32.8/45.3/57.6 | 45.4 | 2/36 | 2/36 |
| all | 92/92 | 37.1 (16.4..63.2) | 20.6 (16) / 21.6 | 29.6 (26) / 29.5 | 42.6 (50) / 42.6 | 16.4/36.4/56.0 | 16.3/36.1/55.8 | 36.1 | 4/92 | 4/92 |

**f0_over_room_bb**: f0 at 0.1 s over the room 60 Hz-4 kHz broadband (dB)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 21/21 | 5.6 (-2.4..24.6) | -1.0 (9) / 0.2 | 10.0 (11) / 9.0 | 24.6 (1) / 23.2 | -4.0/6.2/23.6 | -3.9/6.1/24.0 | 6.4 | 1/21 | 1/21 |
| D4 | 19/19 | 8.5 (-0.5..22.9) | 1.5 (7) / 0.4 | 9.5 (10) / 9.4 | 22.5 (2) / 22.2 | -2.3/7.6/22.9 | -1.9/7.8/23.1 | 7.5 | 1/19 | 0/19 |
| E4 | 16/16 | 22.1 (3.4..27.7) |  | 3.8 (3) / 3.4 | 22.5 (13) / 21.4 | 1.6/20.5/27.5 | 1.4/20.2/27.5 | 20.9 | 1/16 | 1/16 |
| rest | 36/36 | 20.0 (7.3..37.6) |  | 10.5 (2) / 10.5 | 20.4 (34) / 20.0 | 6.5/19.3/36.8 | 6.0/19.3/36.9 | 19.5 | 1/36 | 1/36 |
| all | 92/92 | 13.1 (-2.4..37.6) | 1.3 (16) / 0.4 | 9.5 (26) / 9.0 | 22.1 (50) / 21.1 | -3.1/12.0/36.1 | -2.9/12.2/36.2 | 11.9 | 4/92 | 3/92 |

**f0_L100**: f0 at 0.1 s (dBFS RMS)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 21/21 | -66.3 (-77.9..-47.7) | -72.8 (9) / -72.2 | -65.1 (11) / -65.1 | -47.7 (1) / -47.7 | -78.5/-66.4/-47.7 | -78.7/-66.5/-47.7 | -66.2 | 0/21 | 0/21 |
| D4 | 19/19 | -66.5 (-75.3..-49.9) | -73.8 (7) / -73.8 | -65.4 (10) / -65.3 | -51.8 (2) / -51.9 | -75.9/-66.6/-49.9 | -76.1/-66.6/-49.9 | -66.6 | 0/19 | 0/19 |
| E4 | 16/16 | -53.3 (-71.5..-48.0) |  | -67.3 (3) / -67.2 | -52.0 (13) / -52.1 | -72.1/-53.3/-48.0 | -71.8/-53.3/-48.0 | -53.3 | 0/16 | 0/16 |
| rest | 36/36 | -54.0 (-67.6..-37.5) |  | -64.1 (2) / -64.2 | -53.5 (34) / -53.6 | -67.7/-54.1/-37.5 | -67.7/-54.1/-37.5 | -54.0 | 1/36 | 1/36 |
| all | 92/92 | -61.4 (-77.9..-37.5) | -72.9 (16) / -72.7 | -65.3 (26) / -65.3 | -52.9 (50) / -53.0 | -76.5/-61.5/-37.5 | -76.5/-61.5/-37.5 | -61.5 | 1/92 | 1/92 |

**f0_tpeak_wide**: time of f0 maximum (40 Hz envelope, s)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 21/21 | 0.030 (0.015..0.160) | 0.025 (9) / 0.035 | 0.030 (11) / 0.015 | 0.020 (1) / 0.015 | 0.010/0.020/0.256 | 0.010/0.035/0.335 | 0.035 | 0/21 | 0/21 |
| D4 | 19/19 | 0.015 (0.005..0.075) | 0.015 (7) / 0.022 | 0.015 (10) / 0.015 | 0.050 (2) / 0.015 | 0.015/0.015/0.110 | 0.010/0.020/0.274 | 0.030 | 1/19 | 1/19 |
| E4 | 16/16 | 0.045 (0.015..0.050) |  | 0.035 (3) / 0.015 | 0.045 (13) / 0.015 | 0.015/0.015/0.074 | 0.010/0.015/0.174 | 0.015 | 0/16 | 0/16 |
| rest | 36/36 | 0.030 (0.005..0.100) |  | 0.040 (2) / 0.015 | 0.030 (34) / 0.015 | 0.010/0.015/0.015 | 0.010/0.015/0.195 | 0.015 | 35/36 | 1/36 |
| all | 92/92 | 0.030 (0.005..0.160) | 0.020 (16) / 0.033 | 0.022 (26) / 0.015 | 0.040 (50) / 0.015 | 0.010/0.015/0.175 | 0.010/0.015/0.263 | 0.015 | 36/92 | 2/92 |

**f0_rise**: f0 10-90% rise (40 Hz envelope, s)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 21/21 | 0.025 (0.010..0.245) | 0.115 (9) / 0.110 | 0.020 (11) / 0.020 | 0.015 (1) / 0.010 | 0.010/0.070/0.258 | 0.010/0.070/0.371 | 0.077 | 0/21 | 0/21 |
| D4 | 19/19 | 0.010 (0.010..0.095) | 0.070 (7) / 0.090 | 0.010 (10) / 0.015 | 0.015 (2) / 0.010 | 0.010/0.015/0.160 | 0.010/0.025/0.244 | 0.020 | 0/19 | 0/19 |
| E4 | 16/16 | 0.030 (0.010..0.035) |  | 0.030 (3) / 0.020 | 0.030 (13) / 0.010 | 0.010/0.010/0.115 | 0.010/0.015/0.144 | 0.015 | 0/16 | 0/16 |
| rest | 36/36 | 0.020 (0.010..0.055) |  | 0.030 (2) / 0.010 | 0.020 (34) / 0.010 | 0.010/0.010/0.015 | 0.010/0.010/0.133 | 0.010 | 25/36 | 0/36 |
| all | 92/92 | 0.020 (0.010..0.245) | 0.098 (16) / 0.103 | 0.015 (26) / 0.015 | 0.022 (50) / 0.010 | 0.010/0.010/0.186 | 0.010/0.015/0.231 | 0.015 | 25/92 | 0/92 |

**f0_rate**: f0 decay 0.1 s to 10 dB over room (dB/s)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 21/21 | 16.1 (12.9..23.0) | 16.3 (9) / 10.6 | 15.3 (11) / 11.3 | 13.3 (1) / 9.7 | 4.0/11.1/31.0 | 3.5/11.5/37.2 | 11.4 | 0/21 | 0/21 |
| D4 | 19/19 | 15.7 (13.4..23.1) | 15.9 (7) / 13.4 | 15.4 (10) / 14.2 | 15.1 (2) / 13.8 | 4.4/13.9/44.0 | 3.6/13.3/44.7 | 12.5 | 0/19 | 0/19 |
| E4 | 15/16 | 15.9 (13.8..20.3) |  | 14.9 (2) / 15.7 | 15.9 (13) / 16.5 | 5.6/16.3/57.3 | 4.7/16.3/54.1 | 16.8 | 0/15 | 0/15 |
| rest | 36/36 | 42.3 (16.6..147.0) |  | 24.4 (2) / 23.4 | 44.0 (34) / 39.7 | 6.8/37.4/158.5 | 8.1/38.0/159.1 | 41.8 | 0/36 | 0/36 |
| all | 91/92 | 17.9 (12.9..147.0) | 16.2 (16) / 11.8 | 15.7 (25) / 13.5 | 26.8 (50) / 29.3 | 4.4/18.7/143.7 | 4.0/18.1/150.6 | 18.2 | 0/91 | 0/91 |

**rate_vs_law**: f0 decay / decay law at its pitch (real: fitted law; synth: its own)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 21/21 | 1.14 (0.91..1.63) | 1.16 (9) / 0.93 | 1.09 (11) / 0.99 | 0.95 (1) / 0.99 | 0.61/0.96/1.52 | 0.44/0.96/1.47 | 0.95 | 2/21 | 2/21 |
| D4 | 19/19 | 0.98 (0.83..1.44) | 0.99 (7) / 0.98 | 0.96 (10) / 0.99 | 0.94 (2) / 0.99 | 0.66/0.99/1.58 | 0.60/0.93/1.42 | 0.99 | 0/19 | 1/19 |
| E4 | 15/16 | 0.86 (0.75..1.10) |  | 0.80 (2) / 0.97 | 0.86 (13) / 0.98 | 0.67/0.98/1.37 | 0.67/1.00/1.51 | 1.00 | 0/15 | 0/15 |
| rest | 36/36 | 0.97 (0.69..1.58) |  | 0.93 (2) / 1.04 | 0.99 (34) / 1.00 | 0.68/1.00/1.42 | 0.59/0.98/1.50 | 0.97 | 2/36 | 2/36 |
| all | 91/92 | 0.99 (0.69..1.63) | 1.10 (16) / 0.96 | 1.01 (25) / 0.99 | 0.95 (50) / 1.00 | 0.66/0.99/1.47 | 0.58/0.97/1.48 | 0.97 | 4/91 | 5/91 |

**f0_rate_early**: f0 decay 0.1-0.4 s (dB/s)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 21/21 | 13.5 (11.3..22.6) | 14.2 (9) / 11.9 | 12.9 (11) / 11.5 | 18.4 (1) / 9.9 | 3.0/11.6/35.3 | -7.6/11.4/35.5 | 10.6 | 0/21 | 0/21 |
| D4 | 19/19 | 18.4 (14.5..25.9) | 16.9 (7) / 13.8 | 18.5 (10) / 14.7 | 17.3 (2) / 13.4 | 3.8/14.4/44.0 | -6.5/13.0/46.5 | 12.9 | 0/19 | 0/19 |
| E4 | 15/16 | 17.5 (11.9..28.7) |  | 13.2 (2) / 16.2 | 18.8 (13) / 16.7 | 5.4/16.4/57.5 | -1.6/16.3/61.0 | 17.0 | 0/15 | 0/15 |
| rest | 36/36 | 40.3 (18.1..147.0) |  | 24.7 (2) / 24.3 | 41.1 (34) / 39.8 | 6.5/38.0/158.5 | -5.7/37.3/159.1 | 41.1 | 0/36 | 0/36 |
| all | 91/92 | 19.8 (11.3..147.0) | 16.6 (16) / 12.6 | 15.6 (25) / 13.8 | 27.3 (50) / 29.5 | 3.8/19.0/143.7 | -6.1/18.1/150.6 | 18.1 | 0/91 | 0/91 |

**f0_rate_late**: f0 decay 0.5-1.5 s (dB/s)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 15/21 | 15.5 (9.2..25.6) | 15.2 (5) / 9.0 | 16.0 (9) / 11.1 | 12.8 (1) / 9.8 | 3.6/10.1/25.4 | 3.6/10.3/24.1 | 10.1 | 1/15 | 1/15 |
| D4 | 15/19 | 14.7 (12.6..17.5) | 14.3 (3) / 9.9 | 14.9 (10) / 13.5 | 14.4 (2) / 13.7 | 4.1/12.8/29.3 | 3.7/12.2/28.8 | 12.1 | 0/15 | 0/15 |
| E4 | 15/16 | 15.8 (13.5..19.7) |  | 14.9 (2) / 12.3 | 16.1 (13) / 16.2 | 5.2/15.5/39.8 | 4.2/15.6/40.1 | 16.1 | 0/15 | 0/15 |
| rest | 22/36 | 29.6 (15.1..76.0) |  | 24.3 (2) / 18.1 | 29.6 (20) / 26.9 | 6.0/25.8/53.8 | 7.7/25.7/59.6 | 26.5 | 3/22 | 2/22 |
| all | 67/92 | 16.2 (9.2..76.0) | 14.7 (8) / 9.3 | 15.8 (23) / 12.4 | 18.1 (36) / 21.2 | 4.0/14.8/50.0 | 3.9/15.1/54.0 | 14.7 | 4/67 | 3/67 |

**f0_rate_ratio**: late / early decay

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 15/21 | 1.20 (0.65..2.10) | 1.20 (5) / 0.90 | 1.25 (9) / 0.99 | 0.70 (1) / 1.00 | 0.54/0.98/1.76 | -6.29/0.99/4.61 | 1.05 | 2/15 | 0/15 |
| D4 | 15/19 | 0.83 (0.62..1.18) | 0.95 (3) / 0.96 | 0.82 (10) / 0.97 | 0.84 (2) / 0.99 | 0.67/0.98/1.56 | -6.73/1.03/3.53 | 0.97 | 3/15 | 0/15 |
| E4 | 15/16 | 0.88 (0.66..1.18) |  | 1.13 (2) / 0.96 | 0.84 (13) / 0.99 | 0.71/0.99/1.26 | -3.34/1.00/3.80 | 1.00 | 2/15 | 0/15 |
| rest | 22/36 | 1.05 (0.65..1.38) |  | 0.97 (2) / 0.99 | 1.05 (20) / 1.00 | 0.88/1.00/1.07 | -1.29/1.00/3.84 | 1.00 | 17/22 | 0/22 |
| all | 67/92 | 0.96 (0.62..2.10) | 1.11 (8) / 0.94 | 0.99 (23) / 0.98 | 0.95 (36) / 0.99 | 0.65/0.99/1.50 | -3.90/1.00/3.93 | 1.00 | 24/67 | 0/67 |

**f0_beat_std**: f0 envelope wobble around a straight decay, std (dB)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 21/21 | 0.8 (0.2..1.1) | 0.8 (9) / 0.9 | 0.8 (11) / 0.7 | 0.5 (1) / 0.2 | 0.1/0.8/1.4 | 0.3/0.8/1.5 | 0.8 | 0/21 | 1/21 |
| D4 | 19/19 | 0.7 (0.5..1.3) | 0.9 (7) / 0.8 | 0.7 (10) / 0.7 | 0.5 (2) / 0.4 | 0.1/0.7/1.3 | 0.2/0.7/1.5 | 0.7 | 1/19 | 0/19 |
| E4 | 15/16 | 0.6 (0.5..1.3) |  | 1.2 (2) / 0.8 | 0.6 (13) / 0.4 | 0.1/0.5/1.2 | 0.1/0.5/1.6 | 0.6 | 1/15 | 0/15 |
| rest | 36/36 | 0.7 (0.4..2.0) |  | 0.7 (2) / 0.6 | 0.7 (34) / 0.4 | 0.0/0.5/1.0 | 0.1/0.5/3.6 | 0.6 | 7/36 | 0/36 |
| all | 91/92 | 0.7 (0.2..2.0) | 0.8 (16) / 0.9 | 0.8 (25) / 0.7 | 0.7 (50) / 0.4 | 0.1/0.6/1.3 | 0.1/0.6/2.8 | 0.6 | 9/91 | 1/91 |

**f0_beat_p2p**: same, peak to peak (dB)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 21/21 | 3.9 (0.8..6.9) | 3.7 (9) / 3.9 | 4.0 (11) / 3.6 | 4.3 (1) / 1.2 | 0.6/3.7/7.8 | 1.2/3.9/8.4 | 3.9 | 0/21 | 1/21 |
| D4 | 19/19 | 3.8 (2.3..7.0) | 3.9 (7) / 4.3 | 3.9 (10) / 4.0 | 3.3 (2) / 2.4 | 0.7/3.9/7.1 | 1.0/3.9/8.3 | 4.0 | 0/19 | 0/19 |
| E4 | 15/16 | 4.0 (2.3..8.4) |  | 7.4 (2) / 3.8 | 3.9 (13) / 2.8 | 0.5/3.1/5.9 | 0.5/3.3/10.0 | 3.5 | 2/15 | 0/15 |
| rest | 36/36 | 3.9 (2.4..6.8) |  | 4.7 (2) / 3.3 | 3.9 (34) / 3.0 | 0.3/3.0/6.5 | 0.5/3.6/17.8 | 3.6 | 1/36 | 0/36 |
| all | 91/92 | 3.9 (0.8..8.4) | 3.8 (16) / 4.0 | 4.0 (25) / 3.8 | 3.9 (50) / 3.0 | 0.4/3.4/6.9 | 0.6/3.7/14.1 | 3.8 | 3/91 | 1/91 |

**f0_glide_g1**: f0 pitch 10-50 ms against 0.4-0.8 s (cents)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 12/21 | -0.4 (-12.8..15.2) | 12.7 (2) / 13.1 | -2.2 (9) / 2.7 | 5.7 (1) / 0.0 | -11.2/2.6/32.3 | -32.6/2.5/46.1 | 2.7 | 1/12 | 0/12 |
| D4 | 14/19 | -8.7 (-20.0..2.1) | -12.4 (2) / -1.9 | -9.2 (10) / 0.1 | -0.6 (2) / -0.0 | -14.5/-0.1/12.0 | -26.4/-0.4/43.2 | -0.7 | 4/14 | 0/14 |
| E4 | 15/16 | -1.3 (-12.8..2.2) |  | -5.3 (2) / 0.9 | -1.3 (13) / -0.0 | -2.9/0.0/7.6 | -28.1/0.1/43.8 | -0.1 | 2/15 | 0/15 |
| rest | 34/36 | -0.3 (-21.3..37.4) |  | 0.0 (2) / 0.1 | -0.6 (32) / 0.0 | -2.3/0.0/2.7 | -34.9/-0.0/15.6 | 0.0 | 20/34 | 4/34 |
| all | 75/92 | -1.7 (-21.3..37.4) | 2.6 (4) / -0.1 | -6.0 (23) / 0.8 | -1.1 (48) / 0.0 | -9.0/0.0/20.5 | -34.6/-0.0/41.3 | 0.0 | 27/75 | 4/75 |

**f0_glide_g2**: f0 pitch 50-100 ms (cents)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 12/21 | 5.6 (-5.4..18.1) | 17.6 (2) / 11.6 | 5.2 (9) / 2.9 | -4.9 (1) / 0.3 | -6.9/2.8/29.1 | -17.5/3.8/33.8 | 3.8 | 0/12 | 0/12 |
| D4 | 14/19 | 1.6 (-3.6..7.7) | -0.9 (2) / -2.0 | 2.3 (10) / 0.1 | -2.5 (2) / 0.1 | -12.3/-0.1/8.8 | -19.4/-0.2/12.5 | 0.2 | 0/14 | 0/14 |
| E4 | 15/16 | -2.1 (-5.7..12.9) |  | 6.4 (2) / 0.2 | -2.3 (13) / -0.1 | -3.0/-0.0/6.3 | -17.9/0.0/22.0 | 0.0 | 7/15 | 0/15 |
| rest | 34/36 | -0.8 (-10.5..2.3) |  | 0.3 (2) / 0.1 | -0.9 (32) / -0.0 | -1.8/-0.0/2.8 | -12.9/-0.0/12.6 | 0.0 | 13/34 | 0/34 |
| all | 75/92 | -0.6 (-10.5..18.1) | 8.9 (4) / -0.3 | 2.4 (23) / 0.8 | -1.8 (48) / -0.0 | -7.1/0.0/20.2 | -17.7/0.0/26.4 | 0.1 | 20/75 | 0/75 |

**f0_glide_g3**: f0 pitch 100-200 ms (cents)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 12/21 | 3.6 (-11.6..20.4) | 20.2 (2) / 10.3 | 3.3 (9) / 2.9 | -3.0 (1) / -0.0 | -9.5/2.8/30.5 | -6.0/3.3/33.4 | 2.8 | 1/12 | 1/12 |
| D4 | 14/19 | -4.8 (-14.0..0.5) | -9.4 (2) / -2.8 | -5.1 (10) / -0.1 | -0.8 (2) / 0.1 | -13.2/-0.2/11.9 | -14.2/-0.0/10.5 | -0.2 | 1/14 | 0/14 |
| E4 | 15/16 | -0.7 (-2.6..7.1) |  | 3.9 (2) / 0.7 | -0.7 (13) / 0.0 | -2.0/0.0/9.4 | -5.9/-0.0/10.6 | 0.1 | 3/15 | 0/15 |
| rest | 34/36 | -0.7 (-2.6..2.9) |  | 1.2 (2) / 0.2 | -0.7 (32) / 0.0 | -1.8/0.0/2.6 | -5.1/-0.0/4.5 | 0.0 | 2/34 | 0/34 |
| all | 75/92 | -0.7 (-14.0..20.4) | 7.6 (4) / -0.8 | 0.5 (23) / 0.7 | -0.7 (48) / 0.0 | -8.1/0.0/19.6 | -9.1/0.0/22.1 | 0.1 | 7/75 | 1/75 |

**ot_ratio**: tine overtone (strongest new peak 4.5-8x) / f0

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 21/21 | 6.54 (6.51..6.54) | 6.53 (9) / 6.13 | 6.54 (11) / 6.07 | 6.51 (1) / 5.94 | 5.33/6.08/6.87 | 5.18/6.09/7.80 | 5.03 | 0/21 | 0/21 |
| D4 | 19/19 | 6.48 (5.94..6.48) | 6.48 (7) / 5.97 | 6.48 (10) / 6.18 | 6.47 (2) / 6.21 | 5.32/6.05/6.87 | 4.76/6.09/7.08 | 5.03 | 0/19 | 0/19 |
| E4 | 16/16 | 6.55 (6.54..6.55) |  | 6.55 (3) / 6.18 | 6.55 (13) / 6.12 | 5.32/6.14/6.87 | 5.00/6.00/6.86 | 5.03 | 0/16 | 0/16 |
| rest | 36/36 | 6.50 (4.58..6.83) |  | 6.57 (2) / 5.91 | 6.50 (34) / 6.07 | 5.33/6.07/6.87 | 5.29/6.13/6.89 | 5.02 | 2/36 | 2/36 |
| all | 92/92 | 6.53 (4.58..6.83) | 6.53 (16) / 6.02 | 6.53 (26) / 6.10 | 6.51 (50) / 6.09 | 5.32/6.09/6.87 | 5.00/6.08/7.12 | 5.03 | 2/92 | 2/92 |

**ot_rel_start**: overtone - f0 at 30 ms (dB)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 21/21 | -7.3 (-22.2..5.1) | -8.0 (9) / -13.4 | -7.0 (11) / -12.2 | -7.3 (1) / -12.7 | -29.0/-12.6/1.9 | -40.4/-11.2/23.5 | -20.8 | 3/21 | 0/21 |
| D4 | 19/19 | -2.2 (-13.8..8.0) | -5.8 (7) / -8.9 | -0.9 (10) / -10.9 | -10.5 (2) / -14.2 | -25.2/-10.7/3.0 | -40.8/-8.8/21.3 | -21.6 | 3/19 | 0/19 |
| E4 | 16/16 | -15.4 (-42.3..12.8) |  | 3.6 (3) / -9.8 | -15.8 (13) / -11.0 | -25.9/-10.7/2.6 | -42.2/-10.9/26.0 | -22.5 | 3/16 | 1/16 |
| rest | 36/36 | -14.8 (-47.9..3.1) |  | -27.7 (2) / -11.4 | -14.6 (34) / -10.0 | -24.5/-10.0/3.8 | -42.5/-9.9/23.8 | -23.9 | 9/36 | 1/36 |
| all | 92/92 | -10.5 (-47.9..12.8) | -6.9 (16) / -11.5 | -2.6 (26) / -11.2 | -14.7 (50) / -10.3 | -25.5/-10.8/3.3 | -41.4/-10.3/23.9 | -22.3 | 18/92 | 2/92 |

**ot_rel_peak**: overtone peak - f0 peak (dB)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 21/21 | -3.3 (-16.5..8.5) | -3.3 (9) / -10.0 | 0.0 (11) / -9.2 | -7.5 (1) / -9.1 | -21.0/-9.5/4.5 | -34.8/-9.1/25.1 | -19.6 | 1/21 | 0/21 |
| D4 | 19/19 | -1.4 (-9.4..9.8) | -5.8 (7) / -6.2 | 0.3 (10) / -7.7 | -8.2 (2) / -11.5 | -21.2/-7.6/4.4 | -33.1/-7.2/20.5 | -20.5 | 3/19 | 0/19 |
| E4 | 16/16 | -8.8 (-17.9..9.7) |  | 7.4 (3) / -6.9 | -9.2 (13) / -8.3 | -21.8/-8.0/4.6 | -36.8/-10.3/29.2 | -21.0 | 2/16 | 0/16 |
| rest | 36/36 | -12.3 (-34.3..13.5) |  | -21.1 (2) / -8.7 | -11.3 (34) / -7.5 | -20.9/-7.5/5.0 | -38.5/-8.6/22.7 | -21.3 | 11/36 | 0/36 |
| all | 92/92 | -7.3 (-34.3..13.5) | -4.1 (16) / -8.6 | -0.4 (26) / -8.1 | -9.4 (50) / -7.9 | -21.2/-8.1/4.9 | -37.5/-8.5/23.9 | -20.8 | 17/92 | 0/92 |

**ot_rel_100**: overtone - f0 at 100 ms (dB)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 21/21 | -10.5 (-29.7..11.7) | -10.5 (9) / -22.4 | -9.5 (11) / -22.0 | -24.2 (1) / -23.9 | -42.2/-22.0/-3.2 | -49.8/-18.5/19.8 | -23.7 | 2/21 | 0/21 |
| D4 | 19/19 | -5.2 (-28.9..4.8) | -7.5 (7) / -19.2 | -4.0 (10) / -20.4 | -14.7 (2) / -25.1 | -43.1/-20.0/-0.9 | -47.0/-17.6/16.4 | -23.6 | 3/19 | 0/19 |
| E4 | 16/16 | -9.6 (-20.1..17.7) |  | -7.2 (3) / -19.4 | -9.8 (13) / -19.5 | -40.3/-19.5/-1.3 | -52.5/-19.4/21.0 | -26.5 | 1/16 | 0/16 |
| rest | 36/36 | -34.3 (-68.9..-14.4) |  | -30.4 (2) / -22.2 | -34.3 (34) / -16.3 | -37.9/-16.6/3.9 | -49.6/-16.8/18.8 | -30.3 | 14/36 | 2/36 |
| all | 92/92 | -15.4 (-68.9..17.7) | -10.4 (16) / -21.3 | -7.1 (26) / -21.1 | -29.0 (50) / -17.7 | -40.6/-19.4/0.6 | -50.7/-17.6/19.4 | -26.1 | 20/92 | 2/92 |

**ot_lead**: overtone peak time - f0 peak time (s)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 21/21 | -0.005 (-0.120..0.010) | -0.005 (9) / -0.022 | -0.005 (11) / -0.005 | 0.010 (1) / -0.005 | -0.244/-0.005/0.005 | -0.292/-0.015/0.174 | -0.005 | 1/21 | 0/21 |
| D4 | 19/19 | 0.005 (-0.055..0.025) | 0.005 (7) / -0.010 | 0.010 (10) / 0.000 | -0.020 (2) / 0.000 | -0.095/-0.005/0.005 | -0.225/-0.005/0.126 | 0.000 | 18/19 | 0/19 |
| E4 | 16/16 | 0.000 (-0.030..0.040) |  | -0.015 (3) / 0.000 | 0.000 (13) / 0.000 | -0.062/0.000/0.005 | -0.147/-0.005/0.045 | 0.000 | 4/16 | 0/16 |
| rest | 36/36 | -0.015 (-0.070..0.010) |  | -0.010 (2) / 0.000 | -0.015 (34) / 0.000 | -0.005/0.000/0.000 | -0.169/0.000/0.045 | -0.005 | 30/36 | 0/36 |
| all | 92/92 | 0.000 (-0.120..0.040) | 0.005 (16) / -0.020 | 0.003 (26) / 0.000 | -0.007 (50) / 0.000 | -0.160/0.000/0.005 | -0.231/-0.005/0.095 | 0.000 | 53/92 | 0/92 |

**ot_rate**: overtone decay (dB/s)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 21/21 | 143.9 (110.0..259.3) | 135.9 (9) / 142.1 | 145.1 (11) / 147.8 | 147.9 (1) / 190.0 | 60.6/146.8/264.1 | 38.3/127.1/307.7 | 46.9 | 0/21 | 0/21 |
| D4 | 19/19 | 95.7 (71.8..474.2) | 94.6 (7) / 153.8 | 96.1 (10) / 148.5 | 103.2 (2) / 132.5 | 58.9/149.0/266.6 | 33.3/130.4/325.0 | 57.5 | 1/19 | 1/19 |
| E4 | 16/16 | 128.5 (109.6..165.3) |  | 121.5 (3) / 128.2 | 128.9 (13) / 148.0 | 61.3/147.6/253.6 | 33.6/124.7/308.3 | 62.9 | 0/16 | 0/16 |
| rest | 32/36 | 285.9 (127.8..474.1) |  | 140.0 (1) / 154.9 | 290.2 (31) / 148.7 | 62.5/149.6/248.6 | 43.8/122.4/247.7 | 125.4 | 23/32 | 23/32 |
| all | 88/92 | 138.4 (71.8..474.2) | 110.1 (16) / 147.7 | 121.5 (25) / 148.6 | 228.3 (47) / 148.5 | 60.5/148.5/254.9 | 39.5/125.6/303.1 | 74.2 | 24/88 | 24/88 |

**ot_rate_per_khz**: overtone decay per kHz of its frequency (dB/s/kHz)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 21/21 | 82.9 (63.3..149.5) | 78.3 (9) / 90.4 | 83.6 (11) / 95.7 | 85.6 (1) / 118.3 | 37.1/92.3/172.1 | 24.0/77.9/191.2 | 31.2 | 0/21 | 0/21 |
| D4 | 19/19 | 49.8 (37.4..269.3) | 49.2 (7) / 87.9 | 50.0 (10) / 80.7 | 53.9 (2) / 71.6 | 32.6/85.0/148.9 | 19.1/71.4/179.7 | 36.2 | 1/19 | 1/19 |
| E4 | 16/16 | 58.8 (50.2..75.7) |  | 55.7 (3) / 63.0 | 59.0 (13) / 73.2 | 29.8/71.4/128.3 | 17.7/62.3/152.6 | 33.3 | 0/16 | 0/16 |
| rest | 32/36 | 60.0 (42.1..125.7) |  | 60.3 (1) / 55.2 | 59.7 (31) / 32.7 | 9.1/33.9/108.9 | 7.8/29.3/98.3 | 33.8 | 1/32 | 3/32 |
| all | 88/92 | 60.0 (37.4..269.3) | 63.4 (16) / 88.7 | 66.0 (25) / 82.3 | 59.6 (47) / 43.5 | 10.6/62.1/153.6 | 9.1/52.0/169.6 | 33.3 | 2/88 | 4/88 |

**ot_dur**: overtone audible (until within 6 dB of room, s)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 21/21 | 0.230 (0.060..0.310) | 0.190 (9) / 0.128 | 0.250 (11) / 0.185 | 0.285 (1) / 0.260 | 0.030/0.163/0.517 | 0.035/0.198/0.709 | 0.217 | 0/21 | 0/21 |
| D4 | 19/19 | 0.365 (0.095..0.515) | 0.230 (7) / 0.135 | 0.383 (10) / 0.182 | 0.415 (2) / 0.280 | 0.060/0.170/0.579 | 0.025/0.185/0.751 | 0.205 | 0/19 | 0/19 |
| E4 | 16/16 | 0.360 (0.180..0.490) |  | 0.230 (3) / 0.177 | 0.360 (13) / 0.280 | 0.101/0.265/0.719 | 0.045/0.275/0.847 | 0.340 | 0/16 | 0/16 |
| rest | 36/36 | 0.140 (0.025..0.330) |  | 0.113 (2) / 0.155 | 0.140 (34) / 0.300 | 0.110/0.290/0.812 | 0.049/0.323/0.982 | 0.205 | 12/36 | 2/36 |
| all | 92/92 | 0.223 (0.025..0.515) | 0.210 (16) / 0.130 | 0.255 (26) / 0.180 | 0.172 (50) / 0.295 | 0.055/0.225/0.745 | 0.035/0.250/0.905 | 0.225 | 12/92 | 2/92 |

**ot_snr**: overtone peak over room (dB)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 21/21 | 37.5 (17.8..52.2) | 33.9 (9) / 23.9 | 42.0 (11) / 32.1 | 52.2 (1) / 50.1 | 12.0/29.7/57.5 | 6.0/31.2/65.1 | 20.2 | 0/21 | 0/21 |
| D4 | 19/19 | 38.7 (23.0..49.9) | 25.4 (7) / 26.1 | 40.7 (10) / 32.4 | 46.8 (2) / 41.6 | 13.8/31.7/56.1 | 6.4/32.0/67.6 | 19.5 | 0/19 | 0/19 |
| E4 | 16/16 | 46.0 (28.5..59.0) |  | 46.3 (3) / 32.8 | 45.8 (13) / 46.3 | 18.0/43.8/60.3 | 9.8/41.8/82.4 | 31.9 | 0/16 | 0/16 |
| rest | 36/36 | 45.3 (11.6..60.7) |  | 20.9 (2) / 30.3 | 46.9 (34) / 49.7 | 23.3/48.6/74.0 | 11.5/48.0/83.2 | 34.8 | 3/36 | 0/36 |
| all | 92/92 | 42.6 (11.6..60.7) | 31.4 (16) / 25.1 | 40.7 (26) / 32.2 | 46.1 (50) / 48.4 | 14.2/39.7/70.2 | 7.0/39.0/81.2 | 27.7 | 3/92 | 0/92 |

**ot2_found**: a 14-20x partial found (1/0)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 21/21 | 1.00 (1.00..1.00) | 1.00 (9) / 1.00 | 1.00 (11) / 1.00 | 1.00 (1) / 1.00 | 0.00/1.00/1.00 | 0.00/1.00/1.00 | 1.00 | 0/21 | 0/21 |
| D4 | 19/19 | 1.00 (1.00..1.00) | 1.00 (7) / 1.00 | 1.00 (10) / 1.00 | 1.00 (2) / 1.00 | 0.00/1.00/1.00 | 0.00/1.00/1.00 | 1.00 | 0/19 | 0/19 |
| E4 | 16/16 | 1.00 (1.00..1.00) |  | 1.00 (3) / 1.00 | 1.00 (13) / 1.00 | 0.00/1.00/1.00 | 0.00/1.00/1.00 | 1.00 | 0/16 | 0/16 |
| rest | 36/36 | 1.00 (1.00..1.00) |  | 1.00 (2) / 1.00 | 1.00 (34) / 1.00 | 0.00/1.00/1.00 | 0.00/1.00/1.00 | 1.00 | 0/36 | 0/36 |
| all | 92/92 | 1.00 (1.00..1.00) | 1.00 (16) / 1.00 | 1.00 (26) / 1.00 | 1.00 (50) / 1.00 | 0.00/1.00/1.00 | 0.00/1.00/1.00 | 1.00 | 0/92 | 0/92 |

**ot2_ratio**: 14-20x partial / f0

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 21/21 | 18.46 (14.34..18.78) | 18.46 (9) / 17.20 | 18.46 (11) / 17.35 | 18.50 (1) / 17.62 | 14.13/17.29/19.96 | 14.21/17.25/19.97 | 17.02 | 0/21 | 0/21 |
| D4 | 19/19 | 17.90 (14.19..19.00) | 17.89 (7) / 17.05 | 17.91 (10) / 17.10 | 17.89 (2) / 17.44 | 14.12/17.21/19.86 | 14.06/17.47/19.89 | 16.58 | 0/19 | 0/19 |
| E4 | 16/16 | 18.29 (18.22..18.30) |  | 18.27 (3) / 17.50 | 18.29 (13) / 17.28 | 14.08/17.30/19.90 | 14.19/17.24/19.84 | 17.16 | 0/16 | 0/16 |
| rest | 36/36 | 16.84 (14.06..19.81) |  | 16.96 (2) / 17.14 | 16.84 (34) / 17.20 | 14.12/17.20/19.89 | 14.05/16.85/19.84 | 16.37 | 1/36 | 0/36 |
| all | 92/92 | 17.95 (14.06..19.81) | 18.18 (16) / 17.08 | 18.25 (26) / 17.27 | 17.85 (50) / 17.29 | 14.11/17.26/19.92 | 14.07/17.17/19.90 | 16.69 | 1/92 | 0/92 |

**ot2_rel_peak**: 14-20x partial peak - f0 peak (dB)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 21/21 | -17.7 (-36.2..7.0) | -17.3 (9) / -28.7 | -20.6 (11) / -34.5 | -11.7 (1) / -34.9 | -46.4/-31.1/-17.9 | -52.7/-31.1/5.6 | -33.7 | 11/21 | 1/21 |
| D4 | 19/19 | -16.5 (-33.9..-6.4) | -24.0 (7) / -28.4 | -11.8 (10) / -35.0 | -17.0 (2) / -37.0 | -49.1/-32.3/-17.7 | -49.9/-30.6/0.6 | -33.7 | 12/19 | 0/19 |
| E4 | 16/16 | -15.0 (-27.3..2.5) |  | -5.5 (3) / -32.2 | -15.1 (13) / -41.7 | -56.8/-37.6/-18.3 | -54.5/-36.3/2.7 | -43.4 | 11/16 | 0/16 |
| rest | 36/36 | -37.2 (-64.2..-5.2) |  | -27.8 (2) / -35.6 | -37.5 (34) / -42.2 | -63.9/-41.6/-18.2 | -64.9/-40.1/-3.6 | -46.4 | 6/36 | 0/36 |
| all | 92/92 | -22.5 (-64.2..7.0) | -17.5 (16) / -28.6 | -18.2 (26) / -34.8 | -27.8 (50) / -41.8 | -61.8/-35.3/-17.8 | -61.5/-34.5/2.0 | -38.8 | 40/92 | 1/92 |

**ot2_rate**: 14-20x partial decay (dB/s)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 12/21 | 319.8 (105.1..691.8) | 414.4 (5) / 151.3 | 319.8 (6) / 221.6 | 278.0 (1) / 261.3 | 108.9/220.6/435.2 | 68.2/203.6/603.8 | 298.4 | 2/12 | 1/12 |
| D4 | 12/19 | 162.7 (112.1..574.9) | 481.6 (3) / 108.8 | 141.1 (7) / 217.8 | 394.6 (2) / 237.8 | 54.9/218.3/394.0 | 51.3/192.7/429.6 | 102.8 | 3/12 | 3/12 |
| E4 | 15/16 | 358.0 (255.2..626.8) |  | 291.8 (2) / 225.5 | 360.2 (13) / 245.9 | 94.1/243.2/407.9 | 70.6/221.1/541.6 | 186.7 | 4/15 | 2/15 |
| rest | 19/36 | 314.8 (33.5..469.2) |  | 469.2 (1) / 193.9 | 313.8 (18) / 253.7 | 120.6/251.3/490.0 | 47.9/237.8/665.1 | 235.3 | 2/19 | 1/19 |
| all | 58/92 | 325.0 (33.5..691.8) | 419.6 (8) / 144.0 | 234.2 (16) / 218.7 | 329.8 (34) / 250.7 | 68.4/237.7/456.1 | 53.2/220.8/582.6 | 205.2 | 11/58 | 7/58 |

**h2_rel100**: 2nd harmonic - f0 at 0.1 s (dB; only where > 8 dB over room)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 2/21 | -26.2 (-36.3..-16.1) | -16.1 (1) / -19.5 |  | -36.3 (1) / -26.9 | -43.4/-21.5/-14.4 | -45.5/-21.6/-1.7 | -7.9 | 0/2 | 0/2 |
| D4 | 12/19 | -23.4 (-32.2..-20.1) | -22.8 (2) / -18.9 | -23.4 (9) / -21.7 | -32.2 (1) / -26.8 | -41.4/-20.5/-14.0 | -42.0/-20.6/-1.6 | -8.8 | 0/12 | 0/12 |
| E4 | 11/16 | -35.9 (-41.4..-19.3) |  | -19.3 (1) / -23.3 | -37.4 (10) / -27.7 | -45.8/-27.2/-14.9 | -44.9/-27.8/-6.5 | -7.7 | 0/11 | 0/11 |
| rest | 26/36 | -36.8 (-56.8..-16.3) |  |  | -36.8 (26) / -29.2 | -46.7/-29.0/-15.4 | -50.0/-28.0/-3.0 | -9.0 | 5/26 | 4/26 |
| all | 51/92 | -32.9 (-56.8..-16.1) | -20.3 (3) / -19.0 | -23.4 (10) / -21.9 | -36.2 (38) / -28.6 | -46.2/-25.8/-14.7 | -48.6/-25.2/-1.3 | -8.5 | 5/51 | 4/51 |

**h2_rate**: 2nd harmonic decay (dB/s)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 0 | | | | | | | | | |
| D4 | 2/19 | 42.5 (30.9..54.0) |  | 54.0 (1) / 21.4 | 30.9 (1) / 13.1 | 7.0/18.4/49.1 | 1.5/19.7/53.4 | 18.8 | 1/2 | 1/2 |
| E4 | 7/16 | 49.6 (35.7..71.3) |  |  | 49.6 (7) / 22.1 | 6.3/22.1/80.7 | 5.5/21.8/88.1 | 23.4 | 0/7 | 0/7 |
| rest | 9/36 | 89.6 (38.9..131.7) |  |  | 89.6 (9) / 42.4 | 6.5/41.8/141.0 | 12.3/46.3/166.9 | 56.6 | 0/9 | 0/9 |
| all | 18/92 | 59.3 (30.9..131.7) |  | 54.0 (1) / 18.2 | 60.9 (17) / 34.2 | 5.8/29.4/132.9 | 3.6/30.2/150.3 | 25.8 | 1/18 | 1/18 |

**h2_rate_ratio**: 2nd harmonic decay / f0 decay

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 0 | | | | | | | | | |
| D4 | 2/19 | 2.53 (2.17..2.90) |  | 2.90 (1) / 1.43 | 2.17 (1) / 1.52 | 0.69/1.45/2.42 | 0.27/1.41/2.60 | 1.45 | 1/2 | 1/2 |
| E4 | 7/16 | 3.15 (2.20..4.29) |  |  | 3.15 (7) / 1.38 | 0.59/1.40/3.88 | 0.55/1.41/3.52 | 1.43 | 1/7 | 2/7 |
| rest | 9/36 | 1.68 (1.09..2.60) |  |  | 1.68 (9) / 1.37 | 0.86/1.36/2.13 | 0.72/1.44/2.30 | 1.38 | 2/9 | 2/9 |
| all | 18/92 | 2.31 (1.09..4.29) |  | 2.90 (1) / 1.36 | 2.20 (17) / 1.39 | 0.58/1.38/2.70 | 0.50/1.43/3.26 | 1.44 | 4/18 | 5/18 |

**h2_cents**: 2nd harmonic's peak against 2 f0 (cents)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 21/21 | 0.4 (-25.5..17.3) | -5.4 (9) / 0.2 | 1.9 (11) / 0.0 | 0.4 (1) / 0.0 | -18.0/0.1/24.4 | -19.2/0.0/20.6 | 0.8 | 3/21 | 3/21 |
| D4 | 19/19 | 0.4 (-18.2..15.4) | -0.8 (7) / 0.2 | 0.5 (10) / 0.0 | -9.6 (2) / 0.0 | -20.1/0.0/21.2 | -16.8/-0.0/19.4 | 0.9 | 0/19 | 1/19 |
| E4 | 16/16 | 0.0 (-10.8..1.2) |  | -10.3 (3) / -0.3 | 0.1 (13) / -0.0 | -20.8/-0.0/18.7 | -18.6/-0.0/18.5 | 0.7 | 0/16 | 0/16 |
| rest | 36/36 | -0.1 (-17.7..18.0) |  | -7.0 (2) / -0.1 | -0.1 (34) / -0.0 | -17.0/-0.0/17.7 | -17.9/-0.0/18.0 | 0.9 | 2/36 | 1/36 |
| all | 92/92 | -0.0 (-25.5..18.0) | -1.8 (16) / 0.2 | 0.5 (26) / -0.0 | -0.1 (50) / 0.0 | -18.0/0.0/21.1 | -18.7/-0.0/19.2 | 0.9 | 5/92 | 5/92 |

**h3_rel100**: 3rd harmonic - f0 at 0.1 s (dB)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 1/21 | -32.3 (-32.3..-32.3) |  | -32.3 (1) / -24.7 |  | -38.9/-23.7/-14.9 | -35.9/-21.6/-0.2 | -15.7 | 0/1 | 0/1 |
| D4 | 2/19 | -40.4 (-47.6..-33.2) |  | -33.2 (1) / -24.9 | -47.6 (1) / -23.4 | -36.4/-23.4/-13.9 | -41.0/-21.0/-1.3 | -16.6 | 1/2 | 1/2 |
| E4 | 1/16 | -42.8 (-42.8..-42.8) |  |  | -42.8 (1) / -31.0 | -45.2/-29.1/-15.4 | -48.3/-26.2/-4.0 | -15.6 | 0/1 | 0/1 |
| rest | 15/36 | -38.3 (-50.4..-26.2) |  |  | -38.3 (15) / -29.0 | -47.2/-28.8/-15.2 | -54.0/-27.8/-0.2 | -21.4 | 4/15 | 0/15 |
| all | 19/92 | -38.3 (-50.4..-26.2) |  | -32.7 (2) / -24.9 | -39.1 (17) / -29.3 | -46.1/-27.0/-14.7 | -51.2/-24.7/-1.3 | -17.7 | 5/19 | 1/19 |

**h4_rel100**: 4th harmonic - f0 at 0.1 s (dB)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 1/21 | -33.4 (-33.4..-33.4) |  | -33.4 (1) / -34.9 |  |  | -50.8/-30.1/-16.0 | -17.9 |  |  |
| D4 | 8/19 | -26.7 (-43.5..-17.8) | -21.8 (4) /  | -32.8 (3) /  | -43.5 (1) / -49.3 |  | -49.6/-29.9/-4.8 | -18.3 |  | 0/8 |
| E4 | 4/16 | -30.7 (-46.6..-16.2) |  | -30.3 (3) /  | -46.6 (1) / -48.1 | -50.1/-48.1/-43.6 | -51.0/-38.4/-13.9 | -18.7 |  | 0/4 |
| rest | 19/36 | -39.0 (-57.1..-22.6) |  |  | -39.0 (19) / -49.9 | -57.4/-48.4/-28.9 | -60.6/-44.4/-13.0 | -23.9 |  | 0/19 |
| all | 32/92 | -34.8 (-57.1..-16.2) | -21.8 (4) /  | -31.1 (7) / -33.3 | -39.7 (21) / -49.2 | -57.2/-47.4/-28.5 | -60.6/-41.0/-7.3 | -20.0 | 12/32 | 0/32 |

**h2_snr**: 2nd harmonic peak over room (dB)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 21/21 | 13.7 (5.8..25.4) | 11.2 (9) / 7.9 | 15.4 (11) / 9.8 | 25.4 (1) / 18.9 | 3.7/8.9/30.6 | 4.3/9.4/32.2 | 28.9 | 0/21 | 0/21 |
| D4 | 19/19 | 21.0 (9.8..37.9) | 12.1 (7) / 7.5 | 21.8 (10) / 8.6 | 27.0 (2) / 16.8 | 3.7/8.3/32.7 | 4.1/9.5/35.6 | 29.0 | 1/19 | 1/19 |
| E4 | 16/16 | 19.5 (6.6..27.4) |  | 11.4 (3) / 7.8 | 19.9 (13) / 18.3 | 4.4/16.1/38.8 | 5.2/16.1/42.6 | 42.1 | 0/16 | 0/16 |
| rest | 36/36 | 22.6 (5.5..39.6) |  | 13.5 (2) / 9.4 | 22.9 (34) / 20.4 | 4.3/19.9/52.5 | 4.4/22.6/54.5 | 48.2 | 0/36 | 0/36 |
| all | 92/92 | 19.2 (5.5..39.6) | 11.8 (16) / 7.7 | 19.0 (26) / 8.9 | 22.6 (50) / 19.7 | 3.8/12.5/49.3 | 4.3/13.7/51.4 | 39.4 | 1/92 | 1/92 |

**h3_snr**: 3rd harmonic peak over room (dB)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 21/21 | 15.0 (-2.4..23.6) | 13.2 (9) / 7.9 | 15.8 (11) / 9.8 | 23.6 (1) / 22.4 | 3.5/8.8/31.5 | 3.4/9.6/39.7 | 21.0 | 1/21 | 1/21 |
| D4 | 19/19 | 8.6 (2.5..23.3) | 6.0 (7) / 8.0 | 9.5 (10) / 9.7 | 15.4 (2) / 22.6 | 3.7/9.3/36.7 | 3.9/10.7/46.9 | 21.3 | 1/19 | 2/19 |
| E4 | 16/16 | 15.9 (6.7..28.7) |  | 8.0 (3) / 7.9 | 16.0 (13) / 18.8 | 3.6/16.3/42.4 | 4.8/15.1/51.1 | 36.2 | 0/16 | 0/16 |
| rest | 36/36 | 25.0 (5.2..38.8) |  | 9.1 (2) / 9.6 | 25.2 (34) / 22.3 | 4.3/21.5/53.8 | 4.6/22.7/57.7 | 40.2 | 0/36 | 0/36 |
| all | 92/92 | 15.8 (-2.4..38.8) | 8.0 (16) / 7.9 | 11.9 (26) / 9.6 | 21.4 (50) / 21.0 | 3.6/12.3/49.5 | 3.9/13.9/55.7 | 31.2 | 2/92 | 3/92 |

**thump_bb_snr**: thump (partials notched) 60 Hz-4 kHz, peak 5.8 ms frame over room (dB)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 21/21 | 11.5 (3.7..24.5) | 6.8 (9) / 4.1 | 13.0 (11) / 6.9 | 24.5 (1) / 18.9 | 1.3/5.7/20.7 | 1.7/6.1/27.1 | 5.9 | 1/21 | 0/21 |
| D4 | 19/19 | 16.1 (8.2..22.7) | 10.6 (7) / 4.7 | 17.4 (10) / 7.1 | 17.6 (2) / 18.1 | 1.7/6.2/23.2 | 2.0/6.8/32.2 | 7.0 | 0/19 | 0/19 |
| E4 | 16/16 | 16.9 (8.6..25.8) |  | 12.9 (3) / 5.5 | 17.2 (13) / 17.6 | 3.4/16.0/26.6 | 2.3/16.5/46.5 | 18.1 | 0/16 | 0/16 |
| rest | 36/36 | 22.1 (7.6..37.0) |  | 10.3 (2) / 8.3 | 22.4 (34) / 18.6 | 4.7/17.8/39.2 | 3.8/18.3/45.6 | 19.4 | 0/36 | 0/36 |
| all | 92/92 | 17.2 (3.7..37.0) | 10.0 (16) / 4.4 | 15.1 (26) / 6.9 | 22.0 (50) / 18.2 | 1.9/10.8/35.9 | 2.0/11.9/44.1 | 12.7 | 1/92 | 0/92 |

**thump_rel_f0**: thump peak power - f0 at 30 ms (dB)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 21/21 | 0.0 (-4.7..11.1) | 0.3 (9) / 1.3 | -1.2 (11) / -3.6 | -4.3 (1) / -6.7 | -8.3/-1.9/7.5 | -8.7/-0.4/18.7 | -0.5 | 2/21 | 0/21 |
| D4 | 19/19 | 5.8 (-8.8..9.5) | 6.3 (7) / 0.7 | 5.8 (10) / -4.1 | -7.7 (2) / -7.0 | -9.5/-3.1/4.4 | -8.6/-0.7/15.8 | -1.9 | 14/19 | 1/19 |
| E4 | 16/16 | -6.9 (-10.2..8.9) |  | 3.2 (3) / -1.6 | -7.2 (13) / -7.2 | -9.7/-6.8/1.3 | -11.0/-4.9/21.4 | -3.8 | 3/16 | 0/16 |
| rest | 36/36 | -0.9 (-12.3..21.7) |  | 0.1 (2) / -4.8 | -1.1 (34) / -6.1 | -9.2/-6.0/-0.4 | -11.4/-5.2/14.9 | -4.7 | 20/36 | 3/36 |
| all | 92/92 | -0.3 (-12.3..21.7) | 5.1 (16) / 1.0 | 2.3 (26) / -3.9 | -5.2 (50) / -6.4 | -9.5/-4.7/5.3 | -10.7/-3.4/18.4 | -2.9 | 39/92 | 4/92 |

**thump_dur**: thump: until 60 Hz-4 kHz residual within 6 dB of room (s)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 21/21 | 0.005 (0.002..0.075) | 0.002 (9) / 0.002 | 0.031 (11) / 0.002 | 0.072 (1) / 0.034 | 0.002/0.002/0.037 | 0.002/0.002/0.131 | 0.002 | 5/21 | 0/21 |
| D4 | 19/19 | 0.046 (0.002..0.069) | 0.002 (7) / 0.002 | 0.060 (10) / 0.002 | 0.057 (2) / 0.031 | 0.002/0.002/0.040 | 0.002/0.002/0.132 | 0.002 | 11/19 | 0/19 |
| E4 | 16/16 | 0.060 (0.002..0.098) |  | 0.037 (3) / 0.002 | 0.066 (13) / 0.031 | 0.002/0.028/0.049 | 0.002/0.031/0.292 | 0.041 | 13/16 | 0/16 |
| rest | 36/36 | 0.066 (0.002..0.153) |  | 0.002 (2) / 0.012 | 0.067 (34) / 0.034 | 0.002/0.031/0.117 | 0.002/0.037/0.290 | 0.040 | 2/36 | 0/36 |
| all | 92/92 | 0.054 (0.002..0.153) | 0.002 (16) / 0.002 | 0.038 (26) / 0.002 | 0.066 (50) / 0.033 | 0.002/0.019/0.091 | 0.002/0.019/0.274 | 0.025 | 31/92 | 0/92 |

**thump_centroid**: thump spectral centroid of excess, 60 Hz-4 kHz (Hz)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 21/21 | 497.4 (148.0..978.6) | 357.5 (9) / 169.3 | 562.8 (11) / 244.3 | 921.6 (1) / 327.9 | 115.7/210.4/931.9 | 111.1/220.9/1473.6 | 210.0 | 1/21 | 0/21 |
| D4 | 19/19 | 461.0 (230.7..831.1) | 370.3 (7) / 189.3 | 594.6 (10) / 249.3 | 494.8 (2) / 308.2 | 119.5/244.5/958.1 | 119.0/243.4/1948.7 | 229.7 | 0/19 | 0/19 |
| E4 | 16/16 | 1008.2 (225.9..1716.5) |  | 663.2 (3) / 231.0 | 1056.1 (13) / 377.9 | 135.7/345.6/1642.1 | 140.9/310.9/2581.8 | 326.1 | 1/16 | 0/16 |
| rest | 36/36 | 872.9 (376.8..2330.8) |  | 526.2 (2) / 435.9 | 904.7 (34) / 705.9 | 270.4/693.2/1961.5 | 154.7/668.2/2752.2 | 726.4 | 1/36 | 0/36 |
| all | 92/92 | 665.3 (148.0..2330.8) | 363.9 (16) / 175.6 | 567.4 (26) / 252.9 | 927.7 (50) / 645.5 | 120.5/414.1/1842.2 | 117.7/418.6/2709.2 | 411.8 | 3/92 | 0/92 |

**thump_60_150**: thump 60-150 Hz over room (dB)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 21/21 | 5.3 (3.1..9.8) | 4.7 (9) / 3.9 | 5.7 (11) / 4.4 | 9.7 (1) / 5.8 | 0.7/4.2/8.7 | 0.7/4.2/12.7 | 4.3 | 2/21 | 0/21 |
| D4 | 19/19 | 6.9 (2.1..12.4) | 6.4 (7) / 4.4 | 7.6 (10) / 4.4 | 7.9 (2) / 5.4 | 0.5/4.6/9.6 | 0.8/4.7/12.6 | 4.6 | 3/19 | 0/19 |
| E4 | 16/16 | 6.2 (0.9..12.5) |  | 5.3 (3) / 4.1 | 6.5 (13) / 5.0 | 0.1/4.8/12.1 | 0.5/4.9/19.4 | 5.0 | 1/16 | 0/16 |
| rest | 36/36 | 6.9 (-1.2..18.6) |  | 6.0 (2) / 3.4 | 6.9 (34) / 4.8 | 0.5/4.7/15.4 | 0.7/4.9/28.8 | 5.1 | 6/36 | 3/36 |
| all | 92/92 | 6.4 (-1.2..18.6) | 5.3 (16) / 4.1 | 5.8 (26) / 4.3 | 6.8 (50) / 4.9 | 0.5/4.5/12.6 | 0.7/4.7/26.1 | 4.7 | 12/92 | 3/92 |

**thump_150_400**: thump 150-400 Hz over room (dB)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 21/21 | 12.0 (6.0..22.9) | 9.9 (9) / 6.8 | 14.4 (11) / 11.4 | 22.9 (1) / 22.3 | 2.8/9.8/23.5 | 2.3/9.6/27.7 | 9.7 | 0/21 | 0/21 |
| D4 | 19/19 | 18.2 (12.0..23.4) | 13.8 (7) / 6.7 | 20.0 (10) / 10.8 | 18.5 (2) / 20.1 | 3.1/10.0/22.6 | 3.1/9.9/24.8 | 10.6 | 2/19 | 0/19 |
| E4 | 16/16 | 19.2 (9.1..24.7) |  | 11.1 (3) / 7.9 | 19.6 (13) / 22.0 | 5.2/20.3/30.5 | 3.6/20.6/36.9 | 20.8 | 0/16 | 0/16 |
| rest | 36/36 | 13.7 (3.2..25.2) |  | 12.8 (2) / 9.1 | 13.7 (34) / 6.7 | 1.0/6.8/33.1 | 1.1/7.4/36.7 | 7.5 | 0/36 | 0/36 |
| all | 92/92 | 15.1 (3.2..25.2) | 12.0 (16) / 6.7 | 17.1 (26) / 10.9 | 16.3 (50) / 13.9 | 2.0/10.1/31.4 | 1.6/10.1/33.6 | 10.7 | 2/92 | 0/92 |

**thump_400_1000**: thump 400-1000 Hz over room (dB)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 21/21 | 18.8 (9.4..27.3) | 16.2 (9) / 4.2 | 22.7 (11) / 6.5 | 26.9 (1) / 20.8 | 1.1/5.4/22.5 | 1.3/5.3/26.0 | 11.8 | 8/21 | 3/21 |
| D4 | 19/19 | 21.6 (11.9..30.6) | 13.2 (7) / 4.4 | 22.2 (10) / 7.5 | 25.0 (2) / 19.1 | 1.5/5.7/24.1 | 1.7/6.8/28.0 | 12.4 | 3/19 | 1/19 |
| E4 | 16/16 | 21.2 (7.6..33.0) |  | 10.9 (3) / 8.2 | 22.3 (13) / 23.6 | 3.8/22.1/31.3 | 3.1/20.5/39.0 | 24.8 | 1/16 | 0/16 |
| rest | 36/36 | 31.7 (17.6..50.6) |  | 18.4 (2) / 16.6 | 32.1 (34) / 30.8 | 3.5/30.2/47.9 | 3.6/29.3/51.1 | 30.0 | 1/36 | 0/36 |
| all | 92/92 | 24.0 (7.6..50.6) | 13.9 (16) / 4.3 | 22.0 (26) / 7.4 | 29.8 (50) / 26.2 | 1.7/17.3/46.6 | 1.8/15.7/47.9 | 20.8 | 13/92 | 4/92 |

**thump_1000_2000**: thump 1-2 kHz over room (dB)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 21/21 | 23.8 (9.1..41.4) | 22.0 (9) / 8.0 | 26.0 (11) / 15.8 | 41.4 (1) / 32.1 | 2.2/13.3/38.6 | 1.4/13.1/46.0 | 8.7 | 1/21 | 0/21 |
| D4 | 19/19 | 27.0 (10.4..35.4) | 19.7 (7) / 9.0 | 29.2 (10) / 13.4 | 28.8 (2) / 25.0 | 1.9/13.1/38.1 | 1.9/13.1/50.2 | 7.5 | 0/19 | 0/19 |
| E4 | 16/16 | 26.5 (7.4..35.1) |  | 24.5 (3) / 9.7 | 27.3 (13) / 19.8 | 2.8/18.3/39.3 | 1.9/17.5/61.7 | 20.8 | 0/16 | 0/16 |
| rest | 36/36 | 28.7 (10.3..45.3) |  | 17.1 (2) / 5.1 | 29.0 (34) / 21.1 | 1.8/20.4/49.3 | 1.9/20.8/50.2 | 29.2 | 0/36 | 0/36 |
| all | 92/92 | 27.2 (7.4..45.3) | 21.4 (16) / 8.4 | 27.3 (26) / 13.4 | 29.0 (50) / 21.2 | 1.9/16.6/44.5 | 1.8/16.4/50.4 | 20.3 | 1/92 | 0/92 |

**thump_2000_4000**: thump 2-4 kHz over room (dB)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 21/21 | 6.3 (1.7..37.1) | 3.8 (9) / 2.2 | 11.4 (11) / 2.6 | 37.1 (1) / 10.7 | 0.7/2.4/18.0 | 0.7/2.8/32.8 | 4.8 | 4/21 | 1/21 |
| D4 | 19/19 | 18.8 (2.1..32.2) | 12.5 (7) / 2.4 | 20.7 (10) / 4.2 | 25.4 (2) / 12.5 | 0.9/3.6/27.6 | 0.9/5.1/39.6 | 7.0 | 2/19 | 0/19 |
| E4 | 16/16 | 29.4 (14.4..39.8) |  | 26.1 (3) / 9.2 | 29.7 (13) / 21.8 | 1.7/20.2/40.1 | 1.3/18.0/57.2 | 17.1 | 0/16 | 0/16 |
| rest | 36/36 | 34.9 (7.1..47.4) |  | 19.0 (2) / 9.5 | 35.6 (34) / 21.4 | 1.6/20.7/51.0 | 1.4/19.2/62.8 | 25.1 | 0/36 | 0/36 |
| all | 92/92 | 23.1 (1.7..47.4) | 6.4 (16) / 2.3 | 18.4 (26) / 3.7 | 33.3 (50) / 20.8 | 1.0/9.4/47.0 | 1.0/9.6/59.3 | 14.5 | 6/92 | 1/92 |

**thump_4000_8000**: thump 4-8 kHz over room (dB)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 21/21 | 8.4 (2.5..35.8) | 8.4 (9) / 1.7 | 8.0 (11) / 2.2 | 35.8 (1) / 7.5 | 0.7/2.0/12.5 | 0.5/2.0/32.6 | 1.8 | 8/21 | 2/21 |
| D4 | 19/19 | 18.3 (3.6..33.6) | 10.1 (7) / 1.6 | 22.2 (10) / 2.1 | 25.6 (2) / 8.1 | 0.6/1.9/14.0 | 0.7/2.2/31.6 | 1.8 | 12/19 | 2/19 |
| E4 | 16/16 | 23.0 (7.4..34.7) |  | 23.2 (3) / 1.8 | 22.8 (13) / 7.4 | 1.0/5.1/20.6 | 1.0/4.1/41.2 | 5.1 | 11/16 | 0/16 |
| rest | 36/36 | 28.9 (1.3..44.8) |  | 8.4 (2) / 2.1 | 29.4 (34) / 18.8 | 1.1/18.0/47.8 | 0.9/17.2/53.2 | 17.5 | 0/36 | 0/36 |
| all | 92/92 | 22.2 (1.3..44.8) | 8.8 (16) / 1.6 | 17.5 (26) / 2.1 | 28.9 (50) / 13.6 | 0.7/3.7/42.2 | 0.7/4.1/50.5 | 5.0 | 31/92 | 4/92 |

**body_60_150**: residual 60-150 Hz, 0.06-0.3 s, over room (dB)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 21/21 | -0.4 (-3.1..1.8) | -0.1 (9) / -0.2 | -0.6 (11) / -0.2 | -1.6 (1) / -0.3 | -2.0/-0.2/2.3 | -2.3/-0.1/2.6 | -0.0 | 1/21 | 1/21 |
| D4 | 19/19 | 0.2 (-2.6..2.7) | 0.4 (7) / -0.2 | 0.1 (10) / -0.2 | 1.2 (2) / -0.1 | -2.5/-0.2/2.5 | -2.5/0.0/4.2 | -0.1 | 2/19 | 1/19 |
| E4 | 16/16 | -0.3 (-3.1..2.9) |  | -0.2 (3) / -0.3 | -0.5 (13) / -0.1 | -2.4/-0.1/4.5 | -2.8/-0.1/5.0 | -0.0 | 2/16 | 1/16 |
| rest | 36/36 | -0.6 (-4.6..5.1) |  | -2.6 (2) / -0.3 | -0.4 (34) / -0.1 | -2.4/-0.1/2.7 | -2.3/-0.0/3.5 | -0.0 | 5/36 | 4/36 |
| all | 92/92 | -0.3 (-4.6..5.1) | 0.1 (16) / -0.2 | -0.3 (26) / -0.2 | -0.4 (50) / -0.1 | -2.4/-0.1/2.7 | -2.5/-0.1/3.5 | -0.0 | 10/92 | 7/92 |

**body_150_400**: residual 150-400 Hz, 0.06-0.3 s, over room (dB)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 21/21 | 0.7 (-1.2..2.2) | 0.9 (9) / -0.1 | 0.0 (11) / 0.0 | 0.9 (1) / 0.1 | -3.1/-0.0/3.2 | -2.1/0.3/5.8 | 0.3 | 0/21 | 0/21 |
| D4 | 19/19 | 0.9 (-1.8..3.8) | 0.0 (7) / -0.1 | 1.0 (10) / -0.0 | -0.0 (2) / 0.7 | -2.5/0.0/3.0 | -2.3/0.1/4.2 | 0.4 | 2/19 | 0/19 |
| E4 | 16/16 | -0.2 (-2.0..3.5) |  | -0.6 (3) / 0.1 | 0.2 (13) / -0.1 | -2.9/-0.0/3.4 | -2.6/0.8/14.9 | 1.1 | 1/16 | 0/16 |
| rest | 36/36 | 0.5 (-2.2..4.4) |  | 1.5 (2) / 0.0 | 0.5 (34) / 0.0 | -2.4/0.0/2.7 | -2.7/0.2/10.7 | 0.3 | 3/36 | 0/36 |
| all | 92/92 | 0.6 (-2.2..4.4) | 0.8 (16) / -0.1 | 0.3 (26) / 0.0 | 0.3 (50) / 0.0 | -2.7/-0.0/3.2 | -2.5/0.3/11.0 | 0.4 | 6/92 | 0/92 |

**body_400_1000**: residual 400-1000 Hz, 0.06-0.3 s, over room (dB)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 21/21 | 0.9 (-0.8..2.6) | 0.7 (9) / 0.0 | 0.9 (11) / -0.1 | 1.6 (1) / 0.2 | -1.2/-0.0/1.8 | -1.1/0.1/4.6 | 0.2 | 2/21 | 0/21 |
| D4 | 19/19 | 0.3 (-1.4..2.4) | 0.3 (7) / -0.2 | 0.6 (10) / 0.1 | 1.4 (2) / 0.0 | -1.2/0.0/1.8 | -1.3/0.1/2.2 | 0.3 | 4/19 | 2/19 |
| E4 | 16/16 | 1.3 (-1.0..2.7) |  | 0.7 (3) / 0.1 | 1.3 (13) / 0.0 | -1.2/0.0/2.3 | -1.3/0.5/16.0 | 1.1 | 2/16 | 0/16 |
| rest | 36/36 | 2.6 (-0.7..9.8) |  | 0.6 (2) / 0.2 | 2.8 (34) / 0.2 | -1.2/0.2/7.4 | -1.1/1.0/27.2 | 1.2 | 2/36 | 0/36 |
| all | 92/92 | 1.3 (-1.4..9.8) | 0.4 (16) / -0.1 | 0.8 (26) / 0.1 | 1.9 (50) / 0.2 | -1.2/0.1/4.8 | -1.3/0.4/23.2 | 0.6 | 10/92 | 2/92 |

**body_1000_2000**: residual 1-2 kHz, 0.06-0.3 s (dB)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 21/21 | 1.2 (0.3..5.4) | 1.2 (9) / 0.1 | 1.2 (11) / 0.1 | 5.4 (1) / 0.9 | -0.9/0.2/1.6 | -0.7/0.4/16.7 | 1.0 | 6/21 | 0/21 |
| D4 | 19/19 | 1.5 (-0.1..6.2) | 0.7 (7) / -0.0 | 2.3 (10) / 0.1 | 1.2 (2) / 0.4 | -0.8/0.1/2.2 | -0.8/0.4/25.5 | 1.0 | 6/19 | 0/19 |
| E4 | 16/16 | 1.6 (0.3..3.4) |  | 1.3 (3) / 0.0 | 1.8 (13) / 0.2 | -0.8/0.1/2.3 | -0.7/0.7/28.8 | 3.7 | 6/16 | 0/16 |
| rest | 36/36 | 1.5 (-0.9..9.1) |  | 0.9 (2) / 0.1 | 1.5 (34) / 0.1 | -0.8/0.1/10.4 | -0.9/0.6/21.5 | 2.3 | 1/36 | 1/36 |
| all | 92/92 | 1.5 (-0.9..9.1) | 0.8 (16) / 0.0 | 1.7 (26) / 0.1 | 1.6 (50) / 0.2 | -0.8/0.1/4.9 | -0.8/0.5/22.5 | 1.7 | 19/92 | 1/92 |

**body_2000_4000**: residual 2-4 kHz, 0.06-0.3 s (dB)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 21/21 | 0.3 (-0.5..1.8) | 0.2 (9) / 0.0 | 0.4 (11) / -0.1 | 1.8 (1) / 0.1 | -0.6/-0.0/0.9 | -0.7/0.1/6.5 | 0.3 | 1/21 | 0/21 |
| D4 | 19/19 | 0.5 (0.1..2.7) | 0.2 (7) / -0.0 | 0.8 (10) / -0.0 | 0.7 (2) / 0.0 | -0.6/-0.0/0.8 | -0.6/0.1/15.0 | 0.7 | 5/19 | 0/19 |
| E4 | 16/16 | 2.5 (-0.1..10.7) |  | 0.9 (3) / 0.0 | 2.6 (13) / 0.2 | -0.6/0.2/2.6 | -0.5/0.5/28.6 | 2.6 | 8/16 | 0/16 |
| rest | 36/36 | 1.3 (-1.5..5.3) |  | 0.6 (2) / -0.2 | 1.3 (34) / 0.3 | -0.6/0.3/7.9 | -0.6/0.6/31.6 | 2.3 | 2/36 | 2/36 |
| all | 92/92 | 0.7 (-1.5..10.7) | 0.2 (16) / -0.0 | 0.5 (26) / -0.0 | 1.4 (50) / 0.3 | -0.6/0.1/6.4 | -0.6/0.2/28.7 | 1.1 | 16/92 | 2/92 |

**ring_sus_n**: tones ringing along (new after the pluck, >= 0.15 s, decay measurable)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 21/21 | 0.00 (0.00..0.00) | 0.00 (9) / 0.00 | 0.00 (11) / 0.00 | 0.00 (1) / 0.00 | 0.00/0.00/1.00 | 0.00/0.00/2.65 | 0.00 | 0/21 | 0/21 |
| D4 | 19/19 | 0.00 (0.00..1.00) | 0.00 (7) / 0.00 | 0.00 (10) / 0.00 | 0.00 (2) / 0.00 | 0.00/0.00/2.00 | 0.00/0.00/9.88 | 0.00 | 0/19 | 0/19 |
| E4 | 16/16 | 0.00 (0.00..2.00) |  | 0.00 (3) / 0.00 | 0.00 (13) / 0.00 | 0.00/0.00/2.00 | 0.00/0.00/9.00 | 0.00 | 0/16 | 0/16 |
| rest | 36/36 | 1.00 (0.00..3.00) |  | 0.00 (2) / 0.00 | 1.00 (34) / 0.00 | 0.00/0.00/3.00 | 0.00/0.00/8.25 | 0.00 | 0/36 | 0/36 |
| all | 92/92 | 0.00 (0.00..3.00) | 0.00 (16) / 0.00 | 0.00 (26) / 0.00 | 1.00 (50) / 0.00 | 0.00/0.00/2.00 | 0.00/0.00/8.29 | 0.00 | 0/92 | 0/92 |

**ring_tr_n**: short new tones (< 0.15 s or no decay)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 21/21 | 0.00 (0.00..2.00) | 0.00 (9) / 0.00 | 0.00 (11) / 0.00 | 2.00 (1) / 0.00 | 0.00/0.00/1.00 | 0.00/0.00/4.00 | 0.00 | 1/21 | 0/21 |
| D4 | 19/19 | 0.00 (0.00..3.00) | 0.00 (7) / 0.00 | 0.00 (10) / 0.00 | 2.00 (2) / 0.00 | 0.00/0.00/1.00 | 0.00/0.00/2.00 | 0.00 | 2/19 | 1/19 |
| E4 | 16/16 | 1.00 (0.00..5.00) |  | 0.00 (3) / 0.00 | 1.00 (13) / 0.00 | 0.00/0.00/1.00 | 0.00/0.00/4.00 | 0.00 | 6/16 | 1/16 |
| rest | 36/36 | 1.00 (0.00..5.00) |  | 1.00 (2) / 0.00 | 1.00 (34) / 0.00 | 0.00/0.00/2.00 | 0.00/0.00/4.00 | 0.00 | 10/36 | 1/36 |
| all | 92/92 | 1.00 (0.00..5.00) | 0.00 (16) / 0.00 | 0.00 (26) / 0.00 | 1.00 (50) / 0.00 | 0.00/0.00/1.00 | 0.00/0.00/4.00 | 0.00 | 19/92 | 3/92 |

**ring_sus_rel**: loudest tone ringing along - f0 (dB)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 0 | | | | | | | | | |
| D4 | 4/19 | -7.8 (-11.7..-6.7) |  | -7.8 (4) / -12.9 |  | -28.0/-13.3/-5.8 | -20.3/-11.0/13.2 | -11.7 | 0/4 | 0/4 |
| E4 | 2/16 | -16.8 (-16.9..-16.8) |  |  | -16.8 (2) / -16.1 | -31.4/-16.1/-8.3 | -29.3/-14.5/11.8 | -13.2 | 0/2 | 0/2 |
| rest | 25/36 | -16.2 (-27.3..10.1) |  |  | -16.2 (25) / -16.3 | -35.1/-16.2/-7.7 | -36.3/-16.2/0.2 | -16.1 | 7/25 | 3/25 |
| all | 31/92 | -16.1 (-27.3..10.1) |  | -7.8 (4) / -13.4 | -16.4 (27) / -16.3 | -32.4/-15.8/-7.2 | -34.5/-14.7/10.9 | -13.9 | 7/31 | 3/31 |

**ring_sus_rel100**: loudest tone ringing along - f0, both at 0.1 s (dB)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 0 | | | | | | | | | |
| D4 | 4/19 | -13.2 (-15.3..-9.8) |  | -13.2 (4) / -15.4 |  | -31.8/-17.1/-10.1 | -28.7/-15.0/2.0 | -13.6 | 1/4 | 0/4 |
| E4 | 2/16 | -27.6 (-28.2..-26.9) |  |  | -27.6 (2) / -24.0 | -36.6/-23.1/-11.5 | -35.9/-19.4/-0.9 | -15.9 | 0/2 | 0/2 |
| rest | 25/36 | -27.8 (-48.5..-11.5) |  |  | -27.8 (25) / -20.2 | -43.4/-20.1/-9.4 | -45.9/-20.3/1.2 | -20.6 | 4/25 | 2/25 |
| all | 31/92 | -26.9 (-48.5..-9.8) |  | -13.2 (4) / -16.2 | -27.8 (27) / -21.0 | -39.5/-20.1/-9.7 | -44.9/-19.0/6.8 | -17.9 | 5/31 | 2/31 |

**ring_sus_t3**: tones ringing along: time to within 3 dB of their max (s)

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 0 | | | | | | | | | |
| D4 | 4/19 | 0.020 (0.020..0.020) |  | 0.020 (4) / 0.007 |  | -0.015/0.007/0.045 | -0.005/0.010/0.081 | 0.010 | 0/4 | 0/4 |
| E4 | 2/16 | 0.016 (0.010..0.022) |  |  | 0.016 (2) / 0.007 | -0.016/0.007/0.038 | -0.016/0.010/0.121 | 0.007 | 0/2 | 0/2 |
| rest | 25/36 | 0.010 (-0.015..0.025) |  |  | 0.010 (25) / 0.010 | -0.005/0.010/0.028 | -0.005/0.010/0.067 | 0.010 | 1/25 | 1/25 |
| all | 31/92 | 0.010 (-0.015..0.025) |  | 0.020 (4) / 0.005 | 0.010 (27) / 0.010 | -0.015/0.010/0.035 | -0.010/0.010/0.117 | 0.010 | 1/31 | 1/31 |

**ring_sus_decay_vs_law**: tones ringing along: decay / decay law at their pitch

| group | n | real median (min..max) | soft: real (n) / tine | medium | loud | tine p1/p50/p99 | tine-aug p1/p50/p99 | string-aug p50 | outside tine | outside tine-aug |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 0 | | | | | | | | | |
| D4 | 4/19 | 0.75 (0.68..0.85) |  | 0.75 (4) / 1.35 |  | 0.28/1.49/3.82 | 0.25/1.13/2.81 | 1.36 | 0/4 | 0/4 |
| E4 | 2/16 | 0.78 (0.72..0.84) |  |  | 0.78 (2) / 1.71 | 0.78/1.71/2.90 | 0.22/1.68/3.62 | 1.34 | 1/2 | 0/2 |
| rest | 25/36 | 1.34 (0.53..2.56) |  |  | 1.34 (25) / 1.81 | 0.98/1.79/2.82 | 0.17/1.41/3.14 | 1.56 | 4/25 | 0/25 |
| all | 31/92 | 1.13 (0.53..2.56) |  | 0.75 (4) / 1.40 | 1.24 (27) / 1.77 | 0.63/1.71/3.28 | 0.21/1.45/3.31 | 1.46 | 5/31 | 0/31 |



## Appendix B: model's eye, per region


#### Real median minus synthetic (tine) 5-95% band, by region (cells where >= 25% of the region is outside: median distance outside the band in dB, + = real above p95, - = below p5, [share of cells outside]; in brackets real median - synthetic median; 0 = inside)


C4 all bands (real n=21, synthetic n=336)

| time \ freq | f0/4-f0/1.5 | just under f0 | f0 | f0-2f0 | 2f0 | 2f0-3f0 | 3f0 | 3f0-4f0 | 4f0 | 4.2-6x | 6-7x (overtone) | 7-16x |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| before | 0 (-0) | 0 (+0) | 0 (+0) | 0 (+0) | 0 (-1) | 0 (+0) | 0 (-0) | 0 (-0) | 0 (-1) | 0 (-0) | 0 (-0) | 0 (-0) |
| onset | 0 (+0) | 0 (+1) | 0 (+1) | +4 [33%] (+5) | 0 (+2) | +2 [46%] (+10) | 0 (+3) | +4 [30%] (+6) | +2 [37%] (+6) | 0 (+6) | 0 (+12) | 0 (+4) |
| 0.05-0.3 s | 0 (-0) | 0 (+1) | 0 (+0) | 0 (+1) | 0 (-3) | 0 (-0) | 0 (-3) | 0 (+0) | 0 (+0) | 0 (-0) | 0 (+2) | 0 (-0) |
| 0.3-0.7 s | 0 (-0) | 0 (+0) | 0 (-1) | 0 (-0) | 0 (-3) | 0 (-0) | 0 (-2) | 0 (-0) | 0 (-1) | 0 (-0) | 0 (-1) | 0 (-0) |
| 0.7-1.2 s | 0 (-1) | 0 (-0) | 0 (-4) | 0 (-0) | 0 (-1) | 0 (-0) | 0 (-1) | 0 (-0) | 0 (-1) | 0 (-0) | 0 (-1) | 0 (-0) |

D4 all bands (real n=19, synthetic n=304)

| time \ freq | f0/4-f0/1.5 | just under f0 | f0 | f0-2f0 | 2f0 | 2f0-3f0 | 3f0 | 3f0-4f0 | 4f0 | 4.2-6x | 6-7x (overtone) | 7-16x |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| before | 0 (-0) | 0 (-0) | 0 (+0) | 0 (+0) | 0 (+0) | 0 (-0) | 0 (-0) | 0 (-0) | 0 (-0) | 0 (+0) | 0 (+0) | 0 (+0) |
| onset | 0 (+1) | +2 [35%] (+4) | -0 [26%] (-0) | +3 [44%] (+6) | +3 [48%] (+10) | +5 [55%] (+10) | 0 (+1) | 0 (+6) | +7 [59%] (+11) | +1 [25%] (+8) | 0 (+13) | +3 [28%] (+8) |
| 0.05-0.3 s | 0 (+0) | 0 (+0) | 0 (-1) | 0 (+0) | 0 (+1) | 0 (+1) | 0 (-4) | 0 (+0) | 0 (+2) | 0 (+1) | 0 (+8) | 0 (+1) |
| 0.3-0.7 s | 0 (+0) | 0 (-1) | 0 (-1) | 0 (-0) | 0 (-1) | 0 (-0) | 0 (-2) | 0 (-0) | 0 (+0) | 0 (-0) | 0 (+0) | 0 (+0) |
| 0.7-1.2 s | 0 (+0) | 0 (-1) | 0 (-2) | 0 (-0) | 0 (-1) | 0 (-0) | 0 (-1) | 0 (-0) | 0 (-0) | 0 (-0) | 0 (+0) | 0 (+0) |

E4 all bands (real n=16, synthetic n=256)

| time \ freq | f0/4-f0/1.5 | just under f0 | f0 | f0-2f0 | 2f0 | 2f0-3f0 | 3f0 | 3f0-4f0 | 4f0 | 4.2-6x | 6-7x (overtone) | 7-16x |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| before | 0 (-1) | 0 (+1) | 0 (+1) | 0 (-0) | 0 (+0) | 0 (+0) | 0 (-0) | 0 (-1) | 0 (-1) | 0 (-0) | 0 (+0) | 0 (-0) |
| onset | 0 (-2) | -5 [43%] (-3) | -2 [44%] (-2) | 0 (+1) | 0 (+1) | 0 (+4) | 0 (-3) | 0 (+3) | 0 (+11) | 0 (+10) | 0 (+4) | 0 (+8) |
| 0.05-0.3 s | 0 (-1) | 0 (-0) | 0 (-0) | 0 (+1) | 0 (-4) | 0 (+0) | 0 (-8) | 0 (+1) | 0 (+0) | 0 (+1) | 0 (+7) | 0 (+1) |
| 0.3-0.7 s | 0 (-1) | 0 (-1) | 0 (-0) | 0 (-0) | 0 (-4) | 0 (-0) | 0 (-5) | 0 (+0) | 0 (+0) | 0 (-0) | 0 (-0) | 0 (-0) |
| 0.7-1.2 s | 0 (-1) | 0 (-0) | 0 (+0) | 0 (-0) | 0 (-2) | 0 (+0) | 0 (-2) | 0 (-0) | 0 (+0) | 0 (+0) | 0 (+0) | 0 (+0) |

rest all bands (real n=36, synthetic n=576)

| time \ freq | f0/4-f0/1.5 | just under f0 | f0 | f0-2f0 | 2f0 | 2f0-3f0 | 3f0 | 3f0-4f0 | 4f0 | 4.2-6x | 6-7x (overtone) | 7-16x |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| before | 0 (+0) | 0 (+0) | 0 (+0) | 0 (+1) | 0 (+0) | 0 (+0) | 0 (-0) | 0 (+0) | 0 (+0) | 0 (-0) | 0 (-0) | 0 (+0) |
| onset | 0 (+4) | 0 (+1) | -3 [59%] (-3) | 0 (+5) | 0 (+1) | 0 (+7) | 0 (+2) | +3 [57%] (+12) | +5 [67%] (+16) | +2 [26%] (+7) | 0 (+9) | +3 [31%] (+10) |
| 0.05-0.3 s | 0 (+0) | 0 (+2) | 0 (+0) | 0 (+2) | 0 (-3) | 0 (+1) | 0 (-5) | 0 (+1) | 0 (+2) | 0 (+0) | 0 (+1) | 0 (+1) |
| 0.3-0.7 s | 0 (-0) | 0 (+0) | 0 (-1) | 0 (+0) | 0 (-3) | 0 (+0) | 0 (-3) | 0 (-0) | 0 (+0) | 0 (-0) | 0 (-1) | 0 (+0) |
| 0.7-1.2 s | 0 (-0) | 0 (+0) | 0 (-2) | 0 (+0) | 0 (-1) | 0 (+0) | 0 (-1) | 0 (+0) | 0 (+1) | 0 (+1) | 0 (+1) | 0 (+1) |

C4 soft (real n=9, synthetic n=144)

| time \ freq | f0/4-f0/1.5 | just under f0 | f0 | f0-2f0 | 2f0 | 2f0-3f0 | 3f0 | 3f0-4f0 | 4f0 | 4.2-6x | 6-7x (overtone) | 7-16x |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| before | 0 (+1) | 0 (-0) | 0 (+1) | 0 (-0) | 0 (-2) | 0 (+0) | 0 (+2) | 0 (+0) | 0 (-1) | 0 (+1) | 0 (-0) | 0 (-0) |
| onset | 0 (+1) | 0 (+1) | 0 (+0) | +4 [28%] (+4) | 0 (+1) | 0 (+6) | 0 (+2) | +4 [27%] (+3) | +3 [37%] (+4) | 0 (+3) | 0 (+10) | 0 (+1) |
| 0.05-0.3 s | 0 (+1) | 0 (+1) | 0 (+1) | 0 (+1) | 0 (-2) | 0 (+0) | 0 (-2) | 0 (+0) | 0 (-0) | 0 (+0) | 0 (+1) | 0 (-0) |
| 0.3-0.7 s | 0 (+0) | 0 (+1) | 0 (-1) | 0 (-0) | 0 (-1) | 0 (-0) | 0 (-2) | 0 (+0) | 0 (-0) | 0 (-0) | 0 (+0) | 0 (-0) |
| 0.7-1.2 s | 0 (+0) | 0 (-0) | 0 (-3) | 0 (-0) | 0 (-1) | 0 (-0) | 0 (-1) | 0 (-0) | 0 (-0) | 0 (+0) | 0 (-0) | 0 (-0) |

C4 medium (real n=11, synthetic n=176)

| time \ freq | f0/4-f0/1.5 | just under f0 | f0 | f0-2f0 | 2f0 | 2f0-3f0 | 3f0 | 3f0-4f0 | 4f0 | 4.2-6x | 6-7x (overtone) | 7-16x |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| before | 0 (-1) | 0 (+0) | 0 (-0) | 0 (+0) | 0 (-0) | 0 (+0) | 0 (+0) | 0 (-0) | 0 (-0) | 0 (-0) | 0 (+0) | 0 (-0) |
| onset | 0 (-0) | 0 (+1) | 0 (+0) | +4 [61%] (+6) | 0 (+3) | +8 [76%] (+12) | 0 (+5) | +7 [63%] (+7) | +6 [59%] (+6) | +5 [33%] (+7) | 0 (+12) | 0 (+2) |
| 0.05-0.3 s | 0 (-1) | 0 (+0) | 0 (+0) | 0 (+1) | 0 (-3) | 0 (-0) | 0 (-3) | 0 (-0) | 0 (+0) | 0 (-0) | 0 (+3) | 0 (-0) |
| 0.3-0.7 s | 0 (-0) | 0 (-0) | 0 (-1) | 0 (-0) | 0 (-2) | 0 (-0) | 0 (-3) | 0 (-0) | 0 (-0) | 0 (-0) | 0 (-0) | 0 (-0) |
| 0.7-1.2 s | 0 (-1) | 0 (-0) | 0 (-3) | 0 (-0) | 0 (-1) | 0 (-0) | 0 (-1) | 0 (-0) | 0 (-0) | 0 (-0) | 0 (-0) | 0 (-0) |

D4 soft (real n=7, synthetic n=112)

| time \ freq | f0/4-f0/1.5 | just under f0 | f0 | f0-2f0 | 2f0 | 2f0-3f0 | 3f0 | 3f0-4f0 | 4f0 | 4.2-6x | 6-7x (overtone) | 7-16x |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| before | 0 (-1) | 0 (-1) | 0 (+0) | 0 (-1) | 0 (+1) | 0 (+1) | 0 (-1) | 0 (-0) | 0 (+2) | 0 (+0) | 0 (+0) | 0 (-0) |
| onset | 0 (-1) | 0 (+4) | 0 (+0) | +2 [37%] (+4) | +2 [33%] (+5) | +2 [46%] (+4) | 0 (-0) | 0 (+2) | +12 [56%] (+8) | 0 (+3) | 0 (+9) | +2 [26%] (+2) |
| 0.05-0.3 s | 0 (-0) | 0 (-1) | 0 (-0) | 0 (+0) | 0 (-1) | 0 (-0) | 0 (-2) | 0 (-0) | +3 [35%] (+1) | 0 (+0) | +3 [28%] (+3) | 0 (-0) |
| 0.3-0.7 s | 0 (+0) | 0 (-1) | 0 (-1) | 0 (-0) | 0 (-0) | 0 (-0) | 0 (-1) | 0 (+0) | 0 (+0) | 0 (+0) | 0 (+0) | 0 (-0) |
| 0.7-1.2 s | 0 (+0) | 0 (-1) | 0 (-2) | 0 (-0) | 0 (-0) | 0 (-0) | 0 (-1) | 0 (-0) | 0 (-1) | 0 (+1) | 0 (+0) | 0 (-0) |

D4 medium (real n=10, synthetic n=160)

| time \ freq | f0/4-f0/1.5 | just under f0 | f0 | f0-2f0 | 2f0 | 2f0-3f0 | 3f0 | 3f0-4f0 | 4f0 | 4.2-6x | 6-7x (overtone) | 7-16x |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| before | 0 (-0) | 0 (-0) | 0 (+0) | 0 (+0) | 0 (+0) | 0 (-0) | 0 (+0) | 0 (-0) | 0 (-0) | 0 (-0) | 0 (+0) | 0 (+0) |
| onset | 0 (+1) | +5 [53%] (+5) | -0 [41%] (-0) | +6 [59%] (+7) | +3 [59%] (+12) | +10 [76%] (+12) | 0 (+2) | +5 [60%] (+7) | +11 [74%] (+12) | +7 [41%] (+11) | 0 (+17) | +8 [52%] (+10) |
| 0.05-0.3 s | 0 (+0) | 0 (-0) | 0 (-1) | 0 (+1) | 0 (+4) | 0 (+1) | 0 (-3) | 0 (+0) | +5 [30%] (+2) | 0 (+1) | +4 [36%] (+10) | 0 (+1) |
| 0.3-0.7 s | 0 (+0) | 0 (-1) | 0 (-1) | 0 (+0) | 0 (+0) | 0 (-0) | 0 (-2) | 0 (-0) | 0 (-0) | 0 (-0) | 0 (+0) | 0 (+0) |
| 0.7-1.2 s | 0 (+0) | 0 (-1) | 0 (-2) | 0 (+0) | 0 (-0) | 0 (-0) | 0 (-1) | 0 (-0) | 0 (-0) | 0 (-0) | 0 (+0) | 0 (+0) |

E4 medium (real n=3, synthetic n=48)

| time \ freq | f0/4-f0/1.5 | just under f0 | f0 | f0-2f0 | 2f0 | 2f0-3f0 | 3f0 | 3f0-4f0 | 4f0 | 4.2-6x | 6-7x (overtone) | 7-16x |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| before | 0 (+0) | 0 (+1) | 0 (+3) | 0 (+1) | 0 (+3) | 0 (+1) | 0 (+3) | 0 (+2) | 0 (+1) | 0 (+2) | 0 (+2) | 0 (+2) |
| onset | 0 (+1) | +4 [36%] (+6) | -0 [44%] (+1) | +3 [40%] (+5) | 0 (+6) | +2 [45%] (+5) | 0 (+2) | +6 [60%] (+7) | +16 [78%] (+21) | +11 [48%] (+12) | +4 [56%] (+15) | +11 [49%] (+14) |
| 0.05-0.3 s | 0 (-0) | 0 (+1) | 0 (+0) | 0 (+4) | 0 (+3) | 0 (+1) | 0 (-0) | 0 (+3) | +3 [37%] (+4) | 0 (+3) | 0 (+5) | 0 (+4) |
| 0.3-0.7 s | 0 (-0) | 0 (+1) | 0 (+1) | 0 (+2) | 0 (+2) | 0 (+2) | 0 (+1) | 0 (+1) | 0 (+3) | 0 (+2) | 0 (+3) | 0 (+3) |
| 0.7-1.2 s | 0 (+0) | 0 (+1) | 0 (+2) | 0 (+2) | 0 (+2) | 0 (+2) | 0 (+2) | 0 (+2) | 0 (+2) | 0 (+2) | 0 (+2) | 0 (+2) |

E4 loud (real n=13, synthetic n=208)

| time \ freq | f0/4-f0/1.5 | just under f0 | f0 | f0-2f0 | 2f0 | 2f0-3f0 | 3f0 | 3f0-4f0 | 4f0 | 4.2-6x | 6-7x (overtone) | 7-16x |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| before | 0 (-1) | 0 (+0) | 0 (+1) | 0 (-0) | 0 (-0) | 0 (+0) | 0 (+0) | 0 (-0) | 0 (-1) | 0 (-0) | 0 (+0) | 0 (-0) |
| onset | 0 (-2) | -6 [49%] (-3) | -2 [44%] (-2) | +1 [42%] (+1) | 0 (+2) | 0 (+4) | 0 (-2) | +7 [29%] (+3) | +7 [70%] (+12) | +7 [43%] (+11) | 0 (+7) | +6 [35%] (+8) |
| 0.05-0.3 s | 0 (-1) | 0 (-0) | 0 (-0) | 0 (+1) | 0 (-1) | 0 (+1) | 0 (-7) | 0 (+1) | 0 (+0) | 0 (+2) | 0 (+8) | 0 (+1) |
| 0.3-0.7 s | 0 (-1) | 0 (-1) | 0 (-1) | 0 (-0) | 0 (-3) | 0 (-0) | 0 (-5) | 0 (-0) | 0 (+0) | 0 (-0) | 0 (-0) | 0 (-0) |
| 0.7-1.2 s | 0 (-1) | 0 (-0) | 0 (+0) | 0 (-0) | 0 (-2) | 0 (+0) | 0 (-2) | 0 (-0) | 0 (+0) | 0 (-0) | 0 (+0) | 0 (-0) |

#### Real median minus synthetic (tine-aug) 5-95% band, by region (cells where >= 25% of the region is outside: median distance outside the band in dB, + = real above p95, - = below p5, [share of cells outside]; in brackets real median - synthetic median; 0 = inside)


C4 all bands (real n=21, synthetic n=336)

| time \ freq | f0/4-f0/1.5 | just under f0 | f0 | f0-2f0 | 2f0 | 2f0-3f0 | 3f0 | 3f0-4f0 | 4f0 | 4.2-6x | 6-7x (overtone) | 7-16x |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| before | 0 (-0) | 0 (+0) | 0 (+0) | 0 (-0) | 0 (-1) | 0 (+0) | 0 (-1) | 0 (-0) | 0 (-1) | 0 (-0) | 0 (-0) | 0 (-0) |
| onset | 0 (+0) | 0 (+1) | 0 (+1) | +4 [26%] (+5) | 0 (+2) | +2 [37%] (+9) | 0 (+2) | 0 (+5) | 0 (+6) | 0 (+4) | 0 (+11) | 0 (+2) |
| 0.05-0.3 s | 0 (-1) | 0 (+0) | 0 (+0) | 0 (+0) | 0 (-4) | 0 (-0) | 0 (-5) | 0 (-0) | 0 (-0) | 0 (-1) | 0 (+2) | 0 (-0) |
| 0.3-0.7 s | 0 (-0) | 0 (-0) | 0 (-1) | 0 (-0) | 0 (-3) | 0 (-0) | 0 (-3) | 0 (-0) | 0 (-1) | 0 (-0) | 0 (-1) | 0 (-1) |
| 0.7-1.2 s | 0 (-1) | 0 (-1) | 0 (-4) | 0 (-1) | 0 (-2) | 0 (-0) | 0 (-2) | 0 (-0) | 0 (-1) | 0 (-0) | 0 (-1) | 0 (-1) |

D4 all bands (real n=19, synthetic n=304)

| time \ freq | f0/4-f0/1.5 | just under f0 | f0 | f0-2f0 | 2f0 | 2f0-3f0 | 3f0 | 3f0-4f0 | 4f0 | 4.2-6x | 6-7x (overtone) | 7-16x |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| before | 0 (-0) | 0 (-1) | 0 (+0) | 0 (+0) | 0 (+0) | 0 (-0) | 0 (+0) | 0 (-0) | 0 (-0) | 0 (+0) | 0 (+0) | 0 (+0) |
| onset | 0 (+1) | 0 (+4) | 0 (+0) | +3 [31%] (+6) | 0 (+8) | +4 [52%] (+10) | 0 (+0) | 0 (+5) | +6 [48%] (+10) | 0 (+7) | 0 (+13) | 0 (+7) |
| 0.05-0.3 s | 0 (+0) | 0 (+0) | 0 (-1) | 0 (+0) | 0 (-0) | 0 (+0) | 0 (-4) | 0 (+0) | 0 (+1) | 0 (+1) | 0 (+7) | 0 (+1) |
| 0.3-0.7 s | 0 (+0) | 0 (-1) | 0 (-2) | 0 (-0) | 0 (-2) | 0 (-0) | 0 (-3) | 0 (-0) | 0 (-0) | 0 (-0) | 0 (+0) | 0 (-0) |
| 0.7-1.2 s | 0 (+0) | 0 (-1) | 0 (-2) | 0 (-0) | 0 (-1) | 0 (-0) | 0 (-1) | 0 (-0) | 0 (-0) | 0 (+0) | 0 (+0) | 0 (+0) |

E4 all bands (real n=16, synthetic n=256)

| time \ freq | f0/4-f0/1.5 | just under f0 | f0 | f0-2f0 | 2f0 | 2f0-3f0 | 3f0 | 3f0-4f0 | 4f0 | 4.2-6x | 6-7x (overtone) | 7-16x |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| before | 0 (-1) | 0 (+1) | 0 (+1) | 0 (-0) | 0 (+0) | 0 (+0) | 0 (-0) | 0 (-1) | 0 (-1) | 0 (-0) | 0 (+0) | 0 (-0) |
| onset | 0 (-2) | 0 (-4) | 0 (-1) | 0 (+1) | 0 (+1) | 0 (+3) | 0 (-3) | 0 (+1) | 0 (+9) | 0 (+7) | 0 (+6) | 0 (+7) |
| 0.05-0.3 s | 0 (-2) | 0 (-3) | 0 (-0) | 0 (-1) | 0 (-4) | 0 (-0) | 0 (-9) | 0 (+0) | 0 (-0) | 0 (+0) | 0 (+6) | 0 (+0) |
| 0.3-0.7 s | 0 (-1) | 0 (-1) | 0 (-0) | 0 (-0) | 0 (-4) | 0 (-0) | 0 (-5) | 0 (-0) | 0 (-0) | 0 (-0) | 0 (-0) | 0 (-0) |
| 0.7-1.2 s | 0 (-1) | 0 (-1) | 0 (+0) | 0 (-0) | 0 (-2) | 0 (+0) | 0 (-2) | 0 (-0) | 0 (+0) | 0 (-0) | 0 (+0) | 0 (-0) |

rest all bands (real n=36, synthetic n=576)

| time \ freq | f0/4-f0/1.5 | just under f0 | f0 | f0-2f0 | 2f0 | 2f0-3f0 | 3f0 | 3f0-4f0 | 4f0 | 4.2-6x | 6-7x (overtone) | 7-16x |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| before | 0 (+0) | 0 (+1) | 0 (+1) | 0 (+1) | 0 (+1) | 0 (+0) | 0 (+0) | 0 (+0) | 0 (+1) | 0 (-0) | 0 (-0) | 0 (+0) |
| onset | 0 (+3) | 0 (+2) | 0 (-3) | 0 (+5) | 0 (+0) | 0 (+6) | 0 (+1) | 0 (+10) | +1 [37%] (+12) | 0 (+5) | 0 (+7) | 0 (+7) |
| 0.05-0.3 s | 0 (+0) | 0 (+1) | 0 (+0) | 0 (+1) | 0 (-4) | 0 (+0) | 0 (-6) | 0 (+1) | 0 (+1) | 0 (-1) | 0 (-1) | 0 (-1) |
| 0.3-0.7 s | 0 (-0) | 0 (+0) | 0 (-1) | 0 (+0) | 0 (-3) | 0 (+0) | 0 (-3) | 0 (+0) | 0 (-0) | 0 (-0) | 0 (-2) | 0 (-0) |
| 0.7-1.2 s | 0 (-0) | 0 (+0) | 0 (-2) | 0 (+1) | 0 (-1) | 0 (+1) | 0 (-1) | 0 (+1) | 0 (+1) | 0 (+1) | 0 (+1) | 0 (+1) |

C4 soft (real n=9, synthetic n=144)

| time \ freq | f0/4-f0/1.5 | just under f0 | f0 | f0-2f0 | 2f0 | 2f0-3f0 | 3f0 | 3f0-4f0 | 4f0 | 4.2-6x | 6-7x (overtone) | 7-16x |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| before | 0 (+1) | 0 (-0) | 0 (+1) | 0 (-1) | 0 (-2) | 0 (+0) | 0 (+1) | 0 (-0) | 0 (-1) | 0 (+0) | 0 (-1) | 0 (-0) |
| onset | 0 (+1) | 0 (+1) | 0 (+1) | 0 (+3) | 0 (-0) | 0 (+5) | 0 (+2) | 0 (+2) | +1 [26%] (+3) | 0 (+2) | 0 (+9) | 0 (+0) |
| 0.05-0.3 s | 0 (+0) | 0 (+1) | 0 (+1) | 0 (+0) | 0 (-3) | 0 (+0) | 0 (-3) | 0 (-0) | 0 (-0) | 0 (-0) | 0 (+1) | 0 (-0) |
| 0.3-0.7 s | 0 (-0) | 0 (+1) | 0 (-1) | 0 (-0) | 0 (-2) | 0 (-0) | 0 (-3) | 0 (+0) | 0 (-0) | 0 (-0) | 0 (-0) | 0 (-0) |
| 0.7-1.2 s | 0 (-0) | 0 (-0) | 0 (-4) | 0 (-1) | 0 (-2) | 0 (-0) | 0 (-1) | 0 (-0) | 0 (-0) | 0 (+0) | 0 (-0) | 0 (-0) |

C4 medium (real n=11, synthetic n=176)

| time \ freq | f0/4-f0/1.5 | just under f0 | f0 | f0-2f0 | 2f0 | 2f0-3f0 | 3f0 | 3f0-4f0 | 4f0 | 4.2-6x | 6-7x (overtone) | 7-16x |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| before | 0 (-1) | 0 (+0) | 0 (-0) | 0 (-0) | 0 (-0) | 0 (-0) | 0 (+0) | 0 (-0) | 0 (-0) | 0 (-0) | 0 (-0) | 0 (-0) |
| onset | 0 (-1) | 0 (+1) | 0 (+1) | +4 [49%] (+6) | 0 (+3) | +7 [74%] (+12) | 0 (+4) | +7 [43%] (+6) | +4 [48%] (+6) | 0 (+6) | 0 (+12) | 0 (+2) |
| 0.05-0.3 s | 0 (-1) | 0 (+0) | 0 (+0) | 0 (+1) | 0 (-3) | 0 (-0) | 0 (-3) | 0 (-1) | 0 (-0) | 0 (-0) | 0 (+2) | 0 (-0) |
| 0.3-0.7 s | 0 (-0) | 0 (-0) | 0 (-1) | 0 (-0) | 0 (-3) | 0 (-0) | 0 (-3) | 0 (-1) | 0 (-1) | 0 (-0) | 0 (-1) | 0 (-0) |
| 0.7-1.2 s | 0 (-1) | 0 (-1) | 0 (-3) | 0 (-1) | 0 (-1) | 0 (-0) | 0 (-1) | 0 (-0) | 0 (-0) | 0 (-0) | 0 (-0) | 0 (-0) |

D4 soft (real n=7, synthetic n=112)

| time \ freq | f0/4-f0/1.5 | just under f0 | f0 | f0-2f0 | 2f0 | 2f0-3f0 | 3f0 | 3f0-4f0 | 4f0 | 4.2-6x | 6-7x (overtone) | 7-16x |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| before | 0 (-1) | 0 (-1) | 0 (+0) | 0 (-0) | 0 (+1) | 0 (+1) | 0 (-1) | 0 (-0) | 0 (+2) | 0 (+0) | 0 (+0) | 0 (-0) |
| onset | 0 (-1) | 0 (+3) | 0 (+0) | 0 (+3) | 0 (+4) | +3 [39%] (+5) | 0 (-0) | 0 (+2) | +8 [56%] (+8) | 0 (+3) | 0 (+8) | 0 (+2) |
| 0.05-0.3 s | 0 (+0) | 0 (-1) | 0 (-0) | 0 (+0) | 0 (-2) | 0 (+0) | 0 (-3) | 0 (-0) | 0 (+0) | 0 (+0) | 0 (+3) | 0 (-0) |
| 0.3-0.7 s | 0 (+0) | 0 (-1) | 0 (-1) | 0 (-0) | 0 (-1) | 0 (-0) | 0 (-2) | 0 (+0) | 0 (-0) | 0 (+0) | 0 (+0) | 0 (-0) |
| 0.7-1.2 s | 0 (+0) | 0 (-1) | 0 (-3) | 0 (-0) | 0 (-1) | 0 (-0) | 0 (-1) | 0 (-0) | 0 (-1) | 0 (+1) | 0 (+0) | 0 (+0) |

D4 medium (real n=10, synthetic n=160)

| time \ freq | f0/4-f0/1.5 | just under f0 | f0 | f0-2f0 | 2f0 | 2f0-3f0 | 3f0 | 3f0-4f0 | 4f0 | 4.2-6x | 6-7x (overtone) | 7-16x |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| before | 0 (+0) | 0 (-1) | 0 (+1) | 0 (+0) | 0 (+0) | 0 (-0) | 0 (+0) | 0 (-0) | 0 (-0) | 0 (-0) | 0 (+0) | 0 (+0) |
| onset | 0 (+1) | +4 [48%] (+5) | 0 (-0) | +4 [53%] (+7) | +2 [48%] (+11) | +8 [73%] (+11) | 0 (+2) | +2 [46%] (+6) | +5 [70%] (+11) | 0 (+10) | 0 (+17) | +3 [37%] (+9) |
| 0.05-0.3 s | 0 (+0) | 0 (-0) | 0 (-1) | 0 (+1) | 0 (+3) | 0 (+1) | 0 (-3) | 0 (+0) | 0 (+2) | 0 (+1) | +3 [29%] (+10) | 0 (+1) |
| 0.3-0.7 s | 0 (+0) | 0 (-0) | 0 (-1) | 0 (+0) | 0 (-1) | 0 (-0) | 0 (-2) | 0 (-0) | 0 (-1) | 0 (-0) | 0 (+0) | 0 (+0) |
| 0.7-1.2 s | 0 (+0) | 0 (-1) | 0 (-2) | 0 (+0) | 0 (-0) | 0 (-0) | 0 (-1) | 0 (-0) | 0 (-0) | 0 (-0) | 0 (+0) | 0 (+0) |

E4 medium (real n=3, synthetic n=48)

| time \ freq | f0/4-f0/1.5 | just under f0 | f0 | f0-2f0 | 2f0 | 2f0-3f0 | 3f0 | 3f0-4f0 | 4f0 | 4.2-6x | 6-7x (overtone) | 7-16x |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| before | 0 (+1) | 0 (+1) | 0 (+3) | 0 (+1) | 0 (+2) | 0 (+1) | 0 (+2) | 0 (+2) | 0 (+1) | 0 (+3) | 0 (+3) | 0 (+2) |
| onset | 0 (+1) | +3 [42%] (+5) | 0 (+1) | +2 [34%] (+5) | 0 (+7) | +1 [38%] (+5) | 0 (+1) | +6 [60%] (+7) | +16 [78%] (+20) | +10 [53%] (+11) | +5 [56%] (+15) | +10 [49%] (+13) |
| 0.05-0.3 s | 0 (-0) | 0 (+1) | 0 (+0) | 0 (+4) | 0 (+4) | 0 (+1) | 0 (-0) | 0 (+3) | 0 (+4) | 0 (+3) | 0 (+5) | 0 (+4) |
| 0.3-0.7 s | 0 (-0) | 0 (+1) | 0 (+1) | 0 (+2) | 0 (+2) | 0 (+2) | 0 (+1) | 0 (+1) | 0 (+2) | 0 (+2) | 0 (+2) | 0 (+3) |
| 0.7-1.2 s | 0 (-0) | 0 (+1) | 0 (+2) | 0 (+2) | 0 (+2) | 0 (+2) | 0 (+3) | 0 (+2) | 0 (+2) | 0 (+2) | 0 (+2) | 0 (+2) |

E4 loud (real n=13, synthetic n=208)

| time \ freq | f0/4-f0/1.5 | just under f0 | f0 | f0-2f0 | 2f0 | 2f0-3f0 | 3f0 | 3f0-4f0 | 4f0 | 4.2-6x | 6-7x (overtone) | 7-16x |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| before | 0 (-1) | 0 (+0) | 0 (+2) | 0 (-0) | 0 (-0) | 0 (+0) | 0 (+0) | 0 (-0) | 0 (-1) | 0 (-0) | 0 (+0) | 0 (-0) |
| onset | 0 (-2) | 0 (-4) | 0 (-1) | 0 (+1) | 0 (+2) | 0 (+3) | 0 (-1) | 0 (+2) | 0 (+10) | 0 (+9) | 0 (+7) | 0 (+7) |
| 0.05-0.3 s | 0 (-2) | 0 (-2) | 0 (-0) | 0 (-0) | 0 (-2) | 0 (-0) | 0 (-7) | 0 (+0) | 0 (-0) | 0 (+0) | 0 (+7) | 0 (+0) |
| 0.3-0.7 s | 0 (-1) | 0 (-1) | 0 (-1) | 0 (-0) | 0 (-3) | 0 (-0) | 0 (-4) | 0 (-0) | 0 (+0) | 0 (-1) | 0 (-0) | 0 (-0) |
| 0.7-1.2 s | 0 (-1) | 0 (-1) | 0 (-0) | 0 (-0) | 0 (-2) | 0 (+0) | 0 (-2) | 0 (+0) | 0 (+0) | 0 (-0) | 0 (+0) | 0 (-0) |

## Appendix C: dependence on pluck strength

Spearman rho of each feature (minus its tine's median) with the labeller's snr, C4/D4/E4 pooled; ** = p < 0.01. Synthetic: tine draws, snr of the real partner.

| feature | real rho (n) | p | synthetic tine rho |
|---|---|---|---|
| f0_snr ** | +0.61 (56) | 5.3e-07 | +0.65 |
| f0_over_room_bb ** | +0.63 (56) | 1.8e-07 | +0.68 |
| f0_L100 ** | +0.71 (56) | 7.78e-10 | +0.71 |
| f0_tpeak_wide | +0.16 (56) | 0.253 | -0.35 |
| f0_rise ** | -0.44 (56) | 0.000738 | -0.42 |
| f0_rate | +0.02 (55) | 0.879 | +0.04 |
| rate_vs_law | +0.02 (55) | 0.904 | +0.05 |
| f0_rate_early | +0.11 (55) | 0.428 | +0.03 |
| f0_rate_late | +0.14 (45) | 0.375 | +0.17 |
| f0_rate_ratio | -0.19 (45) | 0.214 | +0.08 |
| f0_beat_std | -0.20 (55) | 0.153 | -0.42 |
| f0_beat_p2p | -0.04 (55) | 0.762 | -0.24 |
| f0_glide_g1 | +0.08 (41) | 0.641 | -0.02 |
| f0_glide_g2 | -0.32 (41) | 0.039 | -0.03 |
| f0_glide_g3 | -0.20 (41) | 0.221 | -0.02 |
| ot_ratio | -0.13 (56) | 0.338 | -0.00 |
| ot_rel_start | -0.06 (56) | 0.677 | -0.06 |
| ot_rel_peak | -0.04 (56) | 0.795 | -0.05 |
| ot_rel_100 | -0.04 (56) | 0.761 | -0.06 |
| ot_lead | -0.01 (56) | 0.954 | +0.21 |
| ot_rate | +0.19 (56) | 0.156 | +0.02 |
| ot_rate_per_khz | +0.20 (56) | 0.141 | +0.05 |
| ot_dur ** | +0.45 (56) | 0.000579 | +0.25 |
| ot_snr ** | +0.39 (56) | 0.00312 | +0.38 |
| ot2_found | +nan (56) | nan | +0.16 |
| ot2_ratio | +0.19 (56) | 0.171 | +0.07 |
| ot2_rel_peak | -0.06 (56) | 0.636 | -0.30 |
| ot2_rate | -0.01 (39) | 0.93 | +0.12 |
| h2_rel100 | -0.15 (23) | 0.491 | -0.15 |
| h2_cents | +0.02 (56) | 0.872 | -0.03 |
| h4_rel100 ** | -0.86 (12) | 0.000332 | -0.43 |
| h2_snr ** | +0.35 (56) | 0.0082 | +0.23 |
| h3_snr | +0.21 (56) | 0.114 | +0.21 |
| thump_bb_snr ** | +0.54 (56) | 1.51e-05 | +0.53 |
| thump_rel_f0 | -0.34 (56) | 0.0114 | -0.49 |
| thump_dur | +0.34 (56) | 0.0111 | +0.36 |
| thump_centroid | +0.18 (56) | 0.179 | +0.37 |
| thump_60_150 | +0.13 (56) | 0.329 | +0.14 |
| thump_150_400 ** | +0.49 (56) | 0.000117 | +0.63 |
| thump_400_1000 ** | +0.35 (56) | 0.0077 | +0.43 |
| thump_1000_2000 ** | +0.38 (56) | 0.0035 | +0.37 |
| thump_2000_4000 | +0.27 (56) | 0.0483 | +0.26 |
| thump_4000_8000 | +0.22 (56) | 0.102 | +0.32 |
| body_60_150 | -0.01 (56) | 0.939 | +0.02 |
| body_150_400 | +0.14 (56) | 0.287 | +0.05 |
| body_400_1000 | +0.20 (56) | 0.145 | +0.04 |
| body_1000_2000 | +0.30 (56) | 0.0241 | +0.16 |
| body_2000_4000 | +0.24 (56) | 0.0784 | +0.07 |
| ring_sus_n | +0.21 (56) | 0.12 | +0.38 |
| ring_tr_n | +0.29 (56) | 0.028 | +0.11 |


## Appendix D: tones ringing along (real, >= 0.15 s, decay measurable)


D4: 1922 Hz = 6.48 f0 (-10 dB at 0.1 s, t3 20 ms, decay x0.7 law), 2216 Hz = 7.48 f0 (-14 dB at 0.1 s, t3 20 ms, decay x0.7 law), 2216 Hz = 7.48 f0 (-12 dB at 0.1 s, t3 20 ms, decay x0.8 law), 2217 Hz = 7.48 f0 (-15 dB at 0.1 s, t3 20 ms, decay x0.9 law)

E4: 2519 Hz = 7.55 f0 (-29 dB at 0.1 s, t3 15 ms, decay x0.8 law), 2851 Hz = 8.54 f0 (-28 dB at 0.1 s, t3 30 ms, decay x0.9 law), 2851 Hz = 8.55 f0 (-27 dB at 0.1 s, t3 10 ms, decay x0.7 law)

rest: 398 Hz = 0.80 f0 (-32 dB at 0.1 s, t3 5 ms, decay x0.9 law), 447 Hz = 0.84 f0 (-29 dB at 0.1 s, t3 10 ms, decay x1.1 law), 447 Hz = 0.37 f0 (-46 dB at 0.1 s, t3 25 ms, decay x1.0 law), 447 Hz = 0.44 f0 (-31 dB at 0.1 s, t3 25 ms, decay x0.8 law), 447 Hz = 0.42 f0 (-23 dB at 0.1 s, t3 20 ms, decay x2.3 law), 500 Hz = 1.26 f0 (-44 dB at 0.1 s, t3 -0 ms, decay x1.3 law), 500 Hz = 0.84 f0 (-43 dB at 0.1 s, t3 5 ms, decay x2.6 law), 500 Hz = 1.26 f0 (-49 dB at 0.1 s, t3 -0 ms, decay x1.2 law), 532 Hz = 1.19 f0 (-40 dB at 0.1 s, t3 5 ms, decay x1.1 law), 532 Hz = 1.19 f0 (-39 dB at 0.1 s, t3 5 ms, decay x1.1 law), 532 Hz = 0.79 f0 (-48 dB at 0.1 s, t3 5 ms, decay x1.3 law), 533 Hz = 0.79 f0 (-42 dB at 0.1 s, t3 15 ms, decay x2.6 law), 597 Hz = 1.19 f0 (-26 dB at 0.1 s, t3 5 ms, decay x1.8 law), 597 Hz = 0.83 f0 (-28 dB at 0.1 s, t3 6 ms, decay x1.3 law), 597 Hz = 0.83 f0 (-27 dB at 0.1 s, t3 5 ms, decay x1.6 law), 671 Hz = 0.84 f0 (-33 dB at 0.1 s, t3 10 ms, decay x1.5 law), 672 Hz = 0.84 f0 (-11 dB at 0.1 s, t3 -15 ms, decay x1.8 law), 672 Hz = 0.67 f0 (-31 dB at 0.1 s, t3 15 ms, decay x2.7 law), 720 Hz = 0.68 f0 (-20 dB at 0.1 s, t3 20 ms, decay x2.0 law), 720 Hz = 0.80 f0 (-13 dB at 0.1 s, t3 20 ms, decay x1.8 law), 720 Hz = 0.80 f0 (-23 dB at 0.1 s, t3 15 ms, decay x1.9 law), 720 Hz = 1.21 f0 (-37 dB at 0.1 s, t3 5 ms, decay x1.9 law), 720 Hz = 0.80 f0 (-19 dB at 0.1 s, t3 15 ms, decay x2.0 law), 721 Hz = 0.68 f0 (-26 dB at 0.1 s, t3 5 ms, decay x1.4 law), 800 Hz = 0.80 f0 (-28 dB at 0.1 s, t3 5 ms, decay x1.3 law), 800 Hz = 1.19 f0 (-47 dB at 0.1 s, t3 -0 ms, decay x1.0 law), 900 Hz = 0.84 f0 (-23 dB at 0.1 s, t3 5 ms, decay x1.2 law), 1068 Hz = 0.79 f0 (-27 dB at 0.1 s, t3 10 ms, decay x0.9 law), 1202 Hz = 1.20 f0 (-16 dB at 0.1 s, t3 20 ms, decay x1.7 law), 1202 Hz = 1.20 f0 (-20 dB at 0.1 s, t3 15 ms, decay x1.5 law), 1646 Hz = 3.69 f0 (-33 dB at 0.1 s, t3 25 ms, decay x0.8 law), 1646 Hz = 2.29 f0 (-45 dB at 0.1 s, t3 -0 ms, decay x0.4 law), 1646 Hz = 4.65 f0 (-27 dB at 0.1 s, t3 10 ms, decay x0.8 law), 1804 Hz = 4.54 f0 (-43 dB at 0.1 s, t3 -5 ms, decay x0.5 law)

## Appendix E: training levels


Training (trainex.py, 1000 examples, 10948 notes after the warm-up):
| quantity | training p1 / p5 / p50 / p95 / p99 | real (92) min / p5 / p50 / p95 / max | real under training p1 / p5 |
|---|---|---|---|
| note over what is under it, at its pitch (front-end dB) | 6.9 / 16.1 / 41.3 / 70.4 / 89.6 | 17.5 / 20.3 / 37.3 / 58.7 / 65.7 | 0 / 0 |
| note over the floor alone, at its pitch | 19.5 / 30.8 / 58.6 / 91.4 / 102.5 | 17.5 / 20.3 / 37.3 / 58.7 / 65.7 | 3 / 30 |
| note's value at its pitch (front-end dB) | -29.1 / -17.4 / 13.2 / 41.8 / 48.3 | -15.0 / -12.1 / 0.4 / 19.0 / 24.7 | 0 / 0 |
| example level / clip active level (dBFS) | -64.4 / -62.0 / -36.1 / -12.2 / -10.3 | -71.4 / -69.9 / -62.9 / -46.3 / -39.8 | 32 / 49 |
| floor (white, dBFS) / room before the pluck (full band, dBFS) | -94.8 / -93.8 / -81.4 / -63.2 / -60.6 | -74.9 / -74.8 / -73.5 / -70.9 / -69.2 | 0 / 0 |

note over what is under it, interferer none: n=1533, p5/p50/p95 32.0/57.6/93.2

note over what is under it, interferer speech: n=5366, p5/p50/p95 15.9/40.2/61.9

note over what is under it, interferer other: n=4049, p5/p50/p95 14.2/38.2/61.6

real C4: note over room at its pitch p0/p50/p100 17.5/27.1/39.6

real D4: note over room at its pitch p0/p50/p100 20.1/29.5/43.0

real E4: note over room at its pitch p0/p50/p100 20.5/39.8/47.0

real rest: note over room at its pitch p0/p50/p100 35.4/47.4/65.7

training notes under 345 Hz: n=2002, note over under p5/p50/p95 11.4/37.4/72.1


## v2, intermediate (2026-12-14)

(This section describes an intermediate v2, recentred afterwards; see "v2, final" below.
Its outputs were renamed with the suffix `v2a`: `features_v2a.json`, `patches_v2a.npz`,
`compare_v2a.md`, `labelcheck_v2a.json`, `fig_eyes_*_v2a.png`; `compare_v2.py _v2a`
reproduces its tables.)

The same comparison rerun on the synthesiser v2 (`synth_pluck(..., voice=, soft_db=)`,
`draw_pluck_voice`), drawn as `_pluck_notes` draws it: one voice per invented instrument
(drawn after the decay law), `soft_db` = the pluck's gain U(-12, 0) dB plus, for the 31% of
notes that are a chord's 2nd / 3rd note, U(0, 20) dB (median 7.9 dB); v2's ring-along tones
(-50..-12 dB, 0.5-2.9x the law, 0-25 ms late, rising with the voice). Same 92 real notes,
same seeds (1001...), same matching (f0 level at 0.1 s, room EQ'd to each clip), 1472 `tine`,
1472 `tine-aug`, 552 `string-aug`. v1 numbers are those of the sections above.
Commands: `run.py 16 6 8 v2` (-> `features_v2.json`, `patches_v2.npz`), `compare_v2.py`
(full output: scratchpad `measure/compare_v2.md`), `labelcheck.py 200 v1|v2`,
`analyze.py --synth v2 eyes` for the figures (`fig_eyes_*_v2.png`).

One caveat on how the note is matched: every synthetic note is rescaled to its real note's
level, so `soft_db` no longer moves with the note's level across notes. The thump-to-note
slope (item 2) therefore measures about 1 - (spread of thump_db) here, not the voice's
`thump_slope`; inside one training example the thump falls `thump_slope` dB per dB of note
(drawn 0.3-1.0, median 0.65), which covers the real 0.36-0.55.

### Before / after per item

Raw `tine`, each real note against the pool of its own pitch group. "out" = real notes
outside that pool's 1-99% range.

| item / feature | real median (range) | v1 p1/p50/p99 | v2 p1/p50/p99 | out v1 | out v2 | out v1 aug | out v2 aug |
|---|---|---|---|---|---|---|---|
| 2 thump over room, soft (dB) | 10.0 (3.7..13.8) | 1.0/4.4/8.3 | 1.1/4.4/11.9 | 0/16 | 0/16 | 0/16 | 0/16 |
| 2 thump over room, medium | 15.1 (4.0..22.7) | 2.9/6.9/13.5 | 2.3/6.8/16.8 | 0/26 | 0/26 | 0/26 | 0/26 |
| 2 thump over room, loud | 22.0 (9.0..37.0) | 6.3/18.2/38.2 | 4.8/17.9/39.1 | 1/50 | 1/50 | 0/50 | 0/50 |
| 2 thump - f0 at 30 ms, D4 | 5.8 (-8.8..9.5) | -9.5/-3.1/4.4 | -9.4/-2.7/6.4 | 14/19 | 6/19 | 1/19 | 0/19 |
| 2 thump - f0 at 30 ms, rest | -0.9 (-12.3..21.7) | -9.2/-6.0/-0.4 | -12.5/-6.7/3.9 | 20/36 | 7/36 | 3/36 | 0/36 |
| 2 thump duration, loud (s) | 0.066 (0.002..0.153) | .002/.033/.115 | .002/.037/.150 | 17/50 | 3/50 | 0/50 | 0/50 |
| 2 thump duration, medium (s) | 0.038 (0.002..0.075) | .002/.002/.025 | .002/.002/.034 | 13/26 | 9/26 | 0/26 | 0/26 |
| 2 thump 4-8 kHz, C4 / D4 / E4 (dB) | 8.4 / 18.3 / 23.0 | p99 12.5/14.0/20.6 | p99 17.6/21.8/31.6 | 8/21, 12/19, 11/16 | 7/21, 6/19, 4/16 | 2, 2, 0 | 0, 0, 0 |
| 2 thump centroid, C4 / E4 (Hz) | 497 / 1008 | p50 210 / 346 | p50 266 / 500 | 1, 1 | 0, 0 | 0 | 0 |
| 2 slope thump vs f0 level (low 3 / rest) | 0.44 / 0.51 | 0.80 / 0.94 | 0.80 / 0.93 (see caveat) | | | | |
| 3 overtone - f0 at 0.1 s, C4 / D4 / E4 | -10.5 / -5.2 / -9.6 | p50 -22 / -20 / -19.5 | p50 -12.9 / -14.6 / -17.5 | 2, 3, 1 | 1, 2, 1 | 0 | 0 |
| 3 overtone audible, rest (s) | 0.140 (0.025..0.330) | .110/.290/.812 | .050/.180/.744 | 12/36 | 2/36 | 2/36 | 0/36 |
| 3 overtone decay per kHz, rest | 60 (42..126) | 9/34/109 | 22/63/168 | 1/32 | 0/32 | 3/32 | 0/32 |
| 3 overtone decay, rest (dB/s) | 286 (128..474) | 62/150/249 | 62/264/823 | 23/32 | 0/32 | 23/32 | 0/32 |
| 4 tones at 7-10x, D4 / E4 (per note) | 0 (0..1) / 0 (0..2) | none | 0..1 / 0..2 | 8/19, 7/16 | 0, 0 | 0 | 0 |
| 4 loudest 7-10x tone - f0 at 0.1 s | -28.4 (-48.7..-12.3) | none | -44.3/-26.8/-15.7 | (no v1 pool) | 6/16 | | 1/16 |
| 4 18x partial peak - f0 peak, low 3 | -16.5 (-36.2..7.0) | -54/-33/-18 | -54/-32/-10 | 34/56 | 16/56 | 1/56 | 0/56 |
| 5 ring-along - f0 at 0.1 s, rest | -27.8 (-48.5..-11.5) | -43/-20/-9 | -40/-20/-9 | 4/25 | 6/25 | 2/25 | 4/25 |
| 5 ring-along decay / law, rest | 1.34 (0.53..2.56) | 0.98/1.79/2.82 | 0.41/1.25/2.86 | 4/25 | 0/25 | 0/25 | 0/25 |
| 6 h2 - f0 at 0.1 s | -32.9 (-56.8..-16.1) | -46/-26/-15 | -57/-29/-15 | 5/51 | 1/51 | 4/51 | 3/51 |
| 6 h3 - f0 at 0.1 s | -38.3 (-50.4..-26.2) | -46/-27/-15 | -54/-29/-16 | 5/19 | 1/19 | 1/19 | 1/19 |
| 6 h2 decay / f0 decay | 2.31 (1.09..4.29) | 0.58/1.38/2.70 | 0.76/2.01/4.13 | 4/18 | 2/18 | 5/18 | 0/18 |
| 7 f0 peak time, loud (s) | 0.040 (0.005..0.100) | .010/.015/.015 | .010/.020/.080 | 33/50 | 4/50 | 1/50 | 1/50 |
| 7 f0 10-90% rise, loud (s) | 0.022 (0.010..0.055) | .010/.010/.015 | .010/.015/.035 | 24/50 | 7/50 | 0/50 | 0/50 |
| 7 overtone peak time, low 3 (s) | 0.025 (0.015..0.085) | .010/.015/.020 | .010/.015/.040 | 39/56 | 17/56 | 0/56 | 0/56 |
| 7 overtone peak - f0 peak, low 3 (s) | 0.003 (-0.120..0.040) | -.192/-.005/.005 | -.217/-.015/.010 | 23/56 | 6/56 | 0/56 | 0/56 |

Rows not shown are in `compare_v2.md` (thump - f0 for C4 2 -> 1 / E4 3 -> 2 out of 21 / 16;
overtone audible for C4-E4 0 out with both; overtone decay per kHz low 3: 1/56 both).

What did not move: **the thump's level over the room at a matched note level**, the medians
of soft / medium / loud stay 4.4 / 6.8 / 17.9 dB against real 10.0 / 15.1 / 22.0 (v1 4.4 /
6.9 / 18.2). v2 widened the top of the range (p99 soft 8.3 -> 11.9, medium 13.5 -> 16.8) so
no real note is outside any more, but the real medians still sit at v2's 86th-94th
percentile: `thump_db` (median -14 dB under the fundamental) is centred too low for soft and
medium plucks of this kalimba; the slope only helps within an example. Medium thump
duration: 9 of 26 real notes still last longer than v2's p99 (34 ms against real median 38
ms). Ring-along level: 6/25 outside (v1 4/25), all on the quiet side (real -48..-41 dB at
0.1 s; v2 draws down to -50 dB, but its p1 at 0.1 s is -40 dB; why the quietest drawn
tones do not show up at that level was not looked into, a guess is that they fall under the
feature's 12 dB detection threshold over the room). The 7-10x partials, now present, are a little weak: real median -28.4 against
v2 -26.8, but 6 of 16 real below v2's p1 (-44 dB): the real ones that quiet are partials
that had decayed by 0.1 s (fast), v2's decay by the overtone's law is slower.

### Model's eye, onset row (-0.05..+0.05 s)

Share of (time, bin) cells where the real median lies outside the synthetic 5-95% band:

| group | band | n | v1 tine | v2 tine | v1 tine-aug | v2 tine-aug |
|---|---|---|---|---|---|---|
| C4 | all | 21 | 13% | 5% | 8% | 3% |
| D4 | all | 19 | 26% | 18% | 15% | 9% |
| E4 | all | 16 | 14% (8% below) | 1% | 3% | 0% |
| rest | all | 36 | 23% | 3% | 2% | 0% |
| C4 | medium | 11 | 29% | 15% | 19% | 10% |
| D4 | soft | 7 | 22% | 15% | 12% | 9% |
| D4 | medium | 10 | 44% | 29% | 35% | 15% |
| E4 | medium | 3 | 40% | 32% | 38% | 17% |
| E4 | loud | 13 | 30% (10% below) | 3% | 6% | 2% |

Nearly all of what is left is real above the band (the thump of medium D4 / C4 plucks, as
in the level table). No region opened where real is below v2 (no "overshoot"): of all 5 x
12 time-frequency regions in every group and band, the only ones that crossed 25% with v2
and not with v1 are D4 "just under f0" at the onset (24% -> 25-29%, +1.2..+2.4 dB, real
above) and D4 soft 4f0 at 0.05-0.3 s in tine-aug (24% -> 25%, +4 dB): the same D4 cells
v1 already missed, by a hair more. The share below the band went down everywhere (E4 8% ->
0%, E4 loud 10% -> 1%).

### Far corners and draws at the edge

Real medians under v2's 10th or over its 90th percentile (raw `tine`; with `tine-aug` all
but four are inside 10-90%): D4's f0 peaks early and rises fast (peak time 1st pct, 10-90%
rise 0th: the real D4 median sits at the measurement's floor of 10 ms, which no synthetic
note goes under; v1 the same corner); E4 overtone peak time (100th pct, raw and v1 alike; 84th in aug); the 18x
partial of D4 / E4 (93rd / 90th, v1 100th); E4 h2 decay ratio (93rd); the D4 thump in level,
length, 150-400 Hz, 400-1000 Hz and 4-8 kHz (91st-98th); the after-thump "body" 400 Hz-4 kHz
on most groups (91st-97th, as v1: this is the clips' room response under the note, not the
synthesiser); f0 decay early/late ratio E4 5th, rest 98th, and the f0 glide of D4/E4 (4-8th;
unchanged from v1).

Values v2 produces that this kalimba never shows (raw `tine`; whether they are implausible
for some tine is a judgement, none is impossible): f0 10-90% rise over 0.1 s in 14.2% of
notes (v1 10.3%, real 8 of 92, all soft) and f0 peak after 0.1 s in 5.3% (v1 2.6%, real 2):
both come from quiet notes (median snr 22 against 36), where the measurement times the
noise, and the voices behind them are ordinary (rise_s 10 ms), so it is low level, not a
slow attack; the overtone audible over 0.8 s in 21 notes (1.4%; v1 8, real max 0.52 s),
from voices with `overtone_decay` near 33 dB/s/kHz (the low end, real min 37) and
`overtone_db` near +1; thump over the room above 40 dB in 6 (real max 37); thump lasting
over 0.15 s in 9 (0.6%, max 0.30 s; real max 0.153); overtone decay up to 823 dB/s on the
upper tines (real max 474), from the upper `overtone_decay` draws (150 dB/s/kHz x 2.5-5 kHz
x up to 1.5 noise) and the 800 cap. Nothing produced louder than real at the top: the
overtone at 0.1 s reaches +6.8 (C4) where one real note has +11.7 and one +17.7 (E4), and
the start of the overtone never exceeds +12 dB over f0 (one real note does).

### Labeller sanity (`labelcheck.py`)

200 notes each, the same 200 draws of real notes (level, room) and the same seeds, raw
`tine`, `label_clip` per clip (no decay cue):

| | v1 | v2 |
|---|---|---|
| exactly one certain note at the pitch, no unsure tone | 185 / 200 | 177 / 200 |
| ... of the rest: an unsure tone besides the note | 11 | 20 |
| ... note missing or off ("too weak", "unsteady pitch") | 4 | 1 (+1 not found, +1 extra note) |
| onset error, median / 5-95% (ms) | -4.4 / -4.4..1.4 | -4.4 / -4.4..1.4 |
| abs onset error < 10 ms | 99% | 100% |

v2 costs 8 notes, almost all a ring-along tone the labeller cannot settle without the decay
cue: v2 draws them with decay down to 0.5x the law, which is what makes them hard (on
purpose, see `_pluck_notes`). In training these tones are `ignore`, so the label of the
note is not affected. The note itself is found and timed as well as with v1.

## v2, final (2026-12-14)

The v2 synthesiser after its recentring (in `augment.py`: rise `(1 - exp(-t/tau))^2`;
`overtone_rise_s` log-triangular 2 / 25 / 80 ms; `thump_db` triangular(-32, 6, 12);
`thump_slope` triangular(0.1, 0.4, 1.0), cap +18 dB; thump band centre 150-4000 Hz over a
broad part 0-30 dB under it, flat up to `thump_corner_hz` 300-8000 Hz, then -6 dB/octave;
thump attack 0.5-10 ms). `_pluck_notes`' v2 branch (ring-along, gain, `soft_db`) did not
change, so `synth.py` draws as before. Same 92 real notes, seeds, matching and pools as the
two runs above. Outputs: scratchpad `measure/features_v2.json`, `patches_v2.npz`,
`compare_v2.md` (`compare_v2.py _v2`), `labelcheck_v2.json`. The caveat on the thump slope
from the intermediate section holds here too.

### Before / after: v1, v2 intermediate (v2a), v2 final

Raw `tine` medians (p50) and real notes outside the pool's 1-99% range; `aug` = the same for
`tine-aug`.

| item | real median | p50 v1 / v2a / v2 | out v1 / v2a / v2 | aug out v1 / v2a / v2 |
|---|---|---|---|---|
| thump over room, soft (dB) | 10.0 | 4.4 / 4.4 / 4.7 | 0 / 0 / 0 of 16 | 0 / 0 / 0 |
| thump over room, medium | 15.1 | 6.9 / 6.8 / 8.3 | 0 / 0 / 0 of 26 | 0 / 0 / 0 |
| thump over room, loud | 22.0 | 18.2 / 17.9 / 21.1 | 1 / 1 / 0 of 50 | 0 / 0 / 0 |
| thump - f0 at 30 ms, C4 / D4 / E4 / rest | 0.0 / 5.8 / -6.9 / -0.9 | rest: -6.0 / -6.7 / -3.5 | 39 / 16 / 2 of 92 | 4 / 0 / 1 |
| thump duration, loud (s) | 0.066 | 0.033 / 0.037 / 0.040 | 17 / 3 / 5 of 50 | 0 / 0 / 0 |
| thump duration, medium (s) | 0.038 | 0.002 / 0.002 / 0.008 | 13 / 9 / 8 of 26 | 0 / 0 / 0 |
| thump 4-8 kHz, C4 / D4 / E4 | 8.4 / 18.3 / 23.0 | E4: 5.1 / 9.0 / 18.7 | 31 / 17 / 3 of 56 | 4 / 0 / 0 |
| thump centroid, all groups (Hz) | 461-1008 | C4: 210 / 266 / 335 | 3 / 0 / 0 of 92 | 0 / 0 / 0 |
| overtone at 0.1 s, C4 / D4 / E4 | -10.5 / -5.2 / -9.6 | C4: -22.0 / -12.9 / -13.6 | 6 / 4 / 2 of 56 | 0 / 0 / 0 |
| overtone audible, C4 (s) | 0.230 | 0.163 / 0.265 / 0.260 | 0 / 0 / **1** of 21 | 0 / 0 / 0 |
| overtone audible, rest | 0.140 | 0.290 / 0.180 / 0.165 | 12 / 2 / 2 of 36 | 2 / 0 / 1 |
| overtone decay, rest (dB/s) | 286 | 150 / 264 / 273 | 23 / 0 / 0 of 32 | 23 / 0 / 0 |
| 7-10x partials, level at 0.1 s | -28.4 | none / -26.8 / -27.1 | - / 6 / 5 of 16 | - / 1 / 1 |
| 18x partial, low tines | -16.5 | -33.2 / -31.7 / -27.5 | 34 / 16 / 16 of 56 | 1 / 0 / 0 |
| ring-along level, rest | -27.8 | -20.1 / -20.0 / -21.2 | 4 / 6 / 4 of 25 | 2 / 4 / **5** |
| ring-along decay / law | 1.34 | 1.79 / 1.25 / 1.29 | 4 / 0 / 0 of 25 | 0 / 0 / 0 |
| h2 at 0.1 s / h2 decay ratio | -32.9 / 2.31 | -25.8 / -29.1 / -29.0 | 9 / 3 / 2 of 69 | 9 / 3 / 3 |
| f0 peak time, loud (s) | 0.040 | 0.015 / 0.020 / 0.020 | 33 / 4 / 4 of 50 | 1 / 1 / 1 |
| f0 10-90% rise, loud (s) | 0.022 | 0.010 / 0.015 / 0.015 | 24 / 7 / 4 of 50 | 0 / 0 / 0 |
| overtone peak time, low tines (s) | 0.025 | 0.015 / 0.015 / 0.020 | 39 / 17 / 3 of 56 | 0 / 0 / 0 |
| overtone - f0 peak, low tines (s) | 0.003 | -0.005 / -0.015 / -0.005 | 23 / 6 / 1 of 56 | 0 / 0 / 0 |

### Model's eye, onset row (-0.05..+0.05 s)

Share of cells with the real median outside the synthetic 5-95% band, raw `tine`
(`tine-aug` in brackets):

| group | band | n | v1 | v2a | v2 final |
|---|---|---|---|---|---|
| C4 | all | 21 | 13% (8%) | 5% (3%) | 1% (1%) |
| D4 | all | 19 | 26% (15%) | 18% (9%) | 7% (2%) |
| E4 | all | 16 | 14% (3%) | 1% (0%) | 0% (0%) |
| rest | all | 36 | 23% (2%) | 3% (0%) | 0% (0%) |
| C4 | medium | 11 | 29% (19%) | 15% (10%) | 3% (1%) |
| D4 | soft | 7 | 22% (12%) | 15% (9%) | 6% (3%) |
| D4 | medium | 10 | 44% (35%) | 29% (15%) | 14% (6%) |
| E4 | medium | 3 | 40% (38%) | 32% (17%) | 21% (6%) |
| E4 | loud | 13 | 30% (6%) | 3% (2%) | 2% (2%) |

What is left is real above the band (D4 / E4 medium, +1..+3 dB).

### Where the real thump medians sit in the final v2 (percentile; raw `tine` / `tine-aug`; v1 raw in brackets)

| item | cells |
|---|---|
| over the room, soft / medium / loud | 88 / 76, 86 / 73, 55 / 49 (v1 100, 100, 72) |
| thump - f0 at 30 ms, C4 / D4 / E4 / rest | 47 / 39, 88 / 70, 25 / 22, 64 / 49 (v1 70, 100, 47, 98) |
| duration, medium / loud | 96 / 79, 89 / 60 (v1 100, 98; soft: both at the 2 ms floor) |
| 4-8 kHz, C4 / D4 / E4 / rest | 59 / 61, 86 / 82, 63 / 69, 67 / 64 (v1 98, 100, 100, 80) |
| centroid, C4 / D4 / E4 / rest | 64 / 65, 61 / 56, 73 / 72, 52 / 51 (v1 91, 83, 90, 63) |

Soft and medium plucks are still in the upper part of the v2 range (86th-88th raw), and the
medium thump's length at the 96th: 8 of 26 medium real notes last longer than any but 1% of
v2 thumps (v2 p99 46 ms; real median 38, max 75 ms). Everything else is now central.

### Overshoot

* Model's eye: no time-frequency region has the real median below the v2 5-95% band in 25%
  of its cells. Regions at 10-14% below: only D4 medium, under the fundamental (f0/4-f0/1.5)
  in every time block including the one before the pluck, by 1.0-1.6 dB, and C4 / D4 medium
  at f0 in 0.05-0.3 s (11%, -0.1 dB). The first is in the room before the pluck too, so it
  is the room matching, not the note. The only region newly past 25% is E4 medium at f0 at
  the onset (n = 3; real above, +1.3 dB).
* Features with the real median under v2's 10th percentile: D4 f0 peak time (4th; v1 1st),
  D4 f0 rise (0th, the 10 ms floor of the measurement; v1 the same), E4 f0 early/late decay
  ratio (4th; v1 4th), D4 f0 glide (6th; v1 4th). None is a thump or attack item made worse
  by the recentring; E4 thump - f0 moved from the 41st (v2a) to the 25th, not a corner.
* Edge draws, raw `tine` (1472 notes; real 92 for comparison):

| draw | v2 final | v2a | real |
|---|---|---|---|
| thump over the room > 37 dB | 51 (3.5%), max 57.8 dB | 16 (1.1%), max 45.6 | 1, max 37.0 |
| thump over the room > 40 dB | 25 (1.7%) | 6 (0.4%) | 0 |
| thump lasting > 0.15 s | 3 (0.2%), max 0.34 s | 9 (0.6%), max 0.30 | 1, max 0.153 |
| thump - f0 at 30 ms > 15 dB | 2 (0.1%), max 15.5 | 1, max 16.1 | 2, max 21.7 |
| f0 10-90% rise > 0.1 s | 181 (12.3%), max 0.42 s | 209 (14.2%) | 8 (all soft) |
| f0 peak later than 0.1 s | 59 (4.0%) | 78 (5.3%) | 2 |
| overtone peak later than 85 ms | 5 (0.3%), max 0.26 s | 3 (0.2%) | 0 (max 85 ms) |
| overtone audible > 0.8 s | 21 (1.4%), max 1.03 s | 21 (1.4%) | 0 (max 0.52) |

  The loudest thumps come from voices with `thump_db` near +5 dB (median of all voices now
  -3.4) on notes at real loud levels: the over-the-room tail grew (p99 for loud notes 44 dB
  against real max 37). The slow f0 rises are still quiet notes (the measurement times the
  noise), as in v2a; the slowest overtone peaks come from `overtone_rise_s` near 47 ms with
  the squared rise.

### Labeller sanity (200 notes, same draws and seeds as v1 / v2a)

| | v1 | v2a | v2 final |
|---|---|---|---|
| exactly one certain note at the pitch, nothing unsure | 185 | 177 | 178 |
| ... failures: an unsure tone (ring-along) | 11 | 20 | 17 |
| ... failures: note missing / off | 4 | 3 | 5 (too weak, dies too fast, read as an overtone of 120 Hz, not found, 1 unexplained) |
| labeller onset - true onset, median (ms) | -4.4 | -4.4 | **-1.5** |
| 5-95% / 1-99% (ms) | -4.4..1.4 / -4.4..4.3 | -4.4..1.4 / -7.3..4.3 | **-7.3..4.3 / -16.2..10.4** |
| abs error > 10 ms | 1 | 0 | **10** |

The labeller's timing spreads with the final v2: 10 of 199 notes off by more than 10 ms (up
to 16 ms early), where v1 and v2a had 0-1. The onset is timed from the pluck's high partials
and the final v2's thump can start slowly (attack up to 10 ms) and its overtones rise later.
Training does not use the labeller on synthetic notes (the onset label is the note's sample
0), so this does not change training labels; it means the labeller's -4.4 ms constant offset
on v1 is not a property of every plausible tine, and the real notes' labelled onsets may be
spread the same way.
