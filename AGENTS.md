# AGENTS.md — whistle-house

Instructions for humans and coding agents working in this repo. Keep this file current: if you
change the layout, commands, or a rule below, update it in the same change.

## What this is

Detect whistled (and hummed) tunes from a room microphone (Raspberry Pi 5 + USB mic) and trigger
home automation (Home Assistant events, webhooks). This is v2, a ground-up rebuild of
`~/projects/whistled-tune-detection` (v1). The only thing carried over from v1 is the
STFT → mel → dB transform. v1's main failure was **talking triggered the lights**. v2's goal is a
lightweight **learned detector** for whistles and hums that rejects speech and noise, trained
on data from this mic with noise mixed in synthetically.

## Architecture

```
audio ─▶ Transform ─▶ [Filter, Filter, …] ─▶ WhistleDetector ─▶ TuneRecognizer ─▶ Outputs
        (FrameBlock)       (FrameBlock)       (WhistleEvents)     (TuneMatches)
```

* Every slot is **swappable**. Implementations are registered classes (`@register`) with a
  pydantic `Config`. A pipeline is a JSON spec naming one implementation per slot (plus a list of
  filters) with params: `data/pipelines/<name>.json`, `whistle_house.pipeline.PipelineSpec`.
* Types between stages are defined in `src/whistle_house/types.py`. They are the contract.
  A `WhistleEvent` is one note with a `kind` (`whistle` or `hum`; for a hum the contour is the
  fundamental). The recognizer matches a tune within one kind and reports it (`TuneMatch.kind`,
  also sent to Home Assistant), so a tune fires whether it is whistled or hummed.
* **An event is not a note.** The tracker ends an event when the pitch jumps, not when the
  sound stops: a slide through several notes is one event, a leap splits one. Recognizers
  that need notes must find them in the contours (`score_align` does; `note_template`
  assumes one event per note and fails on legato). A recognizer also gets the notes still
  sounding (`process(events, now, active)`) and a `flush(now)` at the end of a stream.
* **Notes that ring are the exception** (kind `pluck`: a plucked string, a kalimba tine).
  There an event is a note: one pitch, overlapping the next, several starting together for a
  chord. `score_align` matches such kinds by their starts only (`onset_kinds`, see "Tunes").
  The `learned` detector reports `pluck` events from a checkpoint trained with the class
  (`--add-classes pluck`, see "The `pluck` class"): several pitches per frame, each note
  started by the model's onset output. As of 2026-12-04 no such model has been trained.
* **Streaming only.** Stages receive data incrementally and keep their own state. Offline analysis
  (`Pipeline.analyze`) and training-data generation feed whole signals through the *same*
  streaming code. Invariant: streaming in any chunk size == offline. Tests enforce this, so don't
  break it.
* The `Frontend` (transform + filters) is what a learned detector consumes. Checkpoints record
  the frontend spec they were trained on, and a pipeline using a checkpoint must use that
  frontend.

## Layout

```
AGENTS.md            this file (CLAUDE.md just imports it)
scripts/train-forever.sh  rerun a training command with --resume until it finishes
deploy/whistle-house.service  systemd unit that runs `serve` on the Pi (see "Running the server")
notebook/            lab notebook: one dated markdown file per training run / experiment
                     (machine, command, trade-offs, results); committed. scripts/<date>-<topic>/
                     holds the one-off measurement scripts an entry's numbers came from
reports/             research reports (2026-11-28: turning this into a product, hardware plan);
research_notes/      the sourced notes behind each report, one folder per report
pyproject.toml       python package (uv). extras: ml (torch), wandb (training machine only).
                     dev group: pytest, ruff, librosa
mise.toml            node version for the manager (managed by mise)
src/whistle_house/
  types.py           FrequencyAxis, FrameBlock, WhistleEvent, DetectorOutput, TuneMatch
  pipeline.py        PipelineSpec / Frontend / Pipeline / PipelineStore
  threads.py         one thread per numeric library in `serve` (see "Inference on the Pi") and in
                     every training data / labelling worker (many-core training machines)
  settings.py        .env loading; data dir (WHISTLE_HOUSE_DATA) + external root (WHISTLE_HOUSE_EXTERNAL)
  tunes.py           Tune model (Score = sheet music, or a template fitted from examples),
                     TuneLibrary (data/tunes.json), note-template fitting
  noise_profiles.py  per-bin silence stats for spectral_gate / adaptive_gate
                     (data/noise_profiles/<name>.json); filter_profiles = which a filter uses
  cli.py             `whistle-house` CLI: serve, devices, analyze, import, datasets, train-detector, warmstart
  stages/
    base.py          stage ABCs + registry (register, build_stage, list_stages);
                     Filter.telemetry/telemetry_info: optional live state for the Live page
    transforms/stft.py   StreamingSTFT core + stft_mel (v1 port) + stft_linear + stft_log
                         (60 Hz-4 kHz, 24 bins/octave, n_fft 4096: covers hums and whistles)
    filters/basic.py     identity, noise_floor, frame_median, band_reject
    filters/spectral_gate.py  gate against a measured noise profile (needs a silence recording;
                              `set_profile` = statistics given directly, used by training)
    filters/adaptive_gate.py  several profiles (quiet, fridge, fan...): a Bayes filter tracks
                              which one is on per frame and gates with it (see "Adaptive gate")
    detectors/common.py  ContourTracker (links per-frame pitch candidates into notes),
                         drop_harmonics (which peaks of a frame are overtones),
                         RingingTracker (kind `pluck`: several notes at once, each started
                         by an onset; an onset on a ringing note = plucked again)
    detectors/peak_tracker.py  heuristic baseline (also auto-labels clean whistle pitch)
    detectors/learned.py       WhistleNet-backed detector (torch, lazy import): one tracker per
                               kind the checkpoint detects (whistle, hum, pluck), true
                               streaming; `pluck` = every peak of its pitch map + the
                               model's onset map (`note_threshold`, `needs_onset`);
                               `speech_hold_s`: hums held back while / after speech (needs a
                               checkpoint with a speech output)
    recognizers/score_align.py    tunes written as sheet music: aligns the score to the pitch
                                  curve, free in tempo and (unless the tune asks for its
                                  exact pitch) in key (see "Tunes" below)
    recognizers/onsets.py         the same tunes on notes that ring (plucked, struck): onsets
                                  grouped into chords against the written notes; used by
                                  score_align for its `onset_kinds`
    recognizers/note_template.py  per-note template fitted from examples (one event per note)
  audio/             io.py (load/save/resample), sources.py (MicSource, ReplaySource, ArraySource;
                     MicSource resamples when the device can't run at the pipeline rate),
                     render.py (filtered frames -> audio: the "Processed" playback in the manager)
  data/
    store.py         recordings: data/recordings/<id>.wav + <id>.json (label, tune, segments, split)
    augment.py       mix_at_snr, gain/EQ/reverb/saturate, random_channel + room_reverb (the `room`
                     recipe), synth_background (steady room noise + mains hum / fan tones, the
                     `*-gate` recipes), synth_whistle, synth_hum, synth_pseudo_speech,
                     synth_pluck (one ringing note: a tine or a string),
                     labelled-clip augmentation (splice_notes, warp_clip, reverse/envelope)
    perform.py       simulated performances of a Score (key, tempo, slides, sloppiness) as a
                     pitch curve -> events through the real ContourTracker; for recognizer tests.
                     `perform_plucked` + `stream_events`: the same for notes that ring
                     (overlapping one-pitch events, chords, strumming)
    training.py      collect_sources (+ LabelCache pitch auto-labels), ExampleGenerator (one f0
                     label column per class), MIX_PRESETS / HUM_MIX_PRESETS (what is in an
                     example), AUGMENT_PRESETS (the channel and room it goes through; the
                     `*-gate` ones also gate half of the examples, see "Gated examples"),
                     speech_labels (frame labels for the presence-only `speech` output),
                     POLY_CLASSES (`pluck`): notes that ring, labels with several pitches
                     per frame + onsets + tones to ignore (`poly_labels`, `poly_columns`),
                     examples mixed from single-note clips / synthetic instruments
    pluck_labels.py  note labels for clips of notes that ring (`kalimba`, `pluck`): steady
                     decaying tones grouped into plucks, no tuning goes in; numpy / scipy
                     only, cached per clip (see "Plucked-note labels")
    hum_labels.py    pYIN hum pitch labels (offline, librosa), harmonic-level profile
  external/          external datasets: base.py (download/prepare/manifest framework),
                     datasets.py (mlend_whistles, mlend_hums, musan, esc50, demand)
  ml/                model.py (WhistleNet, causal CNN; HarmonicStack input; ARCHS small/large/harmonic/harmonic_deep/harmonic_long;
                     `aux` = presence-only outputs such as speech, `add_aux` puts one on an old checkpoint;
                     `onsets` = an onset map per class whose notes ring, `add_classes` puts
                     a class on an old checkpoint),
                     train.py (training loop, per-class metrics, status json, resume state;
                     multi-pitch and onset targets for `pluck`),
                     tracking.py (optional Weights & Biases logging),
                     export.py (ONNX export of a checkpoint + OnnxStream, the torch-free
                     runtime behind the learned detector's `onnx` backend),
                     inspect.py + inspect_page.html (layer-by-layer report of a whistle + hum
                     checkpoint on the recordings, see "Model report" below)
                     quant.py (fixed-point simulation: a model with `quant: int8` rounds every
                     tensor, weight and bias as ESP-DL does on an ESP32-P4; checked against
                     Espressif's esp-ppq; see "Fixed-point port")
  outputs/           output types (log, webhook, home_assistant_event) + OutputStore (data/outputs.json)
  server/            app.py (FastAPI /api + /ws/live, serves manager/dist), engine.py (LiveEngine;
                     its watchdog reopens the mic after an error or 10 s without audio)
manager/             Vite + React + TS manager website
  src/api.ts         typed client — mirror of server/app.py routes
  src/pages/         Live, Data, Tunes, Pipelines, Models, Outputs
  src/lib/score.ts   pitch spelling, note values, bar lines, WebAudio playback of a Score
  src/components/    ScoreEditor (sheet-music editor with chords and the exact-pitch switch,
                     VexFlow; lazy-loaded, ~900 kB with its music font), Spectrogram (canvas + SVG overlays), SchemaForm, AnalysisView
                     (spectrograms + Original/Processed playback; pYIN pitch over `hum`
                     clips, note labels over `kalimba` / `pluck` clips), RecordPanel,
                     NoiseProfilePanel (extra controls under a spectral_gate / adaptive_gate
                     filter), AdaptiveGateLive (Live page: which background the room is in) (collapsed
                     to one line by default), NoiseProfiles (Data page: make a profile from a
                     silence recording; list, compare, add to a pipeline, delete profiles)
tests/               pytest: transform parity (v1 + librosa), pipeline, tunes, noise gate, external data,
                     augmentation labels, server API, harmonic model (test_harmonic.py),
                     overtone rejection (test_overtones.py), written tunes against simulated
                     performances (test_score_align.py), plucked performances, chords and
                     exact pitch on onsets (test_onsets.py), plucked-note labeller on
                     synthetic tines (test_pluck_labels.py), the `pluck` class: labels,
                     onset output, targets, chord decoding (test_pluck_training.py),
                     model report (test_inspect.py),
                     ONNX export == torch + thread limit (test_onnx.py),
                     mic watchdog (test_engine_watchdog.py), adaptive_gate (test_adaptive_gate.py),
                     speech output + speech hold (test_speech_head.py),
                     room backgrounds + gated training examples (test_gate_augment.py),
                     fixed-point simulation, activation / width options (test_quant.py;
                     fixtures/esp_ppq_tiny.pt = a small model as esp-ppq quantised it)
.env.example         settings template; copy to .env (gitignored)
data/                runtime data, gitignored (recordings, models, tunes, outputs, pipelines,
                     reports/<model>/ = model reports)
```

## Commands

```bash
uv sync                      # python deps (+ dev group)
uv sync --extra ml           # + torch, for the learned detector / training (+ onnx export)
uv sync --extra onnx         # the Pi: onnxruntime only, runs exported checkpoints without torch
uv run pytest -q             # tests (must pass before committing)
uv run ruff format src tests && uv run ruff check src tests

uv run whistle-house serve                    # live engine + API + built manager on :8000
uv run whistle-house serve --replay some.wav  # no mic: loop a file in real time as the "mic"
uv run whistle-house serve --no-live          # no audio input at all
uv run whistle-house devices
uv run whistle-house analyze clip.wav --pipeline default
uv run whistle-house import *.wav --label speech       # bulk-add to the dataset
uv run whistle-house train-detector --name whistlenet --device auto
uv run whistle-house train-detector --pipeline hum-log --arch harmonic --name humnet  # + hums
uv run whistle-house train-detector ... --augment room   # channel + room simulation: use it for
                                               # any model that must reject speech (see below)
uv run whistle-house train-detector --mix finetune --augment room-mic --keep last --patience 0 \
  --epochs 20 --steps-per-epoch 100 --init-from <pretrain> ...   # the mic fine-tune
uv run whistle-house train-detector ... --augment room-gate   # (fine-tune: room-mic-gate) for
                                               # a model used behind spectral_gate / adaptive_gate
uv run whistle-house train-detector ... --add-classes pluck   # + plucked notes (kalimba,
                                               # pizzicato): chords, an onset output; with
                                               # --init-from the class is added to the checkpoint
uv run whistle-house train-detector ... --onsets all   # an onset output for every class (pluck
                                               # always has one); drawn on the spectrograms
uv run whistle-house train-detector ... --aux speech   # + a speech output (presence only); the
                                               # learned detector's speech_hold_s uses it
uv run whistle-house train-detector ... --activation relu --width 16   # a new model for a
                                               # fixed-point port: no GELU, fewer channels
uv run whistle-house train-detector ... --init-from <float model> --quant int8   # train it as
                                               # an int8 simulation (--epochs 0: only quantise it)
uv run whistle-house train-detector ... --resume   # same command again: continue a crashed run
uv run whistle-house train-detector ... --wandb-project whistle-house   # + Weights & Biases
uv run whistle-house datasets list             # external datasets + status
uv run whistle-house datasets fetch all        # training machine only (refuses on a Pi)
uv run whistle-house warmstart                 # fetch -> pretrain -> fine-tune (see below)
uv run whistle-house noise-profile create room --add   # profile from all 'silence' recordings,
                                               # + add a spectral_gate to the default pipeline
uv run whistle-house hum-labels                # pYIN pitch + harmonic profile of every 'hum' clip
uv run whistle-house pluck-labels [-v]         # notes of every 'kalimba' / 'pluck' clip (-v: also
                                               # what was not taken for a note, and why)
uv run whistle-house inspect-model humnet      # -> data/reports/humnet/index.html (~1 min,
                                               # ~1.7 GB peak; Models page: "Build report")
uv run whistle-house export-onnx humnet        # -> data/models/humnet.onnx, checked against
                                               # torch (or 'all'; Models page: "Export ONNX")

# On a machine synced with extras (`--extra ml`, `--extra onnx`), a bare `uv run` can re-sync the
# venv without them and remove torch (seen on lgn9 and dirk). Use `.venv/bin/whistle-house` /
# `.venv/bin/python` there, or `uv run --extra ml ...`.

# manager (node via mise: `mise install` once; prefix with `mise exec --` if mise isn't activated)
cd manager && npm install
npm run dev      # vite dev server, proxies /api + /ws to :8000 (WHISTLE_HOUSE_API to override)
npm run build    # -> manager/dist, served by `whistle-house serve`
npm run lint
```

### Running the server

**On the Pi (dirk) `serve` is a systemd service**, `whistle-house.service`
(`deploy/whistle-house.service`, installed in `/etc/systemd/system/`, enabled since
2026-11-23). It runs the checkout's `.venv` directly as `aidan` from
`~/projects/whistle-house`, so code changes there take effect on restart; it restarts
on a crash and comes back after dirk's nightly 03:00 reboot. A missing or unplugged mic does
not stop it: the engine's watchdog reopens it (backing off to one try a minute), and the
manager's Live page shows the error meanwhile. Don't run `serve` in tmux on dirk too: one
process owns :8000 and the mic. Checked on 2026-11-23: it starts at boot with the mic open,
and when the mic vanished the engine went to `error` and kept retrying. Reopening after the
mic came back was not seen on the hardware (the test rebooted dirk, see "Mic" below); the unit
test covers it.

```bash
ssh dirk sudo systemctl restart whistle-house   # after pulling / editing backend code
ssh dirk sudo systemctl stop whistle-house      # free the mic, e.g. to run `serve --replay` by hand
ssh dirk journalctl -u whistle-house -f         # its log
ssh dirk 'cd ~/projects/whistle-house/manager && ~/.local/bin/mise exec -- npm run build'
#   after manager changes; no restart needed for that
```

The unit runs `.venv/bin/whistle-house`, not `uv run`, which would re-sync the venv without
the `onnx` extra. After changing dependencies: `uv sync --extra onnx` on dirk, then restart.
If you edit the unit file, copy it to `/etc/systemd/system/`, `systemctl daemon-reload` and
restart.

**Everywhere else (the Mac, the training machine) `serve` runs in tmux**, in one agreed
place, the **`server` window of the tmux session `whistle-house`**, started from the repo
root, so any agent or human can find it, read its log and restart it. Don't start `serve` any
other way (background job, another terminal, a second copy): one process owns :8000 and the
mic. Check for it first; if it's there, reuse it. tmux comes from Homebrew on the Mac (`brew
install tmux`), apt on the Pi.

```bash
tmux has-session -t whistle-house 2>/dev/null || tmux new-session -d -s whistle-house -n server -c "$PWD"
tmux send-keys -t whistle-house:server 'uv run whistle-house serve' Enter     # start (add flags as needed)
tmux capture-pane -p -t whistle-house:server -S -200                          # read its output
tmux send-keys -t whistle-house:server C-c                                    # stop; then send the
                                                                              # start line again to restart
tmux attach -t whistle-house                                                  # watch it yourself
```

Long training runs go in their own window of the same session (e.g. `train`), run under
`scripts/train-forever.sh`, which reruns the command with `--resume` after a crash (see
"Resuming" below).

The window holds a shell and the server is typed into it, so a crash leaves the traceback
readable in the pane. Restart after backend changes; say in your report if you restarted it
with different flags than it had (look at the pane for the last command line).

## Rules

1. **Keep the manager up to date.** The manager is the one place to see and control the system.
   Any new backend capability ships with its API route (`server/app.py`), its wrapper in
   `manager/src/api.ts`, and UI in a page. Run `npm run build && npm run lint` in `manager/`.
   New *stages* and *output types* need no frontend work: the manager renders their forms from
   the pydantic `Config` JSON schema. So give every field a default and a `description`.
2. **Adding a stage implementation:** subclass the base in `stages/base.py`, set `name`, define
   `Config(StageConfig)`, implement `process`/`push` (+ `reset`, + `flush` for detectors),
   decorate with `@register`, and import the module in the slot's `__init__.py`. Add a test
   (streaming == offline at minimum). Filters whose output is "dB above a floor" (0 = floor)
   set `relative_output = True` so Processed playback (`audio/render.py`) maps them correctly.
3. **Don't change the behaviour of an existing registered stage** in ways that change its
   output (trained checkpoints depend on the frontend). Add a new name or a new config field
   whose default keeps the old behaviour. `tests/test_transform.py` pins `stft_mel` to v1.
4. **Training runs on another machine** (clone the repo, copy `data/`). The Pi only runs
   inference and must never store external datasets (`datasets fetch` refuses on a Pi). Don't spend effort making training fast on the Pi. Inference cost on the Pi does
   matter: a pipeline using the `learned` detector should use `chunk_size` ≈ 4096 and
   `backend: onnx` (see "Inference on the Pi").
5. **Data is precious.** `data/` is gitignored and holds hand-collected recordings. Never delete
   or rewrite recordings or `data/` contents without asking. Recording splits are deterministic
   from the id (`split_for`). Don't reshuffle them.
6. **Mic contention on the Pi:** `whistle-house.service` (v2) holds the USB mic. Stop it
   before running anything else live on dirk, or use `--replay`. v1's `whistle-hass.service`
   is disabled (it fires the same Home Assistant events); keep it off while v2 runs.
7. Use mise for toolchains (node). Don't hand-install runtimes.
8. Keep code typed, small, and documented at module level. `ruff` must pass.
9. **Hum pipelines:** the `harmonic` model needs a log-frequency front end (`stft_log`; training
   refuses anything else) and must not sit behind `noise_floor`, which adapts to held notes and
   swallows a steady hum within a second. Use `spectral_gate` (or no filter) instead.

## Tunes (sheet music, `score_align`)

* A tune is written in the manager's Tunes page (`ScoreEditor`): notes and rests with lengths
  in beats, a base tempo, playback. Stored as `Tune.score` (`pitch` = MIDI number or null for
  a rest, `beats`, quarter = 1; `chord` = more pitches sounded with it; `flat` and
  `beats_per_bar` are display only). A pipeline
  matches written tunes only if its recognizer is `score_align` (the Tunes page warns and
  offers to switch the active pipeline); `note_template` only matches fitted templates.
* **Matching is deliberately loose.** Only intervals and relative note lengths count: any key
  (continuous, not snapped to semitones), 0.5x-2x the written tempo, whistled or hummed.
  How it works (module docstring of `score_align.py` has the detail): the recent events of a
  kind are one pitch curve; it is cut into steps of roughly constant pitch, long steps into
  short pieces; dynamic programming assigns each written note a run of pieces; cost per note
  = time-weighted pitch error (flat beyond 2 tolerances, and at least half of a note must be
  on pitch) + error of its onset-to-onset time against the tempo + a loose check of the
  silent share against the written rest. Key candidates come from votes of every
  (piece, note) pair, tempo candidates from the phrase length; both are refitted from the
  best alignment. Score = `exp(-mean cost per note)`.
* **Leniency options** (both off by default, set on the recognizer in the Pipelines page).
  A real hum of a 3-note tune that sounded right scored 0.67 (recording 56484487dcd3 on
  dirk): the voice dipped 1.5 st under the last note for 0.25 s before settling, and notes
  drifted by up to a semitone; 94% of the cost was pitch, timing almost nothing.
  `off_pitch_cost` (default 2) is the most that time off a note's pitch can cost; 0.75
  makes slides, scoops and overshoots cheap (that hum: 0.79). `median_weight` (0-1, default
  0) judges a note by its central pitch (time-weighted median of its pieces) instead of by
  every moment; at 1 scoops and drift inside a note cost nothing (that hum: 0.97, alone or
  with the lower cap). At least half of every note must still be on pitch. The price, in
  simulation at threshold 0.5: random 3-9 note melodies matching one of four 3-note tunes
  went from 1 of 400 to 7 (either option alone) or 10 (both); against the five 4-8 note
  test tunes from 5 to 9 of 400. The median matrix costs ~4 ms per alignment at 96 pieces
  on a Mac; not timed on the Pi.
* **Exact pitch** (`Score.exact_pitch`, the "exact pitch" box in the editor; added
  2026-12-03 for tuned things: a string, a kalimba). The written pitches themselves count,
  octave included, and the tempo stays free. Only keys within `Score.exact_tolerance`
  semitones (default 0.5) of the written pitch are tried, and a match is dropped when the
  key measured from it (the median offset of its on-pitch notes) is outside that: a hard
  limit on the performance as a whole (in simulation a ±0.5 tune matched from -0.4 to +0.4
  and nothing at ±0.7 or an octave away), while each note is still judged around the
  measured key with `pitch_tolerance`. `meta.key` of a match is then how far out of tune the
  instrument is. A one-note tune only makes sense this way (the Tunes page says so); in a
  curve kind it matches a single standing-alone note 0.25x-3x its written length, and two
  quick notes of that pitch read as one.
* **Notes that ring: `onset_kinds`** (default `["pluck"]`; `recognizers/onsets.py`). A
  plucked or struck note is one pitch, rings on under the next, and several can start
  together, so the curve alignment does not apply. For these kinds every event is an onset
  (its start; its pitch = the median of its first 0.25 s, so a note still ringing already
  has its final value), onsets within `chord_window_s` (0.08) of each other are one chord,
  and the last N groups are compared one to one with the N written notes: every written
  pitch of a note must be in its group (pitches sounded beyond them cost `extra_pitch_cost`
  each, default 1: a chord is not its top line, and a single note is not a chord), and the
  times from onset to onset are judged against the beats at a fitted tempo. How long a note
  rings says nothing, so each note is taken to last its written length: the tune fires
  `quiet_after_s` (+ `settle_s`) after the last note's written length if nothing else has
  started, while that note still rings, and the note before the tune (taken to be as long
  as the tune's first note) must have ended `quiet_before_s` before it. **Write a short
  last note for a quick response** (an eighth at 100 bpm: 1.05 s after the pluck). Of
  several tunes that match, the one with the most notes wins. **Chords** (`ScoreNote.chord`;
  Shift+click or Shift+A-G in the editor) are only matched this way: a curve kind skips a
  tune that has one. Simulation only (`perform_plucked`; `tests/test_onsets.py`): all of
  400 mildly sloppy plucked performances (0.15 st pitch error, 10% timing error, any key,
  0.6-1.7x tempo, chords strummed over up to 30 ms) of 4 tunes of 3-4 notes, two of them
  with chords, matched (5th percentile of scores 0.88), and none of 1000 random 3-7 note
  melodies did. Untested on a real detector, because none reports
  `pluck` events yet. Known gaps: a ringing note that the detector drops and picks up again
  would count as a second onset; a chord strummed slower than `chord_window_s` falls apart
  into single notes.
* **A tune must stand alone** (default): quiet before the first note (`quiet_before_s`) and
  after the last (`quiet_after_s`, then `settle_s` for the detector's latency), because short
  tunes are often inside longer ones. So a match fires ~0.75 s after the last note. Set
  either to 0 to drop that side.
* Measured on the real mic clips: event boundaries are almost all pitch jumps (median gap
  between events 0.01 s), 14 of 75 whistle and 9 of 15 hum events hold more than one note, and
  held pitches are not on a semitone grid. That is why nothing is quantised to semitones and
  why a semitone step between two notes cannot be told from a slightly mistuned repeat.
* Simulation (`data/perform.py`, `tests/test_score_align.py`), 5 tunes of 4-8 notes: of 300
  moderately sloppy performances (0.3 st pitch error, 12% timing error, legato, slides,
  scoops) none was missed outright and the 5th percentile of scores was 0.56-0.64, against a
  threshold of 0.5; 1 of 400 random 3-9 note melodies scored above it. A tune with
  few distinct pitches (repeats of one note) is the weakest kind. ~2-9 ms per finished note
  for 3 tunes on a Mac; not yet timed on the Pi or tested on real performances of a written
  tune.
* **Missing notes are not allowed yet.** The place for it is marked in `align`: one more
  move that stays at the same boundary and pays a penalty, with a count of misses in the
  state.
* Repeated notes: a gap (even two frames the tracker bridged) marks a new note; without one
  the repeat costs `slur_penalty` but still matches by timing.

## Data & training strategy

* **Collect on the deployment mic** via the manager's Live page:
  `whistle` (clean, quiet room: becomes positives, with pitch auto-labelled by `peak_tracker`),
  `speech` (lots; the v1 failure mode), `noise`/`music` (TV, kitchen, doors…), `silence`,
  `hum` (clean humming: positives for the `harmonic` model, pitch labelled by pYIN; a
  whistle-only model uses them as hard negatives alongside the external hums),
  `pluck` (plucked strings) and `kalimba` (labels since 2026-12-03, collected for the
  `pluck` class that does not exist yet: training ignores them, like `other`; see Roadmap).
* **Plucked-note labels: `data/pluck_labels.py`** (2026-12-04; how it works is in the
  module docstring, what it was measured on in the roadmap's kalimba paragraph and the
  notebook). The third auto-labeller, for `kalimba` and `pluck` clips: notes as (onset,
  end, Hz), several at once, and **no note table, scale or reference pitch** (the owner's
  requirement). `label_clip` sorts a clip's steady decaying tones into `notes`, `unsure`
  (6-22 dB under its pluck's loudest: a softer second note of a chord or another tine
  ringing along) and `rest` (overtone, harmonics, quieter ringing; each with `why`).
  `label_recordings` takes the recordings of one label as one instrument: with 20 certain
  notes over an octave it fits their usual decay (`c * hz^a` dB/s) and settles the unsure
  tones with it (`apply_decay`); below that they stay unsure. That decay cue is a property
  of one instrument and its limits were set on one kalimba: a second kalimba or a violin
  under the same label would spoil the fit, so give another instrument another label.
  Labels are cached per clip before the cue in `data/cache/labels/pluck-<config>.json`.
  The Data page draws them over a clip (solid green = note, dashed orange = unsure, with
  the rejected tones listed): `GET /api/recordings/<id>/pluck-notes`. The first request
  labels every clip of that label (0.6 s per clip on a Mac; in two worker processes, so
  the live engine's thread is left alone: on dirk 36 s for the 58 kalimba clips with the
  service live and the engine running throughout, 12 ms per request once cached). Nothing trains on these labels
  Known gap: a loud sound over a ringing note cuts it in two (module docstring).
* **The `pluck` class** (`--add-classes pluck`, the "plucked notes" box on the Models page;
  2026-12-04, notebook `2026-12-04-pluck-class.md`). The third class, for notes that ring:
  several pitches per frame and an onset output. The owner's requirements: no reliance on
  an instrument's exact notes, a kalimba never heard before must work, chords on any
  instrument.
  *Labels* (`POLY_CLASSES`, `poly_labels`, `poly_columns` in `data/training.py`): the class's
  own label column holds 1 / 0 / -1 (a note sounds / nothing / only things that are neither)
  and 28 more columns at the end of the label array hold 8 note pitches, a flag per pitch
  on the frame its note starts, and 12 pitches to leave out of the loss. A note counts as
  sounding until it has died away by 15 dB (`pluck_sustain_db`, at least 0.15 s); its tail
  and every tone that rings along are ignored, not called silence. Recipes without the
  class generate what they did before.
  *Examples* (`ExampleGenerator._pluck_notes`): a run of plucks of one instrument, each 1-3
  notes within 30 ms, 0.12-1.5 s apart, 15% of them on a note still ringing (stopped
  first, then plucked: where the onset output learns "again"). Notes come from the mic
  clips with exactly one certain note (`_mic_plucks`; chords and melodies are never
  training material, they are the test), all played at one other speed per example
  (`p_pluck_shift`, +-7 semitones: another instrument, in tune with itself), or from
  `augment.synth_pluck` on an instrument invented per example (5-12 pitches on no grid,
  its own decay law, tines or strings). `PLUCK_MIX` splits the class's share between the
  two: `pretrain` is all synthetic, `mic` 60% mic, `finetune` 35%. A pluck example holds no
  whistle or hum (one class per example, as before). No external plucked notes yet.
  *Model* (`ml/model.py`): `WhistleNetConfig.onsets` = classes with an onset map, stacked
  after the pitch maps (salience is (B, T, K + O, F); same 1x1 convolution, so ONNX export
  and the fixed-point simulation see one more channel). `add_classes` puts the class on a
  checkpoint without changing its other outputs.
  *Training* (`ml/train.py`): pitch target = a bump per sounding note, judged in frames
  where a note sounds and away from ignored pitches; onset target = a bump at the pitch in
  the frame a note starts (half of one either side), judged in every frame (summed over
  the bins, `onset_pos_weight` 3) except where an ignored tone begins. Metrics:
  `pluck_precision` / `_recall` / `_f1` count pitch peaks per frame against the notes
  (the F1 is part of the mean that picks a checkpoint), `pluck_overtone_rate` = false
  peaks on an overtone or harmonic of a note, `pluck_onset_*` the note starts.
  *Detector* (`learned`, `common.RingingTracker`): for `pluck`, every peak of the pitch
  map over `note_threshold` (0.5) is a candidate; a note starts only where the onset map
  fires (`needs_onset`, `onset_threshold` 0.5), lasts while its pitch is there, and an
  onset at the pitch of a note 5 frames old ends it and starts the next. One event per
  note, as `score_align`'s `onset_kinds` expects; notes still ringing are in `active`.
  *Onset outputs for the other classes* (`--onsets whistle,hum` or `--onsets all`; "onset
  outputs" on the Models page; added to a checkpoint with `--init-from`). `pluck` always has
  one. For a whistle or hum the target is where the tracker would start an event: the sound
  comes in after 3 frames without it, or the pitch jumps by more than 1.5 semitones from one
  frame to the next (`_mono_onsets`; a return after a shorter gap, and a sound already on
  when the window starts, are left out of the loss). Metrics `whistle_onset_f1` etc.,
  outside the mean. The detector does not use these for whistles and hums: it reports every
  onset map's peaks over `onset_threshold` as (time, Hz, probability) in
  `DetectorOutput.onsets` (-> `AnalysisResult.onsets`, `onsets` in `/api/analyze` and in
  the websocket "frames" message), and the Data and Live spectrograms draw them as short
  vertical ticks in a pale shade of the kind's colour, brighter the surer.
  **Status: code and tests only.** No model with the class has been trained to the end. An
  8-epoch start on synthetic notes alone was stopped (it ran on the Mac, which is not
  where training runs): at epoch 7 its val `pluck_f1` was 0.43 and rising, and with the
  thresholds turned down a 3-epoch checkpoint put both notes of a recorded chord of the
  owner's kalimba, which it had never heard, at the right pitch and time. That is one clip,
  not a result. Not tried on a model with the class: `inspect-model`, `--quant int8`, the
  Pi. Next: train on lgn9 (notebook: the commands), score with
  `notebook/scripts/2026-12-04-pluck-class/eval_recordings.py`.
* **Hums (first 6 clips, MacBook mic, one low voice):** f0 82-190 Hz. The fundamental is the
  strongest harmonic in most frames, h2 is 1-9 dB below, h3 -10…-16 dB, h4+ ≤ -25 dB; 75-90%
  of the energy is below 300 Hz, so `stft_mel`'s default range drops what carries the pitch
  (use `stft_log`). Pitch labels come from pYIN (`data/hum_labels.py`: 96-100% of frames
  voiced, cached in `data/cache/labels/hum-*.npz`), not `peak_tracker`. The manager overlays
  them (dashed green) on `hum` recordings. Re-check on the Pi's USB mic, which may roll off
  the fundamental. The speech clips (same voice) have nearly the same per-frame harmonic
  profile as the hums (h2 -11...-16, h3 -12...-16, h4 -19...-26 dB): what separates them is how the comb moves
  over time, which is why the hum model has a longer time receptive field.
* **Hum training data** (only when `hum` is one of the model's classes, i.e. `--arch harmonic`
  or `--classes whistle,hum`): mic `hum` clips and external `hum` clips (MLEnd hums, 4804
  clips / 21.6 h; pYIN takes ~37 core-minutes once, cached in `<external>/labels/*-hum-*.npz`)
  are positives; `synth_hum` fills gaps (source-filter harmonic stack, sometimes high-passed
  like a small mic; the label stays the fundamental). `HUM_MIX_PRESETS` splits each mix
  between whistle, hum and nothing. Hum clips are then never used as interferers. Mic hum
  clips get the same training-only augmentation as mic whistles.
  Clips recorded for a tune (its page, or "Collect data" on the Live page with a tune
  picked) are `whistle` or `hum` clips with a `tune_id` (try-outs of a written tune, or
  examples for a fitted template). The two labels are treated alike there.
* **Mic self-noise: `spectral_gate`.** The USB mic is noisy (steady hiss, ~-35 dBFS). Record
  20-30 s of `silence`, measure a noise profile (manager: the panel under a `spectral_gate`
  filter; CLI: `noise-profile create`), and the gate keeps only bins > `n_std` noise std-devs
  above the noise mean. On the real mic it removed every false event on held-out silence
  (`noise_floor`: 30 in 28 s) and, unlike `noise_floor`, does not swallow long held notes.
  Profiles are measured at the filter's position (upstream chain is fingerprinted; a mismatch
  refuses to build) and are immutable: make a new one when the mic, gain or room changes.
* **Several backgrounds: `adaptive_gate`.** A room has more than one steady background
  (quiet, fridge running, bathroom fan with the door open / closed). `adaptive_gate` holds one
  profile per background (`profiles`, all measured at its position: record a `silence` take of
  each, with notes saying which, and measure one profile per background in the panel under the
  filter) and runs a discrete Bayes filter (HMM forward pass) over (profile, foreground) per
  frame: profiles switch rarely (`dwell_s` 20), foreground comes and goes (`fg_onset_s` 0.5,
  `fg_release_s` 0.7); a background frame is scored per bin as the profile's Gaussian plus a
  `rise_prob` 0.05 chance of the bin being raised by 0..`rise_db` 40 dB; a foreground frame has
  a flat `-log(fg_width_db)` (20) for every profile, so speech or a whistle holds the belief over
  profiles instead of moving it; the per-bin mean log-likelihood counts as
  `evidence_fraction` (0.25) x n_bins independent bins for "is this frame background at all"
  and `profile_evidence_fraction` (0.003) x n_bins for "which profile" (see below). The gate is `spectral_gate`'s with the
  posterior mixture of the profiles as the noise (moment-matched mean/std in dB; it smooths
  `x`, not `x - mu`); with one profile it equals `spectral_gate` (tested). The Live page shows
  the per-frame posterior, the foreground probability and the noise in use (`Filter.telemetry`
  -> `StepResult.filter_state` -> `filter_state` in the websocket "frames" message). On the 5
  real Fifine silence takes (quiet, fridge, fan door open / closed / two doors closed;
  profiles from the first half of each take, scored on the second half, after the first 2 s)
  the right profile won on 96-100% of frames, clean and with synthetic speech, whistle, hum or
  white-noise bursts on top (mean 99.1%). Caveats: the foreground was synthetic, train and test
  halves came from the same take, not yet timed on the Pi (on a Mac the front end with it costs
  ~0.07 ms per frame), and no model has been trained behind it (checkpoints trained ungated or
  behind `spectral_gate` will see different input). A narrow whistle only raises a few bins, so
  it mostly scores as background plus raised bins (foreground stays low), which also keeps the
  belief where it was.
  **Do not raise `profile_evidence_fraction` to make it "more decisive".** The first version
  used 0.25 for both questions and flickered: on 90 s from the live mic the top profile
  changed 456 times (median run 0.1 s), because frames overlap 8x and the room never matches
  a profile exactly. At 0.003: 2 changes on the same 90 s, half-take accuracy 100%, a switch
  settles in 0.2-0.6 s (up to ~1.2 s under speech). **Cross-take check** (second silence and
  fridge takes, 2026-11-23): the two fridge takes agree (0.09 sd per bin) and a fridge profile
  from one take is right on 100% of the other, 0 flips. The two silence takes do not: the
  first ("Actually pretty silent", profile `fifine`) has 8.5 dB more below 140 Hz than the
  second, more than the fridge adds there, so it is a different background (quiet + some low
  rumble) and the second take scored against the first's profiles is called "fridge" 60-80%
  of the time. With the second take as its own profile, quiet > fridge > quiet > fridge (15 s
  each, fridge profile from the other take) gave exactly 3 switches, clean and under
  synthetic speech. Lesson: every background the room can be in needs a profile, backgrounds
  combine (rumble x fridge x fan), and a "foreground" bar that stays up in a quiet room means
  no profile fits. `hold_during_foreground` (default on) applies the profile transition only
  to the background part of the belief, so the belief does not move while a sound is on top
  (live capture: belief moved 1.44 per second during foreground in the first version, 0.014
  now); off, it leaks towards uniform at 1/`dwell_s` per second of talking.
* **Noise robustness is synthetic.** `data/training.py` mixes clean whistles with interferers at
  random SNR (−3…25 dB), plus random gain, EQ and reverb. Interferers come from negative
  recordings on this mic, files in `data/noise/**`, and `synth_pseudo_speech` (harmonic stacks
  with moving formants, the spectral shape that fooled v1).
* **Channel and room: `--augment room`** (`AUGMENT_PRESETS`, laid over any mix; notebook
  2026-11-23). The first recipe (`v1`, still the default so old runs can be repeated) let a
  model read the class off things that are not the sound: reverb was only ever applied to
  the whistle / hum, a lone interferer was 0-30 dB quieter than an example with a positive,
  and each class had the spectral balance of its dataset's microphones. Every `v1` model
  (`harmonic`, `_deep`, `_long`) learned to tell a hum from speech mostly by how much energy
  sits above the fundamental. On the Fifine in the owner's room, 280 Hz-3 kHz arrives 13-18 dB
  weaker relative to the voice's fundamental than on the Mac mic, so his speech there has the
  harmonic roll-off of a training hum (h2 -9, h3 -14, h4 -25 dB; MLEnd hums -8, -15, -23) and
  10-22% of its frames were called hum (MUSAN speech: 0.3-0.5%). Applying that response to
  his Mac-mic speech took it from 0.07% to 36%; removing it from the Fifine speech, 10% to 0%.
  `room` makes those cues useless: a random smooth frequency response per source and on the
  mix (`random_channel`: tilt, shelves up to 20 dB, bumps), the same `room_reverb` (near to
  far) on positives and interferers, a second interferer under the first, one loudness range
  for every example, and twice the speech among the interferers. `room-mic` is `room` with
  the deployment mic's negatives drawn 3x as often (for the fine-tune). `channel` is the ablation
  with only the per-source response (unstable from checkpoint to checkpoint and it costs hum
  recall: use `room`). Validation sets use the same augment, so val numbers of `v1` and `room`
  runs are not comparable: compare on recordings. Result, same arch and settings, no Fifine
  clip seen in training: his Fifine speech called hum 21.6% -> 0.9% of frames, flat from
  -12 to +24 dB of gain (v1: 6% -> 34%), with more of his hums (90% -> 94% of voiced frames)
  and whistles (53% -> 73% of frames) found, and MUSAN speech 0.33% -> 0.16%.
* **Gated examples: `--augment room-gate` / `room-mic-gate`** (notebook
  `2026-11-24-gated-examples.md`). For a model whose pipeline has a `spectral_gate` or
  `adaptive_gate` (a steady 120 Hz mains hum on the Fifine was drawn as a hum note by
  `humnet-long-room2`; the gate removes it). `room` / `room-mic` plus: a steady room
  background under 60% of the examples (`p_background`: a mic `silence` take half the time
  when there are any, else `augment.synth_background` = coloured noise + steady tones, many
  on the mains), and half of all examples passed through `SpectralGate` with a profile
  measured on the 3 s of floor noise + background before the example (`p_gate`; the profile
  is off by a random gain, 15% of the time measured with the background 6-20 dB quieter so
  some leaks, and `n_std` is drawn from 1.5-3). **Train on the pipeline without filters**
  (the generator refuses a front end with filters when `p_gate` > 0); the gate goes in the
  pipeline that uses the model, and the same model also works ungated. Old recipes are
  bit-identical. A gated epoch costs about a third more data-loading time. First models
  (gated examples in the mic fine-tune only, `humnet-long-gate-ft`; `-nohum` = without the
  clips that have the hum): behind the six-profile `adaptive_gate` they keep 57% of the
  Fifine whistle frames, the same as ungated, where models trained without gated frames
  drop to 38-47%; hums 91-94% of voiced frames either way; speech called hum 0.5-0.6% of
  frames behind the gate (others 0.7%), none with a 1 s speech hold. The gate takes the
  120 Hz hum out for every model, even without a profile of it. Ungated, the model that
  never saw the hum clips calls 2.3% of their frames a hum (`humnet-long-room2-sp`: 92%),
  and any model fine-tuned with those clips as negatives ignores it: a `silence` take of a
  new steady noise is both a gate profile (works at once) and a negative for the next
  fine-tune. Gated examples from the start (`humnet-long-gate-pretrain` ->
  `humnet-long-gate`, 131 min instead of 31) gave no clear gain: slightly more whistle
  frames behind the gate (60% against 57%), but a less sure speech output on the owner's
  speech (78% of frames against 88%, so a 1 s hold leaves one hum event in 6.5 min where
  `-ft` leaves none) and twice the whistle events on MUSAN noise. `humnet-long-gate-ft` is
  the one to try. That pretrain, which never heard the Fifine or the hum, calls 0% of the
  hum clips' frames a hum without a gate: steady backgrounds from the start make a model
  ignore such a tone. `humnet-long-gate-ft` behind the gate (the owner's seven profiles,
  1 s speech hold) is dirk's active pipeline since 2026-11-24 08:07; cost in "Inference on
  the Pi". Checked there on recordings only, not yet in a conversation or with the hum on.
* **Speech output: `--aux speech`** (notebook `2026-11-23-speech-head.md`). A presence-only
  head ("is someone talking in this frame?", no pitch) next to the whistle / hum ones, so the
  detector can hold hums back around speech (`speech_hold_s`, see "Inference on the Pi")
  instead of having to call every hum-like syllable correctly on its own. Labels come from
  the speech interferers (`speech_labels` in `data/training.py`): mic `speech` clips and
  external `speech` entries are followed through reverb, channel and mixing; frames within
  30 dB of the speech's loud parts are 1 (gaps under 0.3 s filled) when the speech is no more
  than 10 dB under the rest of the mix, -1 = left out of the loss when 10-20 dB under or when
  the interferer is synthetic pseudo-speech, else 0. The label means "speech is going on"
  (96% of a speech example), not word timing. The head is one linear layer on the features
  the presence head reads (`WhistleNetConfig.aux`; its outputs are extra presence columns
  after the classes); `--aux speech --init-from <checkpoint without one>` adds it
  (`add_aux`). Metrics: `speech_f1`, `speech_recall`, `speech_false_positive_rate`, outside
  the mean F1 that picks a checkpoint. Recipes without `--aux` generate exactly the examples
  they did before. To add another presence-only output: a name in `AUX_CLASSES`, its label
  column in `ExampleGenerator.example`.
* **External datasets** (`external/`, see the workflow below) give a warm start: MLEnd whistles
  (positives), MLEnd hums (hard negatives), MUSAN speech/music/noise, ESC-50, DEMAND. Any other
  audio dropped into `data/noise/` is used as extra interferers. Synthetic whistles fill gaps.
* **Auto-labelling** uses stricter `peak_tracker` params than live detection
  (`GeneratorConfig.labeler_params`), and external whistle clips with <20% labelled frames are
  dropped. Labels are cached per front-end in `data/cache/labels/` and `<external>/labels/`
  (the cache key includes the labeller params, so changing them relabels).
* **Overtones are not notes.** `peak_tracker` turns every prominent peak into a contour, so a
  whistle with visible harmonics also gave a contour at 2x/3x its pitch: 44 of 151 events on
  the mic whistle clips with live params. Its `reject_harmonics` option drops a peak when a
  peak at least as loud sits at 1/2...1/5 of its frequency (0 of 103 with it on). It is off
  by default (existing pipelines keep their behaviour; tick it in the Pipelines page) and on
  for labelling. Whistle labels were only lightly affected (2-3% of labelled time on real
  clips, 22-31% on synthetic whistles with strong overtones, none with the check), and where
  label events overlap the more confident one now wins. pYIN was tried as the whistle
  labeller instead and is not better: it agrees with the checked labels except in glides and
  in ~1% of MLEnd frames where it drops an octave below a tone that is 20 dB louder.
  Training also makes harmonic-rich positives whose label stays the fundamental:
  `synth_whistle(overtones=True)` (`p_whistle_overtones`) and `saturate` (soft clipping, as an
  overdriven mic does; `p_saturate`). `overtone_rate` in the training metrics is the share of
  detected frames whose pitch is the 2nd-4th harmonic of the label (drive it to 0).
* **Mix presets** (`MIX_PRESETS`): `mic` (mic + synthetic), `pretrain` (external +
  synthetic), `finetune` (mostly external + 15% mic whistles, use with `--init-from`).
* **There will never be many mic clips, so fine-tuning leans on generalisation** and is
  watched for overfitting rather than trusted. Validation runs once per epoch, so fine-tunes
  use short epochs (warmstart: 50 steps) with `--patience`. Per validation, `ml/train.py`
  records: `f1` etc. on the val splits (speaker-disjoint external + held-out mic + synthetic;
  this picks the checkpoint), `mic_train_*` (fresh augmentations of the mic clips being
  trained on), `mic_val_*` (held-out mic clips, if any) and `overfit_gap` = `mic_train_f1` −
  `f1`. Overfitting = `mic_train_f1` still rising while `f1` stalls or falls. A fine-tune
  first validates its init checkpoint as epoch 0 and keeps it unless something beats it on
  val, so the result is never worse on val than the pretrained model. The manager's Models
  page plots these curves. Until some mic whistle clips land in the `val` split (~1 in 10 do,
  by id), val cannot show whether fine-tuning helps *on this mic*, only that it did no harm.
* **Mic-clip augmentation (training only).** In the `finetune` mix, mic whistle clips are
  varied before the usual mixing (`GeneratorConfig.p_mic_*`, primitives in `data/augment.py`):
  `splice_notes` (re-order the take's notes into a new melody; needs gaps between notes),
  `warp_clip` (speed change = pitch + tempo together, ±4 semitones, kept on the frequency
  axis, with slow drift), `reverse_clip`, `envelope_clip` (loudness drift). Each returns
  matching f0 labels. `GeneratorConfig.eval_config()` switches them off and every validation
  set uses it: validation must look like real whistling. Add new ones the same way (a
  function returning `(audio, f0)`, a `p_mic_*` field defaulting to 0, zeroed in
  `eval_config`, a label-follows-audio test in `tests/test_augment.py`).
* The `mic` interferer weight is scaled down when there are fewer than
  `mic_full_weight_clips` (10) mic negative clips, so one silence take doesn't crowd out speech.
* Model: `WhistleNet`, a small causal dilated CNN (about 7k params) over frontend frames. For
  each class it detects (`whistle`; `hum` too for the `harmonic` arch) it outputs per-frame
  presence and a pitch-salience map. It is causal, so streaming == offline, and the `learned`
  detector streams it properly: `forward_stream` keeps each layer's last few input frames, so
  a frame is computed once however long the receptive field is. Metrics written per epoch to
  `data/models/<name>.json`, notably `false_positive_rate` (the speech-rejection number to
  drive down). Multi-class models also write `<class>_<metric>`; the plain names are then the
  mean over classes (that mean F1 picks the checkpoint).
* **Harmonic input (`harmonic` arch, whistles + hums).** A hum's harmonics are equally spaced
  in Hz, but the spacing is the pitch, so no fixed kernel fits every note; on a log axis the
  pattern is the same at every pitch but unevenly spaced (+24, +38.04, +48, +55.7 bins), out
  of reach of small kernels. `HarmonicStack` (first layer, no parameters) gives each pitch
  candidate its own linear frequency axis in units of that pitch: input channel `j` at bin `b`
  is the spectrum at `HARMONIC_GRID[j] * f_b` (a constant bin shift on the log axis). The grid
  is 1/3, 1/2, then 1, 1.5, 2, ... 8. At the true pitch the integer channels hold the
  harmonics and the half-integer ones the gaps (on the mic hums 35-50 dB below the
  fundamental, and still ~10 dB below their neighbours at h7-h8 where those rise above the noise);
  at 2 f0 / 3 f0 the sub-harmonic channels are filled; at f0/2 only even channels are. A
  whistle is channel 1 alone. So every bin sees the whole comb (f/3 to 8f) through a plain
  3x3 convolution, and `freq_context` (each block pools its features over all bins and feeds
  that back) covers the rest of the axis. ~31k params, 0.73 s time receptive field, 12 frames
  (140 ms) of lookahead. `tests/test_harmonic.py` pins the alignment on the real front end.
* **Model sizes** (`ml/model.ARCHS`, `--arch`, the "model" select on the Models page): `small`
  is the whistle-only Pi model above; `harmonic` is the whistle + hum model (cheap enough for
  the Pi: about the cost per chunk that `small` had before streaming was made incremental).
  `harmonic_deep` is `harmonic` with its block stack twice over (10 blocks, ~63k params,
  1.45 s time receptive field, same lookahead), about twice the cost per frame; not yet timed
  on the Pi. `harmonic_long` (12 blocks, dilations up to 32 twice, ~76k params) reaches
  further in time both ways: 2.94 s receptive field, of which 32 frames (0.37 s) are
  lookahead. Untrained so far. Its events arrive 0.37 s late, so a pipeline using it needs
  `score_align`'s `settle_s` at 0.5 (default 0.25 covers only the older archs). Training
  examples start from silence, so a model only learns its whole context from frames further
  in than its receptive field: `ml/train.py` makes the windows at least 1.5x the receptive
  field (4.5 s for `harmonic_long`, 3 s as before for every other arch; `window_s` in the
  status file). Its val numbers are therefore on 4.5 s windows and not strictly comparable
  with the 3 s ones of the other archs: compare on the recordings (`inspect-model`). Expect
  about 1.8x the memory per batch of `harmonic_deep`. `large` (about 190k params, frequency dilation, 16 frames of
  lookahead) is a reference model that shows how well detection can be done with this data;
  it is not meant to be cheap on the Pi. A lookahead model is delayed, not non-causal: the
  `learned` detector reports its events and scores `lookahead` frames late and pads the future
  on flush, so streaming == offline still holds. Train `large` with `--batch-size 16` on a
  16 GB Mac (32 runs out of GPU memory and swaps). Fine-tuning keeps the checkpoint's
  architecture.

## Training-machine workflow (warm start)

`--external all` / `warmstart` stop with an error when no prepared dataset is found under
`WHISTLE_HOUSE_EXTERNAL` (an unplugged dataset disk used to turn "all" into "none" and start a
synthetic-only pretrain).

**Resuming.** After every validation `ml/train.py` writes the whole training state (model,
optimiser, LR schedule, epoch, best F1, patience count, history) atomically to
`data/models/<name>.resume.ckpt`; the best model `<name>.pt` is also written atomically. Rerun
the same command with `--resume` and it continues at the next epoch (it refuses if settings
other than device / workers / patience / wandb changed; `warmstart --resume` skips a stage
that already finished). A run started without `--resume` deletes the old state. The manager's
Models page has a Resume button for interrupted runs. `scripts/train-forever.sh <cmd...>`
reruns a command with `--resume` until it exits cleanly (max `MAX_TRIES`, default 20), and on
macOS holds `caffeinate` so the Mac doesn't idle-sleep. Closing a MacBook's lid still sleeps it:
training pauses, and the DataLoader usually dies on wake ("Shared memory manager connection has
timed out"); the retry resumes it, losing the epoch in progress.

**Weights & Biases** (optional): `uv sync --extra ml --extra wandb`, `uv run wandb login`
once, then `--wandb-project <project>` (or `WHISTLE_HOUSE_WANDB_PROJECT` in `.env`). Charts are
against `global_step` (optimiser steps); a resumed run continues the same wandb run; warmstart
groups its pretrain + fine-tune runs under `--name`.

```bash
git clone <repo> && cd whistle-house && uv sync --extra ml
cp .env.example .env            # set WHISTLE_HOUSE_EXTERNAL=/big/disk/whistle-datasets
rsync -a pi:projects/whistle-house/data/ ./data/   # mic recordings, pipelines, tunes
uv run whistle-house datasets fetch all --clean-raw   # ~17 GB MLEnd + 11 GB MUSAN + ~1.3 GB
uv run whistle-house warmstart --skip-fetch --workers 8
#   = train-detector --mix pretrain --external all --name whistlenet-pretrain
#   + train-detector --mix finetune --external all --init-from whistlenet-pretrain --name whistlenet
#       --steps-per-epoch 50 --epochs 60 --patience 15   (short epochs = frequent validation)
#     (fine-tune is skipped if data/ has no mic whistle recordings yet)
uv run whistle-house export-onnx whistlenet     # whistlenet.onnx: what the Pi runs
rsync -a data/models/whistlenet.* pi:projects/whistle-house/data/models/
```

For the whistle + hum model run the same recipe on a log-frequency pipeline:
`uv run whistle-house warmstart --skip-fetch --workers 8 --pipeline hum-log --arch harmonic
--name humnet` (the first run also relabels the external whistles for that front end and
pYIN-labels the external hums).

Then on the Pi make a pipeline with the `learned` detector (`checkpoint: whistlenet.pt`,
`backend: onnx`, `chunk_size` 4096, same transform/filters as the training pipeline). Its `kinds` param limits
what a pipeline reports (e.g. `["whistle"]` to ignore hums). Re-run only the fine-tune
step as more mic data is collected. To add a dataset: subclass `ExternalDataset` in
`external/datasets.py` (`download`, `iter_sources`) and decorate with `@register_dataset`.

## Inference on the Pi

Measured on the Pi 5 (`dirk`), whole pipeline (front end + `learned` detector + `score_align`
with no tunes) per 4096-sample chunk = 93 ms of audio, synthetic test audio, median ms:

| checkpoint (arch)              | torch, no thread limit | torch | onnx | onnx, share of a core |
|--------------------------------|------------------------|-------|------|-----------------------|
| `whistlenet` (small)           | 42                     | 6.1   | 2.3  | 2.5%                  |
| `humnet` (harmonic)            | 76 (worst 124)         | 10.9  | 6.6  | 7%                    |
| `humnet-deep` (harmonic_deep)  | 103                    | 19.7  | 11.1 | 12%                   |
| `whistlenet-large` (large)     | 108                    | 21.6  | 21.1 | 23%                   |

* **Thread limit (`threads.py`).** numpy's OpenBLAS pool (the front end's filterbank multiply)
  and PyTorch's pool fight over the four cores: one `harmonic` forward pass takes 9 ms alone
  and 73 ms with a numpy multiply between calls. `serve` therefore runs each library with one
  thread (`limit_inference_threads`, called before numpy is imported; the environment is put
  back so training runs and reports started by the server keep all cores). More threads give
  these models nothing. Anything else that runs a pipeline live must do the same.
* **`backend: onnx`** on the `learned` detector runs `<name>.onnx` (made by `export-onnx` /
  the Models page's "Export ONNX") in ONNX Runtime: about half the time of PyTorch for
  `small` and `harmonic`, steadier worst case, and the Pi then needs neither torch nor the
  `.pt` (`uv sync --extra onnx`). The graph is one streaming step (`forward_stream` + the
  sigmoids, state in and out, any number of frames); arch, normalisation stats and front end
  travel in the file's metadata. The export is refused unless it matches PyTorch to 1e-4 on
  a stream cut into uneven chunks, and `tests/test_onnx.py` checks events and scores of both
  backends against each other. Default stays `torch`. **Re-export after retraining**: the
  Models page marks an export older than its checkpoint, and the detector logs a warning.
* `harmonic_long` (untrained weights, model alone, onnx, 8 frames): 12.4 ms against 9.5 ms
  for `harmonic_deep` and 4.8 ms for `harmonic`, so about 15% of a core for the pipeline.
* `chunk_size` 1024 instead of 4096 costs about 2.5x the CPU (per-call overhead).
* **Mic: Fifine K669B** (USB `0c76:161e`, ALSA name "USB PnP Audio Device", since
  2026-11-22). It runs at 48 kHz only and PortAudio sees just the bare `hw:` device, so
  `MicSource` opens it at 48 kHz and resamples to the pipeline's 44.1 kHz with a stateful
  `soxr` stream (`StreamResampler`, chunk-invariant), letting PortAudio pick the block size
  (an odd block like 1115 frames lost ~40% of the audio to overflows). Room noise on it:
  about -69 dBFS RMS at mixer gain 215/496 (the old dongle hissed at ~-35 dBFS), with steady
  tones at 97/118/310 Hz (not mains). Checkpoints and noise profiles from the old mic or
  the Mac do not describe it: record a new `silence` clip + profile and new clips for the
  fine-tune. On first plug-in the Pi's firmware mailbox timed out and the device stayed
  unconfigured (`can't set config #1, error -62`, no ALSA card); re-authorising the port
  fixed it: `echo 0 | sudo tee /sys/bus/usb/devices/3-1/authorized`, then `echo 1`. Only as
  that last resort: on 2026-11-23 the same pair, used as an unplug test with the service
  holding the mic, hung dirk within ~30 s of the `echo 1` and the hardware watchdog rebooted
  it (Home Assistant and everything else with it). Test unplugs by hand.
* **First Fifine clips** (2026-11-22, one each: 61 s silence, 22 s whistle, 23 s hum, 21 s
  speech; noise profile `fifine` from the silence). Share of the speech clip reported as hum,
  without / with a `spectral_gate`: `humnet` 11.0% / 11.3%, `humnet-deep` 7.6% / 8.0%,
  `humnet-long-pretrain-e240` (no mic fine-tune) **1.4%** / 3.9%. None fired on silence,
  confused kinds or reported speech as whistle; hum coverage 83-88% for all. The gate
  cleans the spectrum but these models were trained ungated and gain nothing from it on
  speech (it helps the long model on whistles, 85% vs 78%). Live pipeline on dirk:
  `humnet-long-e240` (ungated). 21 s of speech is too little for a rate: record minutes.
* **Speech on the Fifine, and `humnet-long-room2`** (2026-11-23, notebook of that date). A
  conversation fired ~0.7 tunes a minute on `humnet-long-e240-gate`. On 16 speech clips
  (6.5 min, many manners of speaking) the v1 models call 13-19% of frames hum (the 1.4%
  above was one quiet clip), twice that behind the `adaptive_gate` (trained ungated), and the
  recognizer ran at `threshold` 0.1. Cause and fix: "Channel and room" under "Data & training
  strategy". `humnet-long-room2` = `--augment room` pretrain (60 epochs) + a fine-tune on all
  Fifine clips (`--augment room-mic --keep last --epochs 20 --steps-per-epoch 100 --patience
  0`): 0.0% on the five speech clips it never saw (live model 9.7%), 0.27% / 1.2 hum events
  per minute over all 6.5 min, 95% of voiced hum frames, 9 of 9 hummed tune clips matched.
  Sing-song speech is the hard kind: on such clips left out of a fine-tune, ~2% of frames
  (9% without a fine-tune), and "hmm" while thinking is a hum. It was dirk's active pipeline
  (same name; ungated, threshold 0.5) from 2026-11-23 21:55 until `humnet-long-gate-ft`
  replaced it on 2026-11-24 (see "Gated examples"); before that the owner had
  switched hums off on `humnet-long-e240-gate` (`kinds: ["whistle"]`, still so in that
  pipeline). Not measured: a real conversation.
* **Speech hold (`speech_hold_s` on the `learned` detector; needs a checkpoint with a speech
  output).** Once the speech output has been >= `speech_threshold` (0.5) for `speech_min_s`
  (0.1 s), the kinds in `speech_holds` (hums; whistles are never mistaken for speech) get no
  pitch candidates until `speech_hold_s` after the last speech frame, and a hum note still
  sounding when speech is confirmed is dropped. Off by default (0); 1 s is the value tried.
  The speech score is shown as a dotted trace next to the kinds' (`kind_scores["speech"]`).
  First models (head added to `humnet-long-room-pretrain` in the mic fine-tune,
  `humnet-long-room2-sp` and two leave-out folds): the speech output is on for 79-92% of the
  frames (91-99% of voiced frames) of Fifine speech clips the model never saw, 92% of MUSAN
  val speech, 0% of whistles and of 20 of the 21 Fifine hum clips, ~1% of MLEnd hums, 4-6% of
  MUSAN music / noise. With a 1 s hold, hum events on all Fifine speech went 1.2 -> 0 per
  minute, on left-out hard clips 2.4 -> 0 and 11 -> 3 (what is left: "hmm" with nobody
  talking, and speech called from another room), on MUSAN speech 0.7 -> 0.07; every hummed
  tune clip still matched. The cost: a fast hummed melody (notes of 0.2-0.5 s with leaps,
  clip `fb3c1d2fe46f`) reads as speech about half the time and loses two thirds of its
  notes. Do not raise `speech_threshold` / `speech_min_s` to fix that: the hum-like stretches
  of speech are where the speech output is least sure, and they go because confident speech
  is within the hold of them.
  Training the head from the start (`humnet-long-speech-pretrain` -> `humnet-long-speech`,
  100 min instead of 25) gave nothing measurable over adding it in the fine-tune and a hum
  output a little worse on music; `humnet-long-room2-sp` is the one to try. The pretrain
  model, which never heard the Fifine, has its speech output on for 77% of the owner's
  speech there, and a 1 s hold takes its hum events on that speech from 6.1 to 0.8 a
  minute: the hold does not depend on the mic fine-tune.
* **Fine-tuning on mic clips: use `--keep last`.** Val F1 is mostly external data, so with
  the warmstart settings (`--patience 15`, 60 x 50 steps) "best" was an epoch from the LR
  warm-up that had hardly moved, or the init checkpoint itself, and the run stopped at the
  LR peak. A schedule that runs to its end with the last epoch kept (above) gave consistent
  results; `room-mic` draws this mic's negatives 3x as often. Judge it on recordings
  (`notebook/scripts/2026-11-23-speech-vs-hum/`), leaving some clips out to see what
  generalises.
* **`adaptive_gate` + speech head, real tunes, the whole server** (2026-11-24, dirk, 12
  recordings fed in 4096-sample chunks with the service running beside it, the owner's
  three tunes in `score_align`): `humnet-long-room2` (no filter) 14.6 ms per chunk median,
  17.9 at the 95th percentile; `humnet-long-gate-ft` behind a seven-profile `adaptive_gate`
  with the speech hold 15.8 / 18.5 (worst 32.5), so the gate and the speech output cost
  about 1 ms per chunk, 17% of a core in all. The `serve` process with that pipeline and
  one Live page open: 26% of a core over 30 s, 214 MB resident.

## Fixed-point port (int8 on a microcontroller)

Started 2026-11-28 (report `reports/Whistle House product hardware plan.md`, notebook
`2026-11-28-fixed-point.md`). The product plan is an int8 port to an ESP32-P4 running
Espressif's ESP-DL; the question a port stands or falls on is whether the model keeps its
speech rejection in int8. Nothing here runs on a microcontroller yet: it is a simulation.

* **Workload** (`research_notes/.../size_workload.py`): `harmonic_long` is 8.94 M
  multiply-accumulates per frame, 0.77 G per second, 99% of it in the twelve 3x3
  convolutions; its streaming state is 3.44 MB in float32, 0.86 MB in int8. `--width 16`
  costs 44% of that.
* **`WhistleNetConfig.activation`** (`gelu` default | `relu` | `hardswish`; `--activation`)
  and **`TrainConfig.width`** (`--width`, channels per block, 0 = the arch's) are for new
  models; a fine-tune keeps the checkpoint's. ESP-DL fuses ReLU into the convolution; every
  other activation, GELU included, is a 256-entry table there, so the GELU models can be
  ported too.
* **`WhistleNetConfig.quant = "int8"`** (`ml/quant.py`) makes the model compute what the
  integer runtime would, in float: symmetric grids with power-of-two steps, one per tensor
  (`FakeQuant`), weights per output channel with the batch norm folded in, biases at
  input step x weight step, round half to even, saturating adds whose inputs are first
  brought to the output's grid. The module
  docstring lists what follows ESP-DL and what is not simulated. Such a checkpoint loads and
  runs in the `learned` detector like any other (torch backend; streaming == offline holds,
  tested), so recordings are scored with the usual scripts. `export-onnx` and
  `inspect-model` have not been tried on one.
* **Training it:** `--quant int8 --init-from <float checkpoint>` (`add_quant`). The grids are
  set from 50 training batches, epoch 0 is therefore the checkpoint quantised as it is, and
  training continues with the rounding in the forward pass (gradients straight through,
  batch-norm statistics frozen, grids following the activations slowly). `--epochs 0` only
  quantises. Starting from scratch with `--quant` is refused.
* **Result (2026-11-28, simulation only): the model survives int8.** Twelve models scored
  on the recordings: GELU (the deployed `humnet-long-gate-ft`), ReLU, ReLU with 16 channels
  and HardSwish, each in float, quantised as it is (`-ptq`) and trained through the rounding
  (`-q8`). Quantised as it is, every one keeps hums, whistles, tune clips and the speech
  output within a point or two, and behind the gate with the 1 s hold the owner's speech
  gives 0-1 hum events in 6.5 min, float or int8. The deployed model's cost: without the
  hold 0.77 -> 1.99 hum events a minute on his speech, and one of three whistled tune clips
  lost. Quantisation-aware training (from the pretrain, or a short pass from the float
  model) gave nothing over that: **quantise the finished float model.** The loss is the
  activation rounding added up over the blocks, not the weights and not one tensor, so one
  int16 layer would not fix it; 16-bit activations everywhere (`w8a16`) would. GELU can
  stay (a table in ESP-DL); HardSwish is as good, ReLU a little worse. 16 channels hold up
  on the Fifine but give about twice the false hum events on MUSAN music. One seed each,
  small test sets, no real conversation, nothing on hardware. Models are on lgn9
  (`humnet-long-{relu,relu16,hsw}-{pretrain,ft,ft-ptq,q8}`, `humnet-long-gate-ft-ptq`).
* **Checked against Espressif's quantiser, esp-ppq 1.3.15 (2026-11-29, notebook
  `2026-11-29-esp-ppq.md`, scripts in `notebook/scripts/2026-11-29-esp-ppq/`).** esp-ppq
  quantised the deployed model for the P4 and wrote the `.espdl` file (about 0.17 MB of
  model) without changes to the model; GELU goes in as the ONNX `Gelu` operator (opset 20).
  *Arithmetic:* with esp-ppq's exponents on the grids (`quant.set_exponents`) the
  simulation gives the same integer code as esp-ppq's simulator for every value of every
  tensor (`quant.trace`; 0 of 133 million differ), once biases are rounded as esp-ppq
  rounds them, which `ml/quant.py` now does. `tests/fixtures/esp_ppq_tiny.pt` pins that.
  A "share of codes that differ" other than 0 says nothing: the float-bias version
  differed in 45% of the codes and was equally close to the float model. *Layout:* esp-ppq
  has fewer free steps (a block's `ctx`, `mid`, `skip` take the block output's step, the
  pooled mean the Concat's); the simulation's own calibration leaves them free, so a
  `--quant int8` checkpoint is not a file esp-ppq would write. To score what the chip
  would run: quantise in esp-ppq, load its exponents (`compare.py --save`), score that
  checkpoint. *Calibration:* **use `calib_algorithm = "mse"`, not esp-ppq's default
  (`kl`).** `kl` and `percentile` cut the model's input at +-4 and lose a quarter of the
  MLEnd whistle frames (51-54% against 71%); `mse` matches the float model on the
  recordings (the owner's speech behind the gate: 0.77 hum events a minute, as float,
  none with the 1 s hold; hums 90.6% against 91.6%; MLEnd whistles 71%). 16-bit
  activations (`w8a16`) cut the remaining logit error to a quarter. Scoring the same
  exponents twice with that 2^-12-of-a-step difference in the biases moved the hum events
  on the owner's speech by up to 0.3 a minute and a whistled tune clip in or out: int8
  variants closer than that are not told apart by this set. Not resolved: esp-ppq's
  automatic streaming export runs but wires each skip connection to the cached window
  (needs a hand-written `streaming_table` and a check in the runtime); the harmonic stack
  is not in the exported graph. esp-ppq lives in its own venv on lgn9
  (`scratch/espdl/venv`), never in the project's.

## Model report (`inspect-model`)

For whistle + hum (`harmonic` arch) checkpoints. Runs the checkpoint over every recording
(events through the real streaming pipeline, internals through a mirror of
`WhistleNet.forward` that `tests/test_inspect.py` pins to the model) and writes a static page:
headline numbers, the architecture, a per-recording score table, the decision space (the
presence head is linear, so the two presence logits per frame are exactly what it decides
on), the harmonic-stack input at the candidate pitch (hums vs whistles vs speech frames that
fire as hum or don't), per-view attributions of the presence logits, block-1 weights per
harmonic view, a pitch-error histogram against the reference labels, and the training curves.
Its clip explorer has every stage on a shared time axis for all hum and whistle clips and a
sample of the rest (cut to 20 s), with a frame inspector that recomputes the harmonic stack
of the hovered frame. References: pYIN for hums, the strict `peak_tracker` labeller for
whistles. Served by the manager at `/api/models/<name>/report/index.html`. First run
(`humnet-test`, 1,000 steps): hums and whistles ~99% recall, no kind confusion, no octave
errors; speech fires as hum on ~12% of frames because voiced speech also forms a comb in the
stack (~14 dB harmonics over gaps on the frames that fire, vs ~30 dB on hums).

## Roadmap (next steps)

* Hums: two full warm starts on the same data (`--pipeline hum-log`): `humnet` (`harmonic`)
  and `humnet-deep` (`harmonic_deep`). Fine-tuned val F1 0.925 vs 0.933 (hum F1 0.927 vs
  0.941), ~99% recall on the mic hums and whistles for both, no kind confusion or octave
  errors. Speech still fires as hum: on the two held-out speech clips (15 s) 10.1% of frames
  for `humnet`, 5.1% for `humnet-deep`; on train-split speech 1.2% vs 0.3%. Train-split speech
  is also a training interferer (the 23 mic negatives are ~30% of interferer draws, most of
  them the owner's speech), so only held-out speech counts. That was the Mac mic; on the
  Fifine all three archs failed alike and the cause was the training recipe, not the context
  length (`--augment room`, see "Channel and room"). Next: record several minutes of
  conversation on the Fifine and measure `humnet-long-room2` on it (triggers per hour is the
  number that matters); evaluate `humnet-long-room-pretrain-e240` (240 epochs, started on
  lgn9 2026-11-23) and fine-tune it the same way; a mic-negatives probe in `validate()` so a
  fine-tune's "best" checkpoint means something; retrain the cheaper archs with `room` if the Pi's CPU
  matters; a set of measured room responses for validation; hums below 100 Hz are found less
  often (MLEnd has few). Open questions: does singing count as a hum
  (today it is neither class; MUSAN music is an interferer); sustained instrument notes are
  harmonic combs too; re-record hums on the Pi's USB mic.

* **Plucked notes (`pluck`: violin pizzicato, kalimba) as a third kind: tunes side done,
  detector not started** (2026-12-03). Tunes can ask for exact pitch and hold chords, and
  `score_align` matches ringing kinds on onsets (see "Tunes"), tested in simulation only.
  Built on 2026-12-04, untrained: the `pluck` class with labels of several pitches per
  frame, an onset output and a decoder for chords (see "The `pluck` class" under "Data &
  training strategy"). The network needed no new architecture: its pitch output is one
  sigmoid per frequency bin, so several bins can be on at once; the onset map is one more
  channel of the same convolution. Open: two notes a semitone apart low down (E4 and F4 are 20 Hz apart; the labeller needed a
  186 ms window for them, the front end has 93 ms). **The detector must work on a kalimba
  it has never heard, and report chords on any instrument**: that has to come from the
  training data (synthesis with random pitch, decay and overtone ratio, the ~8 external
  kalimbas, the owner's clips pitch-shifted), tested on instruments held out of training.
  All real clips so far are one kalimba, so this is not shown yet. The labeller's decay
  cue is per instrument, but no model sees it: training labels are the certain single
  notes and mixes of them. Still needed: a trained model, external positives, bowed notes and music as negatives, the owner's violin
  clips for the fine-tune (a `pluck` recording label), and a check of what the tracker does
  with a decaying note (dropouts would read as new onsets). Data survey of 2026-12-03
  (nothing downloaded; licences as read on the sources' own pages, check before shipping):
  real violin pizzicato that may be used commercially is scarce, about 500 notes in all:
  University of Iowa MIS (91 single notes in the 2012 set, ~300 more in older multi-note
  files that need splitting; "without restrictions"; matching arco files for negatives),
  VSCO 2 Community Edition (CC0; 44 solo + 44 section notes), Philharmonia samples (49-69,
  MP3, free to use but not to redistribute). OrchideaSOL has 485 but is non-commercial and
  behind a login. The bulk of plucked notes would be guitar and harp: NSynth acoustic guitar
  (13,343 notes with exact pitch, 16 kHz, CC BY 4.0; NSynth does not mark pizzicato on its
  strings), GuitarSet solo takes (CC BY 4.0, per-string f0), VCSL and Etherealwinds harps.
  Bowed negatives: Iowa arco, TinySOL, Philharmonia arco, VSCO sustains.
  **Kalimba and other struck bars** (same survey, same caveats): real kalimba data is
  smaller still, about 160 notes from about 8 instruments, all CC0: VCSL plucked idiophones
  (109 notes, 5 kalimbas / mbiras, traditional tunings so f0 must be estimated per file,
  down to 49 Hz), FreePats Kalimba, Freesound pack 38696 (17 notes soft and hard, needs a
  login), NeoSoundFonts/SimonePiervergili-Kalimba (17 notes). Bars: VCSL glockenspiel and
  hand chimes, Iowa Bells (82) and Vibraphone (168), a few CC0 music-box packs on
  Freesound; NSynth has 27,722 acoustic "mallet" notes of unknown make-up. Exclude:
  Harmonic Frontier Kalimba (NC), Pianobook (terms forbid it), Sonatina (Sampling Plus),
  tubular bells (the named pitch has no partial at f0). So a synthesiser carries the
  pretraining. What the literature measures (Chapman 2006 / 2012, Souza 2011): a kalimba
  note is a strong fundamental + one overtone at 5.3-6.9 x f0 that dies within about half
  the note + a 10-60 ms thumb click, with box resonances at 100-600 Hz; two damped sines
  already passed informal listening. Modal (additive) synthesis in numpy is enough for
  tines, bars and forks (glockenspiel partials 2.76, 5.40; tuning-fork clang about 6x);
  plucked strings as harmonics with amplitude sin(n pi beta) / n^2, decay growing with n^2,
  inharmonicity f_n = n f0 sqrt(1 + B n^2), or Karplus-Strong. Violin pizzicato is short:
  one fit to the Iowa notes gives T60 of about 0.7-1.1 s stopped, about 4 s open (hobby
  project, low confidence). Decay times per register were not found anywhere: measure them
  on the fetched samples. **Consequence for the model:** after its first 100-300 ms a
  kalimba note is a pure tone, like a whistle, so only the onset and the decay tell the
  two kinds apart; expect today's whistle output to fire on one.
  **First kalimba clips (2026-12-04; notebook `2026-12-04-kalimba-labels.md`; the labeller
  is `data/pluck_labels.py`, which gives the prototype's labels on these clips).** 58 clips on the Fifine: 43 single
  notes, 12 two-note chords, two melodies, one with speech on top. **Requirement from the
  owner: nothing may rely on the instrument's exact notes** (it is tuned to itself, not to
  a reference): a note is found wherever it is and given a pitch. So the labeller has no
  note table, scale or reference pitch. What it found: 17 pitches, a C major scale from
  265.6 Hz to 1346 Hz, 16-38 cents sharp of A = 440 with F5 at +51; a tine repeats within
  2 cents an hour apart. Fundamental 35 dB and more over the room, decay about
  `0.0056 * hz^1.37` dB/s (14 at C4, 129 at E6; x1.2 scatter); overtone at 6.47-6.57x for
  C4-A4, gone in 0.2-0.5 s and sometimes louder than the fundamental at the start.
  **Other tines ring along with a pluck**, up to 7 dB under the plucked note, and the 2nd
  harmonic lands 2-14 cents from the tine an octave up. The labeller (186 ms window,
  steady decaying tones, tones that start together = one pluck, its loudest = the note,
  onsets timed from the pluck's high partials) gives exactly one note on all 43
  single-note clips, onset within 6 ms for 90% of them. **Loudness cannot tell the second
  note of a chord (1-20 dB under the first) from a tine ringing along (7 dB and more
  under):** 2 of 12 chords right. A tine that rings along dies 1.2-2.9x faster than a
  plucked note of its pitch; with that cue (a two-number line of decay against pitch,
  fitted to the plucks of the same clips) 11 of 12 chords give two notes and no single
  clip does, but the limits were set on these clips and one step either way loses 3
  chords or adds a false note. So for training: single-note clips are the certain labels,
  chords and melodies are best made by mixing them, tones that ring along are left out of
  the loss, and recorded chords are for testing. Mixing is a fair stand-in: a recorded
  chord differs from the sum of two single takes about as much as a true sum of other
  takes does (19% against 15% of the energy at the fundamentals; two takes of one note an
  hour apart: 21%), each note keeps its pitch within 1 cent and its decay; but one chord
  of the two lowest tines (C4 + F4) carries a sum tone at f1 + f2, 31 dB under the louder
  note, that no mix has (notebook, section 8). `peak_tracker` with the labelling params
  cannot do the job (0 of 34 notes below A4, 33 events that are no note). Not recorded:
  three-note chords, a tine plucked again while ringing, damped notes on purpose (three
  muted G4 plucks in one melody are not labelled). **The deployed model reports 32 of the
  92 notes as events** (15 `hum`, 17 `whistle`), so a kalimba can trigger whistle / hum
  tunes until there is a `pluck` class; none fired during the first recording. Next:
  labels with several pitches per frame in `data/training.py` (certain notes from
  single-note clips, mixed into chords and melodies), then the `pluck` class.
* Written tunes: evaluate `score_align` on real performances (MLEnd has 8 known songs with
  the song in the manifest: write one's opening as a tune, measure recall on it and false
  triggers on the other seven); show why a try-out did not match (best alignment and score
  below threshold) in the manager; allow a missing note; time it on the Pi.
* Segment-level labelling UI in the Data page (draw `segments` on the spectrogram).
* Evaluation page: run several pipelines over the test split and compare event precision/recall
  and false triggers per hour of speech.
* Hard-negative mining: save live clips that triggered events but no tune, for relabelling.
* Pi deployment: install with `--extra onnx`, copy the exported models, time `serve` as a
  whole. Quantising is not needed at these costs.
* v1 (`whistle-hass.service`, `~/projects/whistled-tune-detection`) can be removed from dirk
  once v2 has run as a service for a while.
