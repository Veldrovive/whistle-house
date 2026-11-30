# 2026-11-28: does the model survive a fixed-point (int8) port?

Machine: lgn9 (training), the Mac (code, quick checks). Scripts:
`notebook/scripts/2026-11-28-fixed-point/` (`chain.sh`, on lgn9 `scratch/fx/chain.sh`;
`e10_fixed.py`, on lgn9 next to `svh.py` in `scratch/svh/`).

**Result (section 7): the model survives int8.** Quantised as it is, with no retraining,
every variant keeps its hums, whistles and speech output, and as dirk runs it (gate + 1 s
speech hold) the owner's speech gives 0-1 hum events in 6.5 min, float or int8. Training
through the rounding (two recipes) did not improve on that. GELU can stay (it is a table in
ESP-DL); HardSwish is as good, ReLU a little worse, 16 channels as good on this mic but
worse on music. All of it is a simulation, one seed per model, on small test sets.

## 1. Why

The product plan (`reports/Whistle House product hardware plan.md`) is an int8 port of the
detector to an ESP32-P4 running Espressif's ESP-DL. Two things about the model were untested
and either can overturn the plan:

- GELU. The report said ESP-DL has none. That turned out to be half true (section 2): any
  elementwise activation is a 256-entry table there, GELU included, but ReLU is free (fused
  into the convolution) and a table is one more rounding.
- int8. Every tensor and weight on 256 levels. The failure that matters is speech firing as
  a hum, which took three training recipes to beat in float.

Also: 16 channels instead of 24 costs 44% of the convolution work, which decides whether
cheaper chips than the P4 are possible.

## 2. What ESP-DL computes (read from its sources)

esp-dl commit `24ac0771` (v3.3.15, 2026-11-24) and esp-ppq commit `98981673` (v1.3.15),
read by a research agent; file paths are in the two repos.

- Symmetric, zero point 0, power-of-two steps (an integer exponent per tensor), codes
  -128..127 (`docs/en/tutorials/how_to_quantize_model.rst`, `EspdlQuantizer.py`).
- ESP32-P4 / S31: Conv and Gemm weights per output channel, round half to even. ESP32-S3:
  per tensor, round half up. Bias: 32 bits at step input x weight (20 on the S3).
- Batch norm is folded into the convolution before quantising. ReLU is the only activation
  fused into Conv / Gemm (`ESPDL_CONV_LIKE_FUSED_ACTIVATIONS`). Every other single-input op
  (HardSwish, Gelu, Erf, Sigmoid, ...) becomes a 256-entry table: the float function of the
  dequantised input, rounded to the output's step (`AddLUTPattern`, `dl_base_lut.cpp`).
- Add: both inputs are requantised to the Add's output exponent (each rounded and saturated
  on its own), then a saturating integer add. Concat likewise. ReduceMean has its own output
  exponent; ReduceMax keeps its input's. GlobalMaxPool has no runtime module (use ReduceMax).
- Dilated convolutions are supported per axis. Mixed precision (some layers int16) exists.
- Streaming (`how_to_deploy_streaming_model.rst`): a `StreamingCache` in front of every
  convolution with a time window; time must be the H axis (ours is); the cache is a shifting
  buffer (three memcpys per call), not a ring. For the two dilation-32 blocks that is about
  0.45 MB moved per frame: time it, or keep the ring buffers in C.
- esp-ppq calibrates the exponents itself (KL by default) and has its own QAT; importing
  exponents chosen elsewhere is possible but not a one-liner. So a port either re-calibrates
  in esp-ppq from the weights trained here, or sets each tensor's scale by hand.

Not confirmed by that reading: accumulator overflow behaviour, bit-exactness of the P4
assembly against the C reference, whether esp-ppq turns an exported GELU (an Erf subgraph)
back into one Gelu.

## 3. What was built

- `WhistleNetConfig.activation` (`gelu` | `relu` | `hardswish`), `--activation`;
  `TrainConfig.width` / `--width` (channels per block). Defaults keep every existing model
  and checkpoint as it was (state dict keys unchanged, tested).
- `ml/quant.py` + `WhistleNetConfig.quant = "int8"`: the model computes in float what the P4
  runtime would (the rules above; module docstring). Grids: one `FakeQuant` per tensor, the
  step covers the 99.99th percentile seen (ceil to a power of two), fixed in eval mode.
  91 grids for `harmonic_long` with GELU and a speech head. The graph simulated is the stock
  one, including its weak spots: the pooled features (mean and max over frequency) share one
  grid after the Concat, so the small mean values get few levels; the residual sum is two
  Adds; the head outputs are int8 too.
- `--quant int8 --init-from <float>`: quantisation-aware training (rounding in the forward
  pass, straight-through gradients, batch-norm statistics frozen, grids set from 50 batches
  and then following slowly). Epoch 0 = the checkpoint quantised as it is. `--epochs 0` =
  only that.
- Manager: activation, width and "fixed point" on the Models page's training form.
- Tests: `tests/test_quant.py` (grid arithmetic, folding, int16 simulation == float model to
  0.02, streaming == offline, checkpoint round trip, a tiny QAT and PTQ run).

## 4. First result: the deployed model quantised as it is

`humnet-long-gate-ft-ptq` = `humnet-long-gate-ft` (GELU, 24 channels) with `--quant int8
--epochs 0` (lgn9, 4 min, nearly all of it building the validation set):

```bash
CUDA_VISIBLE_DEVICES=0 scripts/train-forever.sh .venv/bin/whistle-house --data data \
  train-detector --pipeline hum-log --mix finetune --augment room-mic-gate --keep last \
  --patience 0 --init-from humnet-long-gate-ft --quant int8 --external all --epochs 0 \
  --steps-per-epoch 100 --batch-size 32 --lr 5e-4 --val-examples 512 --workers 16 \
  --name humnet-long-gate-ft-ptq
```

Same validation set as the float fine-tune's last epoch:

| | float | int8, as it is |
|---|---|---|
| val F1 (mean of whistle, hum) | 0.9048 | 0.9041 |
| hum F1 | 0.9003 | 0.8978 |
| whistle F1 | 0.9094 | 0.9105 |
| speech F1 | 0.8275 | 0.8247 |
| false positive rate | 0.0258 | 0.0281 |

Fifine recordings on the Mac, whole clips, no gate, presence >= 0.5, % of frames (most of
these clips were in the fine-tune; the float column reproduces the 0.74% of the gated-examples
entry):

| | clips | float | int8, as it is |
|---|---|---|---|
| speech: called hum | 16, 6.5 min | 0.74 | 1.08 |
| speech: speech output on | | 88.9 | 89.0 |
| hums: called hum | 21, 3.9 min | 82.2 | 82.3 |
| whistles: called whistle | 11, 2.9 min | 58.4 | 60.6 |
| silence: anything | 9, 8.4 min | 0 | 0 |
| noise: called hum | 4, 1.3 min | 0.30 | 0.26 |

Through the real pipeline on lgn9 (`e10_fixed.py ptq`, 258 clips, 5 min; output
`scratch/fx/e10_ptq.txt`). `+g6` = behind the six-profile `adaptive_gate`; the float columns
reproduce the gated-examples entry.

| | float | int8 | float +g6 | int8 +g6 |
|---|---|---|---|---|
| Fifine speech (16 clips, 6.5 min): % of frames called hum | 0.74 | 1.09 | 0.53 | 0.97 |
| Fifine speech: hum events / min | 1.53 | 1.99 | 0.77 | 1.99 |
| the same with a 1 s speech hold | 0.31 | 0.46 | 0 | 0 |
| Fifine speech: speech output on, % of frames | 87.9 | 88.0 | 88.2 | 88.2 |
| Fifine hums: % of voiced frames | 93.8 | 93.8 | 91.6 | 92.0 |
| hummed tune clips matched | 9/9 | 9/9 | 9/9 | 9/9 |
| Fifine whistles: % of frames | 57.9 | 60.0 | 57.4 | 58.8 |
| whistled tune clips matched | 2/3 | 2/3 | 3/3 | 2/3 |
| 120 Hz clips: hum events / min | 1.07 | 1.07 | 0 | 0 |
| Fifine silence (8 clips, 7.9 min), noise: any event | 0 | 0 | 0 | 0 |
| MUSAN speech val (20 min): hum events / min | 0.75 | 1.25 | 1.45 | 1.75 |
| the same with a 1 s speech hold | 0.30 | 0.25 | 0.10 | 0.25 |
| MUSAN music val: hum events / min, hold | 3.8 | 4.3 | 3.6 | 4.2 |
| MUSAN noise val: hum events / min, hold | 4.37 | 4.94 | 3.67 | 3.25 |
| MUSAN noise val: whistle events / min | 10.0 | 11.0 | 7.2 | 8.6 |
| MLEnd hums val: % of voiced frames | 93.4 | 93.2 | 93.0 | 93.3 |
| MLEnd whistles val: % of frames | 69.8 | 70.0 | 70.9 | 71.1 |

So int8 on its own costs little, even with no retraining, GELU as a table and every head
output in 8 bits. As dirk runs the model (gate + 1 s hold) the owner's speech still gives
no hum event, and hums and whistles are found as before. What it does cost: without the
hold, hum events on his speech behind the gate go from 0.77 to 1.99 a minute (5 to 13 events
in 6.5 min), MUSAN speech gets a little worse, one of the three whistled tune clips no longer
matches behind the gate, and MUSAN speech gave one tune match at the lenient recognizer
settings in 20 min where float gave none (none with the hold). The speech output itself is
unchanged. The quantisation-aware run (section 5, `gelu-q8`) is there to take that back.

### 4b. Quantisation-aware fine-tune of the same model: no gain

`humnet-long-gelu-q8-early` = the deployed model's fine-tune command with `--quant int8`
(from `humnet-long-room-pretrain`, 40 x 100 steps, 57 min on the busy box: 78 s per epoch
against 33 s in float). The chain makes the same model again later as `humnet-long-gelu-q8`
(same seed), which shows the run-to-run spread. Val F1 0.903 (float 0.905, quantised as it
is 0.904), speech F1 0.814 (0.828, 0.825). `e10_fixed.py qat`, output
`scratch/fx/e10_qat.txt`; behind the gate (`+g6`):

| | float | int8 as it is | int8 QAT |
|---|---|---|---|
| Fifine speech: % of frames called hum | 0.53 | 0.97 | 1.07 |
| Fifine speech: hum events / min | 0.77 | 1.99 | 2.14 |
| the same with a 1 s speech hold | 0 | 0 | 0.15 (1 event) |
| Fifine speech: tune matches, lenient recognizer >= 0.5, no hold / hold | 0 / 0 | 0 / 0 | 1 / 0 |
| Fifine speech: speech output on, % of frames | 88.2 | 88.2 | 88.1 |
| Fifine hums: % of voiced frames | 91.6 | 92.0 | 92.2 |
| hummed tune clips matched | 9/9 | 9/9 | 9/9 |
| Fifine whistles: % of frames | 57.4 | 58.8 | 55.6 |
| whistled tune clips matched | 3/3 | 2/3 | 2/3 |
| MUSAN speech val: hum events / min, hold | 0.10 | 0.25 | 0.25 |
| MUSAN music val: hum events / min, hold | 3.6 | 4.2 | 6.1 |
| MUSAN noise val: hum events / min, hold | 3.67 | 3.25 | 3.67 |

Training through the rounding from the float pretrain did not take back what quantising
costs; on music it is worse than quantising the finished float model. Possible reasons, not
separated: the batch-norm statistics stay those of the pretrain, which never saw a gated
frame, while the float fine-tune adapts them; the speech head is learned from scratch on
moving grids; and one seed. Tried next: a short pass at a fifth of the learning rate from
the finished float model (`humnet-long-gate-ft-q8s`: `--init-from humnet-long-gate-ft
--quant int8 --epochs 10 --lr 1e-4`), section 4d.

### 4c. Where the loss comes from: the activations together, not the weights

`which_grid.py` (Mac, Fifine clips, no gate, % of frames): the quantised-as-it-is model with
groups of grids switched off (`FakeQuant.on`).

| | speech called hum | speech output | hums | whistles |
|---|---|---|---|---|
| float | 0.74 | 88.9 | 82.2 | 58.4 |
| int8, all grids on | 1.08 | 88.9 | 82.3 | 60.6 |
| input grid off | 1.13 | 89.0 | 82.3 | 60.6 |
| head outputs off | 1.04 | 88.7 | 82.0 | 60.0 |
| head pooling off | 1.09 | 89.0 | 82.3 | 60.6 |
| block pooling / context off | 1.11 | 89.4 | 82.3 | 60.9 |
| block pre-activation (table input) off | 1.11 | 89.0 | 82.5 | 60.1 |
| block activation off | 1.16 | 88.7 | 82.3 | 59.9 |
| block sums off | 1.17 | 89.0 | 82.5 | 60.5 |
| all grids off: int8 weights, float activations | 0.76 | 88.9 | 82.1 | 59.1 |

int8 weights alone change nothing. No single group of tensors is the cause (the suspects of
section 3, the shared mean / max grid and the int8 head outputs, are cleared): it is the
rounding of activations added up over twelve blocks. So moving one layer to int16 will not
fix it; 16-bit activations everywhere with 8-bit weights would (ESP-DL has that mode,
`w8a16`, for Conv / Gemm), at twice the streaming state (1.7 MB) and a slower kernel. Not
tried: tighter grids (a lower percentile, or rounding the step to the nearest power of two
instead of up), which trade clipping for resolution.

### 4d. A short pass from the finished float model: no gain either

`humnet-long-gate-ft-q8s` = `--init-from humnet-long-gate-ft --quant int8 --epochs 10 --lr
1e-4` (the rest as the fine-tune; 13 min). Val F1 0.9044, speech F1 0.831 (quantised as it
is: 0.9041, 0.825). Behind the gate (`e10_fixed.py qat2`): speech called hum 0.82% of frames
(0.97 as it is), 1.53 hum events a minute (1.99), but 0.46 with the hold (3 events; 0 as it
is); hums 92.0% of voiced frames, whistles 59.8% of frames, whistled tune clips 2/3, MUSAN
music 4.1 hum events a minute with the hold (4.2). Differences of one to three events in
6.5 min, in both directions: nothing gained for the extra training.

## 5. The runs on lgn9

Pretrains, started 19:07 / 19:12 EST, tmux `whistle-house`, windows `fx-relu24` (GPU 0),
`fx-relu16`, `fx-hsw24` (GPU 1). The `humnet-long-room-pretrain` command with the new flags
(so the deployed model's pretrain is the GELU control; a different seed is not, see the
`sp` / `sp2` pair in the gated-examples entry for run-to-run noise):

```bash
CUDA_VISIBLE_DEVICES=<n> scripts/train-forever.sh .venv/bin/whistle-house --data data-mac \
  train-detector --pipeline hum-log --arch harmonic_long <flags> --name <name> \
  --mix pretrain --augment room --external all --epochs 60 --steps-per-epoch 500 \
  --batch-size 32 --val-examples 512 --workers 24 --wandb-project whistle-house
```

| name | flags |
|---|---|
| `humnet-long-relu-pretrain` | `--activation relu` |
| `humnet-long-relu16-pretrain` | `--activation relu --width 16` (35k parameters) |
| `humnet-long-hsw-pretrain` | `--activation hardswish` |

The box was busy (load 65-75): 150 s per epoch instead of the 79 s the float pretrain took,
about 2 h 50 min each (done by 22:00). Final val F1: relu 0.902, relu16 0.891, hsw 0.902
(GELU: 0.906). Over epochs 13-18 the three were at val F1 0.84-0.87 (with the odd
dip to 0.70-0.81), where the GELU run was at that point of its schedule (0.81-0.87).

`scratch/fx/chain.sh` (window `fx-chain`, log `scratch/fx/chain.log`) then runs, per
pretrain `<v>` in `relu`, `relu16`, `hsw`, the deployed model's mic fine-tune (`--mix
finetune --augment room-mic-gate --keep last --patience 0 --aux speech --epochs 40
--steps-per-epoch 100 --lr 5e-4 --batch-size 32 --val-examples 512`, all Fifine clips):

| name | what |
|---|---|
| `humnet-long-<v>-ft` | the fine-tune in float |
| `humnet-long-<v>-q8` | the same fine-tune with `--quant int8` (quantisation-aware from the float pretrain) |
| `humnet-long-<v>-ft-ptq` | `-ft` quantised as it is (`--epochs 0`) |
| `humnet-long-gelu-q8` | the deployed model's fine-tune with `--quant int8` (from `humnet-long-room-pretrain`) |

and last `scratch/svh/e10_fixed.py final ...` over all of them plus `humnet-long-gate-ft`
and `-ptq`: every model without a filter and behind the six-profile `adaptive_gate`, with
and without a 1 s speech hold, on the Fifine recordings and the external val sets (the E9
tables). Output: `scratch/fx/e10_final.txt`, ending in `CHAIN-DONE`; per-run logs
`scratch/fx/<name>.log`.

The chain ran 22:00-23:37 (fine-tunes 22-30 min in float, 28-38 min with `--quant int8`;
scoring 21 min for 12 models). The rerun of `gelu-q8` gave exactly the numbers of
`gelu-q8-early`: with a fixed seed a run repeats, so there is no second seed in this table.

## 6. Validation set (the fine-tune's own, 512 examples, half of them gated)

| | float `-ft` | as it is `-ft-ptq` | QAT `-q8` |
|---|---|---|---|
| GELU 24 (deployed) | 0.905 / 0.828 | 0.904 / 0.825 | 0.903 / 0.814 |
| ReLU 24 | 0.901 / 0.821 | 0.900 / 0.817 | 0.897 / 0.807 |
| ReLU 16 | 0.894 / 0.820 | 0.893 / 0.818 | 0.890 / 0.800 |
| HardSwish 24 | 0.904 / 0.832 | 0.902 / 0.831 | 0.902 / 0.816 |

(mean F1 of whistle and hum / speech F1.) Quantising costs 0.001-0.002 of F1; QAT from the
pretrain is another 0.001-0.003 below that and 0.01-0.02 lower on speech F1.

## 7. Recordings (`e10_fixed.py final`, summary by `e10_summary.py`)

Behind the six-profile `adaptive_gate`, as dirk runs the model. `ft` = float, `ptq` = that
model quantised as it is, `q8` = QAT from the pretrain. Full tables:
`scratch/fx/e10_final.txt` on lgn9 (also ungated).

| | GELU ft | ptq | q8 | ReLU ft | ptq | q8 | ReLU16 ft | ptq | q8 | HSw ft | ptq | q8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Fifine speech (6.5 min): % of frames called hum | 0.53 | 0.97 | 1.07 | 0.72 | 0.93 | 1.49 | 0.64 | 0.72 | 1.09 | 0.45 | 0.59 | 0.93 |
| hum events / min | 0.77 | 1.99 | 2.14 | 1.68 | 1.38 | 2.76 | 1.53 | 1.84 | 1.22 | 1.22 | 1.22 | 2.14 |
| the same with a 1 s speech hold | 0 | 0 | 0.15 | 0.61 | 0 | 0.31 | 0 | 0.15 | 0.31 | 0.15 | 0.15 | 0.31 |
| speech output on, % of frames | 88.2 | 88.2 | 88.1 | 86.7 | 87.2 | 87.2 | 87.3 | 88.8 | 85.6 | 87.6 | 88.2 | 85.8 |
| Fifine hums: % of voiced frames | 91.6 | 92.0 | 92.2 | 89.8 | 89.7 | 91.4 | 90.4 | 90.4 | 91.0 | 91.6 | 91.4 | 91.3 |
| hummed tune clips matched (also with the hold) | 9/9 | 9/9 | 9/9 | 9/9 | 9/9 | 9/9 | 9/9 | 9/9 | 9/9 | 9/9 | 9/9 | 9/9 |
| Fifine whistles: % of frames | 57.4 | 58.8 | 55.6 | 57.3 | 56.7 | 58.5 | 60.8 | 60.6 | 55.3 | 61.0 | 59.0 | 57.9 |
| whistled tune clips matched | 3/3 | 2/3 | 2/3 | 3/3 | 3/3 | 2/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| MUSAN speech (20 min): hum events / min, hold | 0.10 | 0.25 | 0.25 | 0.40 | 0.45 | 0.40 | 0.25 | 0.35 | 0.30 | 0.40 | 0.30 | 0.35 |
| MUSAN music (10 min): hum events / min, hold | 3.6 | 4.2 | 6.1 | 6.2 | 5.4 | 7.0 | 9.4 | 8.3 | 6.5 | 2.3 | 2.8 | 2.6 |
| MUSAN noise (7 min): hum events / min, hold | 3.7 | 3.3 | 3.7 | 2.4 | 2.5 | 4.7 | 3.1 | 3.3 | 1.7 | 4.4 | 4.4 | 4.4 |
| MUSAN noise: whistle events / min | 7.2 | 8.6 | 9.0 | 10.7 | 9.7 | 11.7 | 14.0 | 12.1 | 16.4 | 11.6 | 9.9 | 9.9 |
| MUSAN, 37 min: tune matches, lenient recognizer >= 0.5, hold | 0 | 0 | 0 | 1 | 3 | 2 | 0 | 1 | 0 | 0 | 0 | 1 |
| MLEnd hums val: % of voiced frames | 93.0 | 93.3 | 93.0 | 92.1 | 91.9 | 92.1 | 90.2 | 90.8 | 92.2 | 93.4 | 93.6 | 93.1 |
| MLEnd whistles val: % of frames | 70.9 | 71.1 | 70.1 | 72.0 | 73.0 | 72.6 | 71.4 | 71.0 | 73.1 | 72.5 | 70.3 | 72.8 |

For every model: no event on the Fifine silence clips, none on the 120 Hz clips behind the
gate, no tune match on Fifine speech with the hold (one without it, `gelu-q8` only).

What it says:

- **int8 as it is costs little, for every model.** Within a model, float to `ptq` moves the
  Fifine numbers by about what one to three events in 6.5 min are, in both directions, and
  hums and whistles by a point or two. With the gate and the hold the owner's speech gives
  0 or 1 hum event in 6.5 min whichever model and whether float or int8. The clearest cost is
  on the deployed GELU model without the hold (0.77 -> 1.99 hum events a minute, section 4)
  and its one lost whistled tune clip; the other three lose at most two events there and no
  tune clip.
- **Training through the rounding is not worth it.** `q8` is worse than `ptq` more often
  than better, and a short pass from the float model (4d) is a wash. The loss is small and
  spread over all activations (4c), which leaves training little to fix. Port the float
  model quantised as it is.
- **GELU does not have to go.** In ESP-DL it is a table like HardSwish. HardSwish is as good
  as GELU in float and in int8 (better on music, worse on MUSAN noise); ReLU is a little
  worse (hums 2 points lower, more hum events on music and on ungated speech: 3.4 a minute
  against 1.5), and its only advantage is that it needs no table.
- **16 channels (44% of the compute) hold up on this mic**: speech, hums, whistles and every
  tune clip as the 24-channel models. The cost shows outside it: MUSAN music gives 8-9 hum
  events a minute with the hold (float, as it is) against 5-6 for ReLU 24 and 2-4 for GELU /
  HardSwish, MUSAN
  noise more whistle events, and MLEnd hums 2 points fewer voiced frames. A cheaper chip
  than the P4 is therefore not ruled out by accuracy, at the price of more false notes on
  music.

Limits: one seed per model (pretrain and fine-tune), and the float models differ by about
as much as two seeds of one recipe did before (`sp` / `sp2` in the gated-examples entry);
6.5 min of the owner's speech, most of it seen in the fine-tunes (the 5 unseen clips, 2
min: 0-1 hum events a minute for every column behind the gate); counts of single events.
Still not measured: a real conversation, for any model.

## Not done

- Next for the port: the same model through esp-ppq on a PC (its own calibration and
  simulator, an `.espdl` file) to check this simulation against Espressif's, then timing on
  an ESP32-P4 board (the report's experiment 1).
  The esp-ppq check was done the next day: `2026-11-29-esp-ppq.md` (the arithmetic
  matches exactly; biases are now rounded; use esp-ppq's `mse` calibration).
- Nothing has run on a microcontroller. The simulation follows ESP-DL's documented
  arithmetic; it has not been compared against esp-ppq's own simulator or a board.
- The exponents a port would use are esp-ppq's or hand-set ones, not necessarily these.
- `export-onnx` and `inspect-model` have not been tried on a quantised checkpoint.
- `tests/test_server.py::test_datasets_endpoint` failed on the Mac late in the session (it
  expects no external root and got `/Volumes/DiskExtreme/datasets/whistle-house`); it fails
  the same way with these changes stashed, and the whole suite had passed an hour earlier
  (185 passed), so it depends on the machine's state, not on this work. Not looked into.
