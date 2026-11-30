# Compute platform for the whistle / hum detector (workload sizing + candidate chips, late 2026)

Notes written 2026-11-28. Local numbers come from a read-only script,
`research_notes/Whistle House product hardware plan/size_workload.py`
(run with `.venv/bin/python` from the repo root; nothing in the repo was changed), and from
`AGENTS.md`. Web numbers are cited inline.
"MAC" = one multiply-accumulate. "GMAC/s" = 10^9 MACs per second.

## 1. How big is the workload (Part A, measured from the code)?

### Takeaway
`harmonic_long` is a 76k-parameter network but a heavy one for a microcontroller: 8.9 M MACs per frame at 86 frames/s = **0.77 GMAC/s**, with a streaming state of **881k values (3.4 MB float32, 0.86 MB int8)**. The FFT and filterbank are small next to it (a few percent of the model), so the model, not the 4096-point FFT, decides the platform.

### Cited Findings
Front end (`stft_log`, 44.1 kHz, n_fft 4096, hop 512):
- 86.13 frames/s (11.61 ms per frame); window 92.9 ms; 2049 rFFT bins; **146 log bins**, 60.0 to 3952.5 Hz at 24 bins/octave — [size_workload.py](file://research_notes/Whistle%20House%20product%20hardware%20plan/size_workload.py), [stft.py](file://src/whistle_house/stages/transforms/stft.py)
- The filterbank matrix is 146 x 2049 but only **803 weights are non-zero**, and only FFT bins 5..377 (up to ~4.06 kHz) are used. numpy multiplies it densely (299k MACs per frame = 25.8 M MAC/s, more than the FFT); a port should use the sparse form (803 MACs per frame) — [size_workload.py](file://research_notes/Whistle%20House%20product%20hardware%20plan/size_workload.py)
- Per frame the transform also does a 4096-sample Hann multiply, |X|^2 on the bins, 146 log10 and a per-frame max (top_db 80) — [stft.py](file://src/whistle_house/stages/transforms/stft.py)

Model (`WhistleNet`, counted with the `speech` aux output for the harmonic archs; kernel 3x3, time-dilated only):

| arch | bins | input ch. | channels | blocks | receptive field (frames) | lookahead | params | MACs / frame | MACs / s | state values | state float32 | state int8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `small` (whistle only, stft_mel) | 128 | 1 | 16 | 4 | 31 | 0 | 7,330 | 0.907 M | 78 M | 57,600 | 225 kB | 56 kB |
| `harmonic` | 146 | 17 | 24 | 5 | 63 | 12 | 31,277 | 3.636 M | 313 M | 215,204 | 841 kB | 210 kB |
| `harmonic_deep` | 146 | 17 | 24 | 10 | 125 | 12 | 63,437 | 7.426 M | 640 M | 432,452 | 1.69 MB | 422 kB |
| **`harmonic_long`** | 146 | 17 | 24 | 12 | 253 | 32 | 76,301 | **8.942 M** | **770 M** | 880,964 | **3.44 MB** | **860 kB** |
| `large` (reference) | 128 | 1 | 48 | 10 | 125 | 16 | 188,738 | 23.96 M | 2,063 M | 749,824 | 2.93 MB | 732 kB |

— [size_workload.py](file://research_notes/Whistle%20House%20product%20hardware%20plan/size_workload.py), [model.py](file://src/whistle_house/ml/model.py)

- `harmonic_long` per block: 3x3 conv 24->24 over 146 bins = 756,864 MACs (first block 17->24: 536,112 + 59,568 for its 1x1 skip); the `freq_context` 48->24 layer is 1,152 MACs; heads: salience 7,008, presence 144. So 99% of the cost is the twelve 3x3 convolutions — [size_workload.py](file://research_notes/Whistle%20House%20product%20hardware%20plan/size_workload.py)
- State = each block's last `2 x dilation` input frames (24 x 146 values per frame). The two dilation-32 blocks hold 224,256 values each = 51% of the state — [size_workload.py](file://research_notes/Whistle%20House%20product%20hardware%20plan/size_workload.py)
- Working activations for a one-frame step are small: about 9.5k values (37 kB float32). Weights: 298 kB float32, 75 kB int8; the exported ONNX file is 401 kB — [size_workload.py](file://research_notes/Whistle%20House%20product%20hardware%20plan/size_workload.py)
- `HarmonicStack` has no parameters: 17 channels x 146 bins of gather + linear interpolation per frame (about 2.5k multiplies), plus a per-frame minimum — [model.py](file://src/whistle_house/ml/model.py)
- Measured on the Pi 5 (Cortex-A76, one thread, ONNX Runtime, float32): `harmonic_long` model alone 12.4 ms per 8 frames; whole pipeline with a seven-profile `adaptive_gate`, speech hold and three tunes 15.8 ms median / 18.5 ms p95 per 4096-sample chunk (93 ms of audio), "17% of a core"; the `serve` process uses 214 MB resident — [AGENTS.md](file://AGENTS.md)
- `adaptive_gate` evaluates, per frame and per (profile, bin), one exp, two normal CDFs and one log in float64: with 7 profiles x 146 bins that is about 4,100 transcendental calls per frame (~350k per second). On the Pi the gate plus speech output cost "about 1 ms per chunk" — [adaptive_gate.py](file://src/whistle_house/stages/filters/adaptive_gate.py), [AGENTS.md](file://AGENTS.md)
- `score_align` (dynamic programming) costs ~2-9 ms per finished note for 3 tunes on a Mac and has not been timed on the Pi; it only runs when a note ends — [AGENTS.md](file://AGENTS.md)
- On this Mac (M2 Pro, one thread, ONNX Runtime): `harmonic_long` 3.22 ms per 8 frames, 0.74 ms for 1 frame; numpy rFFT-4096 20 us; dense filterbank multiply 13 us — [size_workload.py](file://research_notes/Whistle%20House%20product%20hardware%20plan/size_workload.py)

### Inferences
- **Sanity check of the MAC count:** 8 frames x 8.942 M = 71.5 M MACs in 12.4 ms on the Pi 5 = 5.8 GMAC/s effective for float32 ONNX Runtime on one A76 at 2.4 GHz. That is a believable figure (roughly a third of the core's theoretical NEON FMA peak), so the MAC count and the timing agree. The same sum on the M2 Pro gives 22 GMAC/s.
- **The effective rate on the Pi is not pure convolution.** The export computes GELU through `Erf` (12 x 3,504 erf calls per frame) and copies the whole 3.4 MB state in and out of every call. Scaling the Pi number to other cores by "MACs" therefore over-counts convolution work a little; scaling it by "same software, slower core" is the safer method for Linux boards.
- **In units of a Pi 5 core:** the whole pipeline is 0.17 of an A76 core. To run the present Python + ONNX Runtime stack with 2x margin a platform needs about 0.35 Pi-5-core of single-thread float performance (or usable multi-threading), and ~250 MB of RAM.
- **FFT cost on an MCU is small.** A 4096-point real FFT is a 2048-point complex FFT plus a fix-up pass. From the ESP-DSP table below, that is about 0.14-0.22 M cycles on an ESP32-S3, plus roughly 0.1 M cycles for window, power, sparse filterbank and logs: ~0.3 M cycles per frame, ~25 M cycles/s, **about 10% of one 240 MHz core** (my estimate from the 1024-point figures; about 8% of a 400 MHz ESP32-P4 core, whose float FFT is slower per cycle). Buffers are about 50 kB.
- **A cheaper front end with the same output grid exists:** decimate 44.1 kHz by 4 (11.025 kHz, Nyquist 5.5 kHz > 4 kHz) and use n_fft 1024, hop 128. Bin spacing (10.77 Hz), window length (92.9 ms) and frame rate (86.13/s) are identical, so the model input is the same up to the anti-alias filter; the FFT becomes ~4x cheaper (about 3% of an ESP32-S3 core). Needs a parity test against `stft_log`, and possibly a short fine-tune. A MEMS mic at 16 kHz with n_fft 1486 would not be a power of two; 48 kHz / 4 = 12 kHz with n_fft 1024 changes the grid and needs retraining.
- **`adaptive_gate` needs care on an MCU.** ~350k exp / erf / log calls per second at a few hundred cycles each is tens of percent of a 240 MHz core if ported literally. A lookup table per (profile, bin) or evaluating the likelihood every 4th frame (the belief moves over seconds) makes it negligible. On Linux SoCs it is already negligible.
- **`score_align` is bursty, not continuous**, and a match already waits ~0.75 s after the last note, so a C port can run at low priority on a second core. No measurement exists for an MCU.
- **The streaming state is the RAM problem, not the weights.** 0.86 MB int8 does not fit the 512 kB internal RAM of an ESP32-S3 / ESP32-S31 or an RP2350; it must live in PSRAM (the per-frame traffic is small: each block reads 3 frames and writes 1, about 170 kB per frame in int8 = 15 MB/s). A ring buffer per block is required; shifting the windows each frame would move ~0.9 MB per frame.

### Gaps
- No measurement of this pipeline on any core other than the A76 and the M2 Pro. Every other platform figure below is scaled.
- `score_align` has never been timed on the Pi, let alone an MCU.
- int8 accuracy of `harmonic_long` is unknown: no quantised model has been trained or evaluated in the repo.

## 2. Which operators does the model use, and are any awkward for int8 or for MCU runtimes?

### Takeaway
Everything is standard except GELU (exported as `Erf`), which TFLite Micro and ESP-DL do not list, and the way the ONNX export carries state (13 state inputs / outputs with Concat / Slice). A port should replace GELU (ReLU / HardSwish, or an int8 lookup table), move `HarmonicStack` and the state ring buffers into C, and present each block to the runtime as a plain 3x3 convolution on a 3-frame-high input: then dilation disappears from the graph.

### Cited Findings
- The exported `harmonic_long` graph has 568 nodes: 26 `Conv` (12 block convs + 12 `freq_context` 1x1 + block-0 skip + salience; BatchNorm is folded), 12 `Erf` (GELU), 13 `ReduceMean` + 13 `ReduceMax` (pool over frequency), 14 `Gather` + 1 `Where` + 1 `ReduceMin` (`HarmonicStack`), 12 `Pad`, 38 `Concat` / 24 `Slice` (state handling), 2 `MatMul`, 2 `Sigmoid` — [size_workload.py](file://research_notes/Whistle%20House%20product%20hardware%20plan/size_workload.py), [export.py](file://src/whistle_house/ml/export.py)
- Each block: causal 3x3 conv dilated in time only -> BatchNorm -> GELU -> (mean + max over all bins -> 1x1 conv 48->24 -> broadcast add) -> residual add — [model.py](file://src/whistle_house/ml/model.py)
- TFLite Micro's op resolver has Conv2D, DepthwiseConv2D, Mean, ReduceMax, ReduceMin, Gather, SelectV2, FullyConnected, Concatenation, StridedSlice, Pad, Logistic, HardSwish, Relu, LeakyRelu and resource variables, but **no GELU or Erf** — [tflite-micro micro_mutable_op_resolver.h](https://raw.githubusercontent.com/tensorflow/tflite-micro/main/tensorflow/lite/micro/micro_mutable_op_resolver.h)
- ESP-DL lists 68 tested operators in int8 and int16, including Conv (1-D/2-D, groups 1 or depthwise), Relu, HardSwish, Sigmoid, ReduceMean, ReduceMax, ReduceMin, GlobalAveragePool, Add, Mul, Concat, Slice, Gather, Pad, MatMul, Gemm, GRU, LSTM. **Gelu, Erf, Where and GlobalMaxPool are not listed**, and the list does not mention dilation for Conv — [ESP-DL operator_support_state.md](https://github.com/espressif/esp-dl/blob/master/operator_support_state.md)
- ESP-DL has a documented streaming path: `espdl_quantize_torch(..., auto_streaming=True)` makes ESP-PPQ insert `StreamingCache` nodes (sliding windows of past frames) before convolutions and pooling, with dilation feeding the window size; the tutorial model is a TCN; the runtime keeps the state between `model->run()` calls. Multi-input / multi-output streaming and chip latency are not covered — [ESP-DL: how to deploy streaming models](https://docs.espressif.com/projects/esp-dl/en/latest/tutorials/how_to_deploy_streaming_model.html)
- On an STM32N6, operators the NPU cannot take fall back to the CPU (a university case study found Softmax and LayerNorm doing so), and the NPU is only used when the generate command asks for Neural-ART — [STM32N6 NPU deployment, Politecnico di Milano](https://giacomocolosio02.github.io/stm32n6-docs/results_page.html), [ST community thread](https://community.st.com/edge-ai-134/model-inference-on-stm32n6570-dk-much-slower-than-reported-3-6-s-vs-20-ms-158586)

### Inferences
- **GELU:** in int8 any activation is a 256-entry table, so it is free where the runtime allows a LUT, and a retrain with ReLU or HardSwish is the portable route (both are in TFLite Micro and ESP-DL). On NPUs (Neural-ART, Ethos-U, RKNN, Sophgo TPU) an unsupported activation between every convolution would force 12 CPU fallbacks per frame, which defeats the accelerator: retrain without GELU for those.
- **Dilated conv:** only time is dilated. In streaming form the three taps are frames t, t-d, t-2d out of a ring buffer, so the runtime only needs an ordinary 3x3 "valid in time, same in frequency" conv on a 3 x 146 x 24 input. No runtime-side dilation support is needed, and CMSIS-NN / NNoM / microTVM / ExecuTorch all have that op.
- **`freq_context` (mean + max over 146 bins, dense 48->24, broadcast add):** Mean and ReduceMax exist in TFLite Micro and ESP-DL; where global max pooling is missing it is a 1 x 146 MaxPool. In int8 the mean and max of one tensor share its scale, so quantisation is clean.
- **`HarmonicStack`:** fixed gathers + interpolation; simplest done in C before the model (17 x 146 bytes per frame) rather than as Gather / Where ops.
- **Residual adds over 12 blocks** need quantisation-aware training for a stable int8 residual stream; the per-frame dB input (80 dB range) quantises to ~0.3 dB steps, which is finer than the gate's soft threshold.
- **ESP-DL's quantiser uses power-of-two scales** (my understanding of ESP-PPQ's default for ESP targets; not checked in this session), which is why its kernels are fast and why QAT matters more there.
- Risk: if ESP-DL's `StreamingCache` shifts its window on every call rather than using a ring buffer, the two dilation-32 caches alone would move ~0.45 MB per frame (~40 MB/s), which is too much for ESP32-S3 PSRAM. Check the implementation before relying on `auto_streaming`.

### Gaps
- Operator lists for Ethos-U (Vela), Neural-ART, eIQ Neutron, RKNN (RV1106) and the Sophgo TPU were not fetched; "GELU unsupported" on those is my expectation, not a cited fact.
- Whether ESP-DL Conv accepts a dilation attribute (not needed with the ring-buffer formulation).
- No accuracy data for a ReLU / HardSwish or int8 version of the model.

## 3. What throughput can each class of chip actually deliver (published benchmarks scaled to MACs/s)?

### Takeaway
Published Espressif numbers put an ESP32-S3 at 0.14-0.28 GMAC/s (TFLite Micro + ESP-NN) or ~0.85 GMAC/s (ESP-DL), and an ESP32-P4 at 0.47-0.70 GMAC/s (ESP-NN) or ~2.4-2.6 GMAC/s (ESP-DL), all int8. Against 0.77 GMAC/s that means: S3 cannot run `harmonic_long` with margin under either runtime; P4 can, by about 3x, only if the ESP-DL figures carry over to this model's layer shapes. The spread between the two runtimes is 3-5x, so a one-day timing test on a P4 board is worth more than further desk research.

### Cited Findings
- TFLite Micro person detection (Visual Wake Words, int8), `invoke()` time with ESP-NN: ESP32-S3 at 240 MHz **54 ms** (47 ms with internal RAM only; 2300 ms without ESP-NN); ESP32-P4 at 360 MHz 73 ms; **ESP32-S31 at 320 MHz 72 ms**; ESP32 380 ms; ESP32-C3 at 160 MHz 426 ms — [esp-nn README](https://github.com/espressif/esp-nn)
- MobileNetV3-Small int8 224x224 with ESP-NN: P4 at 400 MHz 388 ms single core / 253 ms dual core; S3 729 / 690 ms. YOLO11n int8 192x192: P4 620 ms / 417 ms dual; S3 1253 / 1053 ms. Tensor arena in PSRAM (P4: 200 MHz hex PSRAM; S3: 80 MHz octal PSRAM, 64 kB data cache) — [esp-nn README](https://github.com/espressif/esp-nn)
- ESP-NN kernels use the S3's vector instructions and the P4's PIE / QACC SIMD; **the ESP32-S31 shares the P4 kernels**; ESP32-C3 gets generic optimisations only and the C6 is not mentioned — [esp-nn README](https://github.com/espressif/esp-nn)
- ESP-DL YOLO11n int8: ESP32-S3 640x640 3906 ms, 320x320 961.5 ms; ESP32-P4 640x640 **1366 ms**, 320x320 **312.5 ms** (S3: 240 MHz, octal PSRAM 80 MHz; P4: 400 MHz, 256 kB L2 cache, PSRAM at 250 MHz; the page does not say how many cores were used) — [ESP-DL coco_detect README](https://github.com/espressif/esp-dl/blob/master/models/coco_detect/README.md)
- ESP-DSP, CPU cycles: complex float FFT `dsps_fft2r_fc32` 1024 points: ESP32-S3 97,847, ESP32-P4 126,053; radix-4 `dsps_fft4r_fc32` 1024 points: S3 64,482, P4 89,820; int16 `dsps_fft2r_sc16` 1024 points: S3 15,623, P4 17,523; `dsps_dotprod_f32` 256 points: S3 432, P4 1,319; `dsps_dotprod_s16`: S3 307, P4 208; decimating FIR (1024 samples, 256 taps, /4): S3 115,499, P4 339,796 — [ESP-DSP benchmarks](https://docs.espressif.com/projects/esp-dsp/en/latest/esp32/esp-dsp-benchmarks.html)
- micro_wake_word (the Home Assistant / ESPHome wake word engine on ESP32-S3): 16 kHz audio, 40 features from 30 ms windows every 10 ms, MixConv depthwise models, int8 streaming, one inference every 30 ms; the README gives no latency or size figures — [micro-wake-word README](https://github.com/OHF-Voice/micro-wake-word)
- A guide reports ~30 ms for a DS-CNN keyword model on ESP32-S3 with ESP-NN, and ~80 ms for person detection (secondary source; its own figures are inconsistent) — [applied-ee ESP32 inference notes](https://applied-ee.github.io/embedded/docs/edge-ai/tinyml/esp32-inference/)
- Home Assistant Voice Preview Edition: ESP32-S3 with 16 MB flash and 8 MB octal PSRAM running ESPHome, plus an XMOS XU316 that does echo cancellation, noise suppression and gain control for a two-microphone array — [CNX Software](https://www.cnx-software.com/2024/12/20/59-voice-preview-edition-adds-an-offline-smart-speaker-to-your-home-assistant-server/), [Voice PE datasheet](https://voice-pe.home-assistant.io/resources/home_assistant_voice_preview_edition_datasheet_v1_1.pdf)
- XMOS XU316 (xcore.ai): vendor figures of 51.2 GMACC/s peak at 8 bit and 40.96 GMACC/s sustained at 800 MHz, 256-bit vector unit, 16 logical cores — [DigiKey XU316 product highlight](https://www.digikey.co.uk/en/product-highlight/x/xmos/xu316-xcore-ai-microcontroller-ics)
- STM32N6 (Cortex-M55 at 800 MHz + Neural-ART NPU, 600 GOPS): YAMNet-1024 audio model (64x96 input, int8) 9.9 ms per inference on the STM32N657 Discovery kit — [ST wiki: STM32Cube.AI model performances](https://wiki.st.com/stm32mcu/wiki/AI:STM32Cube.AI_model_performances)
- NXP MCX N947 eIQ Neutron NPU: "up to 42 times faster" than the Cortex-M33 core alone (vendor claim) — [NXP community](https://community.nxp.com/t5/MCX-Microcontrollers-Knowledge/MCXN947-How-to-Train-and-Deploy-Customer-ML-model-to-NPU/ta-p/1899497)
- Silicon Labs MVP accelerator: "up to 8x faster inferencing" than the Cortex-M core (vendor slide, MVP parts in general); the SiWx917 Wi-Fi 6 SoC has a Cortex-M4 at up to 180 MHz with an AI/ML accelerator behind the CMSIS-NN interface — [Silicon Labs blog](https://www.silabs.com/blog/wi-fi-6-solution-features-ai-ml-accelerator-for-edge-ai), [Silicon Labs blog: lightweight acceleration](https://www.silabs.com/blog/edge-ai-compute-in-mcus-lightweight-acceleration-often-wins)
- RP2040 (Cortex-M0+) person detection in TFLite Micro: 824 ms, 588 ms with dual-core CMSIS-NN convs; no RP2350 number found — [Raspberry Pi news](https://www.raspberrypi.com/news/a-big-bang-update-for-tensorflow-lite-for-microcontrollers/)
- Cortex-A53 float convolution anchor: ncnn on a Raspberry Pi 3B+ (A53, 1.4 GHz): squeezenet 125.6 ms on one thread; 4 threads: squeezenet 85.2 ms, mobilenet 108.7 ms, mobilenet_int8 67.0 ms, resnet18 271.9 ms, resnet18_int8 160.1 ms — [ncnn benchmark README](https://raw.githubusercontent.com/Tencent/ncnn/master/benchmark/README.md)
- Raspberry Pi 5 Geekbench single-core score 774 at 2.4 GHz — [Raspberry Pi: benchmarking Pi 5](https://www.raspberrypi.com/news/benchmarking-raspberry-Pi-5/)
- Luckfox Pico RV1103 / RV1106 NPU: 0.5 TOPS with int8 (1 TOPS quoted for int4 or for the G3 part), supports int4 / int8 / int16; RKNN on RV1106 often returns NC1HWC2 tensors — [CNX Software](https://www.cnx-software.com/2024/06/21/luckfox-pico-ultra-micro-development-board-features-mipi-csi-wifi-6-ethernet-poe-gpio-headers), [rknn-runtime crate notes](https://docs.rs/crate/rknn-runtime/0.1.1)

### Inferences
Converting the published model timings into int8 convolution throughput (MAC counts are my estimates from the model papers and Ultralytics' published 6.5 GFLOPs for YOLO11n at 640 = 3.25 GMACs, scaled by input area; they were not fetched in this session):

| Platform, runtime | Basis | int8 throughput |
|---|---|---|
| ESP32-S3, TFLM + ESP-NN | person detection ~7.5 M MACs / 47-54 ms | 0.14-0.16 GMAC/s |
| ESP32-S3, TFLM + ESP-NN | YOLO11n-192 ~0.29 GMACs / 1.25 s (1.05 s dual) | 0.23 (0.28) GMAC/s |
| ESP32-S3, ESP-DL | YOLO11n-640 3.25 GMACs / 3.9 s; -320 0.81 / 0.96 s | 0.83-0.85 GMAC/s |
| ESP32-P4, TFLM + ESP-NN | YOLO11n-192 / 0.62 s (0.42 s dual) | 0.47 (0.70) GMAC/s |
| ESP32-P4, ESP-DL | YOLO11n-640 / 1.37 s; -320 / 0.31 s | 2.4-2.6 GMAC/s |
| ESP32-S31 (one SIMD core, 320 MHz) | person detection 72 ms = P4 at 360 MHz; P4 kernels | about one P4 core x 0.8: roughly 0.4 (ESP-NN) to 1.0-2.0 (ESP-DL) GMAC/s |

- YOLO-style 3x3 convolutions with tens of channels are the right proxy for this model (99% of its MACs are 3x3 convs, 24 -> 24 channels); the depthwise-heavy MobileNet figures understate what the SIMD units do on it. But this model's layers are tiny (1 x 146 positions) and run 86 times a second, so per-call overhead weighs more, and 24 channels fill one and a half 16-lane vectors: expect somewhat less than the YOLO-derived rate. Treat every row as +/- 2x.
- The 3-5x gap between ESP-NN (TFLite quantisation, per-channel multipliers) and ESP-DL (its own quantisation and kernels) is the biggest uncertainty in the whole comparison.
- Cortex-A53 at 1 GHz (Pi Zero 2 W, CM0, SG2000/SG2002's Arm core): ncnn's squeezenet figure (about 0.35 GMACs in 125.6 ms at 1.4 GHz) implies ~2.8 GMAC/s per core for a well-tuned float runtime, so ~2 GMAC/s at 1 GHz. ONNX Runtime on the Pi 5 only reaches 5.8 GMAC/s on this model, far below what ncnn-class code would get from an A76, so the present stack is the slower of the two ways to estimate: by core ratio (an A53 at 1 GHz is roughly 1/6 to 1/8 of an A76 at 2.4 GHz per thread; my estimate, no direct benchmark found) the 15.8 ms chunk becomes 95-126 ms per 93 ms of audio, i.e. **about real time on one core with no margin**; by MACs with an efficient runtime it would be ~40% of one core.
- Cortex-A7 at 1.2 GHz (RV1103 / RV1106, single core) is slower again than an A53 at 1 GHz for NEON float (my estimate: 0.5-0.7x): the current stack would run at 1.5-2.5x real time, so the CPU alone cannot do it; the NPU must.
- Cortex-M33 without Helium (RP2350 at 150 MHz, BK7258, RTL8721Dx-class cores) and single-core RISC-V without vector int8 kernels (ESP32-C5 / C6 / C61 / H4, BL616 / BL618): the ESP32-C3's 426 ms person detection against the S3's 54 ms shows the size of the gap (8x for a 1.5x clock difference). These parts are at or below ~0.05 GMAC/s: more than 10x short of `harmonic_long` and short of `harmonic` too.
- NPUs (Neural-ART 600 GOPS, RV1106 0.5 TOPS, SG2002 1 TOPS, Ethos-U55, XMOS VPU) have nominal rates hundreds of times the 0.77 GMAC/s needed; for them the question is operator mapping and per-call overhead at 86 calls/s, not raw speed.

### Gaps
- No published MAC/s figure for float convolution on ESP32-S3 / P4 (the ESP-DSP float dot product is 1.7 cycles per MAC on the S3 but 5.2 on the P4, which suggests float32 inference on the P4 would be several times slower than int8; no model-level float benchmark was found).
- micro_wake_word latency and model MACs on the S3 are not published in its README.
- No RP2350, BL618, BK7258, RTL8721Dx / RTL8730E, nRF54H20, Apollo510, Alif or PSOC Edge inference benchmarks were found in this session; MLPerf Tiny tables were not fetched.
- No RV1106 / SG2002 NPU timing for a small streaming model; RKNN benchmark tables found cover RK35xx parts.
- No direct Pi Zero 2 W vs Pi 5 single-thread benchmark number (Geekbench does not run in 512 MB).
- ESP-DL benchmark core count is not stated.

## 4. What are the candidate platforms (specs, radio, audio, modules, price, availability)?

### Takeaway
Only Espressif offers the combination wanted here: Wi-Fi, a vector unit with maintained int8 kernels, cheap pre-certified radio modules and open tooling. The ESP32-P4 (no radio; pair with an ESP32-C6 / C5 module) is about $4-5 for the chip; the new single-chip ESP32-S31 (Wi-Fi 6, mass production July 2026) is about $4.2-4.5 but its module certification could not be confirmed. Linux options are cheap on paper ($8-15 boards) but the Raspberry Pi ones are supply-constrained in 2026 and the Rockchip / Sophgo ones have no certified module that I could find.

### Cited Findings
Espressif:
- **ESP32-S3-WROOM-1-N16R8** (dual LX7 240 MHz with vector instructions, 2.4 GHz Wi-Fi 4 + BLE 5, 16 MB flash, 8 MB PSRAM): distributor listings of about $5.16-5.85 at 1 and $3.53-4.41 at 100; DigiKey US reel (1,950) about $4.21 each; DigiKey regional single prices vary widely (EUR 5.6-5.75; about US$10.4 on the Canadian page); 8-week lead time shown — [Findchips](https://www.findchips.com/search/ESP32-S3-WROOM-1-N16R8), [DigiKey US](https://www.digikey.com/en/products/detail/espressif-systems/ESP32-S3-WROOM-1-N16R8/16162642), [DigiKey IE](https://www.digikey.ie/en/products/detail/espressif-systems/ESP32-S3-WROOM-1-N16R8/16162642)
- **ESP32-P4** (dual RISC-V 400 MHz with PIE SIMD, no radio): ESP32-P4NRW32 at LCSC about $5.21 at 1 and $4.13 at 100+ (another snapshot $5.85 / $4.60); forum reports (July 2026) say P4NRW32 is end-of-life and **P4NRW32X (chip revision v3) is the part in mass production** (JLCPCB lists it) — [LCSC](https://www.lcsc.com/product-detail/C22387510.html), [esp32.com forum](https://esp32.com/viewtopic.php?p=155436), [JLCPCB](https://jlcpcb.com/partdetail/EspressifSystems-ESP32P4NRW32X/C54540373)
- Waveshare **ESP32-P4-Module** (P4 + ESP32-C6 over SDIO for 2.4 GHz Wi-Fi 6 / BLE 5, 16 or 32 MB flash, optional IPEX antenna version): $9.99-10.99; no certification stated — [Waveshare](https://www.waveshare.com/product/esp32-p4-module.htm)
- **ESP32-C6** modules (single RISC-V, 2.4 GHz Wi-Fi 6 + BLE + 802.15.4): ESP32-C6-MINI-1 4 MB $2.50, "FCC/CE-RED/SRRC certified"; ESP32-C6-WROOM-1 16 MB $3.50 — [SparkFun C6 MINI](https://www.sparkfun.com/esp32-c6-mini-module-4mb-pcb-antenna.html), [SparkFun C6 WROOM](https://www.sparkfun.com/esp32-c6-wroom-module-16mb-pcb-antenna.html)
- **ESP32-C5**: single-core RISC-V up to 240 MHz, dual-band (2.4 + 5 GHz) Wi-Fi 6, BLE 5, 802.15.4; ESP32-C5-WROOM-1 / -1U modules; mass production April 2025, devkit $15 at launch — [Mouser](https://www.mouser.in/espressif-esp32-c5-wroom-1-esp32-c5-wroom-1u-modules), [CNX Software](https://cnx-software.com/2025/04/30/esp32-c5-mass-production-esp32-c5-devkitc-1-board/?amp=1)
- **ESP32-S31** (announced in mass production 2026-07-27): dual-core RISC-V up to 320 MHz, **one core with a 128-bit SIMD data path**, 40 MHz low-power coprocessor, 512 kB SRAM, 250 MHz DDR PSRAM, 2.4 GHz Wi-Fi 6, Bluetooth 5.4 (LE Audio + Classic), 802.15.4, gigabit Ethernet MAC, two I2S controllers, up to 60 GPIO; sold through Espressif's AliExpress store — [Espressif news](https://www.espressif.com/en/news/ESP32_S31_Mass_Production)
- ESP32-S31-WROOM-3 module: 8 / 16 / 32 MB flash, up to 16 MB octal PSRAM, 22 x 30 x 3.5 mm, datasheet still preliminary (v0.1); boards: ESP32-S31-Korvo-1 (multimedia / audio) and ESP32-S31-Function-CoreBoard-1 — [Espressif datasheet](https://documentation.espressif.com/esp32-s31-wroom-3_datasheet_en.pdf), [Mouser](https://www.mouser.in/new/embedded-solutions/wireless-rf-modules/espressif-esp32-s31-wroom-3-modules/n-6f8wsZ2q60ym), [LinuxGizmos](https://linuxgizmos.com/esp32-s31-development-boards-bring-wi-fi-6-audio-camera-and-hmi-features/)
- ESP32-S31 price: a Hackster headline says it "launches at $4.51"; a reader comment on CNX Software puts the ESP32-S31NRV16 chip at about $4.20 before flash. Both unverified — [Hackster](https://www.hackster.io/news/espressif-s-esp32-s31-dual-core-edge-smarts-microcontroller-hits-the-mainstream-launches-at-4-51-f616e6fc1716.amp), [CNX Software](https://www.cnx-software.com/2026/11/07/waveshare-esp32-s31-zero/)
- **ESP32-E22**: an Espressif release of 2026-06-12 calls it Wi-Fi 6E certified with an open-source Linux driver (a radio co-processor, not an application MCU). **ESP32-H4**: March 2026 release, low-power platform, samples on request (no Wi-Fi) — [Espressif newsroom](https://www.espressif.com/en/company/newsroom/news?page=0%2C0%2C2)

Raspberry Pi:
- **Pi Zero 2 W** (RP3A0: quad Cortex-A53 1 GHz + 512 MB LPDDR2 in one package, 2.4 GHz Wi-Fi 4 + BLE): MSRP still $15 but "sold out almost everywhere for months" in 2026, pre-orders from $22.90, street listings around $33; Raspberry Pi attributes it to memory supply; in production "until at least January 2028" per the DigiKey listing — [raspberry.tips, 2026-09-14](https://raspberry.tips/en/raspberrypi-infos/raspberry-pi-zero-2-w-alternative-sold-out), [Rokland](https://store.rokland.com/collections/vendors/products/raspberry-pi-zero-2-w), [DigiKey](https://www.digikey.com/en/product-highlight/r/raspberry-pi/raspberry-pi-zero-2-w)
- **Compute Module Zero (CM0)** (RP3A0 on a castellated module; 0 / 8 / 16 GB eMMC; optional Wi-Fi 4 + BT 4.2 with u.FL): shown September 2025 "from $18", China only; as of April 2026 the only official reseller is EDATEC (industrial, China) and it is "still not sold in the rest of the world"; AliExpress resellers ask $33-35 for 8 GB + wireless, $53-58 for 16 GB — [CNX Software, 2026-04-27](https://www.cnx-software.com/2026/04/27/raspberry-pi-cm0-system-on-module-is-now-sold-for-33-and-up-on-aliexpress/), [Hackster](https://www.hackster.io/news/raspberry-pi-unveils-the-18-compute-module-0-but-only-for-chinese-customers-for-now-913bf59ab6cc), [Jeff Geerling](https://www.jeffgeerling.com/blog/2025/cm0-new-raspberry-pi-you-cant-buy/)
- **RP2350** (dual Cortex-M33 or RISC-V, 150 MHz): RP2350A $1.10; Pico 2 $5, **Pico 2 W $7** (Infineon CYW43439: 2.4 GHz Wi-Fi 4 + BT 5.2); production lifetime to at least **January 2040**; the RM2 radio module is Raspberry Pi's route for products — [Tom's Hardware](https://tomshardware.com/raspberry-pi/raspberry-pi-pico/raspberry-pi-pico-2s-rp2350-soc-goes-on-general-sale), [Raspberry Pi microcontrollers product guide](https://pip-assets.raspberrypi.com/categories/1358-product-guides/documents/RP-009950-MM-1-Raspberry%20Pi%20Microcontrollers%20product%20guide.pdf), [Raspberry Pi news](https://www.raspberrypi.com/news/raspberry-pi-pico-2-w-on-sale-now/)

Cheap Linux SoCs with DDR in the package:
- **Rockchip RV1103** (Luckfox Pico: Cortex-A7 + RISC-V MCU + 0.5 TOPS NPU, 64 MB DDR2): $6.99-7.99. **RV1106** G2 (128 MB, 0.5 TOPS) / G3 (256 MB, 1 TOPS): Core1106 solderable module (112 castellated pins) $15.99 with Wi-Fi 6 + BT 5.2 as an add-on; Luckfox Pico Ultra W has 2.4 GHz Wi-Fi 6 + BT 5.2 on board ($17.99-29.99 in 2024, Waveshare now lists $40.99-85.99 for the Ultra range) — [Waveshare Luckfox Pico](https://waveshare.com/luckfox-pico.htm), [CNX Software: RV1106 module](https://www.cnx-software.com/2025/01/21/solderable-rockchip-rv1106-system-on-module-features-112-castellated-pins-offers-wifi-6-and-bluetooth-5-2-connectivity/), [CNX Software: Pico Ultra](https://cnx-software.com/2024/06/21/luckfox-pico-ultra-micro-development-board-features-mipi-csi-wifi-6-ethernet-poe-gpio-headers)
- **Sophgo SG2002** (Milk-V Duo 256M: C906 1 GHz + C906 700 MHz, or Cortex-A53 1 GHz instead of the big C906; 256 MB; TPU 1.0 TOPS int8): $7.99, no radio on board. **SG2000** (Milk-V Duo S: same cores, 512 MB, TPU 0.5 TOPS, optional Wi-Fi 6 + BT 5): from $9.90. The A53 and the 1 GHz C906 cannot run at the same time — [electronics-lab](https://electronics-lab.com/milk-v-duo-256m-is-an-sg2002-powered-multi-architecture-sbc-priced-at-7-99), [Milk-V Duo S](https://milkv.io/duo-s), [CNX Software](https://www.cnx-software.com/2024/03/25/duo-s-risc-v-arm-sbc-features-sophgo-sg2000-soc-ethernet-wifi-6-and-bluetooth-5-connectivity/?amp=1)
- **Allwinner V821**: 32-bit RISC-V CPU (1.0-1.2 GHz depending on source) + 600 MHz RISC-V MCU, 64 MB DDR2 in package, **integrated 2.4 GHz Wi-Fi 4** (1T1R; DTIM10 180 uA); a camera SoC; Avaota F1 is a coin-sized board. Successor V861: dual 64-bit RISC-V, 128 MB DDR3L — [CNX Software](https://www.cnx-software.com/2025/04/17/avaota-f1-a-tiny-camera-board-based-on-allwinner-v821-risc-v-soc-with-built-in-wifi-and-64mb-ddr2/?amp=1), [V821 brief](https://whycan.com/files/members/3/V821_Brief_V0.90_EN.pdf), [CNX Software: V861](https://www.cnx-software.com/2026/01/04/allwinner-v861-dual-core-64-bit-risc-v-ai-camera-sip-features-128mb-ddr3l-4k-h-265-h-264-video-encoder/)

Cortex-M with ML acceleration (none has Wi-Fi except where noted):
- **STM32N657** (Cortex-M55 800 MHz + Neural-ART, ROMless): DigiKey $17.81 at 1, about $11.4-12.5 at 500 depending on package; 15-week lead time on some — [DigiKey STM32N657Z0H3Q](https://www.digikey.com/en/products/detail/stmicroelectronics/STM32N657Z0H3Q/25935643), [DigiKey STM32N657L0H3Q](https://www.digikey.com/en/products/detail/stmicroelectronics/STM32N657L0H3Q/25935641)
- **Alif Ensemble**: E7 (two M55 + two A32 + two Ethos-U55) about $21-22 at 1 and $17.2-17.5 at 1,000+ at a third-party reseller; E3 part numbers are AE302F80F55D5xx (no price found) — [X-On](https://www.xonelec.com/mpn/alifsemiconductor/ae722f80f55d5ast), [Keil device list](https://keil.arm.com/subfamily/alif-semiconductor-ensemble-e3)
- **Infineon PSOC Edge E84**: Cortex-M55 400 MHz with Helium + Ethos-U55, plus Cortex-M33 200 MHz with NNLite; the AI kit adds an AIROC CYW55513 Wi-Fi / Bluetooth combo as a separate chip — [Future Electronics](https://www.futureelectronics.com/ftm/ai-edge-solutions/infineon-psoc-edge-e84-microcontroller/), [Infineon AI kit brief](https://www.infineon.com/assets/row/public/documents/30/45/infineon-psoc-edge-e84-ai-kit-product-brief.pdf)
- **Silicon Labs SiWx917**: the one part in this group with integrated Wi-Fi (Wi-Fi 6), Cortex-M4 up to 180 MHz plus an AI/ML accelerator — [Silicon Labs](https://www.silabs.com/blog/wi-fi-6-solution-features-ai-ml-accelerator-for-edge-ai)
- **NXP MCX N947**: Cortex-M33 + eIQ Neutron NPU (see section 3) — [NXP community](https://community.nxp.com/t5/MCX-Microcontrollers-Knowledge/MCXN947-How-to-Train-and-Deploy-Customer-ML-model-to-NPU/ta-p/1899497)

Audio-specific and other Wi-Fi SoCs:
- **XMOS XU316**: DigiKey UK lists QFN / TQFP parts at roughly $6.92-10.07 depending on package and speed grade; no radio — [DigiKey](https://www.digikey.co.uk/en/product-highlight/x/xmos/xu316-xcore-ai-microcontroller-ics)
- **Bouffalo BL616 / BL618**: RISC-V up to 320 MHz, Wi-Fi 6 + BLE 5.x + Zigbee; Ai-M61-32S module: 4 MB pSRAM, ~480-532 kB SRAM (sources differ); Ai-M61-32SU $7.29, kit $4.39; BL616 has 19 GPIO, BL618 35; only a Chinese (CAICT) test report was found, no FCC — [CNX Software](https://www.cnx-software.com/2022/12/29/bouffalo-lab-bl616-bl618-risc-v-mcu-wifi-6-bluetooth-5-2-zigbee/), [LCSC](https://www.lcsc.com/product-detail/C22365151.html), [OpenELAB](https://openelab.com/products/ai-thinker-m61-32su-wi)
- **Realtek RTL8721Dx** (Ai-Thinker BW20): dual-band 2.4 / 5 GHz Wi-Fi 4 + BLE 5.0, Arm v8.1-M core "compatible with Cortex-M4F, up to 330 MHz" — [Ai-Thinker BW20](https://docs.ai-thinker.com/en/bw20/), [PSA Certified listing](https://products.psacertified.org/products/rtl8722f-rtl8721da-rtl8721dc-rtl8721dg-series)
- **Beken BK7258**: 2.4 GHz Wi-Fi 6 + BLE 5.4 audio / video SoC; a hobbyist write-up gives three Cortex-M33 cores (240 MHz + 2 x 480 MHz), 8 MB flash + 16 MB PSRAM; reseller price about INR 480-600 — [Beken press release](https://prnewswire.com/news-releases/beken-releases-bk7258-low-power-audio-and-video-solution-302027072.html), [cionlabs](https://cionlabs.com/product/bk7258), [Hackaday.io](https://hackaday.io/project/205474-bk7258-240mhz2x480mhz-low-power-iot-platform)

Boards with microphones that could be a dev kit:
- **Waveshare ESP32-P4-NANO**: P4 + ESP32-C6-MINI-1, onboard microphone, speaker header, Ethernet; $36.99 on Waveshare's store for the kit listed (from $19.79 on AliExpress in 2024). ESP32-P4-WIFI6 $13.99+, ESP32-P4-WIFI6-DEV-KIT $18.99+ — [CNX Software](https://www.cnx-software.com/2024/11/06/waveshare-esp32-p4-nano-board-offers-ethernet-wifi-6-bluetooth-5-mipi-display-and-camera-interfaces-gpio-headers/), [Waveshare](https://www.waveshare.com/esp32-p4-nano.htm?sku=29030)
- **Seeed XIAO ESP32S3 Sense** (PDM mic + camera): about $24 on Amazon in June 2026 — [camelcamelcamel](https://camelcamelcamel.com/product/B0C69FFVHH)
- **ReSpeaker Lite** (XU316 + 2 mics): $24.90 at launch; with XIAO ESP32S3 $29.90. **ReSpeaker XVF3800** 4-mic array: $49.99, or $54.50 with the XIAO ESP32S3 (July 2025) — [Hackster](https://www.hackster.io/news/seeed-studio-s-respeaker-lite-and-voice-assistant-kit-offer-low-power-on-device-voice-control-25ff3cb53cd5), [CNX Software](https://www.cnx-software.com/2025/07/29/respeaker-xmos-xvf3800-4-mic-array-board-features-esp32-s3-module-works-over-usb/)
- **FutureProofHomes Satellite1**: ESP32-S3 (16 MB flash, 8 MB PSRAM) core + XU316-1024 HAT with four mics, open hardware (CERN-OHL-S); $79.99 pre-order in May 2025 — [CNX Software](https://www.cnx-software.com/2025/05/16/satellite1-dev-kit-is-an-home-assistant-compatible-diy-voice-assistant-with-esp32-s3-module-xmos-xu316-audio-processor/)
- **Home Assistant Voice PE**: $59, ESP32-S3 + XU316, two mics, open firmware for both chips — [CNX Software](https://www.cnx-software.com/2024/12/20/59-voice-preview-edition-adds-an-offline-smart-speaker-to-your-home-assistant-server/)

### Inferences
- An ESP32-P4 design needs no RF certification for the P4 itself (it has no radio); the radio is a pre-certified ESP32-C6-MINI-1 ($2.50) or, for 5 GHz, an ESP32-C5 module, driven over SDIO with esp-hosted. Chip + radio module + flash is roughly $8-9 at 100 units. The Waveshare P4 + C6 module at ~$10 is the same thing pre-assembled but with unknown certification.
- The ESP32-S31 would be the single-chip answer (radio + SIMD core + fast PSRAM, about the price of a P4 alone), but in November 2026 its module datasheet is still preliminary and no FCC ID was found; only one of its two cores has the SIMD unit.
- Raspberry Pi's Linux parts are the only Linux option with a pre-certified radio on a module (Zero 2 W; CM0 with wireless), but in 2026 the Zero 2 W sells at 1.5-2x list when it can be found and the CM0 is not officially sold outside China. Neither is a dependable base for a product today.
- No evidence was found that the RP3A0 system-in-package can be bought on its own.
- Luckfox / Milk-V / Avaota boards carry uncertified radios (or add-on modules); a product would need its own intentional-radiator certification or a separate certified Wi-Fi module, which removes most of their price advantage.

### Gaps
- Unit prices at exactly 1 / 100 / 1000 could not be collected for most parts; what is above is what distributors showed. No price found for: ESP32-C5 modules, ESP32-S31 modules, Alif E1 / E3, MCX N947, PSOC Edge E84 (DigiKey kit prices shown looked wrong), SiWx917, nRF54H20 / nRF54L, Ambiq Apollo4 / 5, RTL8721Dx / RTL8730E modules, V821, RM2.
- Not found at all in this session: Nordic nRF54H20 / nRF54L, Ambiq Apollo 4 / 5, Realtek RTL8730E, WCH parts, Allwinner V851 / T113, Sipeed modules, ESP32-C61, ESP32-S3-BOX-3 and M5Stack pricing. They are not covered by a cited fact here.
- FCC / CE / IC status was confirmed only for ESP32-C6-MINI-1 (per SparkFun's listing). Not confirmed: ESP32-S31-WROOM-3, ESP32-C5-WROOM-1, Waveshare P4 module, Ai-M61, BW20, any Luckfox / Milk-V board, CM0, RM2.
- Idle / active power figures were not collected (only the V821's DTIM current appeared). Long-term availability statements were found only for Raspberry Pi parts; Espressif's longevity commitment was not fetched.
- I2S / PDM channel counts per chip were not collected beyond "two I2S controllers" on the ESP32-S31.
- The Zero 2 W lifetime date (January 2028) is from a distributor page and may be out of date.

## 5. Which candidates can run the model: unchanged, with porting, or not at all?

### Takeaway
Nothing small and cheap runs the current float32 Python + ONNX stack with 2x margin: that needs Pi 5-class cores, and a quad Cortex-A53 (Zero 2 W / CM0) is about break-even on one core. With an int8 port, the ESP32-P4 (plus a C6 / C5 radio) is the one low-cost MCU that plausibly runs `harmonic_long` as it is with 2-3x margin; the ESP32-S31 plausibly runs `harmonic` / `harmonic_deep` and is marginal for `harmonic_long`; the ESP32-S3 and every single-core or SIMD-less Wi-Fi MCU cannot.

### Cited Findings
- Requirement: 0.77 GMAC/s (`harmonic_long`), 0.64 (`harmonic_deep`), 0.31 (`harmonic`), 0.078 (`small`); state 0.86 MB int8 / 3.4 MB float32 for `harmonic_long` — [size_workload.py](file://research_notes/Whistle%20House%20product%20hardware%20plan/size_workload.py)
- Pipeline on the Pi 5: 15.8 ms per 93 ms chunk, 214 MB resident for `serve` — [AGENTS.md](file://AGENTS.md)
- Platform throughput inputs: see the cited benchmark list in section 3 — [esp-nn README](https://github.com/espressif/esp-nn), [ESP-DL coco_detect README](https://github.com/espressif/esp-dl/blob/master/models/coco_detect/README.md)

### Inferences
Share of compute for the model alone (add ~8-10% of one core for the FFT front end and a few percent for gate, tracker and recogniser on MCUs):

| Candidate | float32, current stack | int8 port, `harmonic_long` | 4096 FFT at 86/s | RAM | Verdict for `harmonic_long` |
|---|---|---|---|---|---|
| Raspberry Pi 5 (reference) | 17% of one core (measured) | not needed | trivial | fine | runs unchanged, 6x margin |
| Pi Zero 2 W / CM0 (4x A53 1 GHz, 512 MB) | ~100-135% of one core by core ratio; real time only with 3-4 threads | ~40% of one core with an efficient C++ runtime (ncnn-class) or int8 | trivial | 214 MB of 512 MB | runs unchanged only without margin; with threads or a leaner runtime, about 2x. Measure before trusting |
| RV1103 / RV1106 (1x A7 1.2 GHz, 64-256 MB) | 150-250% of the core: no | NPU: ample on paper | fine | 64 MB cannot hold the Python stack; 256 MB barely | needs RKNN int8 port + C/C++ pipeline |
| SG2002 / SG2000 (1x A53 or C906 1 GHz, 256-512 MB) | ~100-135% of the one core: no | TPU: ample on paper | fine | 256 MB tight, 512 MB fine | needs TPU int8 port, or a C++ float runtime with no margin |
| Allwinner V821 (RV32 ~1 GHz, 64 MB, Wi-Fi 4) | no | no accelerator; hand-written int8 at best | fine | 64 MB | cannot (maybe `harmonic` in C) |
| **ESP32-P4 + C6 / C5** | no (float kernels are not SIMD) | **30-32% (ESP-DL figures) to 110-165% (ESP-NN figures)** | ~8% of a core | 0.86 MB state in 32 MB PSRAM: fine | **likely yes with 2-3x margin via ESP-DL; must be measured** |
| ESP32-S31 (one SIMD core) | no | roughly 40-80% | ~10% of the other core | state in PSRAM | marginal; `harmonic` (15-30%) and probably `harmonic_deep` fit |
| ESP32-S3 | no | 91-93% (ESP-DL) to 280-330% (ESP-NN) | ~10% of a core | state in PSRAM; 80 MHz octal PSRAM is the slow part | **cannot**; `harmonic` at ~37% via ESP-DL (135% via ESP-NN); `small` fits easily |
| ESP32-C5 / C6 / C61 / H4, BL616 / 618, RTL8721Dx, BK7258, RP2350 (+CYW43439) | no | 10x or more short | fits | too little RAM on most | cannot; `small` at best on the faster ones |
| SiWx917 (M4 180 MHz + accelerator, Wi-Fi 6) | no | unknown; likely several times short | fits | small | cannot be assumed |
| STM32N6, Alif E3 / E7, PSOC Edge E84, MCX N947 (NPUs, no Wi-Fi) | no | NPU: ample on paper | trivial (M55 / M33 DSP) | N6 / Alif fine | yes after retraining without GELU; $11-22 chip + radio + flash: not cheap |
| XMOS XU316 (+ESP32 for Wi-Fi) | no | ample on paper | fine | 1 MB class SRAM vs 0.86 MB state: too tight for `harmonic_long` | possible for `harmonic` / `harmonic_deep`; niche toolchain |

What would have to change in the model, with the effect on cost (computed from the layer shapes):
- **int8 with quantisation-aware training and GELU replaced:** required for every MCU / NPU target; state and weights shrink 4x.
- **Channels 24 -> 16:** conv MACs x 0.44 (`harmonic_long` ~0.34 GMAC/s), and 16 channels fill exactly one 128-bit int8 vector on S3 / P4 / S31. State x 0.67.
- **Depthwise-separable blocks** (3x3 depthwise + 1x1): 115.6k instead of 756.9k MACs per block, about 6.5x fewer (~0.13 GMAC/s for 12 blocks), though depthwise kernels vectorise worse and accuracy is untested.
- **Model on every second frame** (hop 1024, 43 frames/s): halves compute and the state's time depth; changes what the dilations mean, so it is a retrain, and pitch contours get half the time resolution.
- **12 bins per octave** (73 bins): halves compute and state, but gives up the quarter-tone grid the recogniser relies on.
- **Front end at 11.025 kHz, n_fft 1024, hop 128:** same features, 4x cheaper FFT; does nothing for the model cost.
- **Smaller arch:** `harmonic_deep` is 83% of the compute and 49% of the state of `harmonic_long`; `harmonic` 41% and 24%.

Plain statement:
- **Runs `harmonic_long` unchanged (float32 ONNX):** Pi 5-class Linux only. A quad-A53 Linux module (Zero 2 W, CM0) probably keeps up but does not meet the 2x margin on one thread.
- **Needs quantisation and porting, then fits with margin:** ESP32-P4 (+ certified C6 / C5 radio module) is the best fit for small, cheap, Wi-Fi and open tooling; NPU parts (RV1106, SG2002, STM32N6, Alif, PSOC Edge, MCX N) fit on paper but with vendor-specific converters, no certified cheap module (Linux SoCs) or high chip cost and no radio (Cortex-M NPUs).
- **Marginal:** ESP32-S31 (single chip with radio; right for `harmonic` / `harmonic_deep`, or `harmonic_long` at 16 channels).
- **Cannot:** ESP32-S3, ESP32-C-series, RP2350, BL616 / BL618, RTL8721Dx, BK7258, V821. The ESP32-S3 is the wake-word class of device: it suits `small`, and possibly `harmonic` under ESP-DL.

### Gaps
- All verdicts except the Pi 5 row are scaled estimates. The decisive unknown is ESP-DL's real throughput on 1 x 146 x 24 layers called 86 times a second on a P4 (and an S31).
- No accuracy numbers for any reduced or quantised variant.
- Multi-thread scaling of ONNX Runtime on this model (small tensors) on an A53 is unknown.

## 6. Linux stack on a small SoC versus an RTOS port, and does a split design make sense?

### Takeaway
Keeping Python + ONNX Runtime on Linux saves the port but ties the product to a board with >= 512 MB RAM and several A53-class cores (in practice a Raspberry Pi part with supply problems), plus an OS image to maintain. An RTOS port is real work (front end, gate, tracker, recogniser in C; int8 retrain) but lands on a $8-10 bill of chips with a certified radio. The split "radio MCU + compute chip" is exactly what ESP32-P4 + ESP32-C6 is, and it is the split worth doing; ESP32-S3 + XMOS XU316 (the Voice PE layout) is the other proven one but costs more and its RAM is tight for this model.

### Cited Findings
- The `serve` process (Python, FastAPI, ONNX Runtime, the pipeline) is 214 MB resident and 26% of a Pi 5 core with one Live page open — [AGENTS.md](file://AGENTS.md)
- The Pi deployment today is a systemd unit on a full Raspberry Pi OS install, with a venv, a nightly reboot and a hardware watchdog — [AGENTS.md](file://AGENTS.md)
- RV1103 boards have 64 MB RAM; RV1106 G2 / G3 128 / 256 MB; SG2002 256 MB; SG2000 512 MB; V821 64 MB — [Waveshare Luckfox Pico](https://waveshare.com/luckfox-pico.htm), [CNX Software: RV1106 module](https://www.cnx-software.com/2025/01/21/solderable-rockchip-rv1106-system-on-module-features-112-castellated-pins-offers-wifi-6-and-bluetooth-5-2-connectivity/), [Milk-V Duo S](https://milkv.io/duo-s), [CNX Software: V821](https://www.cnx-software.com/2025/04/17/avaota-f1-a-tiny-camera-board-based-on-allwinner-v821-risc-v-soc-with-built-in-wifi-and-64mb-ddr2/?amp=1)
- Home Assistant Voice PE, ReSpeaker Lite and Satellite1 all split the work as ESP32-S3 (Wi-Fi, ESPHome, wake word) + XMOS XU316 (audio front end: echo cancellation, noise suppression, gain) — [CNX Software: Voice PE](https://www.cnx-software.com/2024/12/20/59-voice-preview-edition-adds-an-offline-smart-speaker-to-your-home-assistant-server/), [Hackster: ReSpeaker Lite](https://www.hackster.io/news/seeed-studio-s-respeaker-lite-and-voice-assistant-kit-offer-low-power-on-device-voice-control-25ff3cb53cd5), [CNX Software: Satellite1](https://www.cnx-software.com/2025/05/16/satellite1-dev-kit-is-an-home-assistant-compatible-diy-voice-assistant-with-esp32-s3-module-xmos-xu316-audio-processor/)
- Waveshare's P4 module wires an ESP32-C6 to the P4 over SDIO as its Wi-Fi 6 / BLE radio — [Waveshare](https://www.waveshare.com/product/esp32-p4-module.htm)
- The ESP32-E22 is positioned as a Wi-Fi 6E radio with an open-source Linux driver — [Espressif newsroom](https://www.espressif.com/en/company/newsroom/news?page=0%2C0%2C2)

### Inferences
- **Linux, existing stack.** For: no port, the manager website and training loop keep working, OTA is `git pull`. Against: 214 MB RSS rules out every 64-256 MB SoC, so it means a Pi Zero 2 W / CM0-class module or larger; boot takes tens of seconds; SD cards and raw SPI-NAND wear and corrupt on power loss unless the root is read-only with an A/B update scheme; a Debian-style image needs kernel and library security updates for the product's life; unit cost is $15-35 for the module alone at 2026 street prices. Stripping it to a Buildroot image with a C++ runtime removes most of those costs but is then a port anyway.
- **RTOS / bare-metal port (ESP-IDF).** Work items: C front end (decimate, FFT, sparse filterbank, dB), `HarmonicStack` + ring buffers, int8 QAT retrain without GELU and ESP-DL export, table-driven `adaptive_gate`, `ContourTracker`, `score_align` in C, Home Assistant events (native API or MQTT), OTA, and a parity harness against the Python pipeline (the repo's "streaming == offline" tests are the model for it). In return: boots in under a second, no filesystem to corrupt, certified radio module, ESPHome-style distribution possible, chips about $8-10.
- **Middle path:** keep Python for training, the manager and evaluation on a PC / Pi, and make the device a thin detector that reports events (and optionally streams features for debugging). The pipeline's JSON spec and the checkpoint's recorded front end already define what the device must reproduce.
- **Split designs.** (a) ESP32-C6 or C5 (radio, provisioning, OTA) + ESP32-P4 (audio + model): supported by Espressif, cheapest, one toolchain. (b) ESP32-S3 + XU316: proven in three shipping voice products and gives beamforming / AEC for free, but adds $7-10, a second toolchain, and the XU316's RAM is too small for `harmonic_long`'s state. (c) Wi-Fi MCU + Cortex-M NPU (STM32N6, Alif): most headroom per watt, highest cost and two vendor toolchains. (d) Single chip ESP32-S31: no split at all if a smaller arch is acceptable.
- **Suggested first experiment (cheap, decides the plan):** on a Waveshare ESP32-P4-NANO or ESP32-P4-WIFI6 board, time one ESP-DL int8 3x3 conv 24->24 on a 3 x 146 input (one block), single-threaded and with both cores, then multiply by 12. If one frame of `harmonic_long` takes under ~4 ms (35% of the 11.6 ms frame), the P4 path is confirmed; if it is nearer the ESP-NN-derived 13-19 ms, fall back to 16 channels or `harmonic_deep`. Repeat on an ESP32-S31 Korvo / CoreBoard when one is in hand.

### Gaps
- No measured boot times, flash-wear data or power draw for the candidate Linux modules were collected.
- esp-hosted throughput / latency and its certification implications on a custom P4 + C6 board were not researched.
- Whether ESPHome supports the ESP32-P4 / ESP32-S31 well enough in late 2026 to host this as a component was not checked.
