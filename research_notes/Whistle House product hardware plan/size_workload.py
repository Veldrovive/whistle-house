"""Read-only sizing of the WhistleNet archs + stft_log front end (for compute_platform.md).

Run from the repo root:  .venv/bin/python "research_notes/Whistle House product hardware plan/size_workload.py"
Nothing in the repo is modified; no training; only shapes, counts and a few local timings.
"""

from __future__ import annotations

import collections
import time
from pathlib import Path

import numpy as np
import torch

from whistle_house.ml.model import ARCHS, HARMONIC_GRID, WhistleNet, WhistleNetConfig
from whistle_house.stages.transforms.stft import log_filterbank, log_frequencies

SR, N_FFT, HOP = 44100, 4096, 512
FMIN, FMAX, BPO = 60.0, 4000.0, 24

centres = log_frequencies(FMIN, FMAX, BPO)
basis, _ = log_filterbank(SR, N_FFT, FMIN, FMAX, BPO)
F = len(centres)
fps = SR / HOP
print(f"front end: sr {SR}, n_fft {N_FFT}, hop {HOP} -> {fps:.3f} frames/s, {1000 / fps:.2f} ms/frame")
print(f"log bins: {F} ({centres[0]:.1f}..{centres[-1]:.1f} Hz), rfft bins {N_FFT // 2 + 1}")
nz = int((basis != 0).sum())
cols = np.flatnonzero((basis != 0).any(axis=0))
print(
    f"filterbank: dense {basis.shape} = {basis.size} MACs/frame; non-zero weights {nz} "
    f"(sparse MACs/frame); FFT bins used {cols.min()}..{cols.max()} ({len(cols)})"
)
print(f"harmonic grid: {len(HARMONIC_GRID)} channels: {[round(h, 3) for h in HARMONIC_GRID]}")


def size(arch: str, aux: tuple[str, ...] = ()) -> dict:
    kw = dict(ARCHS[arch])
    harmonic = bool(kw.get("harmonics"))
    n_bins = F if harmonic else 128  # small/large are trained on stft_mel (128 mel bins)
    cfg = WhistleNetConfig(n_bins=n_bins, bins_per_octave=BPO if harmonic else 0.0, aux=aux, **kw)
    net = WhistleNet(cfg).eval()
    params = sum(p.numel() for p in net.parameters())
    c, k = cfg.channels, len(cfg.classes)
    cin = len(cfg.harmonics) or 1
    macs, rows = 0, []
    state_vals = 0
    if harmonic:
        # HarmonicStack: per output value one lerp (a + frac*(b-a)) = 1 multiply, 2 adds, 2 gathers
        macs_stack = cin * n_bins
    else:
        macs_stack = 0
    for i, blk in enumerate(net.blocks):
        ci = blk.conv.in_channels
        conv = ci * c * cfg.kernel_t * cfg.kernel_f * n_bins
        skip = ci * c * n_bins if ci != c else 0
        ctx = 2 * c * c if blk.ctx is not None else 0
        macs += conv + skip + ctx
        state_vals += ci * blk.pad_t * n_bins
        rows.append((i, ci, c, blk.conv.dilation, conv, skip, ctx, ci * blk.pad_t * n_bins))
    sal = c * k * n_bins
    pres = 2 * c * (k + len(cfg.aux))
    macs += sal + pres
    # peak activation memory for a one-frame streaming step, float32:
    # block input (ci x (pad_t+1) x F is the state itself, kept), block output c x F, plus the
    # conv's padded working copy. Working set beyond the state = input frame + 2 feature maps.
    act_vals = cin * n_bins + 2 * c * n_bins
    return dict(
        arch=arch, cfg=cfg, net=net, params=params, macs=macs, macs_stack=macs_stack, rows=rows,
        state_vals=state_vals, act_vals=act_vals, n_bins=n_bins, cin=cin,
    )


print()
hdr = f"{'arch':15s} {'bins':>4s} {'cin':>3s} {'ch':>3s} {'blk':>3s} {'RF':>4s} {'look':>4s} {'params':>8s} {'MAC/frame':>11s} {'MAC/s':>10s} {'state vals':>10s} {'state f32':>10s} {'state i8':>9s}"
print(hdr)
results = {}
for arch in ("small", "harmonic", "harmonic_deep", "harmonic_long", "large"):
    r = size(arch, aux=("speech",) if arch.startswith("harmonic") else ())
    results[arch] = r
    cfg = r["cfg"]
    print(
        f"{arch:15s} {r['n_bins']:4d} {r['cin']:3d} {cfg.channels:3d} {len(cfg.dilations):3d} "
        f"{cfg.receptive_field:4d} {cfg.lookahead:4d} {r['params']:8d} {r['macs']:11d} "
        f"{r['macs'] * fps / 1e6:9.1f}M {r['state_vals']:10d} {r['state_vals'] * 4 / 1024:8.0f}kB "
        f"{r['state_vals'] / 1024:7.0f}kB"
    )

print("\nharmonic_long per block: (i, cin, cout, dilation, conv MACs, skip MACs, ctx MACs, state values)")
for row in results["harmonic_long"]["rows"]:
    print("  ", row)
r = results["harmonic_long"]
print(f"harmonic_long working activations per 1-frame step: {r['act_vals']} values = {r['act_vals'] * 4 / 1024:.1f} kB f32")
print(f"weights: {r['params'] * 4 / 1024:.0f} kB f32, {r['params'] / 1024:.0f} kB int8")

# ---------------------------------------------------------------- ONNX graph operators
try:
    import onnx

    for name in ("humnet-long-gate-ft", "humnet", "whistlenet"):
        p = Path("data/models") / f"{name}.onnx"
        if not p.exists():
            continue
        g = onnx.load(str(p)).graph
        ops = collections.Counter(n.op_type for n in g.node)
        print(f"\n{p.name}: {p.stat().st_size / 1024:.0f} kB, {len(g.node)} nodes: {dict(ops.most_common())}")
        print("  inputs:", [(i.name, [d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim]) for i in g.input][:4], "...")
except Exception as e:  # pragma: no cover
    print("onnx inspection skipped:", e)

# ---------------------------------------------------------------- local timings (this machine)
def bench(fn, n=200):
    fn()
    t = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        t.append(time.perf_counter() - t0)
    return 1e3 * float(np.median(t))


rng = np.random.default_rng(0)
x = rng.standard_normal(N_FFT).astype(np.float32)
win = np.hanning(N_FFT).astype(np.float32)
print(f"\n[this machine] rfft 4096 (numpy pocketfft, f64 internally): {bench(lambda: np.fft.rfft(x * win), 2000) * 1e3:.1f} us")
pw = rng.random(N_FFT // 2 + 1).astype(np.float32)
print(f"[this machine] dense filterbank multiply ({basis.shape}): {bench(lambda: pw @ basis.T, 2000) * 1e3:.1f} us")

try:
    import onnxruntime as ort

    torch.set_num_threads(1)
    for name in ("whistlenet", "humnet", "humnet-deep", "humnet-long-gate-ft"):
        p = Path("data/models") / f"{name}.onnx"
        if not p.exists():
            continue
        o = ort.SessionOptions()
        o.intra_op_num_threads = 1
        o.inter_op_num_threads = 1
        s = ort.InferenceSession(str(p), o, providers=["CPUExecutionProvider"])
        ins = s.get_inputs()
        nb = ins[0].shape[2]
        for T in (1, 8):
            feed = {ins[0].name: rng.standard_normal((1, T, nb)).astype(np.float32)}
            for i in ins[1:]:
                feed[i.name] = np.zeros(i.shape, np.float32)
            ms = bench(lambda: s.run(None, feed), 100)
            print(f"[this machine] onnx {name}: {T} frames {ms:.2f} ms ({ms / T:.3f} ms/frame)")
except Exception as e:  # pragma: no cover
    print("onnx timing skipped:", e)
