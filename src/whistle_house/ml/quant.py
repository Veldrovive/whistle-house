"""Fixed-point simulation of ``WhistleNet`` for a microcontroller port (needs torch).

A model with ``WhistleNetConfig.quant`` set (``int8``) computes, in floating point, what an
integer runtime would: every tensor is rounded to a grid of ``2**bits`` levels whose step is a
power of two, every weight likewise. Training such a model is quantisation-aware training
(the rounding is in the forward pass, gradients pass straight through it); running a float
checkpoint through it after ``calibrate`` is post-training quantisation. Either way the
recordings can be scored with the ordinary ``learned`` detector, so "does speech rejection
survive int8?" is answered before any firmware exists.

The arithmetic follows Espressif's ESP-DL 3.3 / esp-ppq 1.3 for the ESP32-P4 (read from their
sources, 2026-11-28; notebook ``2026-11-28-fixed-point.md``):

* symmetric, zero point 0, step ``2**exp`` with an integer ``exp`` per tensor, codes
  ``-2**(bits-1) .. 2**(bits-1) - 1``, round half to even (the S3 rounds half up);
* Conv / Gemm weights per output channel (P4; per tensor on the S3: ``per_channel=False``),
  after the batch norm is folded in; the bias has 32 bits at step input x weight;
* ReLU is fused into the convolution (one rounding, after it); any other activation is a
  256-entry table from the rounded convolution output to the rounded activation output;
* an Add brings both inputs to its output's step (each rounded and saturated on its own) and
  adds with saturation; a Concat does the same to its inputs; a mean has its own step, a max
  keeps its input's.

What is *not* simulated: integer accumulators (float32 sums are exact up to 2**24, and these
layers stay far below), and esp-ppq's own choice of steps (its default calibration is KL; here
a step covers the 99.99th percentile of what calibration saw, rounded up to a power of two).

Checked against esp-ppq 1.3.15 (2026-11-29, notebook ``2026-11-29-esp-ppq.md``): with
esp-ppq's exponents on the grids, this module gives the same integer codes as esp-ppq's own
simulator for every tensor of ``harmonic_long`` (``tests/test_quant.py`` pins that on a small
model). esp-ppq has fewer independent steps than there are grids here: it writes a block's
``ctx``, ``mid`` and ``skip`` tensors at the step of the block's output, and the pooled mean
at the step of the Concat it feeds. Giving those grids the same exponent reproduces that
(rounding twice to one grid is rounding once); ``calibrate`` leaves them free.
"""

from __future__ import annotations

import math

import torch
from torch import nn

QUANT_BITS = {"int8": 8, "int16": 16}  # WhistleNetConfig.quant -> bits of every tensor
_WARMUP = 20  # observations averaged plainly before the running average takes over
_MOMENTUM = 0.05
_EVERY = 8  # after the warm-up: observe one training batch in this many
_HYSTERESIS = 0.1  # log2 units the level may sit outside an exponent's range before it moves
_MIN_STEP = 1e-8  # esp-ppq's OBSERVER_MIN_SCALE
_BIAS_BITS = {8: 32, 16: 40}  # ESP-DL's bias width per tensor width


def quant_bits(quant: str) -> int:
    """Bits per tensor of a ``WhistleNetConfig.quant`` value ("" = 0 = a float model)."""
    if not quant:
        return 0
    if quant not in QUANT_BITS:
        raise ValueError(f"unknown quant {quant!r}; choose from {sorted(QUANT_BITS)}")
    return QUANT_BITS[quant]


def _code_range(bits: int) -> tuple[int, int]:
    return -(2 ** (bits - 1)), 2 ** (bits - 1) - 1


def to_grid(x: torch.Tensor, exp: torch.Tensor, bits: int) -> torch.Tensor:
    """x saturated to the code range and rounded (half to even) to steps of ``2**exp``.
    Gradient: 1 inside the range, 0 where it saturated (straight-through rounding)."""
    step = torch.exp2(exp)
    lo, hi = _code_range(bits)
    xc = torch.maximum(torch.minimum(x, hi * step), lo * step)
    return xc + (torch.round(xc / step) * step - xc).detach()


def cover_exp(level: torch.Tensor, bits: int) -> torch.Tensor:
    """Smallest exponent whose range holds ``level`` (esp-ppq: step = 2 * level / 2**bits,
    log2 rounded up; never below its smallest step, 1e-8, which an all-zero tensor gets)."""
    return torch.ceil(torch.log2((level * 2 / (2**bits - 1)).clamp_min(_MIN_STEP)))


def weight_exp(w: torch.Tensor, bits: int, per_channel: bool = True) -> torch.Tensor:
    """Exponent of a weight's step: one per output channel (dim 0), shape (C,), or one for
    the tensor; the step covers the largest magnitude."""
    mag = w.detach().abs()
    return cover_exp(mag.flatten(1).amax(1) if per_channel else mag.amax(), bits)


def quant_weight(w: torch.Tensor, bits: int, per_channel: bool = True) -> torch.Tensor:
    """A weight on its grid: one power-of-two step per output channel (dim 0) or per tensor,
    covering the largest magnitude."""
    exp = weight_exp(w, bits, per_channel)
    return to_grid(w, exp.view(-1, *([1] * (w.dim() - 1))) if per_channel else exp, bits)


def quant_bias(b: torch.Tensor, w: torch.Tensor, src: FakeQuant, bits: int) -> torch.Tensor:
    """The bias of a Conv / Gemm with weight ``w`` whose input is on the grid ``src``: codes
    of 32 bits (40 with 16-bit tensors) at step = input step x weight step (per output
    channel), so it adds to the integer accumulator as it is. Left untouched until ``src``
    has a step."""
    if not src.ready:
        return b
    step = torch.exp2(src.exp + weight_exp(w, bits))
    top = 2.0 ** (_BIAS_BITS[bits] - 1)
    code = torch.round(b / step).clamp(-top, top - 1)
    return b + (code * step - b).detach()


class FakeQuant(nn.Module):
    """One tensor of the integer graph: rounds its input to the tensor's grid.

    The step is learned from what passes through while the module is in training mode (a
    plain mean of the first observations, then a slow running mean, of the batch's 99.99th
    percentile magnitude), and is fixed in eval mode. Before any observation it lets values
    through untouched. ``on = False`` (not saved) switches the rounding off, to find out
    which tensor an accuracy loss comes from."""

    def __init__(self, bits: int = 8, percentile: float = 0.9999):
        super().__init__()
        self.bits = bits
        self.percentile = percentile
        self.on = True
        self._calls = 0
        self._ready: bool | None = None  # cached ``seen > 0`` (None = look at the buffer)
        self.register_buffer("exp", torch.zeros(()))
        self.register_buffer("level", torch.zeros(()))
        self.register_buffer("seen", torch.zeros((), dtype=torch.long))

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        self._ready = None

    @property
    def ready(self) -> bool:
        if self._ready is None:
            self._ready = bool(self.seen > 0)
        return self._ready

    @torch.no_grad()
    def observe(self, x: torch.Tensor) -> None:
        self._calls += 1
        if self.ready and int(self.seen) >= _WARMUP and self._calls % _EVERY:
            return  # once settled, a look every few batches is enough (and keeps training fast)
        mag = x.detach().abs().flatten().float()
        if mag.numel() > 200_000:  # kthvalue over everything is slow and no more accurate
            mag = mag[:: mag.numel() // 200_000 + 1]
        k = max(1, math.ceil(self.percentile * mag.numel()))
        now = mag.kthvalue(k).values
        n = int(self.seen)
        if n < _WARMUP:
            self.level.copy_((self.level * n + now) / (n + 1))
        else:
            self.level.lerp_(now, _MOMENTUM)
        want = torch.log2(self.level.clamp_min(1e-12) * 2 / (2**self.bits - 1))
        # move only when the level has clearly left the current exponent's octave: a level
        # sitting on a power of two would otherwise flip the step by 2x from batch to batch
        if n < _WARMUP or want > self.exp + _HYSTERESIS or want < self.exp - 1 - _HYSTERESIS:
            self.exp.copy_(torch.ceil(want))
        self.seen += 1
        self._ready = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            self.observe(x)
        if not self.on or not self.ready:
            return x
        return to_grid(x, self.exp, self.bits)

    def add(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """The integer Add: each input brought to this tensor's grid, then a saturating sum.
        The grid is made to hold the inputs as well as the sum (a large value that the other
        input cancels would otherwise saturate before the add)."""
        if self.training:
            self.observe(torch.cat([a.flatten(), b.flatten(), (a + b).flatten()]))
        if not self.on or not self.ready:
            return a + b
        lo, hi = _code_range(self.bits)
        step = torch.exp2(self.exp)
        s = to_grid(a, self.exp, self.bits) + to_grid(b, self.exp, self.bits)
        return torch.maximum(torch.minimum(s, hi * step), lo * step)


def fold_batchnorm(conv: nn.Conv2d, norm: nn.BatchNorm2d) -> tuple[torch.Tensor, torch.Tensor]:
    """Weight and bias of the convolution with the batch norm's running statistics folded in
    (what an integer runtime stores). The statistics are used as they are, also in training
    mode: quantisation-aware training runs with them frozen."""
    g = norm.weight / torch.sqrt(norm.running_var + norm.eps)
    bias = conv.bias if conv.bias is not None else torch.zeros_like(norm.running_mean)
    return conv.weight * g.view(-1, 1, 1, 1), (bias - norm.running_mean) * g + norm.bias


def quantizers(model: nn.Module) -> dict[str, FakeQuant]:
    """Every tensor grid of a model by name (``blocks.3.q.act`` ...)."""
    return {n: m for n, m in model.named_modules() if isinstance(m, FakeQuant)}


def set_exponents(model: nn.Module, exps: dict[str, int]) -> None:
    """Fix every grid's exponent (``exps``: grid name as in ``quantizers`` -> exponent), e.g.
    to the ones esp-ppq calibrated, instead of calibrating here."""
    grids = quantizers(model)
    if set(grids) != set(exps):
        raise ValueError(f"exponents do not match the grids: {sorted(set(grids) ^ set(exps))}")
    for name, q in grids.items():
        q.exp.fill_(float(exps[name]))
        q.level.fill_(float(2.0 ** exps[name] * (2 ** (q.bits - 1) - 1)))
        q.seen.fill_(max(1, int(q.seen)))
        q._ready = None


@torch.no_grad()
def trace(model: nn.Module, x: torch.Tensor) -> dict[str, torch.Tensor]:
    """Every grid's tensor for one ``model.forward_causal(x)``, as integer codes (int16
    storage): what to hold against esp-ppq's simulator or a dump from the chip."""
    got: dict[str, torch.Tensor] = {}
    grids = quantizers(model)
    for name, q in grids.items():
        fwd, add = q.forward, q.add

        def keep(v, name=name, q=q):
            got[name] = torch.round(v / torch.exp2(q.exp)).to(torch.int16)
            return v

        q.forward = lambda v, fwd=fwd, keep=keep: keep(fwd(v))
        q.add = lambda a, b, add=add, keep=keep: keep(add(a, b))
    try:
        model.forward_causal(x)
    finally:
        for q in grids.values():
            del q.forward, q.add
    return got


@torch.no_grad()
def calibrate(model: nn.Module, batches) -> None:
    """Set the steps of a quantised model from normalised input batches ((B, T, F) tensors on
    the model's device). Leaves the model in eval mode."""
    model.train()
    for x in batches:
        model(x)
    model.eval()
