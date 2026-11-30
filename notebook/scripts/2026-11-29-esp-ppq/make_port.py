"""Step 1 of the esp-ppq check (project venv, repo root on lgn9):

  .venv/bin/python scratch/espdl/make_port.py humnet-long-gate-ft [n_calib] [n_test]

Writes into scratch/espdl/<model>/:

  port.onnx  the float model as the graph an ESP-DL port would run: input = the harmonic
             stack (1, 17, T, F), batch norm folded into the convolutions, everything 4-D
             (time = H, frequency = W), outputs = presence / aux / salience logits. Offline
             form: one window of T frames, causal zero padding in time.
  data.pt    calibration and test windows (normalised (N, T, F) frames from the fine-tune's
             generator, as `--quant` calibrates on), the harmonic stack's buffers, and the
             float model's outputs on the test windows.
"""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from whistle_house.cli import _external_list
from whistle_house.data.store import RecordingStore
from whistle_house.data.training import ExampleGenerator, collect_sources, config_for_mix
from whistle_house.ml.model import ACTIVATIONS, WhistleNet, load_checkpoint
from whistle_house.ml.quant import fold_batchnorm
from whistle_house.ml.train import _window_seconds
from whistle_house.pipeline import PipelineStore
from whistle_house.settings import Paths, external_root

OPSET = 20  # the first with a Gelu operator (esp-ppq quantises Gelu as one table lookup)


class PortBlock(nn.Module):
    def __init__(self, blk, act: str):
        super().__init__()
        self.pad_t, self.pad_f = blk.pad_t, blk.pad_f
        w, b = fold_batchnorm(blk.conv, blk.norm)
        self.conv = nn.Conv2d(*w.shape[:2], w.shape[2:], dilation=blk.conv.dilation)
        self.conv.weight.data, self.conv.bias.data = w.detach().clone(), b.detach().clone()
        self.act = ACTIVATIONS[act]
        self.ctx = None
        if blk.ctx is not None:
            cw = blk.ctx.weight.detach()
            self.ctx = nn.Conv2d(cw.shape[1], cw.shape[0], 1)
            self.ctx.weight.data = cw.unsqueeze(-1).clone()
            self.ctx.bias.data = blk.ctx.bias.detach().clone()
        self.skip = None
        if isinstance(blk.skip, nn.Conv2d):
            self.skip = nn.Conv2d(blk.skip.in_channels, blk.skip.out_channels, 1)
            self.skip.load_state_dict(blk.skip.state_dict())

    def forward(self, x):
        y = self.act(self.conv(F.pad(x, (self.pad_f, self.pad_f, self.pad_t, 0))))
        if self.ctx is not None:
            pooled = torch.cat([y.mean(-1, keepdim=True), y.amax(-1, keepdim=True)], dim=1)
            y = y + self.ctx(pooled)
        return y + (x if self.skip is None else self.skip(x))


class Port(nn.Module):
    """`WhistleNet.forward_causal` after the harmonic stack: (1, H, T, F) -> logits
    presence (1, K, T, 1), aux (1, A, T, 1), salience (1, K, T, F)."""

    def __init__(self, net: WhistleNet):
        super().__init__()
        self.blocks = nn.Sequential(*(PortBlock(b, net.cfg.activation) for b in net.blocks))
        self.salience = nn.Conv2d(net.salience.in_channels, net.salience.out_channels, 1)
        self.salience.load_state_dict(net.salience.state_dict())
        self.presence = self._linear(net.presence)
        self.aux = self._linear(net.aux) if net.aux is not None else None

    @staticmethod
    def _linear(lin: nn.Linear) -> nn.Conv2d:
        conv = nn.Conv2d(lin.in_features, lin.out_features, 1)
        conv.weight.data = lin.weight.detach()[:, :, None, None].clone()
        conv.bias.data = lin.bias.detach().clone()
        return conv

    def forward(self, h):
        h = self.blocks(h)
        pooled = torch.cat([h.mean(-1, keepdim=True), h.amax(-1, keepdim=True)], dim=1)
        out = (self.presence(pooled),) + ((self.aux(pooled),) if self.aux is not None else ())
        return (*out, self.salience(h))


def windows(
    model, ck, n: int, seed: int, pipeline="hum-log", mix="finetune", augment="room-mic-gate"
):
    """n normalised (T, F) training windows of the deployed model's fine-tune recipe."""
    paths = Paths(Path("data"))
    spec = PipelineStore(paths.pipelines).get(pipeline)
    frontend = spec.frontend_dict()
    assert ck["frontend"] == frontend
    gcfg = config_for_mix(mix, tuple(model.cfg.classes), augment, aux=tuple(model.cfg.aux))
    gcfg = replace(gcfg, window_s=_window_seconds(model.cfg, spec, paths.root, gcfg.window_s))
    src = collect_sources(
        frontend,
        ("train",),
        store=RecordingStore(paths.recordings),
        label_cache_dir=paths.label_cache,
        external_root=external_root(required=True),
        external_datasets=_external_list("all"),
        noise_dirs=[paths.noise],
        config=gcfg,
        workers=16,
        data_dir=paths.root,
    )
    x, _ = ExampleGenerator(frontend, src, gcfg, paths.root).batch(np.random.default_rng(seed), n)
    return torch.from_numpy((x.astype(np.float32) - ck["norm"]["mean"]) / ck["norm"]["std"])


def main():
    name = sys.argv[1]
    n_calib = int(sys.argv[2]) if len(sys.argv) > 2 else 256
    n_test = int(sys.argv[3]) if len(sys.argv) > 3 else 64
    out = Path("scratch/espdl") / name
    out.mkdir(parents=True, exist_ok=True)
    model, ck = load_checkpoint(Path("data/models") / f"{name}.pt")
    assert not model.cfg.quant, "start from the float checkpoint"
    port = Port(model).eval()

    x = windows(model, ck, n_calib + n_test, seed=20261129)
    calib, test = x[:n_calib], x[n_calib:]
    t = x.shape[1]
    with torch.no_grad():
        pres, sal = model.forward_causal(test)
        got = port(model.stack(test[:4]))
        k = len(model.cfg.classes)
        err = max(
            float((got[0][..., 0].transpose(1, 2) - pres[:4, :, :k]).abs().max()),
            float((got[-1].permute(0, 2, 1, 3) - sal[:4]).abs().max()),
        )
    print(f"port graph vs WhistleNet.forward_causal on 4 windows: max |diff| {err:.2e}")
    assert err < 1e-3

    torch.onnx.export(
        port,
        (torch.zeros(1, len(model.cfg.harmonics), t, model.cfg.n_bins),),
        str(out / "port.onnx"),
        input_names=["stack"],
        output_names=["presence", *(["aux"] if port.aux is not None else []), "salience"],
        opset_version=OPSET,
        do_constant_folding=True,
        dynamo=False,
    )
    torch.save(
        {
            "name": name,
            "arch": ck["arch"],
            "norm": ck["norm"],
            "calib": calib,
            "test": test,
            "stack": {k: getattr(model.stack, k) for k in ("idx", "frac", "valid")},
            "float_presence": pres,  # (N, T, K + A) logits, causal (delayed by lookahead)
            "float_salience": sal,  # (N, T, K, F)
        },
        out / "data.pt",
    )
    print(
        f"wrote {out}/port.onnx and data.pt: {n_calib} calibration + {n_test} test windows of {t} frames"
    )


if __name__ == "__main__":
    main()
