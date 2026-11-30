"""The fixture behind tests/test_quant.py::test_simulation_reproduces_esp_ppq: a small random
model, quantised by esp-ppq, with every tensor of one window as esp-ppq's simulator has it.

On lgn9, repo root (project venv, then esp-ppq's, then the project's again):

  .venv/bin/python scratch/espdl/make_fixture.py
  (cd scratch/espdl && venv/bin/python quantize.py tiny minmax)
  .venv/bin/python scratch/espdl/make_fixture.py --finish
  -> scratch/espdl/tiny/esp_ppq_tiny.pt, copied to tests/fixtures/
"""

import sys
from dataclasses import asdict
from pathlib import Path

import torch
from compare import grid_names, same_shape
from make_port import OPSET, Port

from whistle_house.ml.model import ARCHS, WhistleNet, WhistleNetConfig, add_quant
from whistle_house.ml.quant import set_exponents, trace

OUT = Path("scratch/espdl/tiny")
FRAMES = 12


def tiny() -> WhistleNet:
    arch = {
        **ARCHS["harmonic"],
        "channels": 6,
        "dilations": (1, 2),
        "lookahead": 0,
        "activation": "gelu",
        "aux": ("speech",),
    }
    torch.manual_seed(0)
    model = WhistleNet(WhistleNetConfig(n_bins=146, bins_per_octave=24.0, **arch))
    with torch.no_grad():  # a trained model's batch norms and context path are not the identity
        for blk in model.blocks:
            blk.norm.running_mean.uniform_(-0.5, 0.5)
            blk.norm.running_var.uniform_(0.5, 2.0)
            blk.norm.weight.uniform_(0.5, 1.5)
            blk.norm.bias.uniform_(-0.3, 0.3)
            blk.ctx.weight.normal_(0, 0.1)
            blk.ctx.bias.normal_(0, 0.1)
    return model.eval()


def start():
    OUT.mkdir(parents=True, exist_ok=True)
    model = tiny()
    gen = torch.Generator().manual_seed(1)
    x = 1.5 * torch.randn(34, FRAMES, model.cfg.n_bins, generator=gen)
    with torch.no_grad():
        pres, sal = model.forward_causal(x[32:])
    torch.onnx.export(
        Port(model).eval(),
        (torch.zeros(1, len(model.cfg.harmonics), FRAMES, model.cfg.n_bins),),
        str(OUT / "port.onnx"),
        input_names=["stack"],
        output_names=["presence", "aux", "salience"],
        opset_version=OPSET,
        dynamo=False,
    )
    torch.save(
        {
            "arch": asdict(model.cfg),
            "state_dict": model.state_dict(),
            "calib": x[:32],
            "test": x[32:],
            "stack": {k: getattr(model.stack, k) for k in ("idx", "frac", "valid")},
            "float_presence": pres,
            "float_salience": sal,
        },
        OUT / "data.pt",
    )
    print(f"wrote {OUT}/port.onnx and data.pt")


def finish():
    data = torch.load(OUT / "data.pt", weights_only=False)
    ppq = torch.load(OUT / "ppq_minmax.pt", weights_only=False)
    model = tiny()
    sim = add_quant(model, "int8").eval()
    names = grid_names(ppq, len(sim.blocks))
    exps = {g: int(ppq["exps"][v]["out"]) for g, v in names.items()}
    set_exponents(sim, exps)
    x = data["test"][:1].clone()  # a slice would be saved with the whole storage behind it
    got = trace(sim, x)
    codes, differ = {}, 0
    for g, v in names.items():
        if g == "q.in":
            continue
        codes[g] = same_shape(got[g], ppq["codes"][0][v], g).to(torch.int8).clone()
        differ += int((codes[g] != got[g]).sum())
    print(
        f"{len(codes)} tensors, {sum(c.numel() for c in codes.values())} codes, {differ} differ from the simulation"
    )
    assert differ == 0
    torch.save(
        {
            "tool": "esp-ppq 1.3.15, target esp32p4, int8, minmax calibration",
            "arch": asdict(model.cfg),
            "state_dict": model.state_dict(),
            "x": x,
            "exps": exps,
            "codes": codes,
        },
        OUT / "esp_ppq_tiny.pt",
    )
    print(f"wrote {OUT}/esp_ppq_tiny.pt")


if __name__ == "__main__":
    finish() if "--finish" in sys.argv else start()
