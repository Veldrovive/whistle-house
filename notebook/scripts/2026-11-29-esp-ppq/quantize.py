"""Step 2 of the esp-ppq check (its own venv: esp-ppq 1.3.15, torch, onnx; no whistle_house):

  cd scratch/espdl && venv/bin/python quantize.py humnet-long-gate-ft [kl|percentile|minmax] [w8a8|w8a16]

Quantises <model>/port.onnx for the ESP32-P4 with Espressif's tool, calibrated on the windows
in data.pt, and writes <model>/ppq_<algo>[_w8a16].pt:

  exps     per tensor: the exponent its producer writes it at, and the exponent each consumer
           reads it at (an Add / Concat input is re-rounded to the output's step)
  wexps    per weight / bias: exponent per output channel
  codes    every tensor of the first test windows as integer codes (esp-ppq's simulator)
  outputs  presence / aux / salience of every test window (esp-ppq's simulator, dequantised)

and <model>/<model>_<algo>.espdl, the file the chip loads (with one test window's expected
outputs inside, for the on-device check).
"""

import shutil
import sys

import torch
from esp_ppq.api import espdl_quantize_onnx
from esp_ppq.api.setting import QuantizationSettingFactory
from esp_ppq.executor import TorchExecutor
from esp_ppq.IR import QuantableOperation
from torch.utils.data import DataLoader

N_CODES = 2  # test windows whose every tensor is kept


def main():
    name = sys.argv[1]
    algo = sys.argv[2] if len(sys.argv) > 2 else "kl"
    qtype = sys.argv[3] if len(sys.argv) > 3 else "w8a8"
    tag = algo + ("" if qtype == "w8a8" else f"_{qtype}")
    data = torch.load(f"{name}/data.pt", weights_only=False)
    st = data["stack"]

    def stack(x):  # HarmonicStack.forward: (N, T, F) -> (N, H, T, F)
        a, b = x[..., st["idx"]], x[..., st["idx"] + 1]
        y = a + st["frac"] * (b - a)
        floor = x.amin(-1, keepdim=True).unsqueeze(-1)
        return torch.where(st["valid"], y, floor).permute(0, 2, 1, 3).contiguous()

    calib = [stack(x[None]) for x in data["calib"]]
    test = [stack(x[None]) for x in data["test"]]
    shutil.copy(f"{name}/port.onnx", f"{name}/work_{tag}.onnx")  # the tool rewrites its input
    bits = 16 if qtype != "w8a8" else 8
    setting = QuantizationSettingFactory.espdl_setting(num_of_bits=bits)
    if qtype == "w8a8":
        setting.quantize_activation_setting.calib_algorithm = algo
    graph = espdl_quantize_onnx(
        f"{name}/work_{tag}.onnx",
        f"{name}/{name}_{tag}.espdl",
        DataLoader(calib, batch_size=None),
        len(calib),
        input_shape=list(calib[0].shape),
        inputs=[test[0]],
        target="esp32p4",
        quant_type=qtype,
        setting=setting,
        device="cpu",
        error_report=False,
        export_test_values=True,
        verbose=0,
    )

    def exp_of(cfg):
        if cfg.scale is None:
            return None
        e = torch.log2(cfg.scale.detach().float().flatten())
        assert torch.allclose(e, e.round(), atol=1e-4), "not a power of two"
        return [int(v) for v in e.round()]

    exps, wexps, ops = {}, {}, []
    for op in graph.topological_sort():
        ops.append((op.name, op.type, [v.name for v in op.inputs], [v.name for v in op.outputs]))
        assert isinstance(op, QuantableOperation), f"{op.name} ({op.type}) was not quantised"
        cfgs = list(op.config.input_quantization_config)
        for cfg, var in zip(cfgs, op.inputs, strict=True):
            e = exp_of(cfg)
            if e is None:
                continue
            if var.is_parameter:
                wexps[var.name] = {"exp": e, "bits": cfg.num_of_bits, "state": cfg.state.name}
            else:
                exps.setdefault(var.name, {"out": None, "in": {}})["in"][op.name] = e[0]
        for cfg, var in zip(op.config.output_quantization_config, op.outputs, strict=True):
            rec = exps.setdefault(var.name, {"out": None, "in": {}})
            rec["out"], rec["bits"], rec["rounding"] = (
                exp_of(cfg)[0],
                cfg.num_of_bits,
                cfg.rounding.name,
            )
    exps[graph_input(graph)]["out"] = next(iter(exps[graph_input(graph)]["in"].values()))

    executor = TorchExecutor(graph=graph, device="cpu")
    names = [v for v in exps if v != graph_input(graph)]
    codes = []
    for x in test[:N_CODES]:
        vals = executor.forward(inputs=[x], output_names=names)
        rec = {}
        for n, v in zip(names, vals, strict=True):
            c = (v.detach() / 2.0 ** exps[n]["out"]).round()
            assert float((c * 2.0 ** exps[n]["out"] - v).abs().max()) < 1e-6, f"{n} is off its grid"
            rec[n] = c.to(torch.int8 if exps[n]["bits"] == 8 else torch.int16)
        codes.append(rec)
    outs = {k: [] for k in graph.outputs}
    for x in test:
        for k, v in zip(graph.outputs, executor.forward(inputs=[x]), strict=True):
            outs[k].append(v.detach().clone())
    torch.save(
        {
            "algo": algo,
            "quant_type": qtype,
            "ops": ops,
            "exps": exps,
            "wexps": wexps,
            "codes": codes,
            "outputs": {k: torch.cat(v) for k, v in outs.items()},
        },
        f"{name}/ppq_{tag}.pt",
    )
    kinds = {}
    for _, t, _, _ in ops:
        kinds[t] = kinds.get(t, 0) + 1
    print(f"{tag}: {len(ops)} ops {kinds}; {len(exps)} tensors, {len(wexps)} parameters")


def graph_input(graph) -> str:
    (name,) = graph.inputs
    return name


if __name__ == "__main__":
    main()
