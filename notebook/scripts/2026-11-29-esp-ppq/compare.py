"""Step 3 of the esp-ppq check (project venv, repo root on lgn9):

  .venv/bin/python scratch/espdl/compare.py humnet-long-gate-ft kl [--save]

Puts esp-ppq's exponents (ppq_<algo>.pt) into the `ml/quant.py` simulation of the same model
and compares, on the test windows of data.pt:

  1. the layout: does every tensor esp-ppq re-rounds have a grid in the simulation;
  2. the weights: the simulation's per-channel exponents against esp-ppq's;
  3. every tensor of two windows, code by code (simulation vs esp-ppq's simulator; the first
     run of this script, when the simulation still kept biases in float, is in the notebook);
  4. the outputs of all windows against the float model: esp-ppq's simulator, the simulation
     with esp-ppq's exponents, and the simulation with its own (`<model>-ptq.pt`).

--save writes the simulation with esp-ppq's exponents as data/models/<model>-ppq-<algo>.pt,
a checkpoint the `learned` detector runs (for scoring recordings).
"""

import sys
from pathlib import Path

import torch

from whistle_house.ml.model import add_quant, load_checkpoint, save_checkpoint
from whistle_house.ml.quant import fold_batchnorm, quantizers, set_exponents, trace, weight_exp

ROOT = Path("scratch/espdl")


def grid_names(ppq: dict, n_blocks: int) -> dict[str, str]:
    """Simulation grid -> esp-ppq tensor (by the op that writes it)."""
    out_of = {name: outs[0] for name, _, _, outs in ppq["ops"]}
    kind = {name: t for name, t, _, _ in ppq["ops"]}
    m = {"q.in": "stack", "q.sal": "salience", "q.pres": "presence", "q.aux": "aux"}
    for i in range(n_blocks):
        p = f"/blocks/blocks.{i}/"
        mine = [n for n in out_of if n.startswith(p)]
        (cat,) = [n for n in mine if kind[n] == "Concat"]
        m |= {
            f"blocks.{i}.q.pre": out_of[p + "conv/Conv"],
            f"blocks.{i}.q.act": out_of[p + "Gelu"],
            f"blocks.{i}.q.mean": out_of[p + "ReduceMean"],
            f"blocks.{i}.q.pool": out_of[cat],
            f"blocks.{i}.q.ctx": out_of[p + "ctx/Conv"],
            f"blocks.{i}.q.mid": out_of[p + "Add"],
            f"blocks.{i}.q.out": out_of[p + "Add_1"],
        }
        if p + "skip/Conv" in out_of:
            m[f"blocks.{i}.q.skip"] = out_of[p + "skip/Conv"]
    head = [n for n in out_of if not n.startswith("/blocks/")]
    (m["q.mean"],) = [out_of[n] for n in head if kind[n] == "ReduceMean"]
    (m["q.pool"],) = [out_of[n] for n in head if kind[n] == "Concat"]
    return m


def with_exps(float_model, ppq: dict):
    """The int8 simulation of the model with esp-ppq's exponent on every grid."""
    sim = add_quant(float_model, "int8").eval()
    names = grid_names(ppq, len(sim.blocks))
    set_exponents(sim, {g: int(ppq["exps"][v]["out"]) for g, v in names.items()})
    return sim, names


def check_layout(ppq: dict, names: dict[str, str]) -> list[str]:
    """Tensors esp-ppq reads at another exponent than they were written at: each must be an
    Add / Concat input, read at that op's output exponent (what `FakeQuant.add` and the
    `pool` grid do). Returns the exceptions."""
    kind = {name: t for name, t, _, _ in ppq["ops"]}
    out_of = {name: outs[0] for name, _, _, outs in ppq["ops"]}
    odd = []
    writer = {v: o for o, v in out_of.items()}
    for var, rec in ppq["exps"].items():
        if var not in names.values() and kind.get(writer.get(var, ""), "") != "ReduceMax":
            odd.append(f"{var}: no grid in the simulation")
        for op, e in rec["in"].items():
            if e == rec["out"]:
                continue
            if kind[op] not in ("Add", "Concat") or e != ppq["exps"][out_of[op]]["out"]:
                odd.append(f"{var} -> {op} ({kind[op]}): written at {rec['out']}, read at {e}")
    return odd


def convs(sim):
    """(esp-ppq parameter prefix, weight as the simulation rounds it, bias, input grid)."""
    out = []
    for i, blk in enumerate(sim.blocks):
        src = sim.q["in"] if i == 0 else sim.blocks[i - 1].q["out"]
        out.append((f"blocks.{i}.conv", fold_batchnorm(blk.conv, blk.norm), src, blk, "conv"))
        out.append((f"blocks.{i}.ctx", (blk.ctx.weight, blk.ctx.bias), blk.q["pool"], blk, "ctx"))
        if "skip" in blk.q:
            out.append((f"blocks.{i}.skip", (blk.skip.weight, blk.skip.bias), src, blk, "skip"))
    last = sim.blocks[-1].q["out"]
    out.append(("salience", (sim.salience.weight, sim.salience.bias), last, sim, "salience"))
    out.append(
        ("presence", (sim.presence.weight, sim.presence.bias), sim.q["pool"], sim, "presence")
    )
    if sim.aux is not None:
        out.append(("aux", (sim.aux.weight, sim.aux.bias), sim.q["pool"], sim, "aux"))
    return out


def same_shape(mine: torch.Tensor, theirs: torch.Tensor, grid: str) -> torch.Tensor:
    """esp-ppq's 4-D tensor in the simulation's layout."""
    t = theirs.to(torch.int16)
    if grid in ("q.pres", "q.aux"):
        return t[..., 0].transpose(1, 2)  # (1, K, T, 1) -> (1, T, K)
    return t.reshape(mine.shape)  # trailing frequency axis of 1 dropped


def tensor_report(sim, names, ppq, x) -> tuple[int, int, int, list[str]]:
    lines, total, differ, worst = [], 0, 0, 0
    per_kind: dict[str, list[float]] = {}
    for w in range(len(ppq["codes"])):
        got = trace(sim, x[w : w + 1])
        for grid, var in names.items():
            if grid == "q.in":  # the graph's input: esp-ppq's simulator does not return it
                continue
            theirs = same_shape(got[grid], ppq["codes"][w][var], grid)
            d = (got[grid] - theirs).abs()
            total += d.numel()
            differ += int((d > 0).sum())
            worst = max(worst, int(d.max()))
            per_kind.setdefault(grid.split(".")[-1], []).append(float((d > 0).float().mean()))
    for kind, v in per_kind.items():
        lines.append(
            f"    {kind:5s} codes that differ: mean {100 * sum(v) / len(v):.4f}%  worst tensor {100 * max(v):.4f}%"
        )
    return total, differ, worst, lines


@torch.no_grad()
def outputs(model, x, batch=16):
    pres, sal = zip(
        *(model.forward_causal(x[i : i + batch]) for i in range(0, len(x), batch)), strict=True
    )
    return torch.cat(pres), torch.cat(sal)


def against_float(tag, pres, sal, fp, fs, k) -> str:
    cols = []
    for name, a, b in (
        ("whistle", pres[..., 0], fp[..., 0]),
        ("hum", pres[..., 1], fp[..., 1]),
        ("speech", pres[..., k], fp[..., k]),
    ):
        rms = float((a - b).pow(2).mean().sqrt())
        flips = float(((a > 0) != (b > 0)).float().mean())
        cols.append(f"{name} rms {rms:.3f} flips {100 * flips:.2f}%")
    peak = float((sal.argmax(-1) != fs.argmax(-1))[fp[..., :k] > 0].float().mean())
    cols.append(
        f"salience rms {float((sal - fs).pow(2).mean().sqrt()):.3f} peak moved {100 * peak:.2f}%"
    )
    return f"  {tag:34s} " + " | ".join(cols)


def main():
    name, algo = sys.argv[1], sys.argv[2]
    save = "--save" in sys.argv
    d = ROOT / name
    data = torch.load(d / "data.pt", weights_only=False)
    ppq = torch.load(d / f"ppq_{algo}.pt", weights_only=False)
    model, ck = load_checkpoint(Path("data/models") / f"{name}.pt")
    x, k = data["test"], len(model.cfg.classes)
    sim, names = with_exps(model, ppq)

    print(f"== {name}, esp-ppq calibration: {algo}")
    odd = check_layout(ppq, names)
    print(f"1. layout: {len(names)} grids matched to esp-ppq tensors; {len(odd)} exceptions")
    for line in odd[:10]:
        print("    " + line)
    tied = sum(
        ppq["exps"][names[f"blocks.{i}.q.{a}"]]["out"]
        == ppq["exps"][names[f"blocks.{i}.q.out"]]["out"]
        for i in range(len(sim.blocks))
        for a in ("ctx", "mid")
    )
    print(
        f"    esp-ppq gives ctx / mid the block output's exponent in {tied} of {2 * len(sim.blocks)} cases"
    )

    n_ch = n_bad = 0
    for prefix, (w, _), _, _, _ in convs(sim):
        theirs = torch.tensor(ppq["wexps"][prefix + ".weight"]["exp"]).float()
        mine = weight_exp(w, 8)
        n_ch += len(mine)
        n_bad += int((mine != theirs).sum())
    print(f"2. weights: {n_ch} output channels, exponent differs in {n_bad}")

    total, differ, worst, lines = tensor_report(sim, names, ppq, x)
    print(
        f"3. tensors: {differ} of {total} codes differ ({100 * differ / total:.4f}%), largest difference {worst} code(s)"
    )
    print("\n".join(lines))

    fp, fs = data["float_presence"], data["float_salience"]
    tp = torch.cat([ppq["outputs"]["presence"], ppq["outputs"]["aux"]], 1)[..., 0].transpose(1, 2)
    ts = ppq["outputs"]["salience"].permute(0, 2, 1, 3)
    print(
        f"4. outputs against the float model, {len(x)} test windows (logits; flips = presence decisions that change)"
    )
    print(against_float("esp-ppq simulator", tp, ts, fp, fs, k))
    print(against_float("simulation, esp-ppq exponents", *outputs(sim, x), fp, fs, k))
    own = Path("data/models") / f"{name}-ptq.pt"
    if own.exists():
        print(
            against_float(
                "simulation, its own exponents", *outputs(load_checkpoint(own)[0], x), fp, fs, k
            )
        )
        mine = {g: int(q.exp) for g, q in quantizers(load_checkpoint(own)[0]).items()}
        diff = {g: mine[g] - ppq["exps"][names[g]]["out"] for g in mine}
        hist = {}
        for v in diff.values():
            hist[v] = hist.get(v, 0) + 1
        print(
            f"   exponents, simulation's own minus esp-ppq's: {dict(sorted(hist.items()))} (grids per difference)"
        )
        print(f"   input: own {mine['q.in']}, esp-ppq {ppq['exps']['stack']['out']}")
    if save:
        path = Path("data/models") / f"{name}-ppq-{algo}.pt"
        save_checkpoint(
            path,
            sim,
            (ck["norm"]["mean"], ck["norm"]["std"]),
            ck["frontend"],
            {**ck.get("meta", {}), "grids": f"esp-ppq 1.3.15 {algo}"},
        )
        print(f"saved {path}")


if __name__ == "__main__":
    main()
