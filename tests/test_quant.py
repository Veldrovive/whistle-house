"""Fixed-point simulation of the model (``ml/quant.py``, ``WhistleNetConfig.quant``) and the
activation / width options that go with a microcontroller port."""

import json
from dataclasses import asdict
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from whistle_house.ml.model import (
    ARCHS,
    WhistleNet,
    WhistleNetConfig,
    add_aux,
    add_quant,
    config_from_dict,
    load_checkpoint,
    save_checkpoint,
)
from whistle_house.ml.quant import (
    FakeQuant,
    calibrate,
    cover_exp,
    fold_batchnorm,
    quant_bias,
    quant_weight,
    quantizers,
    set_exponents,
    to_grid,
    trace,
)

FIXTURES = Path(__file__).parent / "fixtures"


def _model(activation="relu", aux=("speech",), **kw) -> WhistleNet:
    arch = {**ARCHS["harmonic"], "channels": 8, "activation": activation, "aux": aux, **kw}
    torch.manual_seed(0)
    model = WhistleNet(WhistleNetConfig(n_bins=48, bins_per_octave=24.0, **arch))
    with torch.no_grad():  # a trained model's batch norms are not the identity
        for blk in model.blocks:
            blk.norm.running_mean.uniform_(-0.5, 0.5)
            blk.norm.running_var.uniform_(0.5, 2.0)
            blk.norm.weight.uniform_(0.5, 1.5)
            blk.norm.bias.uniform_(-0.3, 0.3)
            blk.ctx.weight.normal_(0, 0.1)  # starts at zero: make the context path count
    return model.eval()


def _batches(n=6, frames=80, bins=48, seed=1):
    gen = torch.Generator().manual_seed(seed)
    return [torch.randn(2, frames, bins, generator=gen) for _ in range(n)]


def test_grid_is_a_power_of_two_step_with_saturation_and_half_even_rounding():
    x = torch.tensor([0.5, 1.5, 2.5, -0.5, -1.5, 300.0, -300.0, 1.26])
    y = to_grid(x, torch.tensor(0.0), 8)
    assert y.tolist() == [0.0, 2.0, 2.0, -0.0, -2.0, 127.0, -128.0, 1.0]
    assert to_grid(torch.tensor([0.3]), torch.tensor(-2.0), 8).item() == 0.25
    # the smallest step that still holds the level
    assert cover_exp(torch.tensor(1.99), 8).item() == -6
    assert cover_exp(torch.tensor(2.0), 8).item() == -5
    # gradients pass straight through the rounding, and stop where the value saturated
    x = torch.tensor([0.3, 500.0], requires_grad=True)
    to_grid(x, torch.tensor(0.0), 8).sum().backward()
    assert x.grad.tolist() == [1.0, 0.0]


def test_weights_get_one_step_per_output_channel():
    w = torch.tensor([[0.011, -0.9], [0.011, -0.02]]).view(2, 2, 1, 1)
    per_channel = quant_weight(w, 8).flatten().tolist()
    per_tensor = quant_weight(w, 8, per_channel=False).flatten().tolist()
    assert per_tensor[2] == pytest.approx(0.0078125)  # step 2**-7, set by the 0.9
    assert per_channel[2] == pytest.approx(0.010986328125)  # step 2**-13: the channel's own
    assert per_channel[1] == per_tensor[1]


def test_folded_batchnorm_is_the_convolution_followed_by_the_norm():
    blk = _model().blocks[1]
    x = torch.randn(1, 8, 5, 50)
    w, b = fold_batchnorm(blk.conv, blk.norm)
    with torch.no_grad():
        want = blk.norm(blk.conv(x))
        got = torch.nn.functional.conv2d(x, w, b, dilation=blk.conv.dilation)
    assert torch.allclose(got, want, atol=1e-5)


@pytest.mark.parametrize("activation", ["relu", "hardswish", "gelu"])
def test_int16_simulation_follows_the_float_model(activation):
    """With 16 bits the rounding is negligible, so this pins the fixed-point path (folded
    norm, context, skip, heads) to the float one."""
    model = _model(activation)
    q = add_quant(model, "int16")
    x = _batches(1, seed=5)[0]
    for g in quantizers(q).values():
        g.percentile = 1.0  # cover everything: no saturation, only rounding is left
    calibrate(q, [x] * 3)
    with torch.no_grad():
        (p0, s0), (p1, s1) = model(x), q(x)
    assert (p0 - p1).abs().max() < 0.02 and (s0 - s1).abs().max() < 0.02


def test_bias_is_rounded_to_input_step_times_weight_step():
    src = FakeQuant(8)
    w = torch.tensor([[0.9, 0.1], [0.02, 0.01]])  # steps 2**-7 and 2**-12
    b = torch.tensor([0.3, 0.3], requires_grad=True)
    assert quant_bias(b, w, src, 8) is b  # no input step yet
    set_exponents(src, {"": -3})
    got = quant_bias(b, w, src, 8)
    assert got.tolist() == [round(0.3 * 2**10) / 2**10, round(0.3 * 2**15) / 2**15]
    got.sum().backward()
    assert b.grad.tolist() == [1.0, 1.0]
    # an all-zero weight keeps esp-ppq's smallest step, and the bias its 32 bits
    zero = quant_bias(torch.tensor([0.5]), torch.zeros(1, 2), src, 8)
    assert abs(zero.item() - 0.5) < 1e-6


def test_simulation_reproduces_esp_ppq():
    """`fixtures/esp_ppq_tiny.pt`: a small random GELU model quantised for the ESP32-P4 by
    Espressif's esp-ppq 1.3.15, with the exponents it chose and every tensor of one window as
    its simulator computes it (notebook/scripts/2026-11-29-esp-ppq/make_fixture.py). With
    those exponents the simulation must give the same integer codes."""
    fx = torch.load(FIXTURES / "esp_ppq_tiny.pt", weights_only=True)
    model = WhistleNet(config_from_dict(fx["arch"]))
    model.load_state_dict(fx["state_dict"])
    sim = add_quant(model.eval(), "int8").eval()
    set_exponents(sim, fx["exps"])
    got = trace(sim, fx["x"])
    assert set(fx["codes"]) == set(got) - {"q.in"}
    kinds = {name.split(".")[-1] for name in got}
    assert kinds == {
        "in",
        "pre",
        "act",
        "mean",
        "pool",
        "ctx",
        "mid",
        "skip",
        "out",
        "sal",
        "pres",
        "aux",
    }
    for name, want in fx["codes"].items():
        differ = int((got[name] != want).sum())
        assert differ == 0, f"{name}: {differ} of {want.numel()} codes differ from esp-ppq's"
    assert any(int(c.abs().max()) >= 100 for c in fx["codes"].values())  # the range is used


def test_int8_model_is_on_its_grids_and_streams_like_offline():
    model = _model()
    q = add_quant(model, "int8")
    assert q.cfg.quant == "int8" and add_quant(q, "int8") is q
    grids = quantizers(q)
    # relu is fused into the convolution: no separate grid before it; block 0 has a skip conv
    assert "blocks.0.q.skip" in grids and "blocks.1.q.skip" not in grids
    assert "blocks.0.q.pre" not in grids and "q.aux" in grids
    assert "blocks.0.q.pre" in quantizers(add_quant(_model("gelu"), "int8"))
    x = _batches(1, seed=5)[0]
    with torch.no_grad():
        before = q(x)[0]
    calibrate(q, _batches())
    assert not q.training and all(g.ready for g in grids.values())
    with torch.no_grad():
        pres = q.forward_causal(x)[0]
        again = q.forward_causal(x)[0]
        parts, state = [], q.init_state(2)
        for i in range(0, x.shape[1], 7):
            p, _, state = q.forward_stream(x[:, i : i + 7], state)
            parts.append(p)
        float_pres = model.forward_causal(x)[0]
    assert torch.equal(pres, again)  # eval mode: the grids no longer move
    assert torch.allclose(torch.cat(parts, 1), pres, atol=1e-6)
    assert not torch.equal(before, q(x)[0])  # calibration switched the rounding on
    step = 2.0 ** grids["q.pres"].exp.item()
    codes = pres[..., :2] / step
    assert torch.equal(codes, codes.round()) and codes.abs().max() <= 128
    assert all(torch.is_tensor(s) for s in state)
    # 8 bits change the outputs, but not beyond recognition
    assert 0 < (pres - float_pres).abs().max() < 0.5 * float_pres.abs().max()
    # switching every grid off leaves only the weight rounding
    for g in grids.values():
        g.on = False
    with torch.no_grad():
        assert (q.forward_causal(x)[0] - float_pres).abs().max() < 0.25 * float_pres.abs().max()


def test_quantised_checkpoint_round_trips_and_old_configs_load(tmp_path):
    q = add_quant(_model(), "int8")
    calibrate(q, _batches())
    path = tmp_path / "q.pt"
    save_checkpoint(path, q, (0.0, 1.0), {"sample_rate": 44100}, {})
    loaded, ck = load_checkpoint(path)
    assert ck["arch"]["quant"] == "int8" and loaded.cfg.activation == "relu"
    x = _batches(1, seed=9)[0]
    with torch.no_grad():
        assert torch.equal(loaded(x)[0], q(x)[0])
    # a config written before these fields existed is the float GELU model it always was
    old = {k: v for k, v in asdict(WhistleNetConfig()).items() if k not in ("activation", "quant")}
    cfg = config_from_dict(json.loads(json.dumps(old)))
    assert cfg.activation == "gelu" and cfg.quant == ""
    assert set(WhistleNet(cfg).state_dict()) == set(WhistleNet(WhistleNetConfig()).state_dict())
    assert not any(".q." in k for k in WhistleNet(cfg).state_dict())


def test_aux_head_and_quant_can_be_added_in_either_order():
    plain = _model(aux=())
    a = add_quant(add_aux(plain, ("speech",)), "int8")
    b = add_aux(add_quant(plain, "int8"), ("speech",))
    assert set(a.state_dict()) == set(b.state_dict()) and "q.aux.exp" in a.state_dict()
    with pytest.raises(ValueError, match="already quantised"):
        add_quant(a, "int16")
    with pytest.raises(ValueError, match="unknown quant"):
        WhistleNet(WhistleNetConfig(quant="int4"))
    with pytest.raises(ValueError, match="unknown activation"):
        WhistleNet(WhistleNetConfig(activation="swish"))


def test_quantisation_aware_finetune_and_post_training_quantisation(tmp_path):
    pytest.importorskip("librosa")
    from test_harmonic import LOG_SPEC, _store_with_hums

    from whistle_house.ml import train as train_mod
    from whistle_house.ml.train import TrainConfig, train

    paths, _ = _store_with_hums(tmp_path)
    tiny = {
        "epochs": 1,
        "steps_per_epoch": 2,
        "batch_size": 2,
        "val_examples": 4,
        "device": "cpu",
        "workers": 0,
    }
    train_mod._CALIBRATION_BATCHES = 3
    train(LOG_SPEC, paths, "pre", TrainConfig(**tiny, arch="harmonic", activation="relu", width=8))
    pre, _ = load_checkpoint(paths.models / "pre.pt")
    assert pre.cfg.activation == "relu" and pre.cfg.channels == 8 and pre.cfg.quant == ""

    # quantisation-aware fine-tune: epoch 0 is the float checkpoint quantised as it is
    qat = TrainConfig(**tiny, init_from="pre", mix="finetune", quant="int8", keep="last")
    train(LOG_SPEC, paths, "q", qat)
    status = json.loads((paths.models / "q.json").read_text())
    assert status["state"] == "done" and [h["epoch"] for h in status["history"]] == [0, 1]
    model, _ = load_checkpoint(paths.models / "q.pt")
    assert model.cfg.quant == "int8" and all(g.ready for g in quantizers(model).values())
    assert not torch.equal(model.blocks[0].conv.weight, pre.blocks[0].conv.weight)
    # the batch norm statistics stay those of the float model
    assert torch.equal(model.blocks[0].norm.running_mean, pre.blocks[0].norm.running_mean)

    # epochs=0: post-training quantisation only (weights untouched, grids set)
    ptq = TrainConfig(**{**tiny, "epochs": 0}, init_from="pre", mix="finetune", quant="int8")
    train(LOG_SPEC, paths, "p", ptq)
    model, _ = load_checkpoint(paths.models / "p.pt")
    assert model.cfg.quant == "int8" and model.q["in"].ready
    assert torch.equal(model.blocks[0].conv.weight, pre.blocks[0].conv.weight)

    with pytest.raises(ValueError, match="needs init_from"):
        train(LOG_SPEC, paths, "bad", TrainConfig(**tiny, arch="harmonic", quant="int8"))
