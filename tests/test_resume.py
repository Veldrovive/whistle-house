"""Resuming an interrupted training run (``train(..., resume=True)`` / ``--resume``)."""

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("librosa")

from test_harmonic import LOG_SPEC, _store_with_hums

from whistle_house.ml import train as train_mod
from whistle_house.ml.train import TrainConfig, train

TINY = {
    "epochs": 3,
    "steps_per_epoch": 2,
    "batch_size": 2,
    "val_examples": 4,
    "device": "cpu",
    "workers": 0,
    "arch": "harmonic",
}


class Crash(RuntimeError):
    pass


def _crash_at_step(monkeypatch, n: int) -> None:
    """Make the n-th training step (1-based) raise, as a crash would."""
    calls = {"n": 0}
    real = train_mod._targets

    def targets(*a, **kw):
        calls["n"] += 1
        if calls["n"] == n:
            raise Crash("boom")
        return real(*a, **kw)

    monkeypatch.setattr(train_mod, "_targets", targets)


def test_resume_continues_after_the_last_finished_epoch(tmp_path, monkeypatch):
    paths, _ = _store_with_hums(tmp_path)
    cfg = TrainConfig(**TINY)
    state = paths.resume_state("r")

    with monkeypatch.context() as m:
        _crash_at_step(m, 5)  # first step of epoch 3
        with pytest.raises(Crash):
            train(LOG_SPEC, paths, "r", cfg)
    status = json.loads((paths.models / "r.json").read_text())
    assert status["state"] == "failed" and [h["epoch"] for h in status["history"]] == [1, 2]
    saved = torch.load(state, weights_only=False)
    assert saved["epoch"] == 2 and not saved["done"]
    assert saved["sched"]["last_epoch"] == 4  # 2 epochs x 2 steps

    # other settings are refused; device / workers / patience may change
    with pytest.raises(ValueError, match="epochs"):
        train(LOG_SPEC, paths, "r", TrainConfig(**{**TINY, "epochs": 5}), resume=True)

    train(LOG_SPEC, paths, "r", TrainConfig(**{**TINY, "patience": 9}), resume=True)
    status = json.loads((paths.models / "r.json").read_text())
    assert status["state"] == "done" and "error" not in status
    assert [h["epoch"] for h in status["history"]] == [1, 2, 3]
    assert [r["epoch"] for r in status["resumed"]] == [2]
    saved = torch.load(state, weights_only=False)
    assert saved["done"] and saved["epoch"] == 3 and saved["sched"]["last_epoch"] == 6
    assert (paths.models / "r.pt").exists()

    # resuming a finished run does nothing
    before = (paths.models / "r.pt").stat().st_mtime_ns, (paths.models / "r.json").read_text()
    train(LOG_SPEC, paths, "r", cfg, resume=True)
    assert ((paths.models / "r.pt").stat().st_mtime_ns, (paths.models / "r.json").read_text()) == (
        before
    )

    # a fresh run (no resume) forgets the old state at once, so a later --resume can't pick it up
    with monkeypatch.context() as m:
        _crash_at_step(m, 1)
        with pytest.raises(Crash):
            train(LOG_SPEC, paths, "r", cfg)
    assert not state.exists()


def test_resumed_finetune_skips_the_init_validation(tmp_path, monkeypatch):
    paths, _ = _store_with_hums(tmp_path)
    train(LOG_SPEC, paths, "pre", TrainConfig(**{**TINY, "epochs": 1}))
    ft = TrainConfig(**{**TINY, "init_from": "pre", "mix": "finetune"})
    with monkeypatch.context() as m:
        _crash_at_step(m, 3)  # epoch 2
        with pytest.raises(Crash):
            train(LOG_SPEC, paths, "ft", ft)
    train(LOG_SPEC, paths, "ft", ft, resume=True)
    status = json.loads((paths.models / "ft.json").read_text())
    assert [h["epoch"] for h in status["history"]] == [0, 1, 2, 3]


def test_wandb_run_is_continued_on_resume(tmp_path, monkeypatch):
    pytest.importorskip("wandb")
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setenv("WANDB_DIR", str(tmp_path))
    monkeypatch.setenv("WANDB_SILENT", "true")
    paths, _ = _store_with_hums(tmp_path)
    cfg = TrainConfig(**{**TINY, "log_every": 1}, wandb_project="test", wandb_group="g")
    with monkeypatch.context() as m:
        _crash_at_step(m, 5)
        with pytest.raises(Crash):
            train(LOG_SPEC, paths, "w", cfg)
    first = json.loads((paths.models / "w.json").read_text())["wandb"]
    assert first["project"] == "test" and first["id"]
    train(LOG_SPEC, paths, "w", cfg, resume=True)
    status = json.loads((paths.models / "w.json").read_text())
    assert status["state"] == "done" and status["wandb"]["id"] == first["id"]
    runs = list((tmp_path / "wandb").glob(f"offline-run-*-{first['id']}"))
    assert len(runs) == 2  # the crashed and the resumed process, one wandb run id


def test_keep_last_saves_the_final_epoch_not_the_best(tmp_path):
    """`--keep last`: <name>.pt holds the weights training ended with (for mic fine-tunes,
    where val F1 often keeps the init checkpoint)."""
    paths, _ = _store_with_hums(tmp_path)
    train(LOG_SPEC, paths, "pre", TrainConfig(**TINY))
    train(LOG_SPEC, paths, "ft", TrainConfig(**TINY, init_from="pre", mix="finetune", keep="last"))
    status = json.loads((paths.models / "ft.json").read_text())
    assert status["kept"] == {"epoch": 3, "which": "last"}
    kept = torch.load(paths.models / "ft.pt", weights_only=False)
    final = torch.load(paths.resume_state("ft"), weights_only=False)
    assert kept["meta"]["metrics"]["epoch"] == 3
    for k, v in final["model"].items():
        assert torch.equal(kept["state_dict"][k], v)
    with pytest.raises(ValueError, match="keep"):
        train(LOG_SPEC, paths, "bad", TrainConfig(**TINY, keep="first"))


def test_room_mic_preset_only_changes_the_mic_weight():
    from whistle_house.data.training import config_for_mix

    room = config_for_mix("finetune", ("whistle", "hum"), "room")
    mic = config_for_mix("finetune", ("whistle", "hum"), "room-mic")
    assert mic.interferer_weights["mic"] == 3 * room.interferer_weights["mic"]
    mic.interferer_weights["mic"] = room.interferer_weights["mic"]
    assert mic == room


def test_a_run_recorded_before_pluck_synth_resumes_with_v1(tmp_path, monkeypatch):
    """`pluck_synth` came with v2 as its default; a run recorded without it used v1. The same
    command (default v2) resumes it, with v1, also after a second crash."""
    paths, _ = _store_with_hums(tmp_path)
    state = paths.resume_state("old")
    used = []
    real = train_mod.config_for_mix

    def spy(*a, **kw):
        used.append(kw.get("pluck_synth"))
        return real(*a, **kw)

    monkeypatch.setattr(train_mod, "config_for_mix", spy)

    def forget_setting():  # as a resume state written before the setting existed
        saved = torch.load(state, weights_only=False)
        del saved["status"]["config"]["pluck_synth"]
        torch.save(saved, state)

    cfg = TrainConfig(**TINY)
    assert cfg.pluck_synth == "v2"
    with monkeypatch.context() as m:
        _crash_at_step(m, 3)
        with pytest.raises(Crash):
            train(LOG_SPEC, paths, "old", cfg)
    forget_setting()
    with monkeypatch.context() as m:
        _crash_at_step(m, 1)  # crashes again in its first step after resuming
        with pytest.raises(Crash):
            train(LOG_SPEC, paths, "old", TrainConfig(**TINY), resume=True)
    assert used == ["v2", "v1"]
    assert "pluck_synth" not in json.loads((paths.models / "old.json").read_text())["config"]
    train(LOG_SPEC, paths, "old", TrainConfig(**TINY), resume=True)
    assert used[-1] == "v1"
    assert json.loads((paths.models / "old.json").read_text())["state"] == "done"

    # a run recorded with the setting is held to it
    with monkeypatch.context() as m:
        _crash_at_step(m, 3)
        with pytest.raises(Crash):
            train(LOG_SPEC, paths, "new", cfg)
    with pytest.raises(ValueError, match="pluck_synth"):
        train(LOG_SPEC, paths, "new", TrainConfig(**TINY, pluck_synth="v1"), resume=True)
