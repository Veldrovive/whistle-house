"""Train WhistleNet (whistle, or whistle + hum) on generated (augmented) examples.

Training is meant to run on a workstation/GPU box (clone the repo + copy ``data/`` there), not
the Pi; the Pi only runs inference. ``--device auto`` picks CUDA/MPS when available.

Run via ``whistle-house train-detector`` (or ``whistle-house warmstart`` for the full
external-data recipe) or the manager's Models page. Progress is written to
``<data_dir>/models/<name>.json`` after every epoch so the manager can poll it.

Examples are generated on the fly (augmentation is random every time) by ``workers`` DataLoader
processes, each with its own ``ExampleGenerator``; the main process only runs the model.

Validation (once per epoch, so short epochs = frequent validation) uses fixed example sets:

* ``val``: generated from the *val* splits (speaker-disjoint external clips, held-out mic clips,
  synthetic). This is the generalisation number; the best checkpoint is chosen on its F1.
* ``mic_train``: fresh augmentations of the mic whistle clips being trained on. With only a
  handful of mic clips this keeps rising while ``val`` stalls or drops: that gap
  (``overfit_gap``) is the overfitting signal.
* ``mic_val``: held-out mic whistle clips only, when any exist.

A model with several classes (the ``harmonic`` arch: whistle + hum) reports every metric per
class (``whistle_f1``, ``hum_false_positive_rate``, ...); the unprefixed ones (``f1`` etc.) are
the mean over classes, so checkpoint selection and the overfitting signals work the same way.

``aux`` (``--aux speech``) adds presence-only outputs: a ``speech`` head trained on where the
speech interferers sound (``data/training.speech_labels``; frames labelled -1 are left out of
its loss). Its metrics are reported as ``speech_f1`` etc. and are not part of the mean that
picks the checkpoint. A fine-tune keeps the outputs of its checkpoint and can add the head to
one that has none (``model.add_aux``).

A class whose notes ring (``data/training.POLY_CLASSES``: ``pluck``) has several pitches per
frame and an onset output (``WhistleNetConfig.onsets``). Its pitch target is one bump per
sounding note, its onset target a bump at the pitch of every note in the frame it starts
(and half of one in the frames either side); a note's dying tail and the tones that ring
along with a pluck are left out of both losses. Its metrics count notes per frame: a pitch
peak within 1.5 bins of a labelled note is right, any other is a false one
(``pluck_precision`` / ``_recall`` / ``_f1``; ``pluck_overtone_rate`` = the share of false
ones that sit on an overtone or harmonic of a note), and ``pluck_onset_*`` the same for note
starts within 3 frames and 2 bins. ``init_from`` with a class the checkpoint lacks adds it
(``model.add_classes``).

When fine-tuning (``init_from``) the starting checkpoint is validated first as epoch 0 and is
the initial "best", so a fine-tune can never return something worse on ``val`` than it started
from. ``patience`` stops a run once ``val`` F1 has not improved for that many validations.

Resuming: after every validation the full training state (model, optimiser, LR schedule,
epoch, best F1, patience counter, history) is written atomically to
``models/<name>.resume.ckpt``, next to the best checkpoint ``<name>.pt``. ``train(...,
resume=True)`` (CLI ``--resume``) continues from it after a crash or a stop, at the next
epoch, and refuses if the run's settings changed; a run that already finished is not
repeated. The example stream gets a new seed per resume so data is not replayed. Validation
sets are rebuilt from the seed, so they are the same as before as long as ``data/`` and the
external datasets have not changed.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import maximum_filter

from whistle_house.data.store import RecordingStore
from whistle_house.data.training import (
    POLY_CLASSES,
    ExampleGenerator,
    GeneratorConfig,
    TrainingSources,
    _mp_context,
    collect_sources,
    config_for_mix,
    f0_to_bins,
    poly_columns,
)
from whistle_house.ml.model import (
    ARCHS,
    WhistleNet,
    WhistleNetConfig,
    add_aux,
    add_classes,
    add_quant,
    config_from_dict,
    load_checkpoint,
    log_bins_per_octave,
    save_checkpoint,
)
from whistle_house.ml.quant import calibrate
from whistle_house.ml.tracking import Tracker
from whistle_house.pipeline import Frontend, PipelineSpec
from whistle_house.settings import Paths, external_root
from whistle_house.threads import limit_worker_threads

log = logging.getLogger(__name__)


@dataclass
class TrainConfig:
    epochs: int = 20
    steps_per_epoch: int = 100
    batch_size: int = 16
    lr: float = 2e-3
    val_examples: int = 64
    seed: int = 0
    channels: int = 16
    # ml/model.ARCHS: small (Pi model) | large (reference, with lookahead) | harmonic (whistle +
    # hum, needs a log-frequency front end)
    arch: str = "small"
    # Changes to the arch for a model meant for a fixed-point port (both ignored with
    # init_from, which keeps the checkpoint's architecture): the blocks' non-linearity
    # (ml/model.ACTIVATIONS: gelu | relu | hardswish) and the number of channels (0 = the
    # arch's own; convolution cost goes with its square).
    activation: str = "gelu"
    width: int = 0
    # Fixed-point simulation (ml/quant.py): "int8" trains the init checkpoint with every
    # tensor and weight rounded as an int8 runtime would (quantisation-aware training; needs
    # init_from, batch-norm statistics stay frozen). The grids are set from 50 training
    # batches first, so epoch 0 is the checkpoint quantised as it is, and ``epochs=0`` only
    # does that (post-training quantisation). "" keeps what the init checkpoint is.
    quant: str = ""
    # sounds to detect (data/training.CLASSES); empty = the arch's own (whistle, or whistle+hum)
    classes: list[str] = field(default_factory=list)
    # ... and classes to detect besides those (the arch's own, or the init checkpoint's):
    # "pluck" (notes that ring; gets an onset output). On a checkpoint they are added to it.
    add_classes: list[str] = field(default_factory=list)
    # Classes that get an onset output ("a note starts here, at this pitch") besides the
    # ones whose notes ring, which always have one: names, or "all". For a whistle or hum
    # the detector does not use it yet; the manager shows it. On a checkpoint they are
    # added to it.
    onsets: list[str] = field(default_factory=list)
    # presence-only outputs to add (data/training.AUX_CLASSES: speech); empty = none, or the
    # ones the init checkpoint has
    aux: list[str] = field(default_factory=list)
    aux_weight: float = 1.0
    salience_weight: float = 1.0
    # onset outputs (classes whose notes ring): weight of their loss, and how much more a
    # missed onset costs than a false one (onsets are a few cells in ten thousand)
    onset_weight: float = 1.0
    onset_pos_weight: float = 3.0
    device: str = "auto"  # auto | cpu | cuda | mps
    mix: str = "mic"  # data mix preset: mic | pretrain | finetune (data/training.MIX_PRESETS)
    # channel / room simulation laid over the mix: v1 | channel | room (AUGMENT_PRESETS)
    augment: str = "v1"
    # synthesiser of the synthetic plucked notes (data/training.PLUCK_SYNTHS): v2 (2026-12-14)
    # | v1 (2026-12-04). Only matters with the pluck class. A run recorded before this setting
    # existed used v1.
    pluck_synth: str = "v2"
    external: list[str] = field(default_factory=list)  # external dataset names to use
    init_from: str | None = None  # checkpoint to fine-tune from (path or name in models/)
    patience: int = 0  # stop after this many validations without a better val F1 (0 = never)
    # Which epoch becomes <name>.pt: "best" (highest val F1) or "last". val is mostly external
    # data, so on a mic fine-tune "best" is often the init checkpoint or an epoch from the LR
    # warm-up that has hardly moved; "last" with a schedule that runs to its end (patience 0)
    # keeps what the fine-tune learned. Then judge it on recordings, not on val.
    keep: str = "best"
    workers: int = 4  # example-generation processes (0 = in the main process)
    wandb_project: str | None = None  # log to this Weights & Biases project (ml/tracking.py)
    wandb_group: str | None = None  # wandb group (warmstart: pretrain + fine-tune together)
    log_every: int = 10  # wandb: log the training loss every this many steps


def _arch_settings(cfg: TrainConfig) -> dict:
    """``WhistleNetConfig`` fields of a new model: the arch, with the run's own activation and
    width laid over it."""
    arch = {"channels": cfg.channels, **ARCHS[cfg.arch], "activation": cfg.activation}
    if cfg.width:
        arch["channels"] = cfg.width
    return arch


def _window_seconds(
    net: WhistleNetConfig, spec: PipelineSpec, data_dir: Path, default: float
) -> float:
    """Length of the training examples for a model: the mix's own (3 s) unless the model's
    receptive field needs more.

    A window starts from silence, like a stream, so only frames further in than the receptive
    field are trained with their whole context. Windows are at least 1.5x the receptive field
    (to the next half second). Every arch up to ``harmonic_deep`` (1.45 s) keeps 3 s."""
    fe = Frontend(spec.sample_rate, spec.transform, spec.filters, data_dir)
    times = fe.transform.push(np.zeros(spec.sample_rate, np.float32)).times
    period = float(np.median(np.diff(times)))
    need = 1.5 * net.receptive_field * period
    return max(default, float(np.ceil(need * 2) / 2))


class _ExampleStream(torch.utils.data.IterableDataset):
    """Endless stream of generated batches; every worker gets its own RNG + generator."""

    def __init__(
        self,
        frontend: dict,
        sources: TrainingSources,
        gcfg: GeneratorConfig,
        bs: int,
        seed: int,
        data_dir: Path | None = None,
    ):
        super().__init__()
        self.args = (frontend, sources, gcfg, data_dir)
        self.bs, self.seed = bs, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid = info.id if info else 0
        gen = ExampleGenerator(*self.args)
        rng = np.random.default_rng([self.seed, wid])
        while True:
            x, f0 = gen.batch(rng, self.bs)
            yield x.astype(np.float32), f0.astype(np.float32)


def _targets(f0: np.ndarray, freqs: np.ndarray, sigma_bins: float = 1.0):
    """f0 (B, T, K) -> presence (B, T, K) {0,1}, salience (B, T, K, F) gaussian bumps."""
    bins = f0_to_bins(f0, freqs)
    pres = (~np.isnan(bins)).astype(np.float32)
    grid = np.arange(len(freqs), dtype=np.float32)
    centre = np.nan_to_num(bins, nan=-1e3).astype(np.float32)[..., None]
    sal = np.exp(-0.5 * ((grid - centre) / sigma_bins) ** 2)
    return pres, (sal * pres[..., None]).astype(np.float32)


_ONSET_SHOULDER = 0.5  # onset target in the frames either side of the one a note starts in
_ONSET_FRESH = 12  # frames (~0.14 s) after a tone to ignore begins: its start is not judged
# A whistle or hum (one pitch per frame) starts a note where the detector's tracker would
# start an event: after more frames without it than the tracker bridges, or where the pitch
# jumps between two frames.
_ONSET_GAP = 3
_ONSET_JUMP = 1.5  # semitones


def _near(bins, n_bins: int, width: float, dev="cpu") -> torch.Tensor:
    """bins (..., S) fractional (NaN = none) -> (..., F) bool: is a bin within ``width`` of
    one? (The maps over the bins are built in torch, on ``dev``: in numpy on the training
    process they took a second per batch and left the GPU idle.)"""
    bins = torch.as_tensor(bins, dtype=torch.float32, device=dev)
    grid = torch.arange(n_bins, dtype=torch.float32, device=dev)
    d = torch.nan_to_num((grid - bins[..., None]).abs(), nan=float("inf"))
    return d.amin(dim=-2) <= width


def _bumps(bins, n_bins: int, dev="cpu", sigma_bins: float = 1.0) -> torch.Tensor:
    """bins (B, T, S) fractional (NaN = none) -> (B, T, F): a gaussian bump at each."""
    bins = torch.as_tensor(bins, dtype=torch.float32, device=dev)
    grid = torch.arange(n_bins, dtype=torch.float32, device=dev)
    centre = torch.nan_to_num(bins, nan=-1e3)[..., None]
    return torch.exp(-0.5 * ((grid - centre) / sigma_bins) ** 2).amax(dim=-2)


def _onset_map(bins, n_bins: int, dev="cpu") -> torch.Tensor:
    """Onset target (B, T, F) from the bins (B, T, S) of the notes starting in each frame:
    a bump there and ``_ONSET_SHOULDER`` of one in the frames either side."""
    onset = _bumps(bins, n_bins, dev)
    side = torch.zeros_like(onset)
    side[:, 1:] = onset[:, :-1]
    side[:, :-1] = torch.maximum(side[:, :-1], onset[:, 1:])
    return torch.maximum(onset, _ONSET_SHOULDER * side)


def _mono_onsets(f0: np.ndarray, freqs: np.ndarray, dev="cpu") -> dict:
    """Onset target of a class with one pitch per frame, from its f0 labels (B, T): a note
    starts where the sound comes in after ``_ONSET_GAP`` frames without it, or where the
    pitch jumps by more than ``_ONSET_JUMP`` semitones from one frame to the next. Where it
    comes back after a shorter gap, or is already on in the first frame, nobody can say:
    those cells are left out (``onset_w``). Maps are torch tensors on ``dev``, the bins of
    the starts (``onset_bins``, (B, T, 1)) numpy."""
    n = len(freqs)
    v = f0 > 0
    before = np.zeros_like(f0)
    before[:, 1:] = f0[:, :-1]
    quiet = np.ones_like(v)
    quiet[:, 0] = False
    for d in range(1, _ONSET_GAP + 1):
        quiet[:, d:] &= ~v[:, :-d]
    with np.errstate(divide="ignore", invalid="ignore"):
        jump = v & (before > 0) & (np.abs(12 * np.log2(f0 / before)) > _ONSET_JUMP)
    on = (v & quiet) | jump
    doubt = v & ~on & ~(before > 0)
    ob = f0_to_bins(np.where(on, f0, 0.0), freqs)[..., None]
    onset = _onset_map(ob, n, dev)
    unsure = _near(f0_to_bins(np.where(doubt, f0, 0.0), freqs)[..., None], n, 2.5, dev)
    return {"onset": onset, "onset_w": (~(unsure & (onset < 0.1))).float(), "onset_bins": ob}


def _poly_targets(y: np.ndarray, cols, freqs: np.ndarray, dev="cpu") -> dict:
    """Targets of a class whose notes ring, from the label array y (B, T, C) and the class's
    ``poly_columns``: pitch map ``sal`` (B, T, F) with a bump per sounding note, onset map
    ``onset`` with a bump where a note starts, and for each the cells that count (``*_w``:
    not those near a tone to ignore, unless a note is there); torch tensors on ``dev``. Also
    (numpy) the fractional bins of the notes (B, T, P), of the starting ones, and of the
    tones to ignore."""
    notes, flags, ignore = (y[..., c] for c in cols)
    n = len(freqs)
    nb, ib = f0_to_bins(notes, freqs), f0_to_bins(ignore, freqs)
    sal = _bumps(nb, n, dev)
    ob = np.where(flags > 0.5, nb, np.nan)
    onset = _onset_map(ob, n, dev)
    # the start of a tone to ignore: where its column was free or held another pitch before
    before = np.zeros_like(ignore)
    before[:, _ONSET_FRESH:] = ignore[:, :-_ONSET_FRESH]
    fresh = _near(np.where(ignore != before, ib, np.nan), n, 2.5, dev)
    return {
        "sal": sal,
        "sal_w": (~(_near(ib, n, 2.5, dev) & (sal < 0.1))).float(),
        "onset": onset,
        "onset_w": (~(fresh & (onset < 0.1))).float(),
        "note_bins": nb,
        "onset_bins": ob,
        "ignore_bins": ib,
    }


def _class_targets(y: np.ndarray, classes, aux, name: str, freqs: np.ndarray, dev="cpu") -> dict:
    """``_poly_targets`` or ``_mono_onsets`` of class ``name``, whichever kind it is."""
    if name in POLY_CLASSES:
        return _poly_targets(y, poly_columns(classes, aux, name), freqs, dev)
    return _mono_onsets(y[..., classes.index(name)], freqs, dev)


def _all_targets(
    y: np.ndarray,
    classes: tuple[str, ...],
    aux: tuple[str, ...],
    freqs: np.ndarray,
    onsets: tuple[str, ...] = (),
    dev="cpu",
) -> dict:
    """Every class's targets from a label array, as torch tensors on ``dev``: presence
    ``pres`` (B, T, K) and the frames it counts in ``pres_w``, pitch maps ``sal``
    (B, T, K, F) and their cells ``sal_w``, and for the classes with an onset output
    (``onsets``) ``onset`` / ``onset_w`` (B, T, O, F)."""
    nk = len(classes)
    pres, sal = (torch.from_numpy(a).to(dev) for a in _targets(y[..., :nk], freqs))
    pres_w, sal_w = torch.ones_like(pres), pres[..., None].repeat(1, 1, 1, len(freqs))
    per = {name: _class_targets(y, classes, aux, name, freqs, dev) for name in onsets}
    for k, name in enumerate(classes):
        if name not in POLY_CLASSES:
            continue
        t = per.get(name) or _class_targets(y, classes, aux, name, freqs, dev)
        state = torch.from_numpy(np.ascontiguousarray(y[..., k])).to(dev)
        pres[..., k], pres_w[..., k] = (state > 0.5).float(), (state >= 0).float()
        sal[:, :, k] = t["sal"]
        sal_w[:, :, k] = t["sal_w"] * pres[..., k, None]
    out = {"pres": pres, "pres_w": pres_w, "sal": sal, "sal_w": sal_w}
    if onsets:
        out["onset"] = torch.stack([per[name]["onset"] for name in onsets], dim=2)
        out["onset_w"] = torch.stack([per[name]["onset_w"] for name in onsets], dim=2)
    return out


def _poly_counts(present: np.ndarray, sal: np.ndarray, y: np.ndarray, cols, freqs) -> np.ndarray:
    """Counts for the metrics of a class whose notes ring, over one batch: present (B, T)
    predicted, sal (B, T, F) probabilities. Returns [right pitch peaks, false ones, false
    ones on an overtone or harmonic of a note, notes found, notes, notes in frames called
    present]."""
    n = len(freqs)
    nb = f0_to_bins(y[..., cols[0]], freqs)
    ib = f0_to_bins(y[..., cols[2]], freqs)
    peaks = np.zeros_like(sal, bool)
    peaks[..., 1:-1] = (sal[..., 1:-1] > sal[..., :-2]) & (sal[..., 1:-1] >= sal[..., 2:])
    peaks &= (sal >= 0.5) & present[..., None]
    at_note, at_ignore = _near(nb, n, 1.5).numpy(), _near(ib, n, 2.5).numpy()
    false = peaks & ~at_note & ~at_ignore
    # a false peak at 2x, 3x, 4x or 5-7.3x a note of its frame is the note's own partial
    # (looked up for at most 2000 of them: an untrained model has a great many)
    where = np.argwhere(false)
    over = 0.0
    for b, f, k in where[:2000]:
        ratio = freqs[k] / y[b, f, cols[0]][y[b, f, cols[0]] > 0]
        harmonic = (np.abs(ratio[:, None] / np.array([2, 3, 4]) - 1) < 0.04).any()
        over += bool(harmonic or np.any((ratio > 4.8) & (ratio < 7.5)))
    over *= len(where) / max(min(len(where), 2000), 1)
    wide = peaks.copy()
    wide[..., 1:] |= peaks[..., :-1]
    wide[..., :-1] |= peaks[..., 1:]
    has = ~np.isnan(nb)
    idx = np.clip(np.round(np.nan_to_num(nb)).astype(int), 0, n - 1)
    found = np.take_along_axis(wide, idx, axis=-1) & has
    counts = [(peaks & at_note).sum(), false.sum(), over, found.sum(), has.sum()]
    return np.array([*counts, (has & present[..., None]).sum()], np.float64)


def _poly_metrics(counts: np.ndarray, present: np.ndarray, state: np.ndarray) -> dict:
    right, false, over, found, notes, notes_present = counts
    prec, rec = right / max(right + false, 1), found / max(notes, 1)
    return {
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(2 * prec * rec / max(prec + rec, 1e-9)),
        "false_positive_rate": float((present & (state == 0)).sum() / max((state == 0).sum(), 1)),
        "pitch_acc_1st": float(found / max(notes_present, 1)),
        "overtone_rate": float(over / max(false, 1)),
    }


def _onset_counts(onset: np.ndarray, target: dict) -> np.ndarray:
    """[right, false, found, all] onsets of one class over a batch: onset (B, T, F)
    probabilities against its targets. A predicted onset is a cell at 0.5 or more that is
    the highest of its 3x3 neighbours; it is right within 3 frames and 2 bins of a labelled
    start (each start takes one), and not counted where the target leaves cells out."""
    top = (onset >= 0.5) & (onset == maximum_filter(onset, size=(1, 3, 3)))
    top &= target["onset_w"].cpu().numpy() > 0
    ob = target["onset_bins"]
    out = np.zeros(4)
    for b in range(len(onset)):
        pred = [tuple(p) for p in np.argwhere(top[b])]
        used: set = set()
        truth = [(f, ob[b, f, k]) for f, k in np.argwhere(~np.isnan(ob[b]))]
        for f, k in truth:
            near = [p for p in pred if p not in used and abs(p[0] - f) <= 3 and abs(p[1] - k) <= 2]
            if near:
                used.add(min(near, key=lambda p: abs(p[0] - f)))
        out += [len(used), len(pred) - len(used), len(used), len(truth)]
    return out


def _onset_metrics(counts: np.ndarray) -> dict:
    right, false, found, total = counts
    prec, rec = right / max(right + false, 1), found / max(total, 1)
    return {
        "onset_precision": float(prec),
        "onset_recall": float(rec),
        "onset_f1": float(2 * prec * rec / max(prec + rec, 1e-9)),
    }


def _onset_classes(classes: tuple[str, ...], wanted) -> tuple[str, ...]:
    """The classes that get an onset output, in the order of ``classes``: those whose notes
    ring, and the ones asked for (names, or "all")."""
    unknown = set(wanted) - set(classes) - {"all"}
    if unknown:
        raise ValueError(f"onsets: {sorted(unknown)} are not classes of this model ({classes})")
    return tuple(c for c in classes if c in POLY_CLASSES or c in wanted or "all" in wanted)


def _pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# the metrics every class has (their mean over the classes is reported under the plain names)
_CLASS_KEYS = ("precision", "recall", "f1", "false_positive_rate", "pitch_acc_1st", "overtone_rate")


def _class_metrics(p: np.ndarray, est_hz: np.ndarray, f0: np.ndarray) -> dict:
    """Frame metrics for one class: p (B, T) predicted present, est_hz / f0 (B, T) pitches."""
    t = f0 > 0
    tp, fp, fn = (p & t).sum(), (p & ~t).sum(), (~p & t).sum()
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    both = p & t
    st = 12 * np.log2(est_hz[both] / f0[both]) if both.any() else np.array([])
    pitch_ok = np.abs(st) <= 1.0
    # reported pitch is the 2nd-4th harmonic of the labelled one (within 0.7 semitone)
    overtone = sum(np.abs(st - 12 * np.log2(k)) <= 0.7 for k in (2, 3, 4)) > 0
    return {
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(2 * prec * rec / max(prec + rec, 1e-9)),
        "false_positive_rate": float(fp / max((~t).sum(), 1)),
        "pitch_acc_1st": float(pitch_ok.mean()) if pitch_ok.size else 0.0,
        "overtone_rate": float(np.mean(overtone)) if st.size else 0.0,
    }


def _evaluate(
    model: WhistleNet, x: np.ndarray, f0: np.ndarray, freqs: np.ndarray, norm, dev
) -> dict:
    """x (B, T, F), f0 (B, T, K + A [+ the notes of classes whose notes ring]) -> metrics. With one class: that class's metrics. With
    several: the mean over classes under the plain names, plus ``<class>_<metric>`` for each.
    The A presence-only outputs (``cfg.aux``; labels 1 / 0 / -1 = ignore) add
    ``<name>_precision`` / ``_recall`` / ``_f1`` / ``_false_positive_rate``, outside the mean."""
    model.eval()
    classes, aux, onsets = model.cfg.classes, model.cfg.aux, model.cfg.onsets
    nk = len(classes)
    poly = {k: name for k, name in enumerate(classes) if name in POLY_CLASSES}
    counts = {k: np.zeros(6) for k in poly}
    starts = {name: np.zeros(4) for name in onsets}
    pres_parts, bin_parts = [], []
    with torch.no_grad():
        for i in range(0, len(x), 32):  # chunked: a big val set must not blow up GPU memory
            pres, sal = model(torch.from_numpy((x[i : i + 32] - norm[0]) / norm[1]).to(dev))
            pres_parts.append(torch.sigmoid(pres).cpu().numpy())
            bin_parts.append(sal[:, :, :nk].argmax(-1).cpu().numpy())
            y = f0[i : i + 32]
            for k, name in poly.items():
                counts[k] += _poly_counts(
                    pres_parts[-1][..., k] >= 0.5,
                    torch.sigmoid(sal[:, :, k]).cpu().numpy(),
                    y,
                    poly_columns(classes, aux, name),
                    freqs,
                )
            for o, name in enumerate(onsets, start=nk):
                starts[name] += _onset_counts(
                    torch.sigmoid(sal[:, :, o]).cpu().numpy(),
                    _class_targets(y, classes, aux, name, freqs, dev),
                )
    model.train()
    p = np.concatenate(pres_parts) >= 0.5  # (B, T, K)
    est_hz = freqs[np.concatenate(bin_parts)]
    per = [
        _poly_metrics(counts[k], p[..., k], f0[..., k])
        if k in poly
        else _class_metrics(p[..., k], est_hz[..., k], f0[..., k])
        for k in range(nk)
    ]
    for name in onsets:  # outside the mean, like the presence-only outputs
        per[classes.index(name)].update(_onset_metrics(starts[name]))
    if len(classes) == 1:
        out = per[0]
    else:
        out = {key: float(np.mean([m[key] for m in per])) for key in _CLASS_KEYS}
        for name, m in zip(classes, per, strict=True):
            out.update({f"{name}_{key}": v for key, v in m.items()})
    for a, name in enumerate(model.cfg.aux, start=len(classes)):
        out.update(
            {f"{name}_{key}": v for key, v in _presence_metrics(p[..., a], f0[..., a]).items()}
        )
    return out


def _presence_metrics(p: np.ndarray, target: np.ndarray) -> dict:
    """Frame metrics of a presence-only output: p predicted, target 1 / 0 / -1 (= ignored)."""
    ok, t = target >= 0, target > 0.5
    tp, fp, fn = (p & t & ok).sum(), (p & ~t & ok).sum(), (~p & t & ok).sum()
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(2 * prec * rec / max(prec + rec, 1e-9)),
        "false_positive_rate": float(fp / max((~t & ok).sum(), 1)),
    }


def _resolve_checkpoint(ref: str, paths: Paths) -> Path:
    p = Path(ref)
    if p.exists():
        return p
    p = paths.models / (ref if ref.endswith(".pt") else f"{ref}.pt")
    if not p.exists():
        raise FileNotFoundError(f"checkpoint {ref!r} not found")
    return p


# TrainConfig fields that may differ when a run is resumed (they don't change what is learned)
_CALIBRATION_BATCHES = 50  # training batches that set a quantised model's grids
_RESUME_FREE = {"device", "workers", "patience", "wandb_project", "wandb_group", "log_every"}
# TrainConfig fields whose default changed when they were added: what a run recorded before
# them did
_OLD_DEFAULTS = {"pluck_synth": "v1"}


def _atomic_save(obj, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _load_resume(path: Path, frontend: dict, cfg: TrainConfig) -> dict:
    """The resume state at ``path``, if the run's settings match ``cfg``. A field of
    ``_OLD_DEFAULTS`` the run was recorded without is set on ``cfg`` to its old value."""
    rs = torch.load(path, map_location="cpu", weights_only=False)
    if rs["frontend"] != frontend:
        raise ValueError(f"{path}: the run was started on a different front-end; can't resume")
    # a state written before a setting existed ran with that setting's default, except for
    # those whose old behaviour is not the default (_OLD_DEFAULTS); the run continues with
    # what it was started with
    saved = rs["status"]["config"]
    for k, v in _OLD_DEFAULTS.items():
        if k not in saved:
            if getattr(cfg, k) != v:
                log.info("%s: run started before %s existed: continuing with %r", path, k, v)
            setattr(cfg, k, v)
    old, new = {**asdict(TrainConfig()), **_OLD_DEFAULTS, **saved}, asdict(cfg)
    changed = sorted(k for k in new if k not in _RESUME_FREE and old.get(k) != new[k])
    if changed:
        diff = ", ".join(f"{k}: {old.get(k)!r} -> {new[k]!r}" for k in changed)
        raise ValueError(f"{path}: settings differ from the interrupted run ({diff})")
    return rs


def train(
    spec: PipelineSpec, paths: Paths, name: str, cfg: TrainConfig, resume: bool = False
) -> Path:
    """Train ``name`` and return its best checkpoint. ``resume``: continue an interrupted run
    from its resume state if there is one (else start fresh); return at once if it finished."""
    if cfg.keep not in ("best", "last"):
        raise ValueError(f"keep must be 'best' or 'last', got {cfg.keep!r}")
    torch.manual_seed(cfg.seed)
    status_path = paths.models / f"{name}.json"
    ckpt_path = paths.models / f"{name}.pt"
    state_path = paths.resume_state(name)
    paths.models.mkdir(parents=True, exist_ok=True)
    frontend = spec.frontend_dict()
    rs = _load_resume(state_path, frontend, cfg) if resume and state_path.exists() else None
    if rs is not None and rs["done"]:
        log.info("%s already finished (%s); nothing to resume", name, state_path)
        return ckpt_path
    if rs is not None:
        status = rs["status"]
        status["state"] = "preparing"
        # a setting the run was recorded without stays out, so that the same command (whose
        # default for it may be another value) resumes it again after the next crash
        status["config"] = {
            k: v for k, v in asdict(cfg).items() if k not in _OLD_DEFAULTS or k in status["config"]
        }
        status.setdefault("resumed", []).append({"epoch": rs["epoch"], "time": time.time()})
        status.pop("error", None)
        log.info("resuming %s after epoch %d (best f1 %.4f)", name, rs["epoch"], rs["best"])
    else:
        state_path.unlink(missing_ok=True)  # a fresh run: an older run's state must not be resumed
        status = {
            "name": name,
            "state": "preparing",
            "pipeline": spec.name,
            "frontend": frontend,
            "config": asdict(cfg),
            "history": [],
            "started": time.time(),
        }

    def write_status() -> None:
        status_path.write_text(json.dumps(status, indent=2))

    write_status()
    tracker = Tracker()  # wandb, once the model is built (off without cfg.wandb_project)
    try:
        init = None  # (path, model, checkpoint) when fine-tuning
        if cfg.init_from:
            init_path = _resolve_checkpoint(cfg.init_from, paths)
            init = (init_path, *load_checkpoint(init_path))
            if init[2]["frontend"] != frontend:
                raise ValueError(
                    f"{init_path} was trained on a different front-end; fine-tune with the "
                    f"pipeline it came from ({init[2]['frontend']})"
                )
            # a fine-tune keeps the checkpoint's outputs, and may add classes after them
            classes = tuple(init[1].cfg.classes)
            classes += tuple(c for c in (*cfg.classes, *cfg.add_classes) if c not in classes)
            onsets = _onset_classes(classes, [*cfg.onsets, *init[1].cfg.onsets])
            init = (init[0], add_classes(init[1], classes, onsets), init[2])
            if cfg.aux:  # ... and may add presence-only ones to a checkpoint without any
                init = (init[0], add_aux(init[1], tuple(cfg.aux)), init[2])
            aux = tuple(init[1].cfg.aux)
            if cfg.quant:  # ... and becomes a fixed-point simulation (grids set below)
                init = (init[0], add_quant(init[1], cfg.quant), init[2])
        else:
            if cfg.quant:
                raise ValueError(
                    "quant needs init_from: quantisation-aware training starts from a "
                    "trained float checkpoint"
                )
            if cfg.arch not in ARCHS:
                raise ValueError(f"unknown arch {cfg.arch!r}; choose from {sorted(ARCHS)}")
            classes = tuple(cfg.classes) or tuple(ARCHS[cfg.arch].get("classes", ("whistle",)))
            classes += tuple(c for c in cfg.add_classes if c not in classes)
            aux = tuple(cfg.aux)
            onsets = _onset_classes(classes, cfg.onsets)
        status["classes"] = list(classes)
        status["onsets"] = list(onsets)
        status["aux"] = list(aux)
        net_cfg = init[1].cfg if init is not None else WhistleNetConfig(**_arch_settings(cfg))
        gcfg = config_for_mix(cfg.mix, classes, cfg.augment, aux=aux, pluck_synth=cfg.pluck_synth)
        window_s = _window_seconds(net_cfg, spec, paths.root, gcfg.window_s)
        gcfg = replace(gcfg, window_s=window_s)
        status["window_s"] = window_s
        common = {
            "store": RecordingStore(paths.recordings),
            "label_cache_dir": paths.label_cache,
            "external_root": external_root(required=bool(cfg.external)),
            "external_datasets": cfg.external,
            "noise_dirs": [paths.noise],
            "config": gcfg,
            "workers": max(1, cfg.workers),
            "data_dir": paths.root,
        }
        train_src = collect_sources(frontend, ("train",), **common)
        val_src = collect_sources(frontend, ("val",), **common)
        if not val_src.has_positives():
            val_src = train_src  # early days: validate on fresh draws from train sources
        status["data"] = {"train": train_src.summary(), "val": val_src.summary()}
        write_status()

        gen = ExampleGenerator(frontend, train_src, gcfg, paths.root)
        freqs = gen.axis.freqs
        ecfg = gcfg.eval_config()  # validation: no training-only mic-clip augmentation
        vx, vf0 = ExampleGenerator(frontend, val_src, ecfg, paths.root).batch(
            np.random.default_rng(cfg.seed + 1), cfg.val_examples
        )
        vx = vx.astype(np.float32)
        # Probe sets made only of mic whistle/hum clips (+ the usual interferers/augmentation):
        # the clips being trained on, and held-out mic clips when there are any.
        probes: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        if gcfg.p_mic_whistle > 0 or gcfg.p_mic_hum > 0 or gcfg.p_mic_pluck > 0:
            n_probe = max(4, cfg.val_examples // 2)
            for key, psrc in (("mic_train", train_src), ("mic_val", val_src)):
                if key == "mic_val" and val_src is train_src:
                    continue
                kinds = [
                    k
                    for k, clips in (
                        ("whistle", psrc.mic_positives),
                        ("hum", psrc.mic_hums),
                        ("pluck", psrc.mic_plucks),
                    )
                    if clips and k in classes
                ]
                if not kinds:
                    continue
                share = 0.7 / len(kinds)
                probe_cfg = replace(
                    ecfg,
                    p_mic_whistle=share if "whistle" in kinds else 0.0,
                    p_mic_hum=share if "hum" in kinds else 0.0,
                    p_ext_whistle=0.0,
                    p_synth_whistle=0.0,
                    p_ext_hum=0.0,
                    p_synth_hum=0.0,
                    p_mic_pluck=share if "pluck" in kinds else 0.0,
                    p_synth_pluck=0.0,
                )
                px, pf0 = ExampleGenerator(frontend, psrc, probe_cfg, paths.root).batch(
                    np.random.default_rng(cfg.seed + 2), n_probe
                )
                probes[key] = (px.astype(np.float32), pf0)

        def validate() -> dict:
            m = _evaluate(model, vx, vf0, freqs, norm, dev)
            for key, (px, pf0) in probes.items():
                pm = _evaluate(model, px, pf0, freqs, norm, dev)
                m.update({f"{key}_{k}": v for k, v in pm.items()})
            if "mic_train_f1" in m:
                m["overfit_gap"] = m["mic_train_f1"] - m["f1"]
            return m

        dev = _pick_device(cfg.device)
        status["device"] = str(dev)
        if rs is not None:  # same architecture and normalisation as the interrupted run
            model = WhistleNet(config_from_dict(rs["arch"]))
            model.load_state_dict(rs["model"])
            norm = tuple(rs["norm"])
        elif init is not None:
            init_path, model, ck = init
            norm = (ck["norm"]["mean"], ck["norm"]["std"])
            status["init_from"] = str(init_path)
        else:
            xs, _ = gen.batch(np.random.default_rng(cfg.seed), 16)
            norm = (float(xs.mean()), float(xs.std() + 1e-6))
            arch = {**_arch_settings(cfg), "classes": classes, "aux": aux, "onsets": onsets}
            if arch.get("harmonics"):  # harmonic input: multiples are bin shifts on a log axis
                arch["bins_per_octave"] = log_bins_per_octave(freqs)
            model = WhistleNet(WhistleNetConfig(n_bins=len(freqs), **arch))
        model = model.to(dev)
        model.train()
        start_epoch = rs["epoch"] if rs is not None else 0

        # a resumed run draws new examples rather than replaying the ones it already saw
        stream_seed = cfg.seed + 1_000_003 * start_epoch
        stream = _ExampleStream(frontend, train_src, gcfg, cfg.batch_size, stream_seed, paths.root)
        loader = torch.utils.data.DataLoader(
            stream,
            batch_size=None,
            num_workers=cfg.workers,
            prefetch_factor=4 if cfg.workers else None,
            persistent_workers=cfg.workers > 0,
            multiprocessing_context=_mp_context() if cfg.workers else None,
            worker_init_fn=limit_worker_threads if cfg.workers else None,
        )
        batches = iter(loader)

        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=cfg.lr, total_steps=max(1, cfg.epochs * cfg.steps_per_epoch)
        )
        best, stale = -1.0, 0
        if rs is not None:
            opt.load_state_dict(rs["opt"])
            sched.load_state_dict(rs["sched"])
            best, stale = rs["best"], rs["stale"]
            torch.set_rng_state(rs["torch_rng"])
        status["state"] = "training"
        status["params"] = sum(p.numel() for p in model.parameters())
        prev = status.get("wandb") or {}
        tracker = Tracker.start(
            cfg.wandb_project,
            name,
            cfg.wandb_group,
            {
                **asdict(cfg),
                "pipeline": spec.name,
                "frontend": frontend,
                "classes": list(classes),
                "aux": list(aux),
                "params": status["params"],
                "data": status["data"],
            },
            run_id=prev.get("id") if prev.get("project") == cfg.wandb_project else None,
        )
        status["wandb"] = tracker.info or prev or None
        write_status()
        spe = cfg.steps_per_epoch

        def log_validation(metrics: dict) -> None:
            e = metrics["epoch"]
            tracker.log(e * spe, {k: v for k, v in metrics.items() if k != "epoch"}, "val/")
            tracker.log(e * spe, {"epoch": e})
            if status.get("best") is metrics:
                tracker.summary({"best_f1": best, "best_epoch": e})

        def save_state(epoch: int, done: bool = False) -> None:
            """Everything needed to continue after ``epoch`` (atomic: a crash mid-write keeps
            the previous state)."""
            _atomic_save(
                {
                    "epoch": epoch,
                    "done": done,
                    "arch": asdict(model.cfg),
                    "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "opt": opt.state_dict(),
                    "sched": sched.state_dict(),
                    "best": best,
                    "stale": stale,
                    "norm": list(norm),
                    "frontend": frontend,
                    "torch_rng": torch.get_rng_state(),
                    "status": status,
                },
                state_path,
            )

        def save_model(metrics: dict) -> None:
            meta = {
                "metrics": metrics,
                "mix": cfg.mix,
                "augment": cfg.augment,
                "pluck_synth": cfg.pluck_synth,
                "external": cfg.external,
                "data": status["data"],
            }
            save_checkpoint(ckpt_path, model.cpu(), norm, frontend, meta)
            model.to(dev)

        def keep_if_best(metrics: dict) -> bool:
            nonlocal best
            if metrics["f1"] <= best:
                return False
            best = metrics["f1"]
            status["best"] = metrics
            save_model(metrics)
            return True

        if cfg.quant and rs is None and not model.q["in"].ready:
            # set every tensor's grid from training batches before anything is measured
            calibrate(
                model,
                (
                    torch.from_numpy((next(batches)[0].numpy() - norm[0]) / norm[1]).float().to(dev)
                    for _ in range(_CALIBRATION_BATCHES)
                ),
            )
            model.train()
            log.info("%s: grids set from %d batches", cfg.quant, _CALIBRATION_BATCHES)
        if cfg.init_from and rs is None:  # baseline: the checkpoint we start from, untouched
            # (with quant: quantised as it is, i.e. post-training quantisation)
            metrics = validate()
            metrics.update(epoch=0, loss=None, seconds=0.0)
            status["history"].append(metrics)
            log.info("epoch 0 (init checkpoint) %s", metrics)
            keep_if_best(metrics)
            log_validation(metrics)
            write_status()
            save_state(0)
        stopped = cfg.patience and stale >= cfg.patience  # resumed after its last epoch
        for epoch in range(start_epoch, 0 if stopped else cfg.epochs):
            t0, losses = time.time(), []
            for i in range(cfg.steps_per_epoch):
                x, f0 = next(batches)
                x, f0 = x.numpy(), f0.numpy()
                nk = len(classes)
                x_t = torch.from_numpy((x - norm[0]) / norm[1]).float().to(dev)
                pres, sal = model(x_t)
                loss_o = None
                if not onsets and not any(c in POLY_CLASSES for c in classes):
                    pres_t, sal_t = _targets(f0[..., :nk], freqs)
                    pres_t = torch.from_numpy(pres_t).to(dev)
                    sal_t = torch.from_numpy(sal_t).to(dev)
                    # every class: presence everywhere, pitch only in the frames where it sounds
                    loss_p = F.binary_cross_entropy_with_logits(pres[..., :nk], pres_t)
                    mask = pres_t[..., None].expand_as(sal)
                    loss_s = (
                        F.binary_cross_entropy_with_logits(sal, sal_t, reduction="none") * mask
                    ).sum() / (mask.sum() + 1)
                    loss = loss_p + cfg.salience_weight * loss_s
                else:
                    # the same, with the frames and cells that are neither one nor the other
                    # left out, and the onset maps (every frame: a start comes out of nothing)
                    tg = _all_targets(f0, classes, aux, freqs, onsets, dev)
                    bce = F.binary_cross_entropy_with_logits
                    loss_p = (
                        bce(pres[..., :nk], tg["pres"], reduction="none") * tg["pres_w"]
                    ).sum()
                    loss_p = loss_p / (tg["pres_w"].sum() + 1)
                    loss_s = (bce(sal[:, :, :nk], tg["sal"], reduction="none") * tg["sal_w"]).sum()
                    loss_s = loss_s / (tg["sal_w"].sum() + 1)
                    loss = loss_p + cfg.salience_weight * loss_s
                    if onsets:  # per frame (summed over the bins), like presence
                        loss_o = bce(
                            sal[:, :, nk:],
                            tg["onset"],
                            reduction="none",
                            pos_weight=torch.tensor(cfg.onset_pos_weight, device=dev),
                        )
                        loss_o = (loss_o * tg["onset_w"]).sum() / tg["onset_w"][..., 0].numel()
                        loss = loss + cfg.onset_weight * loss_o
                loss_a = None
                if aux:  # presence-only outputs: every frame whose label is not "ignore" (-1)
                    aux_t = torch.from_numpy(f0[..., nk : nk + len(aux)]).to(dev)
                    known = (aux_t >= 0).float()
                    loss_a = (
                        F.binary_cross_entropy_with_logits(
                            pres[..., nk:], aux_t.clamp(min=0), reduction="none"
                        )
                        * known
                    ).sum() / (known.sum() + 1)
                    loss = loss + cfg.aux_weight * loss_a
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                losses.append(loss.item())
                gstep = epoch * spe + i + 1
                if gstep % cfg.log_every == 0:
                    tracker.log(
                        gstep,
                        {
                            "loss": np.mean(losses[-cfg.log_every :]),
                            "loss_presence": loss_p.item(),
                            "loss_salience": loss_s.item(),
                            **({"loss_aux": loss_a.item()} if loss_a is not None else {}),
                            **({"loss_onset": loss_o.item()} if loss_o is not None else {}),
                            "lr": sched.get_last_lr()[0],
                        },
                        "train/",
                    )
            metrics = validate()
            metrics.update(epoch=epoch + 1, loss=float(np.mean(losses)), seconds=time.time() - t0)
            status["history"].append(metrics)
            log.info("epoch %d %s", epoch + 1, metrics)
            stale = 0 if keep_if_best(metrics) else stale + 1
            log_validation(metrics)
            if cfg.patience and stale >= cfg.patience:
                status["stopped_early"] = epoch + 1
                log.info(
                    "stopping: val f1 has not improved for %d validations (best: epoch %d)",
                    stale,
                    status["best"]["epoch"],
                )
                break
            write_status()
            save_state(epoch + 1)
        if cfg.keep == "last" and status["history"]:  # <name>.pt = where training ended
            save_model(status["history"][-1])
            status["kept"] = {"epoch": status["history"][-1]["epoch"], "which": "last"}
            log.info("kept the last epoch (%d) as %s", status["kept"]["epoch"], ckpt_path.name)
        status["state"] = "done"
        status["finished"] = time.time()
        write_status()
        save_state(status.get("stopped_early", cfg.epochs), done=True)
        tracker.finish()
    except BaseException as e:  # incl. Ctrl-C: the wandb run is marked failed, resume continues it
        tracker.finish(failed=True)
        if isinstance(e, Exception):
            status["state"] = "failed"
            status["error"] = repr(e)
            write_status()
        raise
    return ckpt_path
