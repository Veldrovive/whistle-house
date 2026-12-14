"""Run pipeline variants over every kalimba clip the way the manager's Data page does
(Pipeline.analyze: fresh state, 4096-sample chunks) and keep everything: raw + filtered frames,
the adaptive gate's belief per frame, the detector's presence / pitch / onset maps, events.

Variants (detector = pluck-add-ft, all kinds, speech hold 1 s, as deployed):
  none        no filter
  dep7        adaptive_gate, the seven deployed profiles (as deployed)
  new1        adaptive_gate with only `new-silence` (made here from ce153ea8cb0d)
  dep7new     the seven + new-silence
  dep7-warm   dep7, after 20 s of the new silence fed through the same pipeline (live-like state)
  dep7-torch  dep7 with backend torch
Usage: run.py <variant> [<variant> ...]  -> cache/<variant>/<id>.npz + <id>.json"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

from whistle_house.data.store import RecordingStore
from whistle_house.noise_profiles import NoiseProfileStore, profile_from_recordings
from whistle_house.pipeline import Pipeline, PipelineSpec
from whistle_house.stages.detectors.learned import LearnedDetector

DATA = Path(os.environ["WHISTLE_HOUSE_DATA"])
HERE = Path(__file__).parent
SR = 44100
SILENCE = "ce153ea8cb0d"
SEVEN = [
    "fifine",
    "fifine-fan-door-open",
    "fifine-fan-door-closed",
    "fifine-fan-both-doors-closed",
    "fifine-fridge",
    "weird-hum",
    "hum-2",
]

_orig_track = LearnedDetector._track


def _track(self, pres, sal):
    times = list(self._times[: len(pres)])
    if hasattr(self, "_rec"):
        self._rec.append((np.asarray(times), pres.copy(), sal.copy()))
    return _orig_track(self, pres, sal)


LearnedDetector._track = _track


def base_spec() -> dict:
    return json.loads((DATA / "pipelines" / "pluck-add-ft.json").read_text())


def ensure_new_profile() -> None:
    ps = NoiseProfileStore(DATA / "noise_profiles")
    if ps.exists("new-silence"):
        return
    spec = base_spec()
    store = RecordingStore(DATA / "recordings")
    prof = profile_from_recordings("new-silence", spec, store, [SILENCE], data_dir=DATA)
    ps.save(prof)


def spec_for(variant: str, det_overrides: dict | None = None) -> PipelineSpec:
    d = base_spec()
    v = variant.removesuffix("-warm").removesuffix("-torch")
    if v == "none":
        d["filters"] = []
    elif v == "dep7":
        pass
    elif v == "new1":
        d["filters"][0]["params"]["profiles"] = ["new-silence"]
    elif v == "dep7new":
        d["filters"][0]["params"]["profiles"] = SEVEN + ["new-silence"]
    else:
        raise KeyError(variant)
    if variant.endswith("-torch"):
        d["detector"]["params"]["backend"] = "torch"
    d["detector"]["params"].update(det_overrides or {})
    return PipelineSpec.model_validate(d)


def run_clip(pipe: Pipeline, audio: np.ndarray, warm: np.ndarray | None = None) -> dict:
    """analyze() with everything recorded. With ``warm``, that audio goes first and the
    clip's times / events are reported from where it starts (times shifted to the clip)."""
    pipe.reset()
    det = pipe.detector
    det._rec = []
    cs = pipe.spec.chunk_size
    off = 0.0
    samples = audio if warm is None else np.concatenate([warm, audio])
    if warm is not None:
        off = len(warm) / SR
    raws, filts, probs, fgs, events = [], [], [], [], []
    for i in range(0, len(samples), cs):
        r = pipe.step(samples[i : i + cs])
        raws.append(r.raw)
        filts.append(r.filtered)
        events += r.detection.events
        for t in r.filter_state:
            if t["name"] == "adaptive_gate":
                probs += t["series"]["probs"]
                fgs += t["series"]["foreground"]
    ev, _ = pipe.flush()
    events += ev
    times = np.concatenate([b.times for b in raws])
    rec_t = np.concatenate([a for a, _, _ in det._rec])
    pres = np.concatenate([b for _, b, _ in det._rec])
    sal = np.concatenate([c for _, _, c in det._rec])
    keep = times >= off - 1e-9
    keep_m = rec_t >= off - 1e-9
    out = {
        "times": times[keep] - off,
        "raw": np.concatenate([b.values for b in raws])[keep],
        "filt": np.concatenate([b.values for b in filts])[keep],
        "map_t": rec_t[keep_m] - off,
        "pres": pres[keep_m],
        "sal": sal[keep_m],
    }
    if probs:
        out["gate_probs"] = np.asarray(probs)[keep]
        out["gate_fg"] = np.asarray(fgs)[keep]
    evs = [
        {
            "kind": e.kind,
            "start": e.start - off,
            "end": e.end - off,
            "hz": e.median_hz(),
            "conf": e.confidence,
            "n": len(e.contour),
        }
        for e in events
        if e.end >= off
    ]
    return out, evs


def main():
    ensure_new_profile()
    store = RecordingStore(DATA / "recordings")
    labels = os.environ.get("RUN_LABELS", "kalimba").split(",")
    recs = sorted((r for r in store.list() if r.label in labels), key=lambda r: r.created)
    warm_audio = store.load(SILENCE, SR)[0].astype(np.float32)
    for variant in sys.argv[1:]:
        outdir = HERE / ("cache" if labels == ["kalimba"] else "cache_neg") / variant
        outdir.mkdir(parents=True, exist_ok=True)
        pipe = Pipeline(spec_for(variant), data_dir=DATA)
        det = pipe.detector
        meta = {
            "classes": list(det.classes),
            "onset_channels": det._onset,
            "freqs": pipe.axis.freqs.tolist(),
            "profiles": pipe.frontend.filters[0].profile_names if pipe.frontend.filters else [],
        }
        (outdir / "_meta.json").write_text(json.dumps(meta))
        for r in recs:
            audio = store.load(r.id, SR)[0].astype(np.float32)
            arrs, evs = run_clip(pipe, audio, warm_audio if variant.endswith("-warm") else None)
            np.savez_compressed(outdir / f"{r.id}.npz", **arrs)
            (outdir / f"{r.id}.json").write_text(json.dumps(evs))
        print(variant, "done", len(recs))


if __name__ == "__main__":
    main()
