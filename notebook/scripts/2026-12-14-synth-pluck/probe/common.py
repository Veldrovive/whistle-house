"""Shared helpers of the synthetic-stand-in probe (2026-12-14).

* the 92 single-note kalimba clips and their labels (`clips()`),
* the four detector configurations (model x front end, `spec_for`),
* `run_clip`: `Pipeline.step` over 4096-sample chunks (what `Pipeline.analyze` does) with the
  detector's presence / pitch / onset maps recorded, frames aligned to their own times,
* `score`: the per-clip numbers of the probe (found, overtone events, map values, presence lag).

Data: the repo's `data/` (read only, apart from the label cache). Bulky outputs go to OUT."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[4]
DATA = REPO / "data"
OUT = Path("/private/tmp/claude-501/s/624920792947/scratchpad/probe")
HERE = Path(__file__).parent
SR = 44100
SILENCE = "ce153ea8cb0d"
FRAME = 256 / SR  # one front-end frame

CONFIGS = {  # name -> (checkpoint, backend, gate?)
    "ft-none": ("pluck-add-ft.pt", "onnx", False),
    "ft-gate": ("pluck-add-ft.pt", "onnx", True),
    "pre-none": ("pluck-add-pretrain.pt", "torch", False),
    "pre-gate": ("pluck-add-pretrain.pt", "torch", True),
}


def tine_group(hz: float) -> str:
    for name, ref in (("C4", 265.6), ("D4", 296.6), ("E4", 333.8)):
        if abs(1200 * np.log2(hz / ref)) < 60:
            return name
    return "rest"


def band(snr: float) -> str:
    return "<38" if snr < 38 else ("38-50" if snr < 50 else ">=50")


def clips() -> dict:
    """id -> {note: Tone json, rest: [...], date, onset...}; cached in OUT/clips.json."""
    f = OUT / "clips.json"
    if f.exists():
        return json.loads(f.read_text())
    from whistle_house.data.pluck_labels import label_recordings
    from whistle_house.data.store import RecordingStore

    st = RecordingStore(DATA / "recordings")
    recs = [r for r in st.list() if r.label == "kalimba" and "take" not in (r.tags or [])]
    ids = [r.id for r in recs]
    lab = label_recordings(st, DATA / "cache" / "labels", ids, workers=4)
    out = {}
    for r in recs:
        c = lab.clips[r.id]
        if len(c.notes) != 1 or c.unsure:
            continue
        n = c.notes[0]
        out[r.id] = {
            "note": n.to_json(),
            "rest": [t.to_json() for t in c.rest],
            "created": r.created,
            "duration": r.duration,
            "group": tine_group(n.hz),
            "band": band(n.snr),
        }
    OUT.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, indent=1))
    return out


def spec_for(config: str):
    from whistle_house.pipeline import PipelineSpec

    ckpt, backend, gate = CONFIGS[config]
    d = json.loads((DATA / "pipelines" / "pluck-add-ft.json").read_text())
    if not gate:
        d["filters"] = []
    p = d["detector"]["params"]
    p.update({"checkpoint": ckpt, "backend": backend, "onset_wait": 25})
    return PipelineSpec.model_validate(d)


_patched = False


def _patch():
    global _patched
    if _patched:
        return
    from whistle_house.stages.detectors.learned import LearnedDetector

    orig = LearnedDetector._track

    def _track(self, pres, sal):
        times = list(self._times[: len(pres)])
        if hasattr(self, "_rec"):
            self._rec.append((np.asarray(times), pres.copy(), sal.copy()))
        return orig(self, pres, sal)

    LearnedDetector._track = _track
    _patched = True


def make_pipeline(config: str):
    from whistle_house.pipeline import Pipeline
    from whistle_house.threads import limit_inference_threads

    try:
        limit_inference_threads()
    except Exception:
        pass
    _patch()
    return Pipeline(spec_for(config), data_dir=DATA)


def run_clip(pipe, audio: np.ndarray) -> tuple[dict, list[dict]]:
    """Fresh state, 4096-sample chunks, flush; maps recorded (times = the frames' own)."""
    pipe.reset()
    det = pipe.detector
    det._rec = []
    cs = pipe.spec.chunk_size
    events = []
    for i in range(0, len(audio), cs):
        r = pipe.step(audio[i : i + cs])
        events += r.detection.events
    ev, _ = pipe.flush()
    events += ev
    mt = np.concatenate([a for a, _, _ in det._rec])
    pres = np.concatenate([b for _, b, _ in det._rec])
    sal = np.concatenate([c for _, _, c in det._rec])
    evs = [
        {
            "kind": e.kind,
            "start": float(e.start),
            "end": float(e.end),
            "hz": float(e.median_hz()),
            "conf": float(e.confidence),
        }
        for e in events
    ]
    return {"map_t": mt, "pres": pres, "sal": sal}, evs


def meta(pipe) -> dict:
    det = pipe.detector
    return {
        "classes": list(det.classes),
        "onset": det._onset["pluck"],
        "freqs": np.asarray(pipe.axis.freqs).tolist(),
        "on_threshold": det.config.on_threshold if hasattr(det, "config") else 0.6,
    }


def cents(a, b):
    return abs(1200 * np.log2(a / b))


def score(maps: dict, evs: list[dict], m: dict, onset: float, hz: float, known: list[float]) -> dict:
    """The probe's numbers for one clip with one note (onset s, hz). ``known``: other tones in
    the clip (labeller's rest / unsure for a real clip, the partials put in for a stand-in)."""
    F = np.asarray(m["freqs"])
    ci = m["classes"].index("pluck")
    mt, pres, sal = maps["map_t"], maps["pres"], maps["sal"]
    pitch, ons = sal[:, ci, :], sal[:, m["onset"], :]

    def bins(f, w=1):
        k = np.searchsorted(F, f)
        return np.arange(max(k - w, 0), min(k + w, len(F)))

    w = (mt >= onset - 0.02) & (mt <= onset + 0.3)
    wo = (mt >= onset - 0.05) & (mt <= onset + 0.3)
    b0 = bins(hz)
    ob = np.flatnonzero((F >= 5 * hz) & (F <= 7.5 * hz))
    r = {
        "pitch_f0": float(pitch[w][:, b0].max()),
        "onset_f0": float(ons[wo][:, bins(hz, 2)].max()),
        "pitch_ov": float(pitch[w][:, ob].max()) if len(ob) else None,
        "onset_ov": float(ons[wo][:, ob].max()) if len(ob) else None,
        "pres_max": float(pres[w][:, ci].max()),
    }
    # presence lag: frames from the labelled onset to presence >= on_threshold
    j = np.flatnonzero((mt >= onset - 0.03) & (mt <= onset + 0.6) & (pres[:, ci] >= m["on_threshold"]))
    r["lag"] = None if not len(j) else int(round((mt[j[0]] - onset) / FRAME))
    # onset map: first frame with >= 0.5 near the note
    j = np.flatnonzero((mt >= onset - 0.05) & (mt <= onset + 0.3) & (ons[:, bins(hz, 2)].max(1) >= 0.5))
    r["onset_lag"] = None if not len(j) else int(round((mt[j[0]] - onset) / FRAME))
    found, ov, cls = False, 0, []
    for e in sorted(evs, key=lambda e: e["start"]):
        if e["kind"] != "pluck":
            cls.append(e["kind"])
            continue
        if not found and cents(e["hz"], hz) <= 50 and abs(e["start"] - onset) <= 0.1:
            found = True
            r["start_err"] = e["start"] - onset
            continue
        q = e["hz"] / hz
        if 5 <= q <= 7.5:
            ov += 1
            cls.append("ov")
        elif 16 <= q <= 19:
            cls.append("x17")
        elif 7.5 < q <= 10.5:
            cls.append("x7.5-10")
        elif any(cents(q, k) <= 50 for k in (2, 3, 4)):
            cls.append(f"h{int(round(q))}")
        elif cents(e["hz"], hz) <= 50:
            cls.append("again")
        elif any(cents(e["hz"], k) <= 50 for k in known):
            cls.append("known")
        elif abs(e["start"] - onset) <= 0.05:
            cls.append("nothing@pluck")
        else:
            cls.append("nothing")
    r.update({"found": found, "ov_events": ov, "other": cls})
    return r
