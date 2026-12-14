"""FastAPI backend for the manager (``manager/``). All routes are under /api and /ws.

Keep this file and ``manager/src/api.ts`` in sync (see AGENTS.md).
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import subprocess
import sys
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from whistle_house.audio.io import to_mono_float
from whistle_house.audio.sources import list_input_devices
from whistle_house.data.store import LABELS, Recording, RecordingStore, RecordingUpdate
from whistle_house.noise_profiles import (
    NoiseProfileStore,
    filter_profiles,
    profile_from_recordings,
)
from whistle_house.outputs import OutputInstance, OutputStore, list_output_types
from whistle_house.pipeline import Pipeline, PipelineSpec, PipelineStore
from whistle_house.server.engine import LiveEngine, encode_block
from whistle_house.settings import Paths, default_paths
from whistle_house.stages.base import list_stages
from whistle_house.tunes import Tune, TuneLibrary, fit_note_template, split_by_silence
from whistle_house.types import TuneMatch

log = logging.getLogger(__name__)

MANAGER_DIST = Path(__file__).resolve().parents[3] / "manager" / "dist"


# --------------------------------------------------------------------------- request bodies


class DeviceBody(BaseModel):
    device: str | None


class RecordBody(BaseModel):
    label: str = "whistle"
    tune_id: str | None = None
    notes: str = ""
    tags: list[str] = Field(default_factory=list)


class CaptureBody(RecordBody):
    seconds: float = 5.0


class AnalyzeBody(BaseModel):
    recording_id: str
    pipeline: str | None = None  # saved pipeline name...
    spec: PipelineSpec | None = None  # ...or an unsaved spec from the editor


class AnalyzeRangeBody(AnalyzeBody):
    # only this part of the recording (s; default = all of it), e.g. a window of a long
    # take. The pipeline starts up to ANALYZE_WARMUP_S earlier so its filters and detector
    # have settled; times stay those of the whole recording.
    start: float | None = None
    end: float | None = None


ANALYZE_WARMUP_S = 2.0


def _shift_event(e: dict, dt: float) -> dict:
    return e | {
        "start": e["start"] + dt,
        "end": e["end"] + dt,
        "contour": [[t + dt, *rest] for t, *rest in e["contour"]],
    }


def _shift_match(m: dict, dt: float) -> dict:
    meta = dict(m.get("meta") or {})
    if isinstance(meta.get("notes"), list):
        meta["notes"] = [
            n | {"start": n["start"] + dt, "end": n["end"] + dt} for n in meta["notes"]
        ]
    return m | {
        "time": m["time"] + dt,
        "events": [_shift_event(e, dt) for e in m["events"]],
        "meta": meta,
    }


class FitBody(BaseModel):
    pipeline: str | None = None
    split_gap_s: float = Field(
        1.0, description="Silence that separates repetitions in one recording"
    )


class TrainBody(BaseModel):
    name: str = "whistlenet"
    pipeline: str | None = None
    epochs: int = 20
    steps_per_epoch: int = 100
    batch_size: int = 16
    mix: str = "mic"  # mic | pretrain | finetune
    augment: str = "v1"  # channel / room simulation: an AUGMENT_PRESETS name
    keep: str = "best"  # which epoch becomes <name>.pt: best (val F1) | last
    aux: list[str] = Field(default_factory=list)  # presence-only outputs to add: speech
    # classes besides the arch's (or the init checkpoint's) own: pluck
    add_classes: list[str] = Field(default_factory=list)
    # synthesiser of the synthetic plucked notes (with the pluck class): v2 | v1
    pluck_synth: Literal["v1", "v2"] = "v2"
    onsets: list[str] = Field(default_factory=list)  # classes with an onset output, or "all"
    external: list[str] = Field(default_factory=list)  # external dataset names
    init_from: str | None = None  # model name to fine-tune from
    workers: int = 2
    val_examples: int = 64  # size of the fixed validation set
    patience: int = 0  # stop after N validations without a better val F1 (0 = never)
    arch: str = "small"  # ml/model.ARCHS; ignored when fine-tuning (init_from)
    # for a fixed-point port (ml/quant.py): the blocks' non-linearity and channel count of a
    # new model (0 = the arch's own), and "int8" = train the init checkpoint quantised
    activation: str = "gelu"
    width: int = 0
    quant: str = ""
    wandb_project: str | None = None  # log to this Weights & Biases project (wandb extra)


class PluckEditBody(BaseModel):
    verdict: Literal["note", "rest", "auto"]  # auto = drop the correction of this tone
    onset: float  # s: where the tone starts (within 0.1 s)
    hz: float  # its pitch (within 50 cents)


class TakeCommitBody(BaseModel):
    plucks: list[int] | None = None  # pluck indices; None = every cuttable one
    notes: str = ""  # the new recordings' notes


class NoiseProfileBody(BaseModel):
    name: str
    recording_ids: list[str]
    spec: PipelineSpec  # the (possibly unsaved) pipeline the profile is for
    position: int | None = None  # filter index of the gate (default: its first gate, else end)


class AppState:
    def __init__(self, paths: Paths, device: str | None, live: bool, replay: str | None = None):
        self.paths = paths.ensure()
        self.recordings = RecordingStore(paths.recordings)
        self.tunes = TuneLibrary(paths.tunes)
        self.outputs = OutputStore(paths.outputs)
        self.pipelines = PipelineStore(paths.pipelines)
        self.state = json.loads(paths.state.read_text()) if paths.state.exists() else {}
        self.device = device or self.state.get("device")
        self.engine = LiveEngine(
            paths, self.tunes, self.outputs, self.recordings, self.device, replay=replay
        )
        self.live = live
        self.training: dict[str, subprocess.Popen] = {}
        from whistle_house.data.takes import TakeJobs

        self.take_jobs = TakeJobs(workers=2)  # labels takes in the background

    def save_state(self) -> None:
        self.paths.state.write_text(json.dumps(self.state, indent=2))

    def active_spec(self) -> PipelineSpec:
        name = self.state.get("active_pipeline", "default")
        try:
            return self.pipelines.get(name)
        except FileNotFoundError:
            return self.pipelines.list()[0]


def create_app(
    paths: Paths | None = None,
    device: str | None = None,
    live: bool = True,
    replay: str | None = None,
) -> FastAPI:
    S = AppState(paths or default_paths(), device, live, replay)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            S.engine.set_pipeline(S.active_spec())
        except Exception as e:  # noqa: BLE001 - surface any device error to the UI
            log.error("active pipeline failed to build, falling back to default: %s", e)
            S.engine.set_pipeline(PipelineSpec())
        if S.live:
            S.engine.start()
        yield
        S.engine.stop()
        for p in S.training.values():
            p.terminate()
        S.take_jobs.shutdown()

    app = FastAPI(title="whistle-house", lifespan=lifespan)
    app.state.S = S

    # ------------------------------------------------------------------ status / registry

    @app.get("/api/status")
    def status():
        return {"engine": S.engine.status(), "labels": LABELS, "data_dir": str(S.paths.root)}

    @app.get("/api/devices")
    def devices():
        try:
            return list_input_devices()
        except Exception as e:
            raise HTTPException(500, f"cannot query audio devices: {e}") from e

    @app.post("/api/live/device")
    def set_device(body: DeviceBody):
        S.state["device"] = S.device = S.engine.device = body.device
        S.save_state()
        S.engine.stop()
        S.engine.start()
        return S.engine.status()

    @app.post("/api/live/start")
    def live_start():
        S.engine.start()
        return S.engine.status()

    @app.post("/api/live/stop")
    def live_stop():
        S.engine.stop()
        return S.engine.status()

    @app.get("/api/live/config")
    def live_config():
        return S.engine.config_payload()

    @app.get("/api/stages")
    def stages():
        return list_stages()

    # ------------------------------------------------------------------ pipelines

    @app.get("/api/pipelines")
    def pipelines():
        return {
            "active": S.engine.spec.name if S.engine.spec else None,
            "pipelines": S.pipelines.list(),
        }

    @app.put("/api/pipelines/{name}")
    def put_pipeline(name: str, spec: PipelineSpec):
        spec.name = name
        try:
            Pipeline(spec, tunes=S.tunes, data_dir=S.paths.root)  # validate it builds
            S.pipelines.put(spec)
        except Exception as e:
            raise HTTPException(400, str(e)) from e
        if S.engine.spec and S.engine.spec.name == name:
            S.engine.set_pipeline(spec)
        return spec

    @app.delete("/api/pipelines/{name}")
    def delete_pipeline(name: str):
        if S.engine.spec and S.engine.spec.name == name:
            raise HTTPException(400, "cannot delete the active pipeline")
        S.pipelines.delete(name)
        return {"ok": True}

    @app.post("/api/pipelines/{name}/activate")
    def activate_pipeline(name: str):
        try:
            S.engine.set_pipeline(S.pipelines.get(name))
        except Exception as e:
            raise HTTPException(400, str(e)) from e
        S.state["active_pipeline"] = name
        S.save_state()
        return S.engine.status()

    # ------------------------------------------------------------------ noise profiles

    @app.get("/api/noise-profiles")
    def noise_profiles() -> list[dict]:
        return [asdict(p) for p in NoiseProfileStore(S.paths.noise_profiles).list()]

    @app.post("/api/noise-profiles")
    def create_noise_profile(body: NoiseProfileBody) -> dict:
        """Measure a profile from silence recordings for a (possibly unsaved) pipeline spec."""
        store = NoiseProfileStore(S.paths.noise_profiles)
        try:
            if store.exists(body.name):
                raise FileExistsError(f"noise profile {body.name!r} already exists")
            prof = profile_from_recordings(
                body.name,
                body.spec.model_dump(),
                S.recordings,
                body.recording_ids,
                body.position,
                S.paths.root,
            )
            store.save(prof)
        except (ValueError, KeyError, FileExistsError, FileNotFoundError) as e:
            raise HTTPException(400, str(e)) from e
        return asdict(prof)

    @app.delete("/api/noise-profiles/{name}")
    def delete_noise_profile(name: str):
        users = [
            p.name
            for p in S.pipelines.list()
            if any(name in filter_profiles(f.model_dump()) for f in p.filters)
        ]
        if users:
            raise HTTPException(400, f"noise profile {name!r} is used by pipelines {users}")
        try:
            NoiseProfileStore(S.paths.noise_profiles).delete(name)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        return {"ok": True}

    # ------------------------------------------------------------------ recordings

    @app.get("/api/recordings")
    def recordings(label: str | None = None, tune_id: str | None = None) -> list[Recording]:
        return S.recordings.list(label, tune_id)

    @app.get("/api/recordings/stats")
    def recording_stats():
        return S.recordings.stats()

    @app.get("/api/recordings/{rec_id}")
    def recording(rec_id: str) -> Recording:
        try:
            return S.recordings.get(rec_id)
        except FileNotFoundError as e:
            raise HTTPException(404, "no such recording") from e

    @app.get("/api/recordings/{rec_id}/audio")
    def recording_audio(rec_id: str):
        p = S.recordings.audio_path(rec_id)
        if not p.exists():
            raise HTTPException(404)
        return FileResponse(p, media_type="audio/wav")

    @app.get("/api/recordings/{rec_id}/hum-pitch")
    async def hum_pitch(rec_id: str):
        """pYIN pitch track (offline hum labeller, cached) + harmonic profile of a recording."""
        if not S.recordings.audio_path(rec_id).exists():
            raise HTTPException(404, f"recording {rec_id} not found")
        try:
            from whistle_house.data import hum_labels as hl
        except ImportError as e:  # pragma: no cover - depends on installed extras
            raise HTTPException(501, f"needs the ml extra (librosa): {e}") from e

        def work() -> dict:
            import numpy as np

            f0 = hl.ensure_hum_labels(S.recordings, S.paths.label_cache, [rec_id])[rec_id]
            audio, sr = S.recordings.load(rec_id)
            h = hl.harmonic_levels(to_mono_float(audio), sr, f0)
            return {
                "rate": hl.LABEL_RATE,
                "f0": [round(float(v), 1) for v in f0],
                "harmonics_db": [None if np.isnan(v) else round(float(v), 1) for v in h],
                **hl.summarize(f0),
            }

        try:
            return await asyncio.to_thread(work)
        except ImportError as e:
            raise HTTPException(501, f"needs the ml extra (librosa): {e}") from e

    def _pluck_rec(rec_id: str) -> Recording:
        """The recording, if it is one the plucked-note labeller works on with corrections."""
        from whistle_house.data import pluck_labels as pl

        try:
            rec = S.recordings.get(rec_id)
        except FileNotFoundError as e:
            raise HTTPException(404, f"recording {rec_id} not found") from e
        if rec.label not in pl.PLUCK_LABELS:
            raise HTTPException(400, f"not a recording of plucked notes ({rec.label})")
        if pl.is_take(rec) and pl.missing_labels(S.recordings, S.paths.label_cache, [rec_id]):
            raise HTTPException(409, "the take is not labelled yet: GET its /take first")
        return rec

    def _pluck_payload(rec_id: str) -> dict:
        from whistle_house.data import pluck_labels as pl
        from whistle_house.data.takes import edits_json

        rec = S.recordings.get(rec_id)
        res = pl.label_recordings(S.recordings, S.paths.label_cache, [rec_id], workers=2)
        decay = res.decay.get(rec.label)
        return {
            **res.clips[rec_id].to_json(),
            "edits": edits_json(rec, res.edits.get(rec_id, [])),
            "decay": None if decay is None else {"c": decay[0], "a": decay[1]},
            "decay_notes": res.decay_notes.get(rec.label, 0),
            "decay_min_notes": pl.PluckLabelConfig().decay_min_notes,
        }

    @app.get("/api/recordings/{rec_id}/pluck-notes")
    async def pluck_notes(rec_id: str):
        """Notes of a clip of plucked notes (offline labeller, cached per clip, with the
        recording's hand corrections): `notes`, `unsure` (a second note or a tone ringing
        along) and `rest` (what is no note, with why); `by_hand` on a tone set by a
        correction; `edits` = the corrections and what each did. `decay` is the usual decay
        of this label's notes, when there are enough."""
        from whistle_house.data import pluck_labels as pl

        if not S.recordings.audio_path(rec_id).exists():
            raise HTTPException(404, f"recording {rec_id} not found")
        rec = S.recordings.get(rec_id)
        if pl.is_take(rec) and pl.missing_labels(S.recordings, S.paths.label_cache, [rec_id]):
            raise HTTPException(409, "the take is not labelled yet: GET its /take first")
        return await asyncio.to_thread(_pluck_payload, rec_id)

    @app.post("/api/recordings/{rec_id}/pluck-edits")
    async def pluck_edit(rec_id: str, body: PluckEditBody):
        """Correct the labels by hand: the tone at (onset, hz) is a note / is not / back to
        what the labeller says (`auto`). Replaces an earlier correction of the same tone.
        Returns what GET pluck-notes returns."""
        from whistle_house.data import pluck_labels as pl

        def work() -> dict:
            _pluck_rec(rec_id)
            pl.edit_recording(
                S.recordings,
                S.paths.label_cache,
                rec_id,
                body.verdict,
                body.onset,
                body.hz,
                workers=2,
            )
            return _pluck_payload(rec_id)

        try:
            return await asyncio.to_thread(work)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e

    @app.delete("/api/recordings/{rec_id}/pluck-edits")
    async def clear_pluck_edits(rec_id: str):
        """Drop every correction of this recording: the hand ones and those kept from the
        take it was cut from (`by: "take"`), so the labeller's labels and today's decay cue
        decide again."""

        def work() -> dict:
            _pluck_rec(rec_id)
            S.recordings.set_pluck_edits(rec_id, [])
            return _pluck_payload(rec_id)

        return await asyncio.to_thread(work)

    @app.get("/api/recordings/{rec_id}/take")
    async def take(rec_id: str):
        """A take (tag `take`, label kalimba / pluck) as plucks to cut into clips. While it
        is being labelled (minutes on the Pi): {"state": "working", "seconds"}; poll."""
        from whistle_house.data.takes import NotATake

        if not S.recordings.audio_path(rec_id).exists():
            raise HTTPException(404, f"recording {rec_id} not found")
        try:
            return await asyncio.to_thread(
                S.take_jobs.view, S.recordings, S.paths.label_cache, rec_id
            )
        except NotATake as e:
            raise HTTPException(400, str(e)) from e

    @app.post("/api/recordings/{rec_id}/take/commit")
    async def take_commit(rec_id: str, body: TakeCommitBody):
        """Cut plucks of a take into new recordings (see data/takes.py)."""
        from whistle_house.data import takes

        if not S.recordings.audio_path(rec_id).exists():
            raise HTTPException(404, f"recording {rec_id} not found")
        try:
            return await asyncio.to_thread(
                takes.commit,
                S.recordings,
                S.paths.label_cache,
                rec_id,
                body.plucks,
                body.notes,
                workers=2,
            )
        except takes.NotATake as e:
            raise HTTPException(400, str(e)) from e
        except takes.NotReady as e:
            raise HTTPException(409, f"{e}: GET its /take first") from e

    @app.get("/api/pluck-coverage")
    async def pluck_coverage(label: str = "kalimba"):
        """Single-note clips of a label by pitch (clusters from the data) and loudness."""
        from whistle_house.data import pluck_labels as pl
        from whistle_house.data import takes

        if label not in pl.PLUCK_LABELS:
            raise HTTPException(400, f"label must be one of {', '.join(pl.PLUCK_LABELS)}")
        return await asyncio.to_thread(
            takes.coverage, S.recordings, S.paths.label_cache, label, workers=2
        )

    @app.patch("/api/recordings/{rec_id}")
    def update_recording(rec_id: str, upd: RecordingUpdate) -> Recording:
        return S.recordings.update(rec_id, upd)

    @app.delete("/api/recordings/{rec_id}")
    def delete_recording(rec_id: str):
        S.recordings.delete(rec_id)
        return {"ok": True}

    @app.post("/api/recordings/upload")
    async def upload_recording(
        file: UploadFile = File(...),  # noqa: B008 - FastAPI idiom
        label: str = Form("other"),
        tune_id: str | None = Form(None),
        notes: str = Form(""),
    ) -> Recording:
        import soundfile as sf

        try:
            data, sr = sf.read(io.BytesIO(await file.read()), dtype="float32")
        except Exception as e:
            raise HTTPException(400, f"unsupported audio file (use wav/flac/ogg): {e}") from e
        return S.recordings.add(
            to_mono_float(data),
            sr,
            label=label,
            tune_id=tune_id or None,
            notes=notes,
            source="upload",
            device=file.filename,
        )

    @app.post("/api/record/start")
    def record_start(body: RecordBody):
        try:
            S.engine.start_recording(**body.model_dump())
        except RuntimeError as e:
            raise HTTPException(409, str(e)) from e
        return S.engine.status()

    @app.post("/api/record/stop")
    def record_stop() -> Recording | None:
        return S.engine.stop_recording()

    @app.post("/api/record/cancel")
    def record_cancel():
        S.engine.cancel_recording()
        return S.engine.status()

    @app.post("/api/record/capture")
    def record_capture(body: CaptureBody) -> Recording:
        meta = body.model_dump(exclude={"seconds"})
        try:
            return S.engine.capture(body.seconds, **meta)
        except RuntimeError as e:
            raise HTTPException(409, str(e)) from e

    # ------------------------------------------------------------------ analysis

    def _analyze(spec: PipelineSpec, rec_id: str):
        pipe = Pipeline(spec, tunes=S.tunes, data_dir=S.paths.root)
        audio, _ = S.recordings.load(rec_id, spec.sample_rate)
        return pipe, pipe.analyze(audio)

    def _analyze_range(
        spec: PipelineSpec, rec_id: str, start: float | None = None, end: float | None = None
    ):
        """`_analyze`, or for [start, end) s of the recording: that part (from up to
        ANALYZE_WARMUP_S earlier, on a hop boundary so the frames are the whole clip's)
        goes through the pipeline. Returns (pipe, result, offset of the audio that went in);
        the caller drops what is before `start`."""
        if start is None and end is None:
            return (*_analyze(spec, rec_id), 0.0)
        pipe = Pipeline(spec, tunes=S.tunes, data_dir=S.paths.root)
        audio, _ = S.recordings.load(rec_id, spec.sample_rate)
        sr = spec.sample_rate
        hop = getattr(getattr(pipe.frontend.transform, "stft", None), "hop", 1)
        a = round(max(0.0, (start or 0.0) - ANALYZE_WARMUP_S) * sr) // hop * hop
        b = len(audio) if end is None else max(a, round(end * sr))
        return pipe, pipe.analyze(audio[a:b]), a / sr

    @app.post("/api/analyze")
    async def analyze(body: AnalyzeRangeBody):
        """Run a pipeline over a recording (or over `start`..`end` s of it)."""
        if not S.recordings.audio_path(body.recording_id).exists():
            raise HTTPException(404, f"recording {body.recording_id} not found")
        spec = body.spec or (S.pipelines.get(body.pipeline) if body.pipeline else S.active_spec())
        try:
            pipe, res, dt = await asyncio.to_thread(
                _analyze_range, spec, body.recording_id, body.start, body.end
            )
        except FileNotFoundError as e:
            raise HTTPException(404, str(e)) from e
        except Exception as e:
            raise HTTPException(400, f"{type(e).__name__}: {e}") from e
        events = [e.to_json() for e in res.events]
        matches = [m.to_json() for m in res.matches]
        onsets = {k: list(v) for k, v in res.onsets.items()}
        raw, filtered, scores = res.raw, res.filtered, res.scores
        kind_scores = dict(res.kind_scores)
        if body.start is not None or body.end is not None:
            from whistle_house.types import FrameBlock

            lo = body.start if body.start is not None else -np.inf

            def crop(block: FrameBlock) -> tuple[FrameBlock, np.ndarray]:
                keep = block.times + dt >= lo
                return FrameBlock(block.values[keep], block.times[keep] + dt, block.axis), keep

            raw, _ = crop(raw)
            n_filt = filtered.n_frames
            filtered, keep = crop(filtered)
            if len(scores) == n_filt:
                scores = scores[keep]
            kind_scores = {k: v[keep] if len(v) == n_filt else v for k, v in kind_scores.items()}
            events = [x for e in events if (x := _shift_event(e, dt))["end"] >= lo]
            matches = [x for m in matches if (x := _shift_match(m, dt))["time"] >= lo]
            onsets = {
                k: [(t + dt, hz, p) for t, hz, p in v if t + dt >= lo] for k, v in onsets.items()
            }
        return {
            "pipeline": spec,
            "raw_axis": pipe.frontend.transform.axis.to_json(),
            "axis": pipe.axis.to_json(),
            "raw": encode_block(raw),
            "filtered": encode_block(filtered),
            "scores": scores.tolist(),
            "kind_scores": {k: v.tolist() for k, v in kind_scores.items()},
            "onsets": {
                k: [[round(t, 3), round(hz, 1), round(p, 2)] for t, hz, p in v]
                for k, v in onsets.items()
            },
            "events": events,
            "matches": matches,
        }

    @app.post("/api/render")
    async def render(body: AnalyzeBody):
        """The recording after the pipeline's transform + filters, resynthesised as WAV."""
        import soundfile as sf

        from whistle_house.audio.render import render_processed

        if not S.recordings.audio_path(body.recording_id).exists():
            raise HTTPException(404, f"recording {body.recording_id} not found")
        spec = body.spec or (S.pipelines.get(body.pipeline) if body.pipeline else S.active_spec())

        def work() -> bytes:
            audio, _ = S.recordings.load(body.recording_id, spec.sample_rate)
            out = render_processed(to_mono_float(audio), spec, S.paths.root)
            buf = io.BytesIO()
            sf.write(buf, out, spec.sample_rate, format="WAV", subtype="PCM_16")
            return buf.getvalue()

        try:
            wav = await asyncio.to_thread(work)
        except FileNotFoundError as e:
            raise HTTPException(404, str(e)) from e
        except Exception as e:
            raise HTTPException(400, f"{type(e).__name__}: {e}") from e
        return Response(wav, media_type="audio/wav")

    # ------------------------------------------------------------------ tunes

    @app.get("/api/tunes")
    def tunes() -> list[Tune]:
        return S.tunes.list()

    @app.post("/api/tunes")
    def create_tune(tune: Tune) -> Tune:
        return S.tunes.put(tune)

    @app.put("/api/tunes/{tune_id}")
    def update_tune(tune_id: str, tune: Tune) -> Tune:
        tune.id = tune_id
        return S.tunes.put(tune)

    @app.delete("/api/tunes/{tune_id}")
    def delete_tune(tune_id: str):
        S.tunes.delete(tune_id)
        return {"ok": True}

    @app.post("/api/tunes/{tune_id}/fit")
    async def fit_tune(tune_id: str, body: FitBody):
        tune = S.tunes.get(tune_id)
        rec_ids = list(
            dict.fromkeys(tune.examples + [r.id for r in S.recordings.list(tune_id=tune_id)])
        )
        if not rec_ids:
            raise HTTPException(400, "tune has no example recordings")
        spec = S.pipelines.get(body.pipeline) if body.pipeline else S.active_spec()

        def work():
            instances, per_rec = [], {}
            for rid in rec_ids:
                _, res = _analyze(spec, rid)
                # a tune instance is whistled or hummed, never a mix of the two
                groups = [
                    g
                    for kind in sorted({e.kind for e in res.events})
                    for g in split_by_silence(
                        [e for e in res.events if e.kind == kind], body.split_gap_s
                    )
                ]
                per_rec[rid] = [len(g) for g in groups]
                instances += groups
            return fit_note_template(instances), per_rec

        try:
            template, per_rec = await asyncio.to_thread(work)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        tune.template = template
        tune.examples = rec_ids
        S.tunes.put(tune)
        return {"tune": tune, "notes_per_instance": per_rec}

    # ------------------------------------------------------------------ outputs

    @app.get("/api/output-types")
    def output_types():
        return list_output_types()

    @app.get("/api/outputs")
    def outputs() -> list[OutputInstance]:
        return S.outputs.list()

    @app.post("/api/outputs")
    def create_output(o: OutputInstance) -> OutputInstance:
        try:
            return S.outputs.put(o)
        except Exception as e:
            raise HTTPException(400, str(e)) from e

    @app.put("/api/outputs/{oid}")
    def update_output(oid: str, o: OutputInstance) -> OutputInstance:
        o.id = oid
        try:
            return S.outputs.put(o)
        except Exception as e:
            raise HTTPException(400, str(e)) from e

    @app.delete("/api/outputs/{oid}")
    def delete_output(oid: str):
        S.outputs.delete(oid)
        return {"ok": True}

    @app.post("/api/outputs/{oid}/test")
    async def test_output(oid: str):
        inst = S.outputs.get(oid)
        match = TuneMatch("test", "test", 0.0, 1.0)
        try:
            await asyncio.to_thread(inst.build().fire, match)
        except Exception as e:
            raise HTTPException(502, f"{type(e).__name__}: {e}") from e
        return {"ok": True}

    @app.get("/api/matches")
    def matches():
        return list(S.engine.matches)

    # ------------------------------------------------------------------ models

    @app.get("/api/datasets")
    def datasets():
        """External dataset status. Usually unconfigured on the Pi (fetching happens elsewhere)."""
        from whistle_house.data.training import AUGMENT_PRESETS, MIX_PRESETS
        from whistle_house.external import dataset_status
        from whistle_house.settings import external_root

        root = external_root(required=False)
        return {
            "root": str(root) if root else None,
            "datasets": dataset_status(root),
            "mixes": MIX_PRESETS,
            "augments": AUGMENT_PRESETS,
        }

    @app.get("/api/models")
    def models():
        out = []
        for p in sorted(S.paths.models.glob("*.json")):
            st = json.loads(p.read_text())
            proc = S.training.get(st["name"])
            st["running"] = proc is not None and proc.poll() is None
            st["has_checkpoint"] = (S.paths.models / f"{st['name']}.pt").exists()
            st["can_resume"] = (
                not st["running"]
                and st.get("state") != "done"
                and S.paths.resume_state(st["name"]).exists()
            )
            st.pop("frontend", None)
            st["report"] = _report_status(st["name"])
            st["onnx"] = _onnx_status(st["name"])
            out.append(st)
        return out

    # ONNX exports (`whistle-house export-onnx`, ml/export.py): <name>.onnx next to <name>.pt,
    # run by the learned detector's `onnx` backend.
    def _onnx_status(name: str) -> dict:
        pt, onnx = S.paths.models / f"{name}.pt", S.paths.models / f"{name}.onnx"
        exists = onnx.exists()
        return {
            "exists": exists,
            "exported": onnx.stat().st_mtime if exists else None,
            # the checkpoint was written after the export (retrained, fine-tuned further)
            "stale": exists and pt.exists() and pt.stat().st_mtime > onnx.stat().st_mtime,
        }

    @app.post("/api/models/{name}/export-onnx")
    def export_model_onnx(name: str):
        """Export a checkpoint to ONNX (a few seconds; checked against PyTorch)."""
        pt = S.paths.models / f"{name}.pt"
        if not pt.exists():
            raise HTTPException(404, f"no checkpoint {name}.pt")
        try:
            from whistle_house.ml.export import export_onnx

            export_onnx(pt)
        except ImportError as e:
            raise HTTPException(
                400, f"exporting needs the ml extra here (`uv sync --extra ml`): {e}"
            ) from e
        except RuntimeError as e:
            raise HTTPException(500, str(e)) from e
        return _onnx_status(name)

    # Model reports (`whistle-house inspect-model`, ml/inspect.py): built in a subprocess into
    # <data>/reports/<model>/, served as static files under /api/models/<model>/report/.
    reports: dict[str, subprocess.Popen] = {}

    def _report_status(name: str) -> dict:
        d = S.paths.reports / name
        proc = reports.get(name)
        running = proc is not None and proc.poll() is None
        failed = proc is not None and not running and proc.returncode != 0
        idx = d / "index.html"
        st: dict = {
            "running": running,
            "exists": idx.exists() and (d / "data.json").exists(),
            "built": (d / "data.json").stat().st_mtime if (d / "data.json").exists() else None,
            "failed": failed,
        }
        if failed:
            lp = S.paths.reports / f"{name}.log"
            st["log"] = lp.read_text()[-3000:] if lp.exists() else ""
        return st

    @app.post("/api/models/{name}/report")
    def build_model_report(name: str):
        """(Re)build the layer-by-layer report of a whistle + hum checkpoint."""
        proc = reports.get(name)
        if proc is not None and proc.poll() is None:
            raise HTTPException(409, "report already being built")
        if not (S.paths.models / f"{name}.pt").exists():
            raise HTTPException(404, f"no checkpoint {name}.pt")
        cmd = [
            sys.executable,
            "-m",
            "whistle_house.cli",
            "--data",
            str(S.paths.root),
            "inspect-model",
            name,
        ]
        S.paths.reports.mkdir(parents=True, exist_ok=True)
        log_path = S.paths.reports / f"{name}.log"
        reports[name] = subprocess.Popen(cmd, stdout=log_path.open("w"), stderr=subprocess.STDOUT)
        return {"ok": True, "cmd": cmd}

    @app.get("/api/models/{name}/report/{path:path}", include_in_schema=False)
    def model_report_file(name: str, path: str = ""):
        root = (S.paths.reports / name).resolve()
        f = (root / (path or "index.html")).resolve()
        if root not in f.parents or not f.is_file():
            raise HTTPException(404, "no such report file (build the report first)")
        return FileResponse(f)

    @app.post("/api/models/train")
    def train_model(body: TrainBody):
        proc = S.training.get(body.name)
        if proc is not None and proc.poll() is None:
            raise HTTPException(409, "already training")
        spec_name = body.pipeline or S.active_spec().name
        cmd = [
            sys.executable,
            "-m",
            "whistle_house.cli",
            "--data",
            str(S.paths.root),
            "train-detector",
            "--pipeline",
            spec_name,
            "--name",
            body.name,
            "--epochs",
            str(body.epochs),
            "--steps-per-epoch",
            str(body.steps_per_epoch),
            "--batch-size",
            str(body.batch_size),
            "--mix",
            body.mix,
            "--augment",
            body.augment,
            "--pluck-synth",
            body.pluck_synth,
            "--keep",
            body.keep,
            "--workers",
            str(body.workers),
            "--val-examples",
            str(body.val_examples),
            "--patience",
            str(body.patience),
            "--arch",
            body.arch,
            "--activation",
            body.activation,
            "--width",
            str(body.width),
            "--quant",
            body.quant,
        ]
        if body.external:
            cmd += ["--external", ",".join(body.external)]
        if body.aux:
            cmd += ["--aux", ",".join(body.aux)]
        if body.add_classes:
            cmd += ["--add-classes", ",".join(body.add_classes)]
        if body.onsets:
            cmd += ["--onsets", ",".join(body.onsets)]
        if body.init_from:
            cmd += ["--init-from", body.init_from]
        if body.wandb_project:
            cmd += ["--wandb-project", body.wandb_project]
        log_path = S.paths.models / f"{body.name}.log"
        S.training[body.name] = subprocess.Popen(
            cmd, stdout=log_path.open("w"), stderr=subprocess.STDOUT
        )
        return {"ok": True, "cmd": cmd}

    @app.post("/api/models/{name}/resume")
    def resume_training(name: str):
        """Continue an interrupted run with the settings it was started with."""
        proc = S.training.get(name)
        if proc is not None and proc.poll() is None:
            raise HTTPException(409, "already training")
        status_path = S.paths.models / f"{name}.json"
        if not status_path.exists() or not S.paths.resume_state(name).exists():
            raise HTTPException(404, f"no interrupted run {name!r} to resume")
        st = json.loads(status_path.read_text())
        c = st["config"]
        cmd = [
            sys.executable,
            "-m",
            "whistle_house.cli",
            "--data",
            str(S.paths.root),
            "train-detector",
            "--resume",
            "--pipeline",
            st["pipeline"],
            "--name",
            name,
            "--epochs",
            str(c["epochs"]),
            "--steps-per-epoch",
            str(c["steps_per_epoch"]),
            "--batch-size",
            str(c["batch_size"]),
            "--lr",
            str(c["lr"]),
            "--seed",
            str(c["seed"]),
            "--mix",
            c["mix"],
            "--augment",
            c.get("augment", "v1"),
            "--pluck-synth",
            c.get("pluck_synth", "v1"),  # recorded before the option existed: v1
            "--keep",
            c.get("keep", "best"),
            "--workers",
            str(c["workers"]),
            "--val-examples",
            str(c["val_examples"]),
            "--patience",
            str(c["patience"]),
            "--arch",
            c.get("arch", "small"),
            "--activation",
            c.get("activation", "gelu"),
            "--width",
            str(c.get("width", 0)),
            "--quant",
            c.get("quant", ""),
            "--device",
            c.get("device", "auto"),
        ]
        if c.get("classes"):
            cmd += ["--classes", ",".join(c["classes"])]
        if c.get("external"):
            cmd += ["--external", ",".join(c["external"])]
        if c.get("aux"):
            cmd += ["--aux", ",".join(c["aux"])]
        if c.get("add_classes"):
            cmd += ["--add-classes", ",".join(c["add_classes"])]
        if c.get("onsets"):
            cmd += ["--onsets", ",".join(c["onsets"])]
        if c.get("init_from"):
            cmd += ["--init-from", c["init_from"]]
        if c.get("wandb_project"):  # continues the same wandb run
            cmd += ["--wandb-project", c["wandb_project"]]
        log_path = S.paths.models / f"{name}.log"
        S.training[name] = subprocess.Popen(
            cmd, stdout=log_path.open("a"), stderr=subprocess.STDOUT
        )
        return {"ok": True, "cmd": cmd}

    @app.post("/api/models/{name}/stop")
    def stop_training(name: str):
        proc = S.training.get(name)
        if proc and proc.poll() is None:
            proc.terminate()
        return {"ok": True}

    @app.get("/api/models/{name}/log")
    def model_log(name: str):
        p = S.paths.models / f"{name}.log"
        return {"log": p.read_text()[-20000:] if p.exists() else ""}

    # ------------------------------------------------------------------ live websocket

    @app.websocket("/ws/live")
    async def ws_live(ws: WebSocket):
        await ws.accept()
        q = S.engine.subscribe()
        try:
            await ws.send_json({"type": "config", **S.engine.config_payload()})
            while True:
                await ws.send_json(await q.get())
        except WebSocketDisconnect:
            pass
        finally:
            S.engine.unsubscribe(q)

    # ------------------------------------------------------------------ static manager

    # Built manager (cd manager && npm run build). Unknown non-API paths fall back to
    # index.html so client-side routes (/data, /tunes, ...) survive a reload.
    if MANAGER_DIST.exists():
        app.mount("/assets", StaticFiles(directory=MANAGER_DIST / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str):
            if path.startswith(("api/", "ws/")):
                raise HTTPException(404)
            f = (MANAGER_DIST / path).resolve()
            if path and f.is_file() and MANAGER_DIST.resolve() in f.parents:
                return FileResponse(f)
            return FileResponse(MANAGER_DIST / "index.html")

    return app
