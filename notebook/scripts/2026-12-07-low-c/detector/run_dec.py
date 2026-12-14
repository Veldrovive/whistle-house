"""The decoder fix through the real detector: run.py's variants with the `learned` detector's
`onset_wait` set, into cache/dec-<variant>-w<wait> (kalimba clips) or cache_neg/... (the other
recordings, with RUN_LABELS). Usage: run_dec.py <wait> <variant> [...]"""
import os, sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import run
from whistle_house.data.store import RecordingStore
from whistle_house.pipeline import Pipeline

wait = int(sys.argv[1])
store = RecordingStore(run.DATA / "recordings")
labels = os.environ.get("RUN_LABELS", "kalimba").split(",")
recs = sorted((r for r in store.list() if r.label in labels), key=lambda r: r.created)
warm = store.load(run.SILENCE, run.SR)[0].astype(np.float32)
for variant in sys.argv[2:]:
    out = run.HERE / ("cache" if labels == ["kalimba"] else "cache_neg") / f"dec-{variant}-w{wait}"
    out.mkdir(parents=True, exist_ok=True)
    pipe = Pipeline(run.spec_for(variant, {"onset_wait": wait}), data_dir=run.DATA)
    assert pipe.detector.trackers["pluck"].onset_wait == wait
    meta = {"classes": list(pipe.detector.classes), "onset_channels": pipe.detector._onset,
            "freqs": pipe.axis.freqs.tolist(),
            "profiles": pipe.frontend.filters[0].profile_names if pipe.frontend.filters else []}
    (out / "_meta.json").write_text(json.dumps(meta))
    for r in recs:
        audio = store.load(r.id, run.SR)[0].astype(np.float32)
        arrs, evs = run.run_clip(pipe, audio, warm if variant.endswith("-warm") else None)
        np.savez_compressed(out / f"{r.id}.npz", **arrs)
        (out / f"{r.id}.json").write_text(json.dumps(evs))
    print(out.name, len(recs))
