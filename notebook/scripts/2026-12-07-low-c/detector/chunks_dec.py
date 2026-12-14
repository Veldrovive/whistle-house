"""Real model, deployed gate, onset_wait 25: the same events in chunks of 4096, 1000 and 333
samples on the 18 new clips and 6 old ones. Usage: chunks_dec.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import run
from whistle_house.data.store import RecordingStore
from whistle_house.pipeline import Pipeline
from gt import NEW
store = RecordingStore(run.DATA / "recordings")
ids = NEW + ["aff8b52d0cac", "246c754d5707", "81d1d44e9820", "871d5be62caf", "f9679b4f4182", "cf611e345691"]
spec = run.spec_for("dep7", {"onset_wait": 25})
bad = 0
for rid in ids:
    a = store.load(rid, 44100)[0]
    keys = []
    for cs in (4096, 1000, 333):
        evs = Pipeline(spec.model_copy(update={"chunk_size": cs}), data_dir=run.DATA).analyze(a).events
        keys.append([(e.kind, round(e.start, 4), round(e.end, 4), round(e.median_hz(), 1)) for e in evs])
    bad += not (keys[0] == keys[1] == keys[2])
print(f"{len(ids)} clips, chunk sizes 4096/1000/333: clips whose events differ: {bad}")
