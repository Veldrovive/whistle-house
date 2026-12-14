"""The real material: kalimba clips with exactly one certain note and no unsure tone.

Writes <out>/real_clips.json: id, hz, onset, end, level, snr, rate, created, parent_id,
notes, and the clip's other tones (rest) for the ring-along analysis."""
import json, sys
from pathlib import Path
from whistle_house.data.store import RecordingStore
from whistle_house.data.pluck_labels import label_recordings, is_take

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/private/tmp/claude-501/s/624920792947/scratchpad/measure")
store = RecordingStore(Path("data/recordings"))
recs = [r for r in store.list(label="kalimba")]
ids = [r.id for r in recs if not is_take(r)]
labs = label_recordings(store, Path("data/cache/labels"), ids, workers=4)
rows = []
for r in recs:
    if is_take(r):
        continue
    c = labs.clips[r.id]
    if len(c.notes) != 1 or c.unsure:
        continue
    n = c.notes[0]
    rows.append({
        "id": r.id, "created": r.created, "parent_id": r.parent_id, "notes": r.notes,
        "split": r.split, "duration": r.duration, **n.to_json(),
        "rest": [t.to_json() for t in c.rest],
    })
print(len(recs), "recordings", len(ids), "clips", len(rows), "single-note")
(OUT / "real_clips.json").write_text(json.dumps(rows, indent=1))
