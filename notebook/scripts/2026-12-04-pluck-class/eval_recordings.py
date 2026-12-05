"""A checkpoint with the `pluck` class against the labelled plucked-note recordings.

Runs the `learned` detector (stft_log, no filters) over every `kalimba` / `pluck` recording
of a data directory and compares its `pluck` events with the labeller's notes
(data/pluck_labels.py): an event is a note when its pitch is within 50 cents and its start
within 60 ms. Events at a tone the labeller left unsure or called ringing along are counted
apart from the plainly false ones. Single-note clips, chords (notes field "chord") and the
longer clips are reported separately, single-note clips of the train split (which a fine-tune
on the mic clips has heard; chords and longer clips are never trained on) apart from the rest.
Usage: eval_recordings.py <data dir> <checkpoint name> [detector param=value ...]"""

import json
import sys
from pathlib import Path

import numpy as np

from whistle_house.data.pluck_labels import PLUCK_LABELS, label_recordings
from whistle_house.data.store import RecordingStore
from whistle_house.pipeline import Pipeline, PipelineSpec, StageSpec
from whistle_house.settings import Paths

paths = Paths(Path(sys.argv[1]))
params = {"checkpoint": f"{sys.argv[2]}.pt"}
params.update({k: json.loads(v) for k, v in (a.split("=", 1) for a in sys.argv[3:])})
store = RecordingStore(paths.recordings)
recs = [r for r in store.list() if r.label in PLUCK_LABELS]
labels = label_recordings(store, paths.label_cache, [r.id for r in recs]).clips
spec = PipelineSpec(
    transform=StageSpec(name="stft_log"),
    filters=[],
    detector=StageSpec(name="learned", params=params),
    chunk_size=4096,
)
cents = lambda a, b: abs(1200 * np.log2(a / b))  # noqa: E731
groups: dict[str, list] = {"single, train": [], "single, held out": [], "chord": [], "long": []}
late, other_kinds = [], 0
for r in sorted(recs, key=lambda r: r.created):
    c = labels[r.id]
    audio, _ = store.load(r.id, spec.sample_rate)
    events = Pipeline(spec, data_dir=paths.root).analyze(audio).events
    other_kinds += sum(e.kind != "pluck" for e in events)
    plucks = [e for e in events if e.kind == "pluck"]
    used, found = set(), 0
    for n in c.notes:
        hit = [
            i
            for i, e in enumerate(plucks)
            if i not in used and cents(e.median_hz(), n.hz) <= 50 and abs(e.start - n.onset) <= 0.06
        ]
        if hit:
            i = min(hit, key=lambda i: abs(plucks[i].start - n.onset))
            used.add(i)
            found += 1
            late.append((plucks[i].start - n.onset) * 1000)
    rest = [e for i, e in enumerate(plucks) if i not in used]
    doubt = [t for t in c.unsure + c.rest if not t.why.startswith(("overtone", "harmonic"))]
    part = [t for t in c.rest if t.why.startswith(("overtone", "harmonic"))]
    near = lambda e, tones: any(cents(e.median_hz(), t.hz) <= 50 for t in tones)  # noqa: E731
    again = sum(near(e, c.notes) for e in rest)  # a second event at a note's pitch
    ring = sum(near(e, doubt) and not near(e, c.notes) for e in rest)
    partial = sum(near(e, part) and not near(e, c.notes + doubt) for e in rest)
    single = r.duration < 8 and len(c.notes) == 1 and not c.unsure
    kind = "chord" if r.notes == "chord" else "long" if not single else "single, train"
    if kind == "single, train" and r.split != "train":
        kind = "single, held out"
    groups[kind].append((len(c.notes), found, again, ring, partial, len(rest) - again - ring - partial, r.id))
print(f"{sys.argv[2]} {params}: {len(recs)} recordings")
for kind, rows in groups.items():
    if not rows:
        continue
    a = np.array([row[:6] for row in rows])
    exact = sum(row[0] == row[1] and sum(row[2:6]) == 0 for row in rows)
    print(
        f"  {kind:16s} {len(rows):2d} clips: notes found {a[:, 1].sum()} of {a[:, 0].sum()}; "
        f"clips with every note and nothing else {exact}; other events: {a[:, 2].sum()} a note's "
        f"pitch again, {a[:, 3].sum()} at an unsure / ringing tone, {a[:, 4].sum()} at an overtone "
        f"or harmonic, {a[:, 5].sum()} elsewhere"
    )
if late:
    print(f"  event start - labelled onset: median {np.median(late):+.0f} ms, 5-95% {np.percentile(late, 5):+.0f} to {np.percentile(late, 95):+.0f} ms")
print(f"  events of other kinds (whistle / hum) on these recordings: {other_kinds}")
