"""(b) label_clip on every kalimba clip, (c) label_recordings over all 76 and over the old 58 only.
Writes results.json. Uses fresh cache dirs in the scratch folder (the Pi cache is kept apart)."""
import json, sys
from pathlib import Path
from whistle_house.data import pluck_labels as pl
from whistle_house.data.store import RecordingStore


L = Path(__file__).parent
D = Path('/private/tmp/claude-501/-Users-aidan-projects-2026-fall-whistle-house/2b5951ab-bee9-4152-9c6c-9026a83d85e7/scratchpad/dirk-data')
NEW = "f97255b72bf5 646a0ba28e09 8079580b68b3 9791cec2bf6e 23aa03e6a520 002d4849bd32 bf43042cd7bf 296baf75d25b 664e04a6f27e 78f89acd3706 1e85cf5531dd 6432d3954e5d cfd5cf440b9d 21d0d817f368 dbb0828bb264 e62a1e79c874 2040fa9ef018 b0568d754325".split()

class Subset(RecordingStore):
    def __init__(self, root, drop):
        super().__init__(root)
        self._drop = set(drop)
    def list(self, *a, **k):
        return [r for r in super().list(*a, **k) if r.id not in self._drop]

store = RecordingStore(D / 'recordings')
res_all = pl.label_recordings(store, L / 'cache_all', workers=0)
res_old = pl.label_recordings(Subset(D / 'recordings', NEW), L / 'cache_old', workers=0)
raw = json.loads((L / 'cache_all' / f'pluck-{pl.PluckLabelConfig().key()}.json').read_text())
out = {
    'decay_all': res_all.decay, 'decay_notes_all': res_all.decay_notes,
    'decay_old': res_old.decay, 'decay_notes_old': res_old.decay_notes,
    'b': raw,
    'c_all': {i: c.to_json() for i, c in res_all.clips.items()},
    'c_old': {i: c.to_json() for i, c in res_old.clips.items()},
}
(L / 'results.json').write_text(json.dumps(out))
print(out['decay_all'], out['decay_notes_all'], out['decay_old'], out['decay_notes_old'])
