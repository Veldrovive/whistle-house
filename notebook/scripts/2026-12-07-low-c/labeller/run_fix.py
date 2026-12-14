"""Run the patched labeller (pluck_labels_fix.py: a pluck's own tone down to owned_snr when it owns
a tine overtone) over all 76 kalimba clips through label_recordings; compare with the default."""
import json, sys
from pathlib import Path
L = Path(__file__).parent; sys.path.insert(0, str(L))
import pluck_labels_fix as pl
from whistle_house.data.store import RecordingStore
D = Path('/private/tmp/claude-501/-Users-aidan-projects-2026-fall-whistle-house/2b5951ab-bee9-4152-9c6c-9026a83d85e7/scratchpad/dirk-data')
store = RecordingStore(D / 'recordings')
out = {}
for v in [float(a) for a in sys.argv[1:]]:
    cfg = pl.PluckLabelConfig(owned_snr=v)
    res = pl.label_recordings(store, L / f'cache_fix{v:g}', cfg=cfg)
    out[v] = dict(decay=res.decay, n=res.decay_notes, clips={i: c.to_json() for i, c in res.clips.items()})
(L / 'sweep_fix.json').write_text(json.dumps(out))
