"""Fix trial: lower PluckLabelConfig.note_snr; label all 76 kalimba clips (label_clip + the
per-instrument decay cue, as label_recordings does) and compare with the default config."""
import json, sys
from pathlib import Path
from whistle_house.data import pluck_labels as pl
from whistle_house.data.store import RecordingStore
L = Path(__file__).parent
D = Path('/private/tmp/claude-501/-Users-aidan-projects-2026-fall-whistle-house/2b5951ab-bee9-4152-9c6c-9026a83d85e7/scratchpad/dirk-data')
store = RecordingStore(D / 'recordings')
out = {}
for v in [float(a) for a in sys.argv[1:]]:
    cfg = pl.PluckLabelConfig(note_snr=v)
    res = pl.label_recordings(store, L / f'cache_snr{v:g}', cfg=cfg)
    out[v] = dict(decay=res.decay, n=res.decay_notes, clips={i: c.to_json() for i, c in res.clips.items()})
    print(v, res.decay, res.decay_notes, flush=True)
(L / f'sweep_{"_".join(sys.argv[1:])}.json').write_text(json.dumps(out))
