"""Does the new rule (a waiting onset older than ONSET_RUN frames is replaced by a new onset at
its pitch after a gap) change anything on real maps at onset_wait 25? Replays every cached map
with the rule on and off (ONSET_RUN = 10**9). Usage: replace_check.py <cache variant>..."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from replay import HERE, replay
import numpy as np
from whistle_house.stages.detectors.common import RingingTracker
for v in sys.argv[1:]:
    for sub in ("cache", "cache_neg"):
        d = HERE / sub / v
        if not d.exists():
            continue
        diff = 0
        files = sorted(d.glob("*.npz"))
        for p in files:
            z = np.load(p)
            RingingTracker.ONSET_RUN = 4
            a = replay(z, onset_wait=25)
            RingingTracker.ONSET_RUN = 10**9
            b = replay(z, onset_wait=25)
            RingingTracker.ONSET_RUN = 4
            if a != b:
                diff += 1
                print("  differs:", p.stem, [(round(e["start"], 3), round(e["hz"])) for e in a], [(round(e["start"], 3), round(e["hz"])) for e in b])
        print(f"{sub}/{v}: {len(files)} recordings, events changed by the rule in {diff}")
