"""Pluck events that one decoder setting adds or drops against the deployed one. Usage: diffev.py <variant> key=value ..."""
import json, sys
from pathlib import Path
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from replay import load, replay
from score import GT, classify, gt_notes
v = sys.argv[1]
kw = {k: json.loads(x) for k, x in (a.split("=") for a in sys.argv[2:])}
for rid, clip in GT.items():
    notes, tones = gt_notes(clip)
    z = load(v, rid)
    def cl(evs):
        used = set()
        return {(round(e["start"], 2), round(e["hz"])): classify(e, notes, tones, used)[0] for e in sorted(evs, key=lambda e: e["start"])}
    a, b = cl(replay(z)), cl(replay(z, **kw))
    for k in sorted(set(a) | set(b)):
        if a.get(k) != b.get(k):
            print(rid, "new" if clip["new"] else "old", k, "deployed:", a.get(k), " setting:", b.get(k))
