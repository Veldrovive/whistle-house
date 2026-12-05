"""Found notes of today's detectors (existing.py) against the labels (label_clips.py).
Usage: compare.py <folder>"""
import json, sys
import numpy as np
S = sys.argv[1]; notes = json.load(open(S + '/notes.json'))['clips']; ex = json.load(open(S + '/existing.json'))
for det in ('labeller', 'live'):
    found = {}; extra = 0; nev = 0; total = 0; lo = [0, 0]; hi = [0, 0]
    for cid, clip in notes.items():
        evs = ex[cid][det]; used = set(); nev += len(evs)
        for on, end, hz, lv in clip['notes']:
            total += 1; grp = lo if hz < 440 else hi; grp[1] += 1
            hit = None
            for i, (kind, s, e, ehz) in enumerate(evs):
                if abs(1200 * np.log2(ehz / hz)) < 50 and s < end and e > on - 0.05 and s < on + 0.6: hit = i; break
            if hit is not None:
                used.add(hit); found[evs[hit][0]] = found.get(evs[hit][0], 0) + 1; grp[0] += 1
        extra += len(evs) - len(used)
    print(det, 'notes', total, 'found', found, 'below A4: %d/%d, A4 and up: %d/%d' % (lo[0], lo[1], hi[0], hi[1]), 'events', nev, 'events that are no labelled note', extra)
