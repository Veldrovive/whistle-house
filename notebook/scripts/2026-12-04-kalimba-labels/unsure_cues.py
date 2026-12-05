"""Is there a cue besides loudness for the tones between 6 and 22 dB under a pluck's loudest?
Single-note clips: such a tone is another tine ringing along. Clips with 'chord' in their
notes: the loudest such tone is taken to be the second played note. Prints level, length and
decay against the decay usual at that pitch (a line fitted to the plucked notes).
Usage: unsure_cues.py <folder>"""
import glob, json, sys
import numpy as np, soundfile as sf
sys.path.insert(0, sys.path[0]); from labeller import label, name
S = sys.argv[1]
recs = sorted((json.load(open(j))['created'], j[:-5], json.load(open(j)).get('notes', '')) for j in glob.glob(S + '/rec/*.json'))
rows = []; plucked = []
for c, p, memo in recs:
    x, sr = sf.read(p + '.wav')
    if len(x) / sr > 6 or 'ac244e8baa63' in p: continue
    notes, unsure, rest = label(x, sr)
    plucked += [(n.hz, n.rate) for n in notes]
    second = max(unsure, key=lambda n: n.level, default=None) if memo == 'chord' and len(notes) < 2 else None
    for n in unsure:
        rows.append(('second note' if n is second else 'rings along', memo or 'single', p[-12:], n))
    for n in notes[1:]:
        rows.append(('second note', memo, p[-12:], n))
hz, rate = np.array(plucked).T
a, b = np.polyfit(np.log(hz), np.log(rate), 1)
print(f'usual decay: {np.exp(b):.3g} * hz^{a:.2f} dB/s; plucked notes are within x{np.exp(np.std(np.log(rate) - (a * np.log(hz) + b))):.2f} of it (1 sd)')
for kind in ('second note', 'rings along'):
    for k, memo, cid, n in sorted((r for r in rows if r[0] == kind), key=lambda r: -r[3].rel):
        print(f'{kind:11s} {memo:6s} {cid} {name(n.hz)[:-4]:4s} {n.rel:+4.0f} dB  {n.end - n.onset:.1f} s  decay {n.rate:4.0f} dB/s = x{n.rate / np.exp(a * np.log(n.hz) + b):.2f} of usual')
