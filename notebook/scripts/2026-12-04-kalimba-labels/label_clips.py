"""Label every clip in <folder>/rec (wav + the recording's json). Pass 1: the loudest note of
every pluck, and from those how fast a plucked note dies at each pitch. Pass 2: the labels,
with that decay as the cue for quieter tones. Writes <folder>/notes.json.
Usage: label_clips.py <folder> [-v] [clip ids]   (-v: also what was not taken for a note)"""
import glob, json, sys
import numpy as np, soundfile as sf
sys.path.insert(0, sys.path[0]); from labeller import fit_decay, label, name
S = sys.argv[1]; verbose = '-v' in sys.argv; only = [a for a in sys.argv[2:] if a != '-v']
recs = sorted((json.load(open(j))['created'], j[:-5], json.load(open(j)).get('notes', '')) for j in glob.glob(S + '/rec/*.json'))
audio = {p: sf.read(p + '.wav') for _, p, _ in recs}
first = [n for p, (x, sr) in audio.items() for n in label(x, sr)[0]]
decay = fit_decay(first)
print(f'pass 1: {len(first)} notes; usual decay {decay[0]:.3g} * hz^{decay[1]:.2f} dB/s')
out = {'usual_decay': decay, 'clips': {}}
fmt = lambda n: f"{name(n.hz)[:-4]}@{n.onset:.2f}({n.hz:.1f}Hz,{n.level:.0f}dB,{n.end - n.onset:.1f}s)"
for c, p, memo in recs:
    cid = p[-12:]
    x, sr = audio[p]; notes, unsure, rest = label(x, sr, usual_decay=decay)
    out['clips'][cid] = {'memo': memo, 'seconds': len(x) / sr,
                'notes': [(n.onset, n.end, n.hz, n.level) for n in notes],
                'unsure': [(n.onset, n.end, n.hz, n.level, n.rel) for n in unsure]}
    if only and cid not in only: continue
    print(f"{cid} {c[11:19]} {len(x) / sr:4.1f}s {memo:6s} {len(notes)}: " + "  ".join(fmt(n) for n in notes)
          + ("   UNSURE: " + "  ".join(f"{fmt(n)} {n.rel:+.0f}" for n in unsure) if unsure else ""))
    if verbose:
        for n in sorted(rest, key=lambda n: n.onset):
            if n.snr >= 30: print(f"        x {fmt(n)} snr {n.snr:.0f} wob {n.wobble:.1f} rate {n.rate:.0f}  {n.why}")
json.dump(out, open(S + '/notes.json', 'w'))
