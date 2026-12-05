"""Counts over all clips: single-note clips with exactly one note, chord clips with two, how
the outcome moves with the thresholds, onsets of single notes against the broadband energy
jump, tuning and decay per pitch. Usage: summary.py <folder>"""
import glob, json, sys
import numpy as np, soundfile as sf
from scipy.signal import stft
sys.path.insert(0, sys.path[0]); from labeller import fit_decay, label, name
S = sys.argv[1]
LONG = ('871d5be62caf', '53a190c64706', 'ac244e8baa63')
recs = sorted((json.load(open(j))['created'], j[:-5], json.load(open(j)).get('notes', '')) for j in glob.glob(S + '/rec/*.json'))
audio = {p: sf.read(p + '.wav') for _, p, _ in recs}
first = [n for p, (x, sr) in audio.items() for n in label(x, sr)[0]]
decay = fit_decay(first)

def run(**kw):
    res = {}
    for c, p, memo in recs:
        x, sr = audio[p]
        res[p[-12:]] = (memo, *label(x, sr, **kw))
    return res

def counts(res):
    single = [(len(n), len(u)) for cid, (memo, n, u, r) in res.items() if memo != 'chord' and cid not in LONG]
    chord = [(len(n), len(u)) for cid, (memo, n, u, r) in res.items() if memo == 'chord']
    return (f"single clips with 1 note: {sum(a == 1 for a, b in single)}/{len(single)} ({sum(b > 0 for a, b in single)} with an unsure tone, {sum(a > 1 for a, b in single)} with 2+ notes); "
            f"chord clips with 2 notes: {sum(a == 2 for a, b in chord)}/{len(chord)} ({sum(a == 1 for a, b in chord)} with 1, {sum(a > 2 for a, b in chord)} with 3+, {sum(b > 0 for a, b in chord)} with an unsure tone); "
            f"long clips: {[len(res[c][1]) for c in LONG]}")

print('loudness only        :', counts(run()))
base = run(usual_decay=decay)
print('with the decay cue   :', counts(base))
for sm, rm in ((1.0, 1.5), (1.05, 1.5), (1.25, 1.5), (1.35, 1.5), (1.15, 1.3), (1.15, 1.8)):
    print(f'  second_max {sm} ring_min {rm}:', counts(run(usual_decay=decay, second_max=sm, ring_min=rm)))
for sure, uns in ((3, 22), (10, 22), (6, 16), (6, 28)):
    print(f'  sure_db {sure} unsure_db {uns}:', counts(run(usual_decay=decay, sure_db=sure, unsure_db=uns)))

errs = []
for c, p, memo in recs:
    cid = p[-12:]
    if memo == 'chord' or cid in LONG: continue
    x, sr = audio[p]; n = base[cid][1][0]
    f2, t2, Z2 = stft(x, sr, window='hann', nperseg=512, noverlap=512 - 64, boundary='zeros')
    e = 10 * np.log10((np.abs(Z2[f2 > 200]) ** 2).sum(0) + 1e-14); d = e[8:] - e[:-8]; tt = t2[4:-4]
    w = (tt > n.onset - 0.2) & (tt < n.onset + 0.2)
    errs.append(n.onset - tt[w][np.argmax(d[w])])
errs = 1000 * np.abs(errs)
print(f'onset of {len(errs)} single notes against the broadband jump: median {np.median(errs):.0f} ms, 90% {np.percentile(errs, 90):.0f} ms, worst {errs.max():.0f} ms')

allnotes = [n for cid, (memo, ns, u, r) in base.items() for n in ns]
hz = np.sort([n.hz for n in allnotes]); groups = [[hz[0]]]
for h in hz[1:]:
    (groups[-1].append(h) if 1200 * np.log2(h / groups[-1][-1]) < 30 else groups.append([h]))
print(f'{len(allnotes)} notes at {len(groups)} pitches; usual decay {decay[0]:.3g} * hz^{decay[1]:.2f} dB/s')
for g in groups:
    r = [n.rate for n in allnotes if abs(1200 * np.log2(n.hz / np.median(g))) < 30]
    lv = [n.level for n in allnotes if abs(1200 * np.log2(n.hz / np.median(g))) < 30]
    print(f'  {name(float(np.median(g))):9s} {np.median(g):7.1f} Hz  n={len(g):2d}  spread {1200 * np.log2(max(g) / min(g)):4.1f} c  decay {np.median(r):4.0f} dB/s  level {min(lv):.0f}..{max(lv):.0f} dB')
