"""Labels over the spectrogram: the chord clips, and the long clips with audition files
(left: the recording, right: a decaying sine per labelled note). Run label_clips.py first.
Usage: overlay.py <folder>   -> <folder>/chords.png, long.png, audition-<id>.wav"""
import glob, json, sys
import numpy as np, soundfile as sf
from scipy.signal import stft
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, sys.path[0]); from labeller import label, name
S = sys.argv[1]; decay = tuple(json.load(open(S + '/notes.json'))['usual_decay'])
recs = sorted((json.load(open(j))['created'], j[:-5], json.load(open(j)).get('notes', '')) for j in glob.glob(S + '/rec/*.json'))

def draw(ax, p, t0=None, t1=None):
    x, sr = sf.read(p + '.wav'); notes, unsure, rest = label(x, sr, usual_decay=decay)
    f, t, Z = stft(x, sr, window='hann', nperseg=4096, noverlap=4096 - 512, boundary='zeros')
    k = (f > 230) & (f < 1500); db = 20 * np.log10(np.abs(Z[k]) + 1e-9)
    ax.pcolormesh(t, f[k], db, vmin=np.percentile(db, 40), vmax=db.max(), shading='auto', cmap='gray_r')
    ax.set_yscale('log'); ax.minorticks_off(); ax.set_yticks([262, 330, 392, 523, 659, 784, 1047, 1319]); ax.set_yticklabels(['C4', 'E4', 'G4', 'C5', 'E5', 'G5', 'C6', 'E6'], fontsize=7)
    for n in rest:
        if n.why.startswith('rings') and 230 < n.hz < 1500: ax.plot([n.onset, n.end], [n.hz, n.hz], color='tab:blue', lw=1.5, ls=':')
    for n in unsure:
        ax.plot([n.onset, n.end], [n.hz * 1.03, n.hz * 1.03], color='tab:orange', lw=2.5); ax.text(n.onset, n.hz * 1.07, name(n.hz)[:-4] + '?', color='tab:orange', fontsize=9)
    for n in notes:
        ax.plot([n.onset, n.end], [n.hz * 1.03, n.hz * 1.03], color='tab:red', lw=2.5); ax.plot([n.onset, n.onset], [n.hz * 0.94, n.hz * 1.06], color='tab:red', lw=2)
        ax.text(n.onset, n.hz * 1.07, f'{name(n.hz)[:-4]} {n.level:.0f}', color='tab:red', fontsize=9)
    if t0 is None and notes: t0 = notes[0].onset - 0.3; t1 = t0 + 3.0
    if t0 is not None: ax.set_xlim(t0, t1)
    ax.set_title(f'{p[-12:]}: {len(notes)} notes' + (f', {len(unsure)} unsure' if unsure else ''), fontsize=10)
    return x, sr, notes

chords = [p for c, p, memo in recs if memo == 'chord']
fig, axs = plt.subplots(3, 4, figsize=(22, 14))
for ax, p in zip(axs.ravel(), chords): draw(ax, p)
fig.suptitle('chord clips: red = note (with its level in dB), orange = unsure, blue dots = rings along')
plt.tight_layout(); plt.savefig(S + '/chords.png', dpi=75)
fig, axs = plt.subplots(3, 1, figsize=(20, 21), gridspec_kw={'height_ratios': [1, 1, 0.6]})
for ax, cid in zip(axs, ('871d5be62caf', '53a190c64706', 'ac244e8baa63')):
    x, sr, notes = draw(ax, f'{S}/rec/{cid}', 0, None)
    ax.set_xlim(0, len(x) / sr); ax.set_xticks(np.arange(0, len(x) / sr, 0.5)); ax.grid(axis='x', alpha=0.3)
    tt = np.arange(len(x)) / sr; y = np.zeros(len(x))
    for n in notes:
        m = tt >= n.onset
        y[m] += 10 ** ((n.level - max(n.rate, 5) * (tt[m] - n.onset)) / 20) * np.sin(2 * np.pi * n.hz * (tt[m] - n.onset)) * (tt[m] <= n.end)
    g = 0.5 / max(np.abs(x).max(), np.abs(y).max())
    sf.write(f'{S}/audition-{cid}.wav', np.stack([x * g, y * g], 1), sr)
plt.tight_layout(); plt.savefig(S + '/long.png', dpi=75)
