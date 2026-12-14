"""Figures: (1) spectrograms of a missed and a labelled new low-C clip with the labeller's output,
(2) SNR of every lowest-tine pluck against the 35 dB note limit, (3) old note SNR per pitch,
(4) room spectrum of the new silence take against older ones."""
import json, sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import stft
L = Path(__file__).parent
sys.path.insert(0, str(L))
from gt import load, SR, NEW
r = json.loads((L/'results.json').read_text()); raw = r['b']
BLUE, ORANGE, AQUA, INK, MUTED = '#2a78d6', '#eb6834', '#1baf7a', '#0b0b0b', '#52514e'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'axes.spines.top': False, 'axes.spines.right': False})

def spec_panel(ax, i, title):
    x = load(i)
    f, t, z = stft(x, SR, window='hann', nperseg=8192, noverlap=8192-256, boundary='zeros')
    db = 20*np.log10(np.abs(z)+1e-12); k = f <= 2200
    ax.pcolormesh(t, f[k], db[k], shading='auto', cmap='Greys', vmin=-115, vmax=-60)
    ax.set_yscale('log'); ax.set_ylim(100, 2200)
    for n in raw[i]['notes']:
        ax.plot([n['onset'], n['end']], [n['hz']]*2, color=AQUA, lw=2.5, label='note')
    for n in raw[i]['rest']:
        ax.plot([n['onset'], n['end']], [n['hz']]*2, color=ORANGE, lw=1.5, ls='--')
        if 255 < n['hz'] < 275 or 'overtone' in n['why'] and n is raw[i]['rest'][0]:
            ax.annotate(f"rest: {n['why']} (SNR {n['snr']} dB)", (n['onset'], n['hz']), xytext=(4, 6), textcoords='offset points', color=INK, fontsize=8)
    for n in raw[i]['notes']:
        ax.annotate(f"note (SNR {n['snr']} dB)", (n['onset'], n['hz']), xytext=(4, 6), textcoords='offset points', color=INK, fontsize=8)
    ax.set_title(title, loc='left', color=INK); ax.set_ylabel('Hz'); ax.set_xlabel('s')

fig, axs = plt.subplots(2, 1, figsize=(9, 7), constrained_layout=True)
spec_panel(axs[0], '78f89acd3706', '78f89acd3706 (new, missed): one soft low-C pluck at 1.10 s')
spec_panel(axs[1], 'dbb0828bb264', 'dbb0828bb264 (new, labelled): one low-C pluck at 1.12 s')
fig.text(0.01, 0.002, 'green = note, dashed orange = rest (overtone at 6.5x, 120 Hz room tone, too weak)', color=MUTED)
fig.savefig(L/'fig1_spectrograms.png', dpi=130)

# (2) every lowest-tine tone the labeller measured
fig, ax = plt.subplots(figsize=(8, 3.6), constrained_layout=True)
rows = []
for i, v in raw.items():
    for k in ('notes', 'unsure', 'rest'):
        for n in v[k]:
            if 260 < n['hz'] < 271 and not n['why'].startswith('already'):
                rows.append((i in NEW, n['snr'], k == 'notes', i))
for new, s, ok, i in rows:
    y = 1 if new else 0
    ax.scatter(s, y + (np.random.default_rng(hash(i) % 2**32).uniform(-0.15, 0.15)), s=50,
               color=AQUA if ok else ORANGE, edgecolor='white', linewidth=1.5, zorder=3)
ax.axvline(35, color=INK, lw=1); ax.text(35.3, 1.35, 'note_snr = 35 dB', color=INK)
ax.annotate('chord f9679b4f4182: C4 unsure\n(7 dB under F5), not weak', (59.3, 0), xytext=(-150, -28), textcoords='offset points', color=MUTED, fontsize=8)
ax.set_yticks([0, 1], ['2026-12-04 clips\n(singles, chords, melodies)', '2026-12-08 "C Test"'])
ax.set_xlabel('low-C level over the room just after the pluck (dB, labeller measure)')
ax.set_title('Lowest tine: labelled as a note (green) or "too weak for a note" (orange)', loc='left', color=INK)
ax.set_ylim(-0.5, 1.6)
fig.savefig(L/'fig2_c4_snr.png', dpi=130)

# (3) old notes per pitch
fig, ax = plt.subplots(figsize=(8, 3.4), constrained_layout=True)
for i, v in raw.items():
    for n in v['notes']:
        ax.scatter(n['hz'], n['snr'], s=22, color=BLUE if i not in NEW else AQUA, edgecolor='white', linewidth=1, zorder=3)
ax.axhline(35, color=INK, lw=1); ax.text(1400, 36, 'note_snr 35 dB', color=INK, ha='right')
ax.set_xscale('log'); ax.set_xlabel('note pitch (Hz)'); ax.set_ylabel('SNR (dB)')
ax.set_title('SNR of every labelled note: 2026-12-04 (blue), 2026-12-08 low C (green)', loc='left', color=INK)
fig.savefig(L/'fig3_snr_by_pitch.png', dpi=130)

# (4) silence spectra
s = np.load(L/'silence_spectra.npz')
fig, ax = plt.subplots(figsize=(8, 3.4), constrained_layout=True)
k = (s['f'] >= 60) & (s['f'] <= 1000)
ax.plot(s['f'][k], s['quiet'][k], color=BLUE, lw=2, label='2026-11-23 quiet takes (median)')
ax.plot(s['f'][k], s['allold'][k], color=MUTED, lw=1.5, label='all older silence takes (median)')
ax.plot(s['f'][k], s['new'][k], color=ORANGE, lw=2, label='ce153ea8cb0d, 2026-12-08')
ax.axvline(265.6, color=INK, lw=0.8, ls=':'); ax.text(270, -75, 'low C', color=INK)
ax.set_xscale('log'); ax.set_xlabel('Hz'); ax.set_ylabel('median level (dB, 8192 window)'); ax.legend(frameon=False)
ax.set_title('Room spectrum', loc='left', color=INK)
fig.savefig(L/'fig4_silence.png', dpi=130)
