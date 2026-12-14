"""Independent C4 decay: level of the 250-280 Hz peak (8192 window, parabolic) fitted from
0.2 s to 1.2 s after the pluck (frames >= 12 dB over the pre-pluck level only)."""
import json, sys
import numpy as np
from scipy.signal import stft
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from gt import load, SR
gt = json.load(open(__file__.rsplit('/', 1)[0] + '/gt2.json'))
cache = json.load(open(__file__.rsplit('/', 1)[0] + '/results.json'))['b']
def c4curve(x):
    f, t, z = stft(x, SR, window='hann', nperseg=8192, noverlap=8192-256, boundary='zeros')
    db = 20*np.log10(np.abs(z)+1e-12)
    a, b = np.searchsorted(f, [250, 282])
    k = a + np.argmax(db[a:b], 0)
    al, be, ga = db[k-1, range(db.shape[1])], db[k, range(db.shape[1])], db[k+1, range(db.shape[1])]
    off = 0.5*(al-ga)/(al-2*be+ga)
    return t, be - 0.25*(al-ga)*off
rows = []
ids = list(gt) + ['53a190c64706', '871d5be62caf', 'edb0432a5c09', 'f9679b4f4182', 'ac244e8baa63']
for i in ids:
    x = load(i); t, lv = c4curve(x)
    ons = [n['onset'] for k in ('notes', 'unsure', 'rest') for n in cache[i][k] if 260 < n['hz'] < 271 and n['onset'] > 0.05]
    for o in ons:
        pre = lv[(t > max(0, o-0.5)) & (t < o-0.12)]
        base = np.median(pre) if len(pre) else np.percentile(lv, 5)
        s = (t >= o+0.2) & (t <= o+1.2) & (lv >= base+12)
        r = -np.polyfit(t[s], lv[s], 1)[0] if s.sum() > 20 else np.nan
        rows.append((i, o, r, s.sum()))
        print(f'{i} onset {o:.2f}  decay {r:5.1f} dB/s over {s.sum()} frames  peak-pre {lv[(t>=o)&(t<=o+0.2)].max()-base:.1f} dB')
