"""Room spectrum: the new silence take ce153ea8cb0d against the older silence takes, and the
pre-pluck room in the kalimba clips of both sessions (long window, as the labeller)."""
import json, sys
from pathlib import Path
import numpy as np, soundfile as sf
from scipy.signal import stft
from scipy.ndimage import median_filter
L = Path(__file__).parent
D = Path('/private/tmp/claude-501/-Users-aidan-projects-2026-fall-whistle-house/2b5951ab-bee9-4152-9c6c-9026a83d85e7/scratchpad/dirk-data/recordings')
def spec(i, t1=None):
    x, sr = sf.read(D / f'{i}.wav', dtype='float32')
    if t1: x = x[:int(t1*sr)]
    f, t, z = stft(x, sr, window='hann', nperseg=8192, noverlap=8192-256, boundary='zeros')
    db = 20*np.log10(np.abs(z)+1e-12)
    return f, db
sil = {}
for j in sorted(D.glob('*.json')):
    m = json.loads(j.read_text())
    if m['label'] == 'silence': sil[m['id']] = (m['created'][:16], m.get('notes'))
bands = [(90,105),(112,125),(140,160),(180,240),(255,280),(300,320),(330,500),(500,1000),(1000,3000)]
rows = {}
print('silence take          created           ' + ' '.join(f'{a}-{b}'.rjust(9) for a,b in bands) + '  p10@266 labfloor@266  RMS')
for i,(cr,note) in sil.items():
    f, db = spec(i)
    med = np.median(db, axis=1)
    p10 = np.percentile(db, 10, axis=1); lf = median_filter(p10, size=81, mode='nearest')
    b = int(round(265.6/(f[1]-f[0])))
    vals = [float(med[(f>=a)&(f<=bb)].max()) for a,bb in bands]
    x, sr = sf.read(D / f'{i}.wav', dtype='float32')
    rms = 10*np.log10(np.mean(x**2))
    rows[i] = dict(created=cr, note=note, band_max_median_db=vals, p10_266=float(p10[b]), labfloor_266=float(lf[b]), rms=float(rms))
    print(f'{i} {cr} ' + ' '.join(f'{v:9.1f}' for v in vals) + f'  {p10[b]:7.1f} {lf[b]:9.1f}  {rms:6.1f}  {note}')
# peaks of the new silence take 80-500 Hz over the median of older takes
f, dbn = spec('ce153ea8cb0d'); medn = np.median(dbn, axis=1)
olds = [np.median(spec(i)[1], axis=1) for i in sil if i != 'ce153ea8cb0d']
ref = np.median(np.array(olds), axis=0); quiet = np.median(np.array([np.median(spec(i)[1],axis=1) for i in ('23ec18fee42b','bb3c12342551')]),axis=0)
sel = (f >= 80) & (f <= 600)
d = medn - quiet
print('bins 80-600 Hz where the new silence is >= 6 dB over the two quiet takes:')
for k in np.where(sel & (d >= 6))[0]: print(f'   {f[k]:.1f} Hz new {medn[k]:.1f} quiet {quiet[k]:.1f} (+{d[k]:.1f})')
np.savez(L/'silence_spectra.npz', f=f, new=medn, quiet=quiet, allold=ref)
json.dump(rows, open(L/'silence.json','w'), indent=1)
