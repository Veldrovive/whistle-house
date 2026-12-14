"""Pluck finder independent of the labeller: rises of the 1.2-12 kHz band energy (short window,
11.6 ms) and rises of any steady tone (long window) -- prints candidates per clip."""
import sys, numpy as np
from scipy.signal import stft, find_peaks
sys.path.insert(0, __file__.rsplit('/',1)[0])
from gt import load, NEW, OLDC, SR

def series(x):
    f, t, z = stft(x, SR, window='hann', nperseg=1024, noverlap=1024-128, boundary='zeros')
    p = np.abs(z)**2
    hb = 10*np.log10(p[(f >= 1200) & (f <= 12000)].sum(0) + 1e-14)
    lb = 10*np.log10(p[(f >= 200) & (f <= 330)].sum(0) + 1e-14)
    return t, hb, lb

def find(x, thr=6.0):
    t, hb, lb = series(x)
    rise = np.r_[np.zeros(4), hb[4:] - hb[:-4]]
    lrise = np.r_[np.zeros(8), lb[8:] - lb[:-8]]
    pk, pr = find_peaks(rise, height=thr, distance=int(0.12*SR/128))
    fl = np.percentile(hb, 20)
    return [(float(t[k]), float(rise[k]), float(hb[k:k+6].max()-fl), float(lrise[k:k+12].max())) for k in pk], t, hb, lb

if __name__ == '__main__':
    for i in NEW + OLDC[:3]:
        x = load(i)
        ev, t, hb, lb = find(x)
        print(i, f"{len(x)/SR:.2f}s", ' | '.join(f"t={a:.3f} hrise={b:.1f} hb={c:.1f} lowrise={d:.1f}" for a,b,c,d in ev))
