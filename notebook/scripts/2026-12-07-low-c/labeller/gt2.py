"""Per clip ground truth for the lowest tine, independent of the labeller.
Plucks = rises of >= 8 dB in 0.1 s of any long-window (8192) spectral peak that ends >= 20 dB
over the pre-pluck room at that bin, clustered in time; plus the 1.2-12 kHz click rise.
Per pluck: C4 fundamental (nearest peak 250-280 Hz), its 2nd harmonic, the ~6.5x overtone."""
import json, sys
import numpy as np
from scipy.signal import stft
from scipy.ndimage import median_filter
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from gt import load, NEW, OLDC, SR
from onsets2 import series

def spec(x):
    f, t, z = stft(x, SR, window='hann', nperseg=8192, noverlap=8192-256, boundary='zeros')
    return f, t, 20*np.log10(np.abs(z)+1e-12)

def band(f, db, lo, hi):
    a, b = np.searchsorted(f, [lo, hi])
    k = a + np.argmax(db[a:b], axis=0)
    return db[a:b].max(0), f[k]

def analyse(i, c4_hint=265.6):
    x = load(i); dur = len(x)/SR
    f, t, db = spec(x)
    p10 = np.percentile(db, 10, axis=1)
    labfloor = median_filter(p10, size=81, mode='nearest')
    ts, hb, lb = series(x)
    hr = np.r_[np.zeros(4), hb[4:]-hb[:-4]]
    lr = np.r_[np.zeros(8), lb[8:]-lb[:-8]]
    from scipy.signal import find_peaks
    score = np.maximum(hr / 6.0, lr / 10.0)
    pk, _ = find_peaks(score, height=1.0, distance=int(0.15*SR/128))
    pk = [k for k in pk if 0.05 <= ts[k] <= dur - 0.3]
    ev = [[float(ts[k])] for k in pk]
    out = dict(id=i, dur=dur, peak_dbfs=float(20*np.log10(np.abs(x).max())), plucks=[])
    c4, c4hz = band(f, db, c4_hint*0.97, c4_hint*1.03)
    h2, _ = band(f, db, 2*c4_hint*0.985, 2*c4_hint*1.01)
    ov, ovhz = band(f, db, 6.3*c4_hint, 6.75*c4_hint)
    b266 = int(round(c4_hint/(f[1]-f[0])))
    from scipy.signal import find_peaks as fp
    for e in ev:
        ws = (t >= e[0] + 0.15) & (t <= e[0] + 0.35)
        sp = db[:, ws].mean(1)
        a_, b_ = np.searchsorted(f, [100, 4000])
        q, _ = fp(sp[a_:b_], prominence=10)
        q = q + a_
        freqs = [(int(round(f[k])), int(round(sp[k]-labfloor[k]))) for k in q if sp[k] - labfloor[k] >= 20]
        # onset: steepest click rise within +-0.25 s of the event (event time lags by the window)
        wc = (ts >= e[0] - 0.03) & (ts <= e[-1] + 0.03)
        hr = np.r_[np.zeros(4), hb[4:]-hb[:-4]]
        lr = np.r_[np.zeros(4), lb[4:]-lb[:-4]]
        k = np.where(wc)[0]
        kc = k[np.argmax(hr[k])]; kl = k[np.argmax(lr[k])]
        onset = float(ts[kc]) if hr[kc] >= 6 else float(ts[kl])
        pre = (t >= max(0.1, onset - 0.6)) & (t <= onset - 0.12)
        room266 = float(np.median(db[b266-1:b266+2][:, pre].max(0))) if pre.sum() > 5 else float('nan')
        sel = lambda a, b: (t >= onset + a) & (t <= onset + b)
        lvl = float(np.median(c4[sel(0.06, 0.14)]))
        start = float(c4[sel(-0.02, 0.15)].max())
        ovs = float(ov[sel(-0.02, 0.15)].max())
        h2s = float(h2[sel(0.06, 0.3)].max()) if sel(0.06,0.3).any() else float('nan')
        # decay of C4 from 0.15 s on, while >= labeller floor + 10
        d = sel(0.15, dur - onset)
        d &= c4 > labfloor[b266] + 10
        rate = float(-np.polyfit(t[d], c4[d], 1)[0]) if d.sum() > 20 else float('nan')
        out['plucks'].append(dict(onset=onset, click_rise=float(hr[kc]), click_db=float(hb[kc:kc+6].max()-np.percentile(hb, 20)),
            rose=freqs, c4_hz=float(np.median(c4hz[sel(0.15, 0.6)])), c4_level=lvl, c4_start=start,
            c4_snr_lab=lvl-float(labfloor[b266]), c4_snr_pre=lvl-room266, room266_pre=room266,
            labfloor266=float(labfloor[b266]), overtone_rel=ovs-start, overtone_hz=float(np.median(ovhz[sel(0, 0.1)])),
            h2_rel=h2s-start, rate=rate, after=dur-onset))
    return out

if __name__ == '__main__':
    res = {}
    for i in NEW + OLDC[:3]:
        r = analyse(i); res[i] = r
        print(f"{'NEW' if i in NEW else 'old'} {i} dur={r['dur']:.2f} peak={r['peak_dbfs']:.1f} events={len(r['plucks'])}")
        for p in r['plucks']:
            print("   on={onset:.3f} click={click_rise:.1f}/{click_db:.1f} c4={c4_hz:.1f}Hz lvl={c4_level:.1f} snr_lab={c4_snr_lab:.1f} snr_pre={c4_snr_pre:.1f} floor_lab={labfloor266:.1f} pre={room266_pre:.1f} ov={overtone_rel:+.1f}@{overtone_hz:.0f} h2={h2_rel:+.1f} rate={rate:.1f} after={after:.2f} rose={rose}".format(**p))
    json.dump(res, open(__file__.rsplit('/', 1)[0] + '/gt2.json', 'w'), indent=1)
