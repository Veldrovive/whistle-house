"""Ground truth that does not use the labeller: plucks from the broadband / high-band energy
jump (short window), and per pluck the steady tones in a long window (8192 = 186 ms)."""
import json, sys
from pathlib import Path
import numpy as np, soundfile as sf
from scipy.signal import stft, find_peaks

D = Path('/private/tmp/claude-501/-Users-aidan-projects-2026-fall-whistle-house/2b5951ab-bee9-4152-9c6c-9026a83d85e7/scratchpad/dirk-data/recordings')
SR = 44100
NEW = "f97255b72bf5 646a0ba28e09 8079580b68b3 9791cec2bf6e 23aa03e6a520 002d4849bd32 bf43042cd7bf 296baf75d25b 664e04a6f27e 78f89acd3706 1e85cf5531dd 6432d3954e5d cfd5cf440b9d 21d0d817f368 dbb0828bb264 e62a1e79c874 2040fa9ef018 b0568d754325".split()
OLDC = "aff8b52d0cac 246c754d5707 81d1d44e9820 ac244e8baa63 871d5be62caf 53a190c64706 edb0432a5c09 f9679b4f4182".split()

def load(i):
    x, sr = sf.read(D / f'{i}.wav', dtype='float32', always_2d=False)
    if x.ndim > 1: x = x.mean(1)
    assert sr == SR
    return x

def onsets(x):
    f, t, z = stft(x, SR, window='hann', nperseg=1024, noverlap=1024-128, boundary='zeros')
    p = np.abs(z)**2
    hb = 10*np.log10(p[(f >= 3000) & (f <= 12000)].sum(0) + 1e-14)
    fb = 10*np.log10(p[(f >= 60)].sum(0) + 1e-14)
    rise = hb[4:] - hb[:-4]          # 4 hops = 11.6 ms
    floor = np.percentile(hb, 20)
    pk, _ = find_peaks(rise, height=10, distance=int(0.15*SR/128))
    out = []
    for k in pk:
        j = k + 4
        out.append(dict(t=float(t[k+2]), rise=float(rise[k]), hb_peak=float(hb[j:j+8].max() - floor),
                        fb_peak_dbfs=float(fb[j:j+8].max() - 10*np.log10(1024*np.sum(np.hanning(1024)**2)/1024))))
    return out, t, hb, floor

def long_spec(x):
    f, t, z = stft(x, SR, window='hann', nperseg=8192, noverlap=8192-256, boundary='zeros')
    db = 20*np.log10(np.abs(z)+1e-12)
    return f, t, db

def tone_track(f, t, db, hz):
    b = int(round(hz / (f[1]-f[0])))
    return db[b-2:b+3].max(0), b   # peak of +-2 bins

def measure(i, verbose=True):
    x = load(i)
    dur = len(x)/SR
    ons, ts, hb, hfloor = onsets(x)
    f, t, db = long_spec(x)
    p10 = np.percentile(db, 10, axis=1)
    from scipy.ndimage import median_filter
    lab_floor = median_filter(p10, size=81, mode='nearest')
    first = ons[0]['t'] if ons else dur
    pre = (t > 0.1) & (t < first - 0.12)
    room = np.median(db[:, pre], axis=1) if pre.sum() > 5 else p10
    res = dict(id=i, dur=dur, peak_dbfs=float(20*np.log10(np.abs(x).max()+1e-12)), plucks=[])
    for o in ons:
        t0 = o['t']
        w = (t >= t0 + 0.10) & (t <= t0 + 0.25)
        if not w.any(): continue
        spec = db[:, w].mean(1)
        lo, hi = np.searchsorted(f, [100, 4000])
        pk, _ = find_peaks(spec[lo:hi], prominence=12)
        pk = pk + lo
        tones = []
        for b in pk:
            snr_room = spec[b] - room[b]
            if snr_room < 15: continue
            hz = f[b]
            tr, bb = tone_track(f, t, db, hz)
            # level 0.06-0.14 s after the pluck (as the labeller measures), and the start max
            lv = float(np.median(tr[(t >= t0+0.06) & (t <= t0+0.14)]))
            start_max = float(tr[(t >= t0-0.02) & (t <= t0+0.12)].max())
            # decay: fit from 0.15 s after onset while > room + 10 dB, up to next pluck
            nxt = min([o2['t'] for o2 in ons if o2['t'] > t0 + 0.05] + [dur])
            sel = (t >= t0+0.15) & (t <= min(nxt, dur) - 0.1) & (tr > room[bb] + 10)
            rate = float(-np.polyfit(t[sel], tr[sel], 1)[0]) if sel.sum() > 10 else float('nan')
            tones.append(dict(hz=float(hz), level=lv, start_max=start_max, snr_room=float(lv - room[bb]),
                              snr_labfloor=float(lv - lab_floor[bb]), rate=rate))
        tones.sort(key=lambda d: -d['level'])
        res['plucks'].append(dict(onset=o, after_s=dur - t0, tones=tones))
    b266 = int(round(265.6/(f[1]-f[0])))
    res['room_266'] = float(room[b266]); res['labfloor_266'] = float(lab_floor[b266]); res['p10_266'] = float(p10[b266])
    res['hb_floor'] = float(hfloor)
    # room RMS before the pluck
    n0 = int(max(0.1, first-0.15)*SR)
    res['room_rms_dbfs'] = float(10*np.log10(np.mean(x[:n0]**2)+1e-20)) if n0 > 2000 else None
    return res

if __name__ == '__main__':
    out = {}
    for i in NEW + OLDC:
        r = measure(i); out[i] = r
        tag = 'NEW' if i in NEW else 'old'
        print(f"== {tag} {i} dur={r['dur']:.1f}s peak={r['peak_dbfs']:.1f}dBFS roomRMS={r['room_rms_dbfs']} room@266={r['room_266']:.1f} labfloor@266={r['labfloor_266']:.1f}")
        for p in r['plucks']:
            o = p['onset']
            print(f"  pluck t={o['t']:.3f} rise={o['rise']:.1f}dB hb_above_floor={o['hb_peak']:.1f} after={p['after_s']:.2f}s")
            for tn in p['tones'][:6]:
                print(f"     {tn['hz']:7.1f}Hz lvl={tn['level']:.1f} startmax={tn['start_max']:.1f} snr_room={tn['snr_room']:.1f} snr_lab={tn['snr_labfloor']:.1f} rate={tn['rate']:.1f}")
    Path(__file__).with_name('gt.json').write_text(json.dumps(out, indent=1))
