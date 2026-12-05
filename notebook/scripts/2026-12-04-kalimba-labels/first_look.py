"""First look at the single-note clips: partials, tuning and decay from a long FFT. Usage: first_look.py <folder>"""
"""Per single-note clip: onset, partials (freq, level over noise, decay), from a high-res STFT."""
import glob, json, sys, numpy as np, soundfile as sf
from scipy.signal import stft, find_peaks
S=sys.argv[1]
recs=sorted((json.load(open(j))['created'], j[:-5]) for j in glob.glob(S+'/rec/*.json'))
NF,HOP=8192,256
def midi(f): return 69+12*np.log2(f/440)
NAMES='C C# D D# E F F# G G# A A# B'.split()
def name(f):
    m=midi(f); r=int(round(m)); return f'{NAMES[r%12]}{r//12-1}{(m-r)*100:+.0f}c'
for c,p in recs:
    x,sr=sf.read(p+'.wav'); x=x if x.ndim==1 else x.mean(1)
    if len(x)/sr>5 or p.endswith('ac244e8baa63'): continue
    f,t,Z=stft(x,sr,window='hann',nperseg=NF,noverlap=NF-HOP,boundary=None,padded=False)
    P=np.abs(Z)**2; t=t  # centre times
    band=(f>150)&(f<8000)
    # onset: biggest jump of broadband energy (short window)
    f2,t2,Z2=stft(x,sr,window='hann',nperseg=512,noverlap=512-128,boundary=None,padded=False)
    e=10*np.log10((np.abs(Z2[(f2>200)]**2)).sum(0)+1e-12)
    d=e[4:]-e[:-4]; on=t2[np.argmax(d)+4]
    pre=P[:,t<on-NF/sr/2-0.02]
    noise=np.median(pre,1) if pre.shape[1]>3 else np.median(P,1)
    seg=P[:,(t>on+0.12)&(t<on+0.35)].mean(1)
    snr=10*np.log10(seg/(noise+1e-14))
    pk,_=find_peaks(np.where(band,snr,0),height=12,distance=4)
    out=[]
    for k in pk:
        a,b,cc=np.log(seg[k-1:k+2]); off=0.5*(a-cc)/(a-2*b+cc); fr=f[k]+off*sr/NF
        # decay: slope of dB vs time over on+0.12 .. until 6 dB above noise
        lv=10*np.log10(P[k-1:k+2].sum(0)+1e-14); nz=10*np.log10(noise[k-1:k+2].sum()+1e-14)
        m=(t>on+0.12)&(lv>nz+6); 
        # contiguous run from on+0.12
        idx=np.where(t>on+0.12)[0]; run=[]
        for i in idx:
            if lv[i]>nz+6: run.append(i)
            else: break
        slope=np.polyfit(t[run],lv[run],1)[0] if len(run)>8 else np.nan
        out.append((fr,snr[k],-60/slope if slope<0 else np.nan,len(run)*HOP/sr))
    out.sort(key=lambda o:-o[1])
    f0=out[0][0] if out else np.nan
    print(f"{p[-12:]} on {on:.2f}s  "+ "  ".join(f"{fr:7.1f}Hz({fr/f0:.2f}x {name(fr)}) {s:.0f}dB T60 {t60:.1f}s aud {au:.2f}s" for fr,s,t60,au in out[:6]))
