"""Is a recorded two-note chord the sum of two single-note takes?

For each chord clip: its two tones (the labeller's notes, or note + unsure) and the
single-note clips of the same two tines. Each take is laid under the chord on its own: the
time shift and gain that fit the chord best in a band around the take's fundamental. Then
  1. residual: what share of the chord's energy the sum of the two takes gets wrong
     (sum |P_chord - P_sum| / sum P_chord, power smoothed over 3x3 bins), around the two
     fundamentals and everywhere else (overtones, harmonics, tines ringing along, thump).
     Yardsticks, same procedure: a pseudo-chord (the waveforms of two OTHER takes added)
     and one take of a note against another take of it.
  2. each note's pitch and decay in the chord against the same tine alone.
  3. sum and difference tones (f1+f2, f2-f1): in the chord and not in the sum of takes
     means the two notes do not simply add.
  4. how far apart the two notes of a chord start, with the estimate checked on
     pseudo-chords of known offset.
Usage: chord_superposition.py <folder>   (<folder>/rec/<id>.wav + .json)"""

import itertools
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import uniform_filter
from scipy.signal import stft

from whistle_house.data.pluck_labels import label_recordings
from whistle_house.data.store import RecordingStore

S = Path(sys.argv[1])
SR, PRE, POST, BAND = 44100, 0.1, 1.0, 25.0
SHIFTS = np.arange(-0.060, 0.0601, 0.003)
store = RecordingStore(S / "rec")
recs = {r.id: r for r in store.list()}
lab = label_recordings(store, S / "check" / "cache").clips
cents = lambda a, b: 1200 * np.log2(a / b)  # noqa: E731
key = lambda hz: round(1200 * np.log2(hz) / 30)  # noqa: E731  (tines are 100+ cents apart)
pct = lambda v: np.round(np.percentile(v, [5, 50, 95]), 2)  # noqa: E731


def load(i):
    x, sr = sf.read(S / "rec" / f"{i}.wav", dtype="float32")
    assert sr == SR
    return x


def cut(x, onset, shift=0.0):
    """PRE + POST seconds with the note at PRE - shift."""
    a, n = int(round((onset + shift - PRE) * SR)), int((PRE + POST) * SR)
    seg = x[max(a, 0) : a + n]
    return np.concatenate([np.zeros(max(-a, 0), np.float32), seg, np.zeros(n, np.float32)])[:n]


def spec(x, n=4096, hop=512, fmax=4500.0):
    f, t, z = stft(x, SR, nperseg=n, noverlap=n - hop, boundary=None, padded=False)
    k = (f >= 150) & (f <= fmax)
    return f[k], t, np.abs(z[k]) ** 2


def place(target, take, onset, hz):
    """Shift and gain of a take that fit the target best around hz, in the first 0.4 s."""
    f, t, pt = spec(target, 2048, 128, 1500.0)
    rows, cols = np.abs(f - hz) <= BAND, t <= PRE + 0.4
    pt = pt[rows][:, cols]
    best = None
    for s in SHIFTS:
        pa = spec(cut(take, onset, s), 2048, 128, 1500.0)[2][rows][:, cols]
        g = float((pt * pa).sum() / (pa * pa).sum())
        r = np.abs(pt - g * pa).sum() / pt.sum()
        if best is None or r < best[0]:
            best = (r, s, max(g, 0.0))
    return best[1], best[2]


def residual(target, model, floor, hzs):
    """Share of the target's energy the model gets wrong: near hzs, and in the other bins
    where either is 15 dB over the room. Also the share of the energy that is elsewhere."""
    f, _, pt = spec(target)
    pm = spec(model)[2]
    pt, pm = uniform_filter(pt, 3), uniform_filter(pm, 3)
    fund = np.min(np.abs(f[:, None] - np.array(hzs)[None, :]), 1) <= BAND
    act = (pt > 30 * floor) | (pm > 30 * floor)
    d = np.abs(pt - pm)
    rest = act & ~fund[:, None]
    return d[fund].sum() / pt[fund].sum(), d[rest].sum() / pt[rest].sum(), pt[rest].sum() / pt[act].sum()


floor_of = lambda i: np.percentile(spec(audio[i])[2], 10, axis=1)[:, None]  # noqa: E731
singles, chords = {}, []
for i, r in recs.items():
    c = lab[i]
    if r.notes == "chord":
        two = sorted(c.notes + c.unsure, key=lambda t: -t.level)[:2]
        chords.append((i, sorted(two, key=lambda t: t.hz)))
    elif r.duration < 8 and len(c.notes) == 1 and i != "ac244e8baa63":
        t = c.notes[0]
        if t.onset + POST <= r.duration:
            singles.setdefault(key(t.hz), []).append((i, t))
audio = {i: load(i) for i in recs}
tines = [np.median([t.hz for _, t in takes]) for takes in singles.values()]

print("1. share of the energy the sum of two takes gets wrong: at the fundamentals / elsewhere")
print("   (and how much of the chord's energy is elsewhere)")
res_real, res_pseudo, models, off_real, off_err = [], [], {}, [], []
for cid, (lo, hi) in chords:
    ta, tb = singles.get(key(lo.hz), []), singles.get(key(hi.hz), [])
    if not ta or not tb:
        print(f"  {cid}: no single take of {lo.hz:.0f} or {hi.hz:.0f} Hz long enough")
        continue
    target, floor = cut(audio[cid], min(lo.onset, hi.onset)), floor_of(cid)
    rr, offs, gg = [], [], []
    for (ia, a), (ib, b) in itertools.product(ta, tb):
        (sa, ga), (sb, gb) = place(target, audio[ia], a.onset, lo.hz), place(target, audio[ib], b.onset, hi.hz)
        model = np.sqrt(ga) * cut(audio[ia], a.onset, sa) + np.sqrt(gb) * cut(audio[ib], b.onset, sb)
        rr.append(residual(target, model, floor, [lo.hz, hi.hz]))
        offs.append(sa - sb)  # the higher note starts this much after the lower one
        gg.append((ga, gb))
        if cid not in models or sum(rr[-1][:2]) < models[cid][0]:
            models[cid] = (sum(rr[-1][:2]), model)
    r, off, g = np.median(rr, 0), float(np.median(offs)), np.median(gg, 0)
    res_real.append(r)
    off_real.append(off * 1000)
    # pseudo-chords: other takes truly added, same level ratio and offset; up to 6
    pr = []
    combos = [c for c in itertools.product(ta, tb, ta, tb) if c[0][0] != c[2][0] and c[1][0] != c[3][0]]
    for (ia, a), (ib, b), (ka, a2), (kb, b2) in combos[:6]:
        mix = np.sqrt(g[0]) * cut(audio[ka], a2.onset) + np.sqrt(g[1]) * cut(audio[kb], b2.onset, -off)
        (sa, ga), (sb, gb) = place(mix, audio[ia], a.onset, lo.hz), place(mix, audio[ib], b.onset, hi.hz)
        model = np.sqrt(ga) * cut(audio[ia], a.onset, sa) + np.sqrt(gb) * cut(audio[ib], b.onset, sb)
        pr.append(residual(mix, model, g[0] * floor_of(ka) + g[1] * floor_of(kb), [lo.hz, hi.hz]))
        off_err.append((sa - sb - off) * 1000)
    if pr:
        res_pseudo.append(np.median(pr, 0))
    p = f"sum of other takes {res_pseudo[-1][0]:.2f} / {res_pseudo[-1][1]:.2f}" if pr else ""
    print(f"  {cid} {lo.hz:6.1f} + {hi.hz:6.1f} Hz ({hi.level - lo.level:+3.0f} dB)  recorded chord "
          f"{r[0]:.2f} / {r[1]:.2f} ({r[2] * 100:2.0f}% elsewhere)   {p}   ({len(ta)}x{len(tb)} takes)")
same, other = [], []
hour = lambda i: str(recs[i].created)[11:13]  # noqa: E731
for takes in singles.values():
    for (ia, a), (ib, b) in itertools.permutations(takes, 2):
        target = cut(audio[ia], a.onset)
        s, g = place(target, audio[ib], b.onset, a.hz)
        r = residual(target, np.sqrt(g) * cut(audio[ib], b.onset, s), floor_of(ia), [a.hz])
        (same if hour(ia) == hour(ib) else other).append(r)
f2 = lambda v: f"{v[0]:.2f} / {v[1]:.2f}"  # noqa: E731
print(f"  median: recorded chord {f2(np.median(res_real, 0))}; sum of other takes {f2(np.median(res_pseudo, 0))}")
print(f"  one take of a note against another: same session {f2(np.median(same, 0))} ({len(same)} pairs), "
      f"the other session {f2(np.median(other, 0))} ({len(other)} pairs)")
print(f"  chords were recorded at {sorted({str(recs[c].created)[11:16] for c, _ in chords})}, "
      f"singles in hours {sorted({hour(i) for t in singles.values() for i, _ in t})} UTC")

print("\n2. each chord note against the same tine alone (median of its single takes)")
dc, dr, spread = [], [], []
for cid, two in chords:
    top = max(t.level for t in two)
    for t in two:
        takes = singles.get(key(t.hz), [])
        if takes:
            dc.append(cents(t.hz, np.median([s.hz for _, s in takes])))
            dr.append((t.rate / np.median([s.rate for _, s in takes]), t.level - top, t.hz, cid))
for takes in singles.values():
    if len(takes) > 1:
        spread += [s.rate / np.median([q.rate for _, q in takes]) for _, s in takes]
print(f"  pitch, cents: {pct(dc)} (5/50/95%), largest {max(np.abs(dc)):.1f}")
print(f"  decay, x the tine alone: {pct([d[0] for d in dr])} (5/50/95%); single takes against their own median {pct(spread)}")
for x, rel, hz, cid in sorted(dr):
    if not 0.8 <= x <= 1.25:
        print(f"    x{x:.2f}: {hz:.0f} Hz in {cid}, {rel:+.0f} dB in its chord")

print("\n3. sum and difference tones, dB under the louder note, 0.05-0.30 s after the pluck")


def levels(x, hzs, t0):
    f, t, z = stft(x, SR, nperseg=8192, noverlap=8192 - 512, boundary="zeros")
    db = 20 * np.log10(np.abs(z) + 1e-12)
    w = (t >= t0 + 0.05) & (t <= t0 + 0.30)
    room = np.percentile(db, 10, axis=1)
    k = [slice(round(hz / f[1]) - 1, round(hz / f[1]) + 2) for hz in hzs]
    return np.array([(db[q][:, w].max(0).mean(), room[q].max()) for q in k])


for cid, (lo, hi) in chords:
    if cid not in models:
        continue
    f1, f2 = lo.hz, hi.hz
    taken = tines + [k * f for k in range(1, 7) for f in (f1, f2)]
    prods = {"f1+f2": f1 + f2, "f2-f1": f2 - f1}
    prods = {k: v for k, v in prods.items() if v > 150 and min(abs(v - q) for q in taken) > 15}
    if not prods:
        print(f"  {cid} {f1:.0f} + {f2:.0f}: both fall on a tine or a harmonic")
        continue
    real = levels(audio[cid], [f1, f2, *prods.values()], min(lo.onset, hi.onset))
    model = levels(models[cid][1], [f1, f2, *prods.values()], PRE)
    out = []
    for (name, hz), r, m in zip(prods.items(), real[2:], model[2:], strict=True):
        out.append(f"{name} = {hz:.0f} Hz: chord {r[0] - real[:2, 0].max():+.0f}, sum of takes "
                   f"{m[0] - model[:2, 0].max():+.0f} ({r[0] - r[1]:.0f} dB over the room)")
    print(f"  {cid} {f1:.0f} + {f2:.0f} ({hi.level - lo.level:+.0f} dB): " + "; ".join(out))

print("\n4. start of the higher note after the lower one, ms (3 ms steps)")
print(f"  the estimate on sums of known offset: error {pct(off_err)} ms (5/50/95%), largest {max(np.abs(off_err)):.0f}")
print(f"  recorded chords: {np.round(sorted(off_real), 0)}")
