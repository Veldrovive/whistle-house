"""Training distribution of the pluck class (numbers from the code in data/training.py
_pluck_notes / augment.synth_pluck, sampled with the same formulas) next to the measured
low-C plucks. Usage: traindist.py"""
import json, os, sys
from pathlib import Path
import numpy as np
from scipy.signal import get_window
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from score import GT, LOW_C, cents, gt_notes
from whistle_house.data.augment import active_level_db
from whistle_house.data.store import RecordingStore
rng = np.random.default_rng(0)
lo_hz, hi_hz = 60 * 1.05, 3952.52 / 1.05
notes, rates266 = [], []
for _ in range(200000):
    steps = np.cumsum(rng.uniform(1.0, 4.0, int(rng.integers(5, 13))))
    base = np.exp(rng.uniform(np.log(max(150.0, lo_hz)), np.log(700.0)))
    pitches = base * 2 ** (steps / 12)
    pool = list(pitches[pitches < min(hi_hz, 2500.0)]) or [base]
    notes.append(pool[int(rng.integers(len(pool)))])
    power = rng.uniform(1.0, 1.6)
    scale = 0.0056 * 400.0**1.37 / 400.0**power * np.exp(rng.normal(0, 0.5))
    rates266.append(np.clip(scale * 266**power * np.exp(rng.normal(0, 0.15)), 4.0, 160.0))
notes = np.array(notes)
print("synthetic notes (one draw per example, uniform over the instrument's pool):")
print(f"  lowest possible {150 * 2 ** (1 / 12):.0f} Hz; 5/50/95% {np.percentile(notes, [5, 50, 95]).round(0)} Hz")
for a, b in ((0, 200), (0, 275), (250, 285), (255, 278)):
    print(f"  P({a} <= note < {b} Hz) = {np.mean((notes >= a) & (notes < b)):.3f}")
print(f"  share per octave: <265 {np.mean(notes < 265.7):.3f}, 265-531 {np.mean((notes >= 265.7) & (notes < 531)):.3f}, 531-1063 {np.mean((notes >= 531) & (notes < 1063)):.3f}, >1063 {np.mean(notes >= 1063):.3f}")
print(f"  fundamental decay at 266 Hz (dB/s) 5/50/95%: {np.percentile(rates266, [5, 50, 95]).round(1)}")
print("  tine family 60%: overtone 5.3-6.9x at -20..+6 dB re the fundamental at the start (louder in "
      f"{6 / 26:.0%}), decays 60-250 dB/s; 16.5-18.5x in 50%; 2x/3x at -45..-14 dB in 70%")
print("  string family 40%: harmonics sin(k pi beta)/k^p")
print("  example level (active, dBFS) U(-65, -10); mic floor U(-95, min(-60, level-20)); "
      "within an example each pluck U(-12, 0) dB, chord notes up to 20 dB softer; re-pluck 15% of plucks")
store = RecordingStore(Path(os.environ["WHISTLE_HOUSE_DATA"]) / "recordings")
SR = 44100
print("\nmeasured low-C plucks: active level dBFS, floor dBFS (RMS before the pluck), overtone re f0 in the first 46 ms and its decay")
for rid, clip in GT.items():
    for n in gt_notes(clip)[0]:
        if cents(n["hz"], LOW_C) > 60:
            continue
        x = store.load(rid, SR)[0].astype(np.float64)
        a = int(n["t"] * SR)
        seg = x[a : a + int(1.0 * SR)]
        lvl = active_level_db(seg, SR)
        pre = x[max(0, a - int(0.6 * SR)) : a - int(0.05 * SR)]
        fl = 10 * np.log10(np.mean(pre**2) + 1e-20)
        w = get_window("hann", 2048)
        f = np.fft.rfftfreq(2048, 1 / SR)
        def lv(t, hz):
            s = x[int(t * SR) : int(t * SR) + 2048]
            X = 10 * np.log10(np.abs(np.fft.rfft(s * w)) ** 2 + 1e-20)
            m = np.abs(f - hz) <= max(hz * 0.03, 12.0)
            return X[m].max()
        f0 = n["hz"]
        ov0 = lv(n["t"] + 0.005, 6.53 * f0) - lv(n["t"] + 0.005, f0)
        ovs = [lv(n["t"] + 0.005 + k * 0.025, 6.53 * f0) for k in range(8)]
        od = -np.polyfit(np.arange(8) * 0.025, ovs, 1)[0]
        print(f"  {'N' if clip['new'] else 'o'} {rid} level {lvl:6.1f} dBFS, floor {fl:6.1f} dBFS, level-floor {lvl - fl:5.1f} dB, overtone re f0 (0-46 ms) {ov0:+5.1f} dB, overtone decay {od:5.0f} dB/s")
