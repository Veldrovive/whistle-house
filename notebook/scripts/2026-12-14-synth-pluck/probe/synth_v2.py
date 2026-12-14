"""A copy of `augment._synth_pluck_v2` (family "tine") with switches, for the v2 stand-ins
(as recentred on 2026-12-14; the version before is synth_v2_old.py).

With every switch at its default it is bit-identical to `synth_pluck(..., voice=v,
soft_db=s)` (checked by `python synth_v2.py`). Switches:
  ov          (ratio, dB at the onset re the fundamental, dB/s): the overtone set exactly
              (no per-note spread, no decay law) as in S1; None = drawn as v2 draws it
  fund_rise   "v1": the fundamental and harmonics get v1's 1-6 ms linear ramp
  ov_rise     "v1": the inharmonic partials get v1's 1-6 ms linear ramp
  thump       "v2" | "v1" (v1's thump: low-passed noise, 5-25 ms, -35..-8 dB) |
              "v1level" (v2's thump shape and spectrum at a v1 level, -35..-8 dB) |
              "v1shape" (v1's low-passed noise and 5-25 ms decay at the v2 level)
Random draws that a switch makes unnecessary are still made, so the rest stays the same
note as with the switch off (a v1 ramp / thump draws after everything else)."""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from whistle_house.data.augment import _RISE_TO_1DB, PluckVoice, _log_uniform, thump_gain, thump_level_db


def synth_v2(sr, rng, hz, rate, voice: PluckVoice, soft_db=0.0, ov=None, fund_rise="v2",
             ov_rise="v2", thump="v2", max_s=4.0, ):
    rate = max(float(rate), 1.0)
    n = int(min(max_s, 60.0 / rate + 0.05) * sr)
    t = np.arange(n) / sr
    nyq = 0.45 * sr
    rise = voice.rise_s * rng.uniform(0.7, 1.4) / _RISE_TO_1DB
    ot_rise = voice.overtone_rise_s * rng.uniform(0.7, 1.4) / _RISE_TO_1DB
    up, ot_up = (1 - np.exp(-t / rise)) ** 2, (1 - np.exp(-t / ot_rise)) ** 2
    parts = []

    def partial(f, amp, r, env):
        parts.append(float(f))
        if f >= nyq:
            return np.zeros(n)
        ph = rng.uniform(0, 2 * np.pi)
        return amp * env * 10 ** (-r * t / 20) * np.sin(2 * np.pi * f * t + ph)

    def law(f):
        r = voice.overtone_decay * f / 1000 * np.exp(rng.normal(0, 0.2))
        return float(np.clip(r, 30.0, 800.0))

    fund = partial(hz, 1.0, rate, up)
    inh = np.zeros(n)
    harm = np.zeros(n)
    f = hz * voice.overtone_ratio * rng.uniform(0.99, 1.01)
    db = float(np.clip(voice.overtone_db + rng.normal(0, 4), -25, 12))
    r = law(f)
    if ov is not None:
        f, db, r = hz * ov[0], ov[1], ov[2]
    inh += partial(f, 10 ** (db / 20), r, ot_up)
    if voice.high_ratio:
        f = hz * voice.high_ratio * rng.uniform(0.99, 1.01)
        inh += partial(f, 10 ** (rng.uniform(-40, -5) / 20), law(f), ot_up)
    if rng.random() < 0.5:
        for _ in range(int(rng.integers(1, 3))):
            f = hz * rng.uniform(7, 10)
            inh += partial(f, 10 ** (rng.uniform(-35, -10) / 20), law(f), ot_up)
    if voice.harmonics:
        for k in (2, 3):
            amp = 10 ** (rng.uniform(-60, -14) / 20)
            harm += partial(k * hz, amp, rate * rng.uniform(1, 4), up)

    attack = _log_uniform(rng, 0.0005, 0.010)
    m = min(n, int((attack + 10 * voice.thump_tau_s) * sr) + 1)
    tm = t[:m]
    spec = np.fft.rfft(rng.standard_normal(m)) * thump_gain(sr, m, voice)
    noise = np.fft.irfft(spec, m)
    env = np.where(tm < attack, tm / attack, np.exp(-(tm - attack) / voice.thump_tau_s))
    th = np.zeros(n)
    th[:m] = noise * env
    th /= max(float(np.abs(th).max()), 1e-9)
    level = 10 ** (thump_level_db(voice, soft_db) / 20)

    # switches back to v1 (extra draws come after all v2 draws)
    if fund_rise == "v1":
        ramp = np.clip(t / rng.uniform(0.001, 0.006), 0, 1)
        fund = np.where(up > 0, fund / np.where(up > 0, up, 1), 0) * ramp
        harm = np.where(up > 0, harm / np.where(up > 0, up, 1), 0) * ramp
    if ov_rise == "v1":
        ramp = np.clip(t / rng.uniform(0.001, 0.006), 0, 1)
        inh = np.where(ot_up > 0, inh / np.where(ot_up > 0, ot_up, 1), 0) * ramp
    if thump in ("v1", "v1shape"):
        a = rng.uniform(0.0, 0.95)
        th = lfilter([1 - a], [1, -a], rng.standard_normal(n)) * np.exp(-t / rng.uniform(0.005, 0.025))
        th /= max(float(np.abs(th).max()), 1e-9)
    if thump in ("v1", "v1level"):
        level = 10 ** (rng.uniform(-35, -8) / 20)
    x = fund + inh + harm
    x = x + level * th
    return x, parts


if __name__ == "__main__":
    from whistle_house.data.augment import draw_pluck_voice, synth_pluck

    worst = 0.0
    for s in range(30):
        r1, r2 = np.random.default_rng(s), np.random.default_rng(s)
        v1, v2 = draw_pluck_voice(r1), draw_pluck_voice(r2)
        hz, rate, soft = 200 + 30 * s, 15 + s, s % 12
        a = synth_pluck(44100, r1, hz, rate, "tine", voice=v1, soft_db=soft).audio
        b, _ = synth_v2(44100, r2, hz, rate, v2, soft)
        worst = max(worst, float(np.abs(a - b.astype(np.float32)).max()))
    print("largest difference copy vs synth_pluck over 30 notes:", worst)
