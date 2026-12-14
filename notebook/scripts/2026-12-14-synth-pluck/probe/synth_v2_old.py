"""FROZEN copy of v2 as it was before the recentring of 2026-12-14 (draw_pluck_voice,
thump_gain, the 1 - exp rise, the 0.5-3 ms thump attack, the +12 dB cap), with the
experiment switches that diag.py uses. Self-contained: it no longer equals `synth_pluck`. Switches:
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

from dataclasses import dataclass

_RISE_TO_1DB = float(np.log(1 / (1 - 10 ** (-1 / 20))))


@dataclass
class PluckVoice:
    rise_s: float
    overtone_rise_s: float
    thump_db: float
    thump_slope: float
    thump_tau_s: float
    thump_hz: float
    thump_octaves: float
    thump_flat_db: float
    overtone_ratio: float
    overtone_db: float
    overtone_decay: float
    high_ratio: float
    harmonics: bool


def _lu(rng, lo, hi):
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def draw_pluck_voice(rng):
    return PluckVoice(
        rise_s=_lu(rng, 0.002, 0.040), overtone_rise_s=_lu(rng, 0.002, 0.030),
        thump_db=float(rng.uniform(-32, 4)), thump_slope=float(rng.uniform(0.3, 1.0)),
        thump_tau_s=_lu(rng, 0.003, 0.030), thump_hz=_lu(rng, 150.0, 3000.0),
        thump_octaves=float(rng.uniform(1.0, 3.0)), thump_flat_db=float(rng.uniform(0.0, 20.0)),
        overtone_ratio=float(rng.uniform(5.3, 6.9)), overtone_db=float(rng.triangular(-20, 0, 10)),
        overtone_decay=_lu(rng, 30.0, 150.0),
        high_ratio=float(rng.uniform(16.5, 18.5)) if rng.random() < 0.5 else 0.0,
        harmonics=bool(rng.random() < 0.7),
    )


def thump_gain(sr, n, voice):
    f = np.maximum(np.fft.rfftfreq(n, 1 / sr), 1.0)
    octs = np.log2(f / voice.thump_hz)
    band = 10 ** (-6.0 * (2 * octs / voice.thump_octaves) ** 2 / 20)
    broad = 10 ** (-voice.thump_flat_db / 20) * np.minimum(1.0, voice.thump_hz / f)
    g = np.maximum(band, broad)
    g[f < 20.0] = 0.0
    return g


def thump_level_db(voice, soft_db):
    return float(min(voice.thump_db + (1 - voice.thump_slope) * max(soft_db, 0.0), 12.0))


def synth_v2(sr, rng, hz, rate, voice: PluckVoice, soft_db=0.0, ov=None, fund_rise="v2",
             ov_rise="v2", thump="v2", max_s=4.0, rise_pow=1, gain_fn=None, cap=12.0, attack_fn=None):
    rate = max(float(rate), 1.0)
    n = int(min(max_s, 60.0 / rate + 0.05) * sr)
    t = np.arange(n) / sr
    nyq = 0.45 * sr
    rise = voice.rise_s * rng.uniform(0.7, 1.4) / _RISE_TO_1DB
    ot_rise = voice.overtone_rise_s * rng.uniform(0.7, 1.4) / _RISE_TO_1DB
    up, ot_up = 1 - np.exp(-t / rise), 1 - np.exp(-t / ot_rise)
    if rise_pow != 1:  # experiment: (1 - exp(-t / tau'))^p with tau' so -1 dB comes at the same time
        k = np.log(1 / (1 - 10 ** (-1 / (20 * rise_pow)))) / _RISE_TO_1DB
        up, ot_up = (1 - np.exp(-t * k / rise)) ** rise_pow, (1 - np.exp(-t * k / ot_rise)) ** rise_pow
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

    attack = rng.uniform(0.0005, 0.003)
    if attack_fn is not None:  # experiment: another thump attack
        attack = attack_fn(voice)
    m = min(n, int((attack + 10 * voice.thump_tau_s) * sr) + 1)
    tm = t[:m]
    spec = np.fft.rfft(rng.standard_normal(m)) * (gain_fn or thump_gain)(sr, m, voice)
    noise = np.fft.irfft(spec, m)
    env = np.where(tm < attack, tm / attack, np.exp(-(tm - attack) / voice.thump_tau_s))
    th = np.zeros(n)
    th[:m] = noise * env
    th /= max(float(np.abs(th).max()), 1e-9)
    level = 10 ** (thump_level_db(voice, soft_db) / 20)
    if cap != 12.0:  # experiment: another cap of the thump's level
        level = 10 ** (min(voice.thump_db + (1 - voice.thump_slope) * max(soft_db, 0.0), cap) / 20)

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


