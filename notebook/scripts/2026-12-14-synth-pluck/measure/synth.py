"""Synthetic notes drawn as the pretrain draws them (training.ExampleGenerator._pluck_notes,
the `else:` branch, at the code of 2026-12-14), one note at a time.

`draw_note(rng, hz, family, aug)` invents an instrument exactly as `_pluck_notes` does
(5-12 pitches, steps of 1-4 semitones from a base of 150-700 Hz, decay `scale * hz^power`),
moves it so that one of its pitches is `hz` (the law is in absolute Hz, so this changes
nothing else), and makes that pitch's note as `make()` does: `synth_pluck` + with
`p_pluck_ring` 0.5 one to three tones of the instrument's other pitches ringing along.

`aug=True` then applies, in this order, what `ExampleGenerator.example` does to the clean
signal of a `room` example (pretrain of `pluck-add-pretrain`: `--augment room`): peak to
0.25, `saturate` (p 0.25), `room_reverb` (p 0.5), `random_channel` (p 0.8), and the mix-level
`random_eq` (p 0.5) and `random_channel` (p 0.4), here applied to the note alone (the room
noise added afterwards is the real one). Interferers, level and floor are not applied here
(see trainex.py).
"""

from __future__ import annotations

import numpy as np

from whistle_house.data.augment import (
    draw_pluck_voice,
    random_channel,
    random_eq,
    room_reverb,
    saturate,
    synth_pluck,
)

SR = 44100
LO_HZ = 60.0 * 1.05  # front end's first bin * 1.05, as in _pluck_notes
HI_HZ = 3999.0 / 1.05


def invent(rng: np.random.Generator):
    steps = np.cumsum(rng.uniform(1.0, 4.0, int(rng.integers(5, 13))))
    base = np.exp(rng.uniform(np.log(max(150.0, LO_HZ)), np.log(700.0)))
    pitches = base * 2 ** (steps / 12)
    pool = list(pitches[pitches < min(HI_HZ, 2500.0)]) or [base]
    power = rng.uniform(1.0, 1.6)
    scale = 0.0056 * 400.0**1.37 / 400.0**power * np.exp(rng.normal(0, 0.5))
    return pool, power, scale


def soft_db_of(rng: np.random.Generator) -> float:
    """How much softer than the example's loudest a note is played, as `_pluck_notes`
    draws it: the pluck's gain U(-12, 0) dB; a chord's 2nd / 3rd note (31% of all notes
    with pluck_chord (0.65, 0.25, 0.10)) a further U(0, pluck_chord_db = 20) dB."""
    soft = -rng.uniform(-12, 0)
    if rng.random() < 0.45 / 1.45:
        soft += rng.uniform(0, 20)
    return float(soft)


def draw_note(rng: np.random.Generator, hz: float, family: str = "tine", aug: bool = False,
              p_ring: float = 0.5, pre_s: float = 1.0, total_s: float = 3.6, version: str = "v1"):
    """version "v1": the synthesiser of 2026-12-04; "v2": with a PluckVoice per instrument
    (drawn after the decay law, as `_pluck_notes` does), `soft_db` from `soft_db_of`, v2's
    ring-along tones, and no per-note peak normalisation (irrelevant here: the note is
    scaled to the real note's level afterwards)."""
    pool, power, scale = invent(rng)
    voice = draw_pluck_voice(rng) if version == "v2" else None
    i = int(rng.integers(len(pool)))
    pool = [p * hz / pool[i] for p in pool]

    def rate_of(h):
        return float(np.clip(scale * h**power * np.exp(rng.normal(0, 0.15)), 4.0, 160.0))

    rate = rate_of(pool[i])
    soft = soft_db_of(rng) if voice is not None else 0.0
    if voice is None:
        seg = synth_pluck(SR, rng, pool[i], rate, family).audio.astype(np.float64)
    else:
        seg = synth_pluck(SR, rng, pool[i], rate, family, voice=voice,
                          soft_db=soft).audio.astype(np.float64)
    tt = np.arange(len(seg)) / SR
    rings = []
    if len(pool) > 1 and rng.random() < p_ring:
        for j in rng.choice(len(pool), min(len(pool), int(rng.integers(1, 4))), False):
            if j == i:
                continue
            if voice is None:
                dies = rate_of(pool[j]) * rng.uniform(1.2, 2.9)
                db = rng.uniform(-40, -12)
                amp = 10 ** (db / 20) * np.clip(tt / 0.003, 0, 1)
                seg += amp * 10 ** (-dies * tt / 20) * np.sin(2 * np.pi * pool[j] * tt)
            else:  # as _pluck_notes v2
                dies = rate_of(pool[j]) * rng.uniform(0.5, 2.9)
                late = rng.uniform(0.0, 0.025)
                tau = voice.rise_s / 2.2
                on = np.clip(tt - late, 0, None)
                db = rng.uniform(-50, -12)
                env = 10 ** (db / 20) * (1 - np.exp(-on / tau))
                env *= 10 ** (-dies * on / 20) * np.clip((len(seg) - 1 - tt * SR) / (0.02 * SR), 0, 1)
                seg += env * np.sin(2 * np.pi * pool[j] * on + rng.uniform(0, 2 * np.pi))
            rings.append({"hz": pool[j], "db": db, "rate": dies,
                          "law": scale * pool[j] ** power})
    n = int(total_s * SR)
    x = np.zeros(n)
    k = int(pre_s * SR)
    seg = seg[: n - k]
    x[k : k + len(seg)] = seg
    info = {"rate": rate, "power": power, "scale": scale, "law400": scale * 400.0**power,
            "n_ring": len(rings), "rings": rings, "family": family, "version": version,
            "soft_db": soft}
    if voice is not None:
        info["voice"] = {k: float(v) for k, v in vars(voice).items()}
    if aug:
        x = x * 0.25 / np.abs(x).max()
        if rng.random() < 0.25:
            x = saturate(x, rng).astype(np.float64)
            info["sat"] = 1
        if rng.random() < 0.5:
            x = room_reverb(x, SR, rng).astype(np.float64)
            info["reverb"] = 1
        if rng.random() < 0.8:
            x = random_channel(x, SR, rng).astype(np.float64)
        if rng.random() < 0.5:
            x = random_eq(x, SR, rng).astype(np.float64)
        if rng.random() < 0.4:
            x = random_channel(x, SR, rng).astype(np.float64)
    return x, info
