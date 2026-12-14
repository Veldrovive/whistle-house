"""Attack measures (attack.py) of V0-style stand-ins with one v2 ingredient changed, against
the real clips; no detector. 56 C4/D4/E4 clips x DRAWS draws per variant, same room loop,
timing and fundamental level as build.py. Per measure: real median and where it falls in the
variant's pool (percentile), overall and per loudness band of the real note.

Variants are given in VARIANTS below (voice overrides, rise shape, thump spectrum).
Usage: diag.py [variant ...] (default all)  -> OUT/diag_<variant>.json + table"""

from __future__ import annotations

import json
import sys
import zlib
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402
import numpy as np  # noqa: E402
from attack import bands, timing  # noqa: E402
from build import loop_room  # noqa: E402
from synth_v2_old import draw_pluck_voice as old_voice, synth_v2  # noqa: E402

from whistle_house.data import augment  # noqa: E402
from whistle_house.data.store import RecordingStore  # noqa: E402

SR = common.SR
DRAWS = 8


def flat_gain(sr, n, voice):
    """A broad thump: flat 100 Hz - 8 kHz (no band), falling 6 dB/oct above 8 kHz."""
    f = np.maximum(np.fft.rfftfreq(n, 1 / sr), 1.0)
    g = np.minimum(1.0, 8000.0 / f)
    g[f < 100] = 0.0
    return g


TIED = "--untied" not in sys.argv
GMAX = {g: max(c["note"]["snr"] for c in common.clips().values() if c["group"] == g) for g in ("C4", "D4", "E4")}


def _r(v, salt=0):
    """A generator seeded by the voice, for prototype draws that the voice has no field for."""
    return np.random.default_rng(zlib.crc32(repr((v.thump_hz, v.thump_db, salt)).encode()))


def tri_db(v):
    return replace(v, thump_db=float(_r(v, 1).triangular(-32, 0, 10)))


def tri_slope(v):
    return replace(tri_db(v), thump_slope=float(_r(v, 2).triangular(0.1, 0.4, 1.0)))


def bright_gain(sr, n, v):
    """Band around thump_hz (150-6000 Hz) over a broad part flat up to its own corner
    (500-8000 Hz, log-uniform), flat_db 0-15 under the band."""
    r = _r(v, 3)
    hz = float(np.exp(r.uniform(np.log(150), np.log(6000))))
    corner = float(np.exp(r.uniform(np.log(500), np.log(8000))))
    flat = float(r.uniform(0, 15))
    f = np.maximum(np.fft.rfftfreq(n, 1 / sr), 1.0)
    octs = np.log2(f / hz)
    band = 10 ** (-6.0 * (2 * octs / v.thump_octaves) ** 2 / 20)
    broad = 10 ** (-flat / 20) * np.minimum(1.0, corner / f)
    g = np.maximum(band, broad)
    g[f < 20.0] = 0.0
    return g


def ot_rise(v):
    r = _r(v, 4)
    return replace(v, overtone_rise_s=float(np.exp(r.triangular(np.log(0.002), np.log(0.02), np.log(0.06)))))


def tri2(v):
    r = _r(v, 5)
    return replace(v, thump_db=float(r.triangular(-32, 6, 12)), thump_slope=float(r.triangular(0.1, 0.4, 1.0)))


def ot_rise2(v):
    r = _r(v, 6)
    return replace(v, overtone_rise_s=float(np.exp(r.triangular(np.log(0.002), np.log(0.025), np.log(0.08)))))


def combo2(v):
    return ot_rise2(tri2(v))


def combo(v):
    return ot_rise(tri_slope(v))


VARIANTS = {
    "v2": {},
    "thump+10": {"voice": lambda v: replace(v, thump_db=v.thump_db + 10)},
    "thump+20": {"voice": lambda v: replace(v, thump_db=v.thump_db + 20)},
    "thumpflat": {"gain_fn": flat_gain},
    "thumpflat+10": {"gain_fn": flat_gain, "voice": lambda v: replace(v, thump_db=v.thump_db + 10)},
    "tau x3": {"voice": lambda v: replace(v, thump_tau_s=v.thump_tau_s * 3)},
    "rise^2": {"rise_pow": 2},
    "otrise x2": {"voice": lambda v: replace(v, overtone_rise_s=v.overtone_rise_s * 2)},
    "otrise x2 rise^2": {"rise_pow": 2, "voice": lambda v: replace(v, overtone_rise_s=v.overtone_rise_s * 2)},
    "riseall v1": {"fund_rise": "v1", "ov_rise": "v1"},
    "T1": {"voice": tri_db},
    "T1S": {"voice": tri_slope},
    "bright": {"gain_fn": bright_gain},
    "T1S bright": {"voice": tri_slope, "gain_fn": bright_gain},
    "otrise tri rise^2": {"voice": ot_rise, "rise_pow": 2},
    "all2": {"voice": combo2, "gain_fn": bright_gain, "rise_pow": 2, "cap": 18},
    "all2 atk": {"voice": combo2, "gain_fn": bright_gain, "rise_pow": 2, "cap": 18,
                 "attack_fn": lambda v: float(np.exp(_r(v, 7).uniform(np.log(0.0005), np.log(0.015))))},
    "all": {"voice": combo, "gain_fn": bright_gain, "rise_pow": 2},
}
MEAS = [("F", 0, "F t-6 ms"), ("F", 1, "F t-1 ms"), ("O", 0, "O t-6 ms"), ("O", 1, "O t-1 ms"),
        ("Emid", 2, "Emid rise dB"), ("Ehigh", 2, "Ehigh rise dB"), ("Emid", 0, "Emid t-6 ms"), ("Ehigh", 0, "Ehigh t-6 ms")]


def job(args):
    rid, variant, draws, new_src = args
    C = common.clips()
    M = json.loads((common.OUT / "meas.json").read_text())
    c = C[rid]
    st = RecordingStore(common.DATA / "recordings")
    x = st.load(rid, SR)[0].astype(np.float64)
    nt = c["note"]
    on, hz, rate = nt["onset"], nt["hz"], nt["rate"]
    room_seg = x[int(0.02 * SR) : int((on - 0.05) * SR)]
    spec = VARIANTS.get(variant, {})
    out = []
    for k in range(draws):
        rng = np.random.default_rng(zlib.crc32(f"{rid}/diag/{k}".encode()))
        room = loop_room(room_seg, len(x), rng)
        voice = augment.draw_pluck_voice(rng) if new_src else old_voice(rng)
        soft = float(rng.uniform(0, 12))
        if TIED:  # how much softer than the loudest real pluck of this tine (0-24 dB)
            soft = GMAX[c["group"]] - nt["snr"]
        if new_src:
            note = augment.synth_pluck(SR, rng, hz, rate, "tine", voice=voice, soft_db=soft).audio.astype(np.float64)
        else:
            if "voice" in spec:
                voice = spec["voice"](voice)
            kw = {k2: v for k2, v in spec.items() if k2 != "voice"}
            note, _ = synth_v2(SR, rng, hz, rate, voice, soft, **kw)
        note = note * 10 ** (M[rid]["f0_a0_db"] / 20)
        y = room.copy()
        a = int(round(on * SR))
        m = min(len(note), len(y) - a)
        y[a : a + m] += note[:m]
        b = bands(y, hz)
        out.append([timing(b[k2], on)[i] for k2, i, _ in MEAS])
    return rid, out


def real_rows():
    f = common.OUT / "diag_real.json"
    if f.exists():
        return json.loads(f.read_text())
    C = common.clips()
    st = RecordingStore(common.DATA / "recordings")
    rows = {}
    for rid, c in C.items():
        if c["group"] in ("C4", "D4", "E4"):
            x = st.load(rid, SR)[0].astype(np.float64)
            b = bands(x, c["note"]["hz"])
            rows[rid] = [timing(b[k], c["note"]["onset"])[i] for k, i, _ in MEAS]
    f.write_text(json.dumps(rows))
    return rows


def pct(pool, v):
    pool = np.asarray(pool)
    return 100 * (np.mean(pool < v) + 0.5 * np.mean(pool == v))


def main():
    names = [a for a in sys.argv[1:] if not a.startswith("--")] or list(VARIANTS)
    new_src = "--src" in sys.argv
    C = common.clips()
    real = real_rows()
    ids = sorted(real)
    print("percentile of the real median in each variant's pool (all 56 | soft <38 / medium 38-50 / loud >=50 by the real note's snr)")
    print("| variant | " + " | ".join(f"{m[2]}: pool median: pct of real | pct soft/med/loud" for m in MEAS) + " |")
    print("|---|" + "---|---|" * len(MEAS))
    rm = np.median([real[i] for i in ids], 0)
    bands_med = {b: np.median([real[i] for i in ids if C[i]["band"] == b], 0) for b in ("<38", "38-50", ">=50")}
    print("| real median (soft/med/loud) | " + " | ".join(
        f"{v:.0f} | " + "/".join(f"{bands_med[b][j]:.0f}" for b in ("<38", "38-50", ">=50")) for j, v in enumerate(rm)) + " |")
    for name in names:
        tag = name + (" (src)" if new_src else "")
        with Pool(8) as p:
            res = dict(p.map(job, [(i, name, DRAWS, new_src) for i in ids]))
        (common.OUT / f"diag_{tag.replace(' ', '_')}.json").write_text(json.dumps(res))
        cells = []
        for j in range(len(MEAS)):
            allp = [v[j] for i in ids for v in res[i]]
            s = f"{np.median(allp):.0f}: p{pct(allp, rm[j]):.0f}"
            bandp = []
            for b in ("<38", "38-50", ">=50"):
                bi = [i for i in ids if C[i]["band"] == b]
                pool = [v[j] for i in bi for v in res[i]]
                bandp.append(f"{pct(pool, np.median([real[i][j] for i in bi])):.0f}")
            cells.append(s + " | " + "/".join(bandp))
        print(f"| {tag} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
