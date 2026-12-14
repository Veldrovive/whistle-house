"""Hybrids of a real clip and one of its stand-ins, swapped by frequency band.

Zero-phase split of the whole signal in the FFT domain with masks that sum to 1 at every
frequency (raised-cosine edges, 1/12 octave wide): F = the fundamental, f0 * 2^(+-1/3);
O = the overtone band, 5-7.5x f0; E = everything else (thump, room, harmonics, tines
ringing along). Each band comes from the real clip (R) or the stand-in (S): a hybrid's name
is the source of F, O, E in that order, e.g. "RSR" = real fundamental, synthetic overtone
band, real rest. Checks: real == F + O + E within rounding, and RRR is the real clip.
Usage: hybrid.py <stand-in manifest name> <draws> [groups, default C4,D4,E4] [--tag T]
  -> OUT/stand/<tag>/<id>_<draw>_<FOE>.npy + OUT/<tag>.json"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402
import numpy as np  # noqa: E402

from whistle_house.data.store import RecordingStore  # noqa: E402

SR = common.SR


def edge(f, lo, hi, w=1 / 12):
    """1 inside [lo, hi], 0 outside, raised-cosine over w octaves centred on each edge."""
    lf = np.log2(np.maximum(f, 1e-3))
    up = np.clip((lf - (np.log2(lo) - w / 2)) / w, 0, 1)
    dn = np.clip(((np.log2(hi) + w / 2) - lf) / w, 0, 1)
    return (0.5 - 0.5 * np.cos(np.pi * up)) * (0.5 - 0.5 * np.cos(np.pi * dn))


def masks(n, hz):
    f = np.fft.rfftfreq(n, 1 / SR)
    mf = edge(f, hz * 2 ** (-1 / 3), hz * 2 ** (1 / 3))
    mo = edge(f, 5 * hz, 7.5 * hz)
    return mf, mo, 1 - mf - mo


def split(x, hz):
    X = np.fft.rfft(x)
    return [np.fft.irfft(X * m, len(x)) for m in masks(len(x), hz)]


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    tag = next((a[6:] for a in sys.argv if a.startswith("--tag=")), None)
    name, draws = args[0], int(args[1])
    groups = (args[2] if len(args) > 2 else "C4,D4,E4").split(",")
    tag = tag or f"H_{name}"
    C = common.clips()
    st = RecordingStore(common.DATA / "recordings")
    src = {e["key"]: e for e in json.loads((common.OUT / f"{name}.json").read_text())}
    d = common.OUT / "stand" / tag
    d.mkdir(parents=True, exist_ok=True)
    entries, worst = [], 0.0
    for rid, c in sorted(C.items()):
        if c["group"] not in groups:
            continue
        hz = c["note"]["hz"]
        real = st.load(rid, SR)[0].astype(np.float64)
        rb = split(real, hz)
        worst = max(worst, float(np.abs(sum(rb) - real).max()))
        known = [t["hz"] for t in c["rest"]]
        for k in range(draws):
            e = src[f"{rid}_{k}"]
            sb = split(np.load(e["audio"]).astype(np.float64), hz)
            for combo in itertools.product("RS", repeat=3):
                y = sum(rb[i] if s == "R" else sb[i] for i, s in enumerate(combo))
                key = f"{rid}_{k}_{''.join(combo)}"
                p = d / f"{key}.npy"
                np.save(p, y.astype(np.float32))
                entries.append({"key": key, "id": rid, "audio": str(p), "onset": c["note"]["onset"], "hz": hz,
                                "known": known + e.get("known", [])})
    (common.OUT / f"{tag}.json").write_text(json.dumps(entries, indent=1))
    print(tag, len(entries), "largest |real - sum of bands|:", worst)


if __name__ == "__main__":
    main()
