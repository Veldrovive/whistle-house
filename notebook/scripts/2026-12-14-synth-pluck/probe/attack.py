"""Attack time course per band, real clip vs its S1 stand-in (draw 0), three lowest tines.

Bands (hybrid.py masks; E split further): F = f0 +- 1/3 octave; O = 5-7.5x f0; Elow = under
F; Emid = between F and O (harmonics 2-4x, other tines); Ehigh = over 7.5x f0 (the click).
Envelope: |analytic signal| of the band, smoothed over 2 ms. Per band: time (ms from the
labelled onset) at which it first reaches -6 dB and -1 dB of its peak within
[onset - 50 ms, onset + 300 ms], and its peak over its level in the 100 ms before the onset (dB).
Usage: attack.py"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402
import numpy as np  # noqa: E402
from hybrid import edge  # noqa: E402
from scipy.signal import hilbert  # noqa: E402

from whistle_house.data.store import RecordingStore  # noqa: E402

SR = common.SR


def bands(x, hz):
    f = np.fft.rfftfreq(len(x), 1 / SR)
    mf = edge(f, hz * 2 ** (-1 / 3), hz * 2 ** (1 / 3))
    mo = edge(f, 5 * hz, 7.5 * hz)
    rest = 1 - mf - mo
    lo = rest * (f < hz)
    hi = rest * (f > 7.5 * hz)
    mid = rest - lo - hi
    X = np.fft.rfft(x)
    return {k: np.fft.irfft(X * m, len(x)) for k, m in (("F", mf), ("O", mo), ("Elow", lo), ("Emid", mid), ("Ehigh", hi))}


def timing(y, onset):
    e = np.abs(hilbert(y))
    k = int(0.002 * SR)
    e = np.convolve(e, np.ones(k) / k, "same")
    a, b = int((onset - 0.05) * SR), int((onset + 0.3) * SR)
    seg = e[a:b]
    pk = seg.max()
    pre = e[int((onset - 0.15) * SR) : int((onset - 0.05) * SR)].mean()
    t6 = (np.flatnonzero(seg >= pk / 2)[0] + a) / SR - onset
    t1 = (np.flatnonzero(seg >= pk * 10 ** (-1 / 20))[0] + a) / SR - onset
    return 1000 * t6, 1000 * t1, 20 * np.log10(pk / max(pre, 1e-12))


def main():
    """Usage: attack.py [sets...] (default S1); draw 0 of each set, C4/D4/E4."""
    sets = sys.argv[1:] or ["S1"]
    C = common.clips()
    st = RecordingStore(common.DATA / "recordings")
    man = {n: {e["id"]: e for e in json.loads((common.OUT / f"{n}.json").read_text()) if e["key"].endswith("_0")} for n in sets}
    rows = []
    for rid, c in sorted(C.items()):
        if c["group"] not in ("C4", "D4", "E4"):
            continue
        on, hz = c["note"]["onset"], c["note"]["hz"]
        row = {"id": rid, "group": c["group"]}
        xr = st.load(rid, SR)[0].astype(np.float64)
        for k, b in bands(xr, hz).items():
            row[f"{k}_real"] = timing(b, on)
        for n in sets:
            xs = np.load(man[n][rid]["audio"]).astype(np.float64)
            for k, b in bands(xs, hz).items():
                row[f"{k}_{n}"] = timing(b, on)
        rows.append(row)
    (common.OUT / f"attack_{'_'.join(sets)}.json").write_text(json.dumps(rows))
    names = ["real"] + sets
    q = lambda v: f"{np.median(v):.0f} ({np.percentile(v, 10):.0f}..{np.percentile(v, 90):.0f})"
    print("median (10..90%) over the 56 C4/D4/E4 clips, draw 0")
    print("| band | measure | " + " | ".join(names) + " |")
    print("|---|---|" + "---|" * len(names))
    for k, i, lab in (("F", 0, "t -6 dB, ms"), ("F", 1, "t -1 dB, ms"), ("O", 0, "t -6 dB, ms"), ("O", 1, "t -1 dB, ms"),
                      ("Emid", 2, "rise over room, dB"), ("Ehigh", 2, "rise over room, dB"), ("Elow", 2, "rise over room, dB")):
        print(f"| {k} | {lab} | " + " | ".join(q(np.array([r[f'{k}_{n}'][i] for r in rows])) for n in names) + " |")


if __name__ == "__main__":
    main()
