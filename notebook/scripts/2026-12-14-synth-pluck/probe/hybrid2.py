"""One level down from hybrid.py: swap one part of a band between the real clip (R) and its
S1 stand-in (S), both ways, three lowest tines, draws 0-1.

Parts (they sum back to the clip): E split by frequency into Elow (under the fundamental
band), Emid (between it and the overtone band: harmonics 2-4x, other tines) and Ehigh (over
7.5x f0: the click), and in time into Eatk (onset - 20 ms to onset + 80 ms, 5 ms cosine
tapers) and Eaft (the rest); O split in time the same way (Oatk, Oaft).
Keys: <id>_<k>_R-<part> = all real but that part synthetic; <id>_<k>_S+<part> = all
synthetic but that part real.  -> OUT/H2.json"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402
import numpy as np  # noqa: E402
from attack import bands  # noqa: E402

from whistle_house.data.store import RecordingStore  # noqa: E402

SR = common.SR


def gate(n, onset):
    t = np.arange(n) / SR
    a, b, r = onset - 0.02, onset + 0.08, 0.005
    up = np.clip((t - (a - r / 2)) / r, 0, 1)
    dn = np.clip(((b + r / 2) - t) / r, 0, 1)
    return (0.5 - 0.5 * np.cos(np.pi * up)) * (0.5 - 0.5 * np.cos(np.pi * dn))


def parts(x, hz, onset):
    b = bands(x, hz)
    w = gate(len(x), onset)
    E = b["Elow"] + b["Emid"] + b["Ehigh"]
    return {"F": b["F"], "Elow": b["Elow"], "Emid": b["Emid"], "Ehigh": b["Ehigh"],
            "Eatk": E * w, "Eaft": E * (1 - w), "Oatk": b["O"] * w, "Oaft": b["O"] * (1 - w), "O": b["O"], "E": E}


def main():
    C = common.clips()
    st = RecordingStore(common.DATA / "recordings")
    S = {e["key"]: e for e in json.loads((common.OUT / "S1.json").read_text())}
    d = common.OUT / "stand" / "H2"
    d.mkdir(parents=True, exist_ok=True)
    entries, worst = [], 0.0
    for rid, c in sorted(C.items()):
        if c["group"] not in ("C4", "D4", "E4"):
            continue
        on, hz = c["note"]["onset"], c["note"]["hz"]
        xr = st.load(rid, SR)[0].astype(np.float64)
        pr = parts(xr, hz, on)
        worst = max(worst, np.abs(pr["F"] + pr["O"] + pr["Elow"] + pr["Emid"] + pr["Ehigh"] - xr).max(),
                    np.abs(pr["Eatk"] + pr["Eaft"] - pr["E"]).max())
        for k in range(2):
            e = S[f"{rid}_{k}"]
            xs = np.load(e["audio"]).astype(np.float64)
            ps = parts(xs, hz, on)
            for part in ("Elow", "Emid", "Ehigh", "Eatk", "Eaft", "Oatk", "Oaft"):
                for base, other, tag in ((xr, ps, "R-"), (xs, pr, "S+")):
                    own = pr if tag == "R-" else ps
                    y = base - own[part] + other[part]
                    key = f"{rid}_{k}_{tag}{part}"
                    p = d / f"{key}.npy"
                    np.save(p, y.astype(np.float32))
                    entries.append({"key": key, "id": rid, "audio": str(p), "onset": on, "hz": hz,
                                    "known": [t["hz"] for t in c["rest"]] + e.get("known", [])})
    (common.OUT / "H2.json").write_text(json.dumps(entries))
    print("H2", len(entries), "largest reconstruction error", worst)


if __name__ == "__main__":
    main()
