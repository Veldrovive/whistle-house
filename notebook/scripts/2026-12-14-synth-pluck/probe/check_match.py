"""How well the stand-ins match their real clips: measure.py's fundamental amplitude and
overtone on every stand-in, and the labeller (`label_clip`, on its own: no decay cue) for
level, snr, onset and whether it finds exactly the one note.
Usage: check_match.py <manifest name> [...]  -> OUT/match_<name>.json + summary"""

from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402
import numpy as np  # noqa: E402
from measure import fund, overtone  # noqa: E402

from whistle_house.data.pluck_labels import label_clip  # noqa: E402


def job(e):
    x = np.load(e["audio"]).astype(np.float64)
    C = common.clips()
    nt = C[e["id"]]["note"]
    a0, floor, _ = fund(x, nt["onset"], nt["hz"], nt["rate"])
    o = overtone(x, nt["onset"], nt["hz"], a0, nt["rate"])
    lab = label_clip(x.astype(np.float32), common.SR)
    near = [t for t in lab.notes + lab.unsure + lab.rest if common.cents(t.hz, nt["hz"]) < 50 and abs(t.onset - nt["onset"]) < 0.15]
    r = {"key": e["key"], "id": e["id"], "a0": a0, "floor": floor, "ov": o, "n_notes": len(lab.notes), "n_unsure": len(lab.unsure)}
    if near:
        t = near[0]
        r.update(lab_level=t.level, lab_snr=t.snr, lab_onset=t.onset, lab_rate=t.rate, lab_role="note" if t in lab.notes else ("unsure" if t in lab.unsure else "rest:" + t.why))
    return r


def main():
    M = json.loads((common.OUT / "meas.json").read_text())
    C = common.clips()
    for name in [a for a in sys.argv[1:] if not a.startswith("--")]:
        entries = json.loads((common.OUT / f"{name}.json").read_text())
        f = common.OUT / f"match_{name}.json"
        if f.exists() and "--redo" not in sys.argv:
            rs = json.loads(f.read_text())
        else:
            with Pool(8) as p:
                rs = p.map(job, entries, chunksize=4)
            f.write_text(json.dumps(rs, indent=1))
        da0 = np.array([r["a0"] - M[r["id"]]["f0_a0_db"] for r in rs])
        has = [r for r in rs if "lab_level" in r]
        dl = np.array([r["lab_level"] - C[r["id"]]["note"]["level"] for r in has])
        ds = np.array([r["lab_snr"] - C[r["id"]]["note"]["snr"] for r in has])
        do = np.array([1000 * (r["lab_onset"] - C[r["id"]]["note"]["onset"]) for r in has])
        dr = np.array([r["lab_rate"] / C[r["id"]]["note"]["rate"] for r in has])
        single = sum(r["n_notes"] == 1 and r["n_unsure"] == 0 and r.get("lab_role") == "note" for r in rs)
        pct = lambda a: "median %+.2f, 5-95%% %+.1f..%+.1f" % (np.median(a), *np.percentile(a, [5, 95]))
        print(f"== {name}: n={len(rs)}")
        print("  A0 (own measure) stand-in - real:", pct(da0))
        print(f"  labeller finds the note: {len(has)}; as the one certain note, no unsure: {single}")
        print("  labeller level diff dB:", pct(dl))
        print("  labeller snr diff dB:", pct(ds))
        print("  labeller onset diff ms:", pct(do))
        print("  labeller rate ratio:", pct(dr))
        roles = {}
        for r in rs:
            roles[r.get("lab_role", "not seen")] = roles.get(r.get("lab_role", "not seen"), 0) + 1
        print("  role:", roles)
        ok = lambda o: bool(o) and bool(o.get("measurable"))
        ovs = [(r, r["ov"], M[r["id"]]["ov"]) for r in rs if ok(r["ov"]) and ok(M[r["id"]]["ov"])]
        if ovs:
            print("  overtone rel dB stand-in - real:", pct(np.array([a["rel_db"] - b["rel_db"] for _, a, b in ovs])),
                  " rate ratio:", pct(np.array([a["rate"] / b["rate"] for _, a, b in ovs])), " n", len(ovs))
            for g in ("C4", "D4", "E4"):
                sel = [(a, b) for r, a, b in ovs if C[r["id"]]["group"] == g]
                if sel:
                    print(f"    {g}: overtone rel dB stand-in {np.median([a['rel_db'] for a, _ in sel]):+.1f} real {np.median([b['rel_db'] for _, b in sel]):+.1f}; "
                          f"rate stand-in {np.median([a['rate'] for a, _ in sel]):.0f} real {np.median([b['rate'] for _, b in sel]):.0f}; "
                          f"|diff| rel dB median {np.median([abs(a['rel_db'] - b['rel_db']) for a, b in sel]):.1f}")


if __name__ == "__main__":
    main()
