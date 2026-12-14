"""Per GT note: first frame the pluck onset map has a peak (>= 0.5) within 0.7 st of the note,
first frame a pitch candidate (presence >= 0.6, peak >= 0.5) is within 0.7 st of it, and the lag
between them in frames (the tracker keeps an onset for 4 frames). Also the max of the pluck
presence in the first 50 ms after the onset. Usage: lag.py <variant> [...]"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from replay import AXIS, ONS, P, load  # noqa: E402
from score import GT, LOW_C, cents, gt_notes  # noqa: E402

from whistle_house.stages.detectors.common import salience_candidates  # noqa: E402

out = {}
for variant in sys.argv[1:]:
    sc = json.loads((HERE / f"score_{variant}.json").read_text())
    rows = []
    for rid, clip in GT.items():
        z = load(variant, rid)
        mt = z["map_t"]
        for i, n in enumerate(gt_notes(clip)[0]):
            w = np.flatnonzero((mt >= n["t"] - 0.05) & (mt <= n["t"] + 0.4))
            t_on = t_c = None
            for j in w:
                s, p = z["sal"][j], z["pres"][j]
                if t_on is None and any(cents(h, n["hz"]) < 70 for h, _ in salience_candidates(s[ONS], AXIS, 0.5, 12)):
                    t_on = j
                if t_c is None and p[P] >= 0.6 and any(cents(h, n["hz"]) < 70 for h, _ in salience_candidates(s[P], AXIS, 0.5, 12)):
                    t_c = j
            found = sc[rid]["notes"][i]["found"]
            rows.append({"id": rid, "new": clip["new"], "lowc": bool(cents(n["hz"], LOW_C) < 60), "hz": n["hz"],
                         "found": bool(found), "lag": None if t_on is None or t_c is None else int(t_c - t_on),
                         "no_onset": t_on is None, "no_cand": t_c is None,
                         "pres50": float(z["pres"][t_on:t_on + 5, P].max()) if t_on is not None else None})
    out[variant] = rows
    print(f"== {variant}")
    for g, sel in (("new low C", lambda r: r["new"] and r["lowc"]), ("old low C", lambda r: not r["new"] and r["lowc"]),
                   ("old other notes", lambda r: not r["new"] and not r["lowc"])):
        rs = [r for r in rows if sel(r)]
        lags = [r["lag"] for r in rs if r["lag"] is not None]
        miss = [r for r in rs if not r["found"]]
        print(f"  {g:16s} n={len(rs):3d} missed {len(miss):2d}; lag onset->candidate (frames): "
              f"median {np.median(lags):.0f}, >4: {sum(l > 4 for l in lags)}, >=4: {sum(l >= 4 for l in lags)}; "
              f"no onset {sum(r['no_onset'] for r in rs)}, no candidate {sum(r['no_cand'] for r in rs)}")
        for r in miss:
            print(f"     missed {r['id']} {r['hz']:.0f} Hz lag {r['lag']} no_onset {r['no_onset']} no_cand {r['no_cand']} pres in 5 frames after onset {r['pres50']}")
        hist = np.bincount(np.clip(np.array(lags) + 2, 0, 20)) if lags else []
        print("     lag histogram (from -2):", list(hist))
(HERE / "lag.json").write_text(json.dumps(out, indent=1))
