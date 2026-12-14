"""Does the labeller label a synthetic note as the one note it is? `label_clip` on synthetic
`tine` notes (synth.py, raw, v1 or v2) at the real notes' pitches and levels over the
matched room (run.py's synth_job recipe). The same real notes and the same seeds for both
versions. Counts: exactly one certain note, within 50 cents of the drawn pitch, and no
unsure tone; and the onset error of the labeller's tone nearest the pitch.
Usage: labelcheck.py n version [workers]"""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from feat import Env, bw_note  # noqa: E402
from run import OUT, SR, band_powers, match_room, room  # noqa: E402
from synth import draw_note  # noqa: E402

REPO = HERE.parents[3]


def job(args):
    from whistle_house.audio.io import load_audio
    from whistle_house.data.pluck_labels import label_clip

    k, row, L100, version = args
    x, _ = load_audio(REPO / f"data/recordings/{row['id']}.wav", SR)
    pre = x[max(int(0.03 * SR), int((row["onset"] - 0.42) * SR)) : int((row["onset"] - 0.04) * SR)]
    target = band_powers(pre) / len(pre)
    rng = np.random.default_rng(900000 + k)
    s, info = draw_note(rng, row["hz"], "tine", False, version=version)
    E = Env(s, 1.0, row["hz"], bw_note(row["hz"]))
    s = s * 10 ** ((L100 - E.at(0.1)) / 20)
    r = room()
    j = int(rng.integers(0, len(r) - len(s)))
    mix = s + match_room(r[j : j + len(s)].astype(np.float64), target * len(s))
    lab = label_clip(mix.astype(np.float32), SR)
    cents = lambda t: abs(1200 * np.log2(t.hz / row["hz"]))  # noqa: E731
    one = len(lab.notes) == 1 and cents(lab.notes[0]) < 50 and not lab.unsure
    near = [t for t in lab.notes + lab.unsure + lab.rest if cents(t) < 50]
    err = min(near, key=lambda t: abs(t.onset - 1.0)).onset - 1.0 if near else None
    return {"k": k, "id": row["id"], "hz": row["hz"], "one": one, "n_notes": len(lab.notes),
            "n_unsure": len(lab.unsure), "found": bool(near), "err_ms": None if err is None else err * 1000,
            "note_is_right": bool(lab.notes) and cents(lab.notes[0]) < 50,
            "whys": [t.why for t in near][:3], "others": [(round(t.hz), t.why) for t in lab.notes + lab.unsure if cents(t) >= 50]}


if __name__ == "__main__":
    n, version = int(sys.argv[1]), sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    rows = json.loads((OUT / "real_clips.json").read_text())
    feats = {r["id"]: r["features"]["f0_L100"] for r in json.loads((OUT / "features.json").read_text())
             if r["src"] == "real"}
    pick = np.random.default_rng(7)
    jobs = []
    for k in range(n):
        row = rows[int(pick.integers(len(rows)))]
        jobs.append((k, row, feats[row["id"]], version))
    with Pool(workers) as p:
        res = p.map(job, jobs)
    (OUT / f"labelcheck_{version}.json").write_text(json.dumps(res, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    e = np.array([r["err_ms"] for r in res if r["err_ms"] is not None])
    one = sum(r["one"] for r in res)
    print(f"{version}: {one}/{n} exactly one certain note at the pitch, no unsure; "
          f"found at all {sum(r['found'] for r in res)}/{n}; onset error ms median {np.median(e):.1f}, "
          f"5-95% {np.percentile(e, 5):.1f}..{np.percentile(e, 95):.1f}, |e|<10ms {np.mean(abs(e) < 10):.2f}")
