"""Is the labeller's onset (used for the real notes) biased against the true onset (used for
the synthetic ones)? label_clip on synthetic `tine` notes (synth.py, raw) at the real notes'
pitches and levels over the matched room (run.py's synth_job recipe), onset error printed.
Usage: onsetcheck.py [n]"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from feat import Env, bw_note, note_features  # noqa: E402
from run import OUT, SR, band_powers, match_room, room  # noqa: E402
from synth import draw_note  # noqa: E402
from whistle_house.audio.io import load_audio  # noqa: E402
from whistle_house.data.pluck_labels import label_clip  # noqa: E402

REPO = HERE.parents[3]
n = int(sys.argv[1]) if len(sys.argv) > 1 else 60
rows = json.loads((OUT / "real_clips.json").read_text())
rng = np.random.default_rng(7)
errs, found = [], 0
for j in range(n):
    row = rows[int(rng.integers(len(rows)))]
    x, _ = load_audio(REPO / f"data/recordings/{row['id']}.wav", SR)
    L100 = note_features(x, row["onset"], row["hz"])["f0_L100"]
    pre = x[max(int(0.03 * SR), int((row["onset"] - 0.42) * SR)) : int((row["onset"] - 0.04) * SR)]
    target = band_powers(pre) / len(pre)
    s, info = draw_note(rng, row["hz"], "tine", False)
    E = Env(s, 1.0, row["hz"], bw_note(row["hz"]))
    s = s * 10 ** ((L100 - E.at(0.1)) / 20)
    r = room()
    k = int(rng.integers(0, len(r) - len(s)))
    mix = s + match_room(r[k : k + len(s)].astype(np.float64), target * len(s))
    lab = label_clip(mix.astype(np.float32), SR)
    near = [t for t in lab.notes + lab.unsure + lab.rest if abs(1200 * np.log2(t.hz / row["hz"])) < 50]
    if near:
        found += 1
        errs.append(min(near, key=lambda t: abs(t.onset - 1.0)).onset - 1.0)
e = np.array(errs) * 1000
print(f"{found}/{n} found; onset error ms: median {np.median(e):.1f}, "
      f"5-95% {np.percentile(e, 5):.1f} .. {np.percentile(e, 95):.1f}, |e|<6ms {np.mean(abs(e) < 6):.2f}")
