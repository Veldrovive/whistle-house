"""Model maps at the fundamental and the ~6.5x overtone of every GT pluck (low C by default).

For each pluck: presence (whistle / hum / pluck / speech) max over [t, t+0.5 s]; pluck pitch
map at the fundamental (max over the 2 bins around it, and whether it is a local peak over
note_threshold); pluck onset map max around the fundamental in [t-0.05, t+0.2]; the same at
the overtone; gated / raw dB at those bins.
Usage: maps.py <variant> [all]   (default: only plucks within 60 cents of low C)"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from score import GT, LOW_C, cents, gt_notes  # noqa: E402

variant = sys.argv[1]
allp = len(sys.argv) > 2
meta = json.loads((HERE / "cache" / variant / "_meta.json").read_text())
F = np.array(meta["freqs"])
CL = {k: i for i, k in enumerate(meta["classes"])}
ON = meta["onset_channels"]
sc = json.loads((HERE / f"score_{variant}.json").read_text())


def bins_near(hz, width=1):
    """indices of the two log bins that straddle hz (plus `width-1` either side)"""
    k = np.searchsorted(F, hz)
    return np.arange(max(k - width, 0), min(k + width, len(F)))


def local_peak_value(frame, idx):
    """largest local maximum of `frame` within idx (0 if none)"""
    best = 0.0
    for i in idx:
        if 0 < i < len(frame) - 1 and frame[i] > frame[i - 1] and frame[i] >= frame[i + 1]:
            best = max(best, float(frame[i]))
    return best


rows = []
for rid, clip in GT.items():
    notes, tones = gt_notes(clip)
    z = np.load(HERE / "cache" / variant / f"{rid}.npz")
    t, mt = z["times"], z["map_t"]
    pres, sal = z["pres"], z["sal"]
    for n in notes:
        if not allp and cents(n["hz"], LOW_C) > 60:
            continue
        f0 = n["hz"]
        ov = [x for x in tones if x["t"] == n["t"] and x.get("of") == f0 and x["role"] == "overtone"]
        fo = ov[0]["hz"] if ov else 6.53 * f0
        w = (mt >= n["t"] - 0.02) & (mt <= n["t"] + 0.5)
        wo = (mt >= n["t"] - 0.05) & (mt <= n["t"] + 0.2)
        b0, bo = bins_near(f0), bins_near(fo)
        pitch = sal[:, CL["pluck"], :]
        onset = sal[:, ON["pluck"], :]
        p0 = pitch[w][:, b0].max()
        peak0 = max(local_peak_value(fr, b0) for fr in pitch[w])
        o0 = onset[wo][:, bins_near(f0, 2)].max()
        po = pitch[w][:, bo].max()
        oo = onset[wo][:, bins_near(fo, 2)].max()
        # frame where pitch at f0 is highest: is it split between the two bins?
        j = np.argmax(pitch[w][:, b0].max(1))
        fr = pitch[w][j]
        wf = (t >= n["t"]) & (t <= n["t"] + 0.3)
        ev = [e for e in sc[rid]["events"] if abs(e["start"] - n["t"]) < 0.15]
        rows.append(
            {
                "id": rid,
                "new": clip["new"],
                "t": n["t"],
                "hz": f0,
                "found": any(e["cls"] == "found" and cents(e["hz"], f0) < 60 for e in sc[rid]["events"]),
                "pres_pluck": round(float(pres[w][:, CL["pluck"]].max()), 2),
                "pres_hum": round(float(pres[w][:, CL["hum"]].max()), 2),
                "pres_whistle": round(float(pres[w][:, CL["whistle"]].max()), 2),
                "pres_speech": round(float(pres[w][:, 3].max()), 2),
                "pitch_f0": round(float(p0), 2),
                "peak_f0": round(peak0, 2),
                "split": [round(float(fr[b]), 2) for b in b0],
                "onset_f0": round(float(o0), 2),
                "pitch_ov": round(float(po), 2),
                "onset_ov": round(float(oo), 2),
                "raw_f0": round(float(z["raw"][wf][:, b0].max()), 1),
                "filt_f0": round(float(z["filt"][wf][:, b0].max()), 1),
                "raw_ov": round(float(z["raw"][wf][:, bo].max()), 1),
                "filt_ov": round(float(z["filt"][wf][:, bo].max()), 1),
                "events": [(e["kind"][0], round(e["hz"]), e["cls"]) for e in ev],
            }
        )
(HERE / f"maps_{variant}{'_all' if allp else ''}.json").write_text(json.dumps(rows, indent=1))
if not allp:
    print(f"== {variant}: plucks near low C")
    print("id           new found  presP presH presW presS | pitchF0 peakF0 split(b51,b52) onsetF0 | pitchOv onsetOv | rawF0 filtF0 rawOv filtOv | events")
    for r in rows:
        print(
            f"{r['id']} {'N' if r['new'] else 'o'} {'Y' if r['found'] else '-'}   {r['pres_pluck']:.2f} {r['pres_hum']:.2f} {r['pres_whistle']:.2f} {r['pres_speech']:.2f} |"
            f" {r['pitch_f0']:.2f}  {r['peak_f0']:.2f}  {r['split']}  {r['onset_f0']:.2f} | {r['pitch_ov']:.2f} {r['onset_ov']:.2f} |"
            f" {r['raw_f0']:6.1f} {r['filt_f0']:5.1f} {r['raw_ov']:6.1f} {r['filt_ov']:5.1f} | {r['events']}"
        )
