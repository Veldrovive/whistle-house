"""Table of the decoder fix through the real detector (run_dec.py caches): onset_wait 4 vs 25;
check that wait 4 reproduces the diagnosis caches event for event, torch == onnx at 25, and list
the events 25 adds / removes on the old clips. Usage: table_dec.py"""
import json, math, sys
from collections import Counter
from pathlib import Path
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import score
def evkey(d, rid):
    return sorted((e["kind"], round(e["start"], 4), round(e["hz"], 2)) for e in json.loads((d / f"{rid}.json").read_text()))
C, N = HERE / "cache", HERE / "cache_neg"
for v in ("none", "dep7", "dep7-warm", "new1"):
    same = all(evkey(C / f"dec-{v}-w4", r) == evkey(C / v, r) for r in score.GT)
    print(f"wait 4 == diagnosis run, {v}: {same}")
negs = [p.stem for p in (N / "dep7").glob("*.npz")]
print("wait 4 == diagnosis run, negatives dep7:", all(evkey(N / "dec-dep7-w4", r) == evkey(N / "dep7", r) for r in negs))
print("torch == onnx at 25:", all(evkey(C / "dec-dep7-torch-w25", r) == evkey(C / "dec-dep7-w25", r) for r in score.GT))
for w in (4, 25):
    res = {v: score.score(f"dec-{v}-w{w}") for v in ("none", "dep7", "dep7-warm", "new1")}
    def lowc(s):
        n = [x for c in s.values() if c["group"] == "new" for x in c["notes"] if abs(1200 * math.log2(x["hz"] / 265.7)) < 60]
        return f"{sum(x['found'] for x in n)}/{len(n)}"
    d = res["dep7"]
    single = [x for c in d.values() if c["group"] == "old-single" for x in c["notes"]]
    oldlow = [x for c in d.values() if c["group"] != "new" for x in c["notes"] if abs(1200 * math.log2(x["hz"] / 265.7)) < 60]
    cl = Counter((c["group"] == "new", e["cls"]) for c in d.values() for e in c["events"] if e["kind"] == "pluck" and e["cls"] != "found")
    wh = sum(e["kind"] != "pluck" for c in d.values() for e in c["events"])
    neg = sum(e["kind"] == "pluck" for r in negs for e in json.loads((N / f"dec-dep7-w{w}" / f"{r}.json").read_text()))
    print(f"\nonset_wait {w}: new low C none/dep7/warm/new1 {lowc(res['none'])} / {lowc(res['dep7'])} / {lowc(res['dep7-warm'])} / {lowc(res['new1'])}; "
          f"deployed gate: old single {sum(x['found'] for x in single)}/{len(single)}, old low C {sum(x['found'] for x in oldlow)}/{len(oldlow)}, "
          f"x6.5 new/old {cl[(True,'x6.5')]}/{cl[(False,'x6.5')]}, harmonic old {sum(v for (n,k),v in cl.items() if not n and k.startswith('h'))}, "
          f"other false new/old {sum(v for (n,k),v in cl.items() if n and k not in ('x6.5',) and not k.startswith('h'))}/{sum(v for (n,k),v in cl.items() if not n and k not in ('x6.5',) and not k.startswith('h'))}, "
          f"whistle/hum {wh}, pluck events on negatives {neg}")
    for v in ("none", "new1"):
        dv = res[v]; cv = Counter((c['group']=='new', e['cls']) for c in dv.values() for e in c['events'] if e['kind']=='pluck' and e['cls']!='found')
        print(f"   {v}: x6.5 new/old {cv[(True,'x6.5')]}/{cv[(False,'x6.5')]}, other old {sum(x for (n,k),x in cv.items() if not n and k!='x6.5' and not k.startswith('h'))}")
print("\nold clips, deployed gate: events 25 adds (+) or removes (-) against 4")
a, b = json.loads((HERE / "score_dec-dep7-w4.json").read_text()), json.loads((HERE / "score_dec-dep7-w25.json").read_text())
for rid in score.GT:
    if score.GT[rid]["new"]:
        continue
    ka = {(e["kind"], round(e["start"], 3), round(e["hz"])): e["cls"] for e in a[rid]["events"]}
    kb = {(e["kind"], round(e["start"], 3), round(e["hz"])): e["cls"] for e in b[rid]["events"]}
    for k in sorted(set(ka) ^ set(kb), key=lambda k: k[1]):
        print(f"  {'+' if k in kb else '-'} {rid} ({a[rid]['group']}) {k[0]} start {k[1]:.3f} s {k[2]} Hz: {kb.get(k) or ka.get(k)}")
