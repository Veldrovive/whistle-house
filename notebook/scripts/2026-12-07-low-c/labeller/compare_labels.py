"""Compare Pi cache vs local label_clip, and label_recordings with/without the 18 new clips."""
import json
from pathlib import Path
L = Path(__file__).parent
r = json.loads((L/'results.json').read_text())
pi = json.loads((L/'pi-cache-original.json').read_text())
NEW = "f97255b72bf5 646a0ba28e09 8079580b68b3 9791cec2bf6e 23aa03e6a520 002d4849bd32 bf43042cd7bf 296baf75d25b 664e04a6f27e 78f89acd3706 1e85cf5531dd 6432d3954e5d cfd5cf440b9d 21d0d817f368 dbb0828bb264 e62a1e79c874 2040fa9ef018 b0568d754325".split()
def sig(d):
    return {k: sorted((round(t['onset'],2), round(t['hz'])) for t in d[k]) for k in ('notes','unsure','rest')}
diff = [i for i in r['b'] if sig(r['b'][i]) != sig(pi[i])]
print('label_clip vs Pi cache, clips that differ:', diff)
for i in diff:
    print(i, sig(r['b'][i]), sig(pi[i]))
for (c, a), name in ((r['decay_old']['kalimba'], 'old58'), (r['decay_all']['kalimba'], 'all76')):
    print(name, f'c={c:.5f} a={a:.3f}', ' '.join(f'{hz}:{c*hz**a:.1f}' for hz in (265.6, 446.5, 671.3, 1005.8, 1346.3)))
ch = 0
for i in r['c_old']:
    a, b = r['c_old'][i], r['c_all'][i]
    if sig(a) != sig(b):
        ch += 1
        print('CHANGED', i)
        for k in ('notes','unsure'):
            print('   old58', k, [(t['onset'], t['hz'], t['rate'], t['rel']) for t in a[k]])
            print('   all76', k, [(t['onset'], t['hz'], t['rate'], t['rel']) for t in b[k]])
print('old clips whose labels change when the 18 are added:', ch)
def counts(res, ids):
    return sum(len(res[i]['notes']) for i in ids), sum(len(res[i]['unsure']) for i in ids)
old = list(r['c_old'])
print('old58 notes/unsure with old fit', counts(r['c_old'], old), 'with new fit', counts(r['c_all'], old))
for i in NEW:
    print(i, 'b notes', [(t['hz'], t['snr']) for t in r['b'][i]['notes']], 'c notes', [(t['hz']) for t in r['c_all'][i]['notes']], 'c unsure', [t['hz'] for t in r['c_all'][i]['unsure']])
