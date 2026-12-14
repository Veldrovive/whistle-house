"""Compare the note_snr sweep against the default (both through label_recordings, decay cue applied)."""
import json
from pathlib import Path
L = Path(__file__).parent
r = json.loads((L/'results.json').read_text()); base = r['c_all']
sw = json.loads((L/'sweep_30_28_25.json').read_text())
NEW = set("f97255b72bf5 646a0ba28e09 8079580b68b3 9791cec2bf6e 23aa03e6a520 002d4849bd32 bf43042cd7bf 296baf75d25b 664e04a6f27e 78f89acd3706 1e85cf5531dd 6432d3954e5d cfd5cf440b9d 21d0d817f368 dbb0828bb264 e62a1e79c874 2040fa9ef018 b0568d754325".split())
meta = {}
D = Path('/private/tmp/claude-501/-Users-aidan-projects-2026-fall-whistle-house/2b5951ab-bee9-4152-9c6c-9026a83d85e7/scratchpad/dirk-data/recordings')
for i in base: meta[i] = json.loads((D/f'{i}.json').read_text())
MEL = {'871d5be62caf', '53a190c64706', 'ac244e8baa63'}
def kind(i):
    if i in NEW: return 'new'
    if i in MEL: return 'multi'
    return 'chord' if meta[i].get('notes') == 'chord' else 'single'
def summary(cl):
    s = {'single_1': 0, 'single_n': 0, 'chord_2': 0, 'new_1': 0, 'notes': 0, 'unsure': 0}
    for i, c in cl.items():
        k = kind(i); n = len(c['notes'])
        s['notes'] += n; s['unsure'] += len(c['unsure'])
        if k == 'single': s['single_1'] += n == 1; s['single_n'] += 1
        if k == 'chord': s['chord_2'] += n == 2
        if k == 'new': s['new_1'] += n == 1
    return s
sig = lambda c, k: sorted((round(t['onset'], 2), round(t['hz'])) for t in c[k])
print('default', r['decay_all'], summary(base))
for v, d in sw.items():
    print(f'note_snr {v}', d['decay'], d['n'], summary(d['clips']))
    for i in base:
        a, b = base[i], d['clips'][i]
        if sig(a, 'notes') != sig(b, 'notes') or sig(a, 'unsure') != sig(b, 'unsure'):
            print(f'   {kind(i):6s} {i} notes {sig(a,"notes")} -> {sig(b,"notes")}  unsure {sig(a,"unsure")} -> {sig(b,"unsure")}')
