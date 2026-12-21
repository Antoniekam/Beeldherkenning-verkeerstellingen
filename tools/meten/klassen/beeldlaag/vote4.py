"""vote4.py: uitkomst op blinde sporen (vote3.json): één uitsnede tegenover stemmen over de scherpste 4 erbij, voor 1.4.0 (alleen beeldlaag) en 1.5.0 (beide modellen)."""
import sys, json, numpy as np
sys.path.insert(0, '/home/user/work/t'); import ft3; cat = ft3.cat; T = ft3.T
from verkeerstelling.classifier import PRIOR, K
D = json.load(open('/home/user/work/vote3.json')); fix = json.load(open('/home/user/work/fix_labels.json'))
def prior(cls):
    p = np.full(K, 0.02, np.float32)
    for c, w in PRIOR.get(int(cls), {}).items(): p[cat.FINE.index(c)] += w
    return p
for labels in ('oud', 'nieuw'):
    rows = []
    for d in D:
        y = d['y']
        if labels == 'nieuw' and d['path'] in fix:
            if fix[d['path']] is None: continue
            y = cat.FINE.index(fix[d['path']])
        rows.append((d, y))
    y = np.array([r[1] for r in rows]); print(f'--- labels {labels}: {len(rows)} sporen')
    for naam, w in (('1.4.0', 0.0), ('1.5.0', 0.4)):
        for stem, n in (('1 uitsnede', 1), ('stemmen over 5', 5)):
            P = []
            for d, _ in rows:
                A, B = np.array(d['A'][:n]), np.array(d['B'][:n]); F = (A + 1e-6) ** (1 - w) * (B + 1e-6) ** w; F /= F.sum(1, keepdims=True); p = F.mean(0) * prior(d['cls']); P.append(p / p.sum())
            P = np.array(P); r = T.rapport(f'{naam} {stem}', y, P.argmax(1), P.max(1)); print(r[0]); print('   ' + r[-1])
            if naam == '1.5.0' and stem != '1 uitsnede': print('\n'.join(r[1:-1]))
