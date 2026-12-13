"""Traint het model 'zijn twee sporen één voertuig?' (verkeerstelling/zelfde.py) op de handtellingen.

    python train_zelfde.py     toetst per camera die niet in de training zat en schrijft het eindmodel
                               (vraagt scikit-learn; de app zelf heeft dat niet nodig)
Positief: een dubbeltelling met het spoor waar hij het dichtst tegenaan ligt. Negatief: twee tellingen die elk
bij een eigen voertuig uit de handtelling horen.
"""
import json, sys, collections, tempfile, os, numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from common import *; from runcount import count; from evalgt import evaluate; from gtbuild import to_rows
from verkeerstelling import zelfde
# Trainingsfragmenten. De controlestukken c10b, dccb en d26b (zelfde camera's, later tijdvak) blijven erbuiten.
DAY = ['s61', 's27d', 's6mm', 's28', 's76', 'h61', 'h27', 'h28', 'h6mm', 'c10a', 'dcca', 'd26a', 'f01a']
HOLD = ['c10b', 'dccb', 'd26b']
cam = lambda f: f[1:].rstrip('d') if f[0] in 'sh' else f[:3]        # fragment -> camera
STR = lambda f: (1, 2) if f.startswith('c10') else (1, 2, 3)          # paren verzamelen bij deze analyse-instellingen
dflt = lambda f: 1                                                    # meten met de standaard van de app: elk beeld

def pairs(frag, st):
    log = []; ev = count(frag, stride=st, counter_kw=dict(pair_model=None, pair_log=log)); rows = to_rows(frag, ev)
    for i, r in enumerate(rows): r['i'] = i
    res, det = evaluate(frag, ev, rows=rows); bad = {ev[r['i']].id for k in ('dubbel', 'vals') for r in det[k]}; ids = {e.id for e in ev}
    return [dict(f, frag=frag, st=st, a=a, b=b, ba=a in bad, bb=b in bad) for a, b, f in log if a in ids and b in ids]

def dataset():
    P = [p for f in DAY for st in STR(f) for p in pairs(f, st)]
    best = {}
    for k, p in enumerate(P):
        if p['ba'] != p['bb']:
            key = (p['frag'], p['st'], p['a'] if p['ba'] else p['b']); q = p['touch'] + p['insmax'] - p['lat']
            if key not in best or q > best[key][0]: best[key] = (q, k)
    pos = {v[1] for v in best.values()}
    keep = [k for k, p in enumerate(P) if k in pos or not (p['ba'] or p['bb'])]
    X = np.nan_to_num(np.array([[float(P[k][f]) for f in zelfde.FEATURES] for k in keep]), posinf=99, neginf=-99)
    return X, np.array([k in pos for k in keep]), np.array([cam(P[k]['frag']) for k in keep])

def fit(X, y, seed=0):
    return GradientBoostingClassifier(n_estimators=200, max_depth=3, subsample=0.8, random_state=seed).fit(X, y, sample_weight=np.where(y, 5.0, 1.0))

def export(m, path):
    trees = []
    for est in m.estimators_[:, 0]:
        t = est.tree_; trees.append(dict(feature=[int(v) for v in t.feature], threshold=[float(v) for v in t.threshold], left=[int(v) for v in t.children_left], right=[int(v) for v in t.children_right], value=[float(v) for v in t.value[:, 0, 0]]))
    x0 = np.zeros((1, len(zelfde.FEATURES))); rate = float(m.learning_rate)
    offset = float(m.decision_function(x0)[0] - rate * sum(est.predict(x0)[0] for est in m.estimators_[:, 0]))
    json.dump(dict(features=zelfde.FEATURES, offset=offset, rate=rate, trees=trees), open(path, 'w'))

def measure(model_for, frags=DAY, strides=None):
    tot = collections.Counter(); per = {}
    for f in frags:
        ev = count(f, stride=(strides or {}).get(f, dflt(f)), counter_kw=dict(pair_model=model_for(f)))
        res, det = evaluate(f, ev); c = {k: len(v) for k, v in det.items()}; tot.update(c); per[f] = c
    return tot, per

if __name__ == '__main__':
    X, y, C = dataset(); print(len(y), 'paren', int(y.sum()), 'positief', {c: int(y[C == c].sum()) for c in sorted(set(C))}, flush=True)
    print('zonder model', dict(measure(lambda f: None)[0]), flush=True)
    tmp = tempfile.mkdtemp(); M = {}
    for c in sorted({cam(f) for f in DAY}):
        export(fit(X[C != c], y[C != c]), f'{tmp}/{c}.json'); M[c] = zelfde.SameVehicleModel(f'{tmp}/{c}.json')
    tot, per = measure(lambda f: M[cam(f)]); print('per camera buiten de training', dict(tot), flush=True)
    out = sys.argv[1] if len(sys.argv) > 1 else str(zelfde.MODEL_FILE)
    m = fit(X, y); export(m, out); full = zelfde.SameVehicleModel(out)
    assert abs(full.probability(dict(zip(zelfde.FEATURES, X[0]))) - m.predict_proba(X[:1])[0, 1]) < 1e-6
    print('eindmodel (alle camera\'s in de training)', dict(measure(lambda f: full)[0]), os.path.getsize(out) // 1024, 'kB')
    print('controlestukken (niet in de training)', dict(measure(lambda f: full, frags=HOLD)[0]), flush=True)
