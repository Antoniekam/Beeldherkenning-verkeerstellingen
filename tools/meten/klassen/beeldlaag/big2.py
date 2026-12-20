"""dino2.py: lineaire laag op vector van CLIP ViT-L/14, zelfde verdeling en weging als ft3; vergelijk met START-regels in fttrain6.log (CLIP lineair)."""
import sys, json, numpy as np
sys.path.insert(0, '/home/user/work/t'); import ft3; R = ft3.R; T = ft3.T
from sklearn.linear_model import LogisticRegression
it = ft3.items(); assert [r['path'] for r in it] == json.load(open('big_paths.json'))
E = np.load('big.npy'); E = E / np.linalg.norm(E, axis=1, keepdims=True)
y = np.array([r['y'] for r in it])
ctl = np.array([r['src'] == 'oud' and r['frag'] in T.CONTROLE for r in it]); bl = np.array([r['src'] == 'nieuw' and R.blind(r['cam']) for r in it])
PR = T.prior([json.loads(r['votes']) if r['src'] == 'oud' else {str(r['cls']): 1.0} for r in it], np.array([r['src'] == 'oud' and r['cam'] in T.SNELWEG for r in it]))
tr = ~ctl & ~bl
for C in (3, 10, 30, 100):
    m = LogisticRegression(C=C, max_iter=3000, class_weight=None).fit(E[tr], y[tr])
    for naam, mk in (('controle', ctl), ('blind', bl)):
        P = np.zeros((mk.sum(), PR.shape[1])); P[:, m.classes_] = m.predict_proba(E[mk]); P = P * PR[mk]; P /= P.sum(1, keepdims=True)
        ls = T.rapport(f'C={C} {naam}', y[mk], P.argmax(1), P.max(1)); print('\n'.join(ls if C == 30 and naam == 'blind' else ls[:1]), flush=True)
