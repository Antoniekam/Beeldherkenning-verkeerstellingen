"""big3.py: lineaire laag op ViT-L/14-vector samen met beeldlaag v4 (pred_v4.npz) op de blinde camera's."""
import sys, json, numpy as np, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, '/home/user/work/t'); import ft3; R = ft3.R; T = ft3.T
from sklearn.linear_model import LogisticRegression
it = ft3.items(); E = np.load('big.npy'); E = E / np.linalg.norm(E, axis=1, keepdims=True); y = np.array([r['y'] for r in it])
ctl = np.array([r['src'] == 'oud' and r['frag'] in T.CONTROLE for r in it]); bl = np.array([r['src'] == 'nieuw' and R.blind(r['cam']) for r in it])
m = LogisticRegression(C=30, max_iter=3000).fit(E[~ctl & ~bl], y[~ctl & ~bl])
d = np.load('pred_v4.npz'); ix = {r['path']: i for i, r in enumerate(it)}; sel = [ix[p] for p in d['path'].astype(str)]
PL = np.zeros_like(d['P']); PL[:, m.classes_] = m.predict_proba(E[sel]); yy = d['y']
for w in (0, 0.3, 0.5, 0.7, 1):
    P = d['P'] ** (1 - w) * (PL + 1e-6) ** w; P /= P.sum(1, keepdims=True)
    print(f'gewicht groot model {w}:', '\n'.join(T.rapport('blind', yy, P.argmax(1), P.max(1)) if w == 0.5 else [T.rapport('blind', yy, P.argmax(1), P.max(1))[i] for i in (0, -1)]), flush=True)
