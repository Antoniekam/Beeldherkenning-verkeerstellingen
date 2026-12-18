"""evalonnx.py MODEL.onnx : meet met de echte Classifier (zoals de tool) op controlestukken en blinde camera's."""
import sys, json, numpy as np, cv2
sys.path.insert(0, '/home/user/work/t'); import ft3; R = ft3.R; T = ft3.T; cat = ft3.cat
from verkeerstelling.classifier import Classifier
clf = Classifier(sys.argv[1]); print('beeldlaag:', clf.has_fine, flush=True)
it = ft3.items()
for naam, sel in (('controlestukken', [r for r in it if r['src'] == 'oud' and r['frag'] in T.CONTROLE]), ('blinde camera\'s', [r for r in it if r['src'] == 'nieuw' and R.blind(r['cam'])])):
    E, F = [], []
    for i in range(0, len(sel), 16):
        e, f = clf.embed([cv2.imread(r['path']) for r in sel[i:i + 16]], with_classes=True); E.append(e); F.append(f)
    E = np.concatenate(E); F = np.concatenate(F) if clf.has_fine else None
    votes = [json.loads(r['votes']) if r['src'] == 'oud' else {str(r['cls']): 1.0} for r in sel]
    excl = [r['src'] == 'oud' and r['cam'] in T.SNELWEG for r in sel]; y = np.array([r['y'] for r in sel])
    for titel, fine in (('klassenlaag', None), ('beeldlaag', F)):
        if titel == 'beeldlaag' and F is None: continue
        P = np.zeros((len(sel), len(cat.FINE)), np.float32)
        for ex in (False, True):
            m = np.array(excl) == ex
            if m.any():
                _, p = clf.classify(E[m], [v for v, k in zip(votes, m) if k], None, (cat.FIETS, cat.BAKFIETS, cat.BROMFIETS, cat.VOETGANGER) if ex else (), fine=None if fine is None else fine[m]); P[m] = p
        for l in T.rapport(f'{naam}, {titel}', y, P.argmax(1), P.max(1)): print(l, flush=True)
