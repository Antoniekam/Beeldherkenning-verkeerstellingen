"""dino3.py: combineert de beeldlaag (1.4.0) met een lineaire laag op DINOv2; meet op controle en blind."""
import sys, json, numpy as np, cv2
sys.path.insert(0, '/home/user/work/t'); import ft3; R = ft3.R; T = ft3.T
from sklearn.linear_model import LogisticRegression
from verkeerstelling.classifier import Classifier
it = ft3.items(); E = np.load('dino.npy'); E = E / np.linalg.norm(E, axis=1, keepdims=True)
y = np.array([r['y'] for r in it])
ctl = np.array([r['src'] == 'oud' and r['frag'] in T.CONTROLE for r in it]); bl = np.array([r['src'] == 'nieuw' and R.blind(r['cam']) for r in it])
PR = T.prior([json.loads(r['votes']) if r['src'] == 'oud' else {str(r['cls']): 1.0} for r in it], np.array([r['src'] == 'oud' and r['cam'] in T.SNELWEG for r in it]))
tr = ~ctl & ~bl; m = LogisticRegression(C=30, max_iter=3000).fit(E[tr], y[tr])
clf = Classifier('/home/user/work/onnx_v4/clip_vision.onnx'); K = PR.shape[1]
for naam, mk in (('controle', ctl), ('blind', bl)):
    sel = [r for r, k in zip(it, mk) if k]; F = []
    for i in range(0, len(sel), 16): F.append(clf.embed([cv2.imread(r['path']) for r in sel[i:i + 16]], with_classes=True)[1])
    F = np.concatenate(F); D = np.zeros((mk.sum(), K)); D[:, m.classes_] = m.predict_proba(E[mk])
    np.savez(f'dino3_{naam}.npz', F=F, D=D, y=y[mk], PR=PR[mk])
    for w in (0, 0.3, 0.5, 0.7):
        for mode in ('som', 'product'):
            P = ((1 - w) * F + w * D) if mode == 'som' else (F ** (1 - w) * (D + 1e-4) ** w); P = P * PR[mk]; P /= P.sum(1, keepdims=True)
            ls = T.rapport(f'{naam} w={w} {mode}', y[mk], P.argmax(1), P.max(1)); print(ls[0], ls[-1], flush=True)
