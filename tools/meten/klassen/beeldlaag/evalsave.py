"""evalsave.py MODEL.onnx UIT.npz : kansen per blinde uitsnede bewaren (echte Classifier), voor meting op nagelopen labels."""
import sys, json, numpy as np, cv2
sys.path.insert(0, '/home/user/work/t'); import ft3; R = ft3.R; T = ft3.T; cat = ft3.cat
from verkeerstelling.classifier import Classifier
clf = Classifier(sys.argv[1])
sel = [r for r in ft3.items() if r['src'] == 'nieuw' and R.blind(r['cam'])]
E, F = [], []
for i in range(0, len(sel), 16):
    e, f = clf.embed([cv2.imread(r['path']) for r in sel[i:i + 16]], with_classes=True); E.append(e); F.append(f)
E = np.concatenate(E); F = np.concatenate(F)
_, P = clf.classify(E, [{str(r['cls']): 1.0} for r in sel], None, (), fine=F)
np.savez(sys.argv[2], P=P, y=np.array([r['y'] for r in sel]), path=np.array([r['path'] for r in sel]))
print(len(sel), (P.argmax(1) == np.array([r['y'] for r in sel])).sum())
