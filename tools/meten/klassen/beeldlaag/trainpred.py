"""trainpred.py: kansen van beide modellen voor de gelabelde zware voertuigen van trainingscamera's (om twijfelachtige labels te vinden)."""
import sys, json, numpy as np, cv2
sys.path.insert(0, '/home/user/work/t'); import ft3; R = ft3.R; cat = ft3.cat; T = ft3.T
from verkeerstelling.classifier import Classifier, prepare
W = '/home/user/work'; H = [cat.FINE.index(c) for c in (cat.VRACHT, cat.OPLEGGER, cat.TREKKER, cat.VRACHT_AANHANGER)]
it = [r for r in ft3.items() if r['path'] and r['y'] in H and not (r['src'] == 'nieuw' and R.blind(r['cam'])) and not (r['src'] == 'oud' and r['frag'] in T.CONTROLE)]
print(len(it), flush=True); clf = Classifier(W + '/onnx_v4/clip_vision.onnx', groot=W + '/onnx_groot/clip_groot.onnx'); A, B = [], []
for i in range(0, len(it), 8):
    ims = [cv2.imread(r['path']) for r in it[i:i + 8]]
    _, a = clf.embed(ims, with_classes=True, groot=False); A.append(a); B.append(clf.groot.run(None, {'image': np.stack([prepare(x) for x in ims])})[0])
    if i % 400 == 0: print(i, flush=True)
np.savez(W + '/trainpred.npz', path=np.array([r['path'] for r in it]), y=np.array([r['y'] for r in it]), A=np.concatenate(A), B=np.concatenate(B)); print('klaar', flush=True)
