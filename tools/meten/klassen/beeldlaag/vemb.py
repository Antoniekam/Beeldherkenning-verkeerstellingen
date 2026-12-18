"""vemb.py: beeldvector van de gelabelde uitsnede en van elke spooruitsnede (vote/*/*/emb.npz), om te controleren of het spoor
hetzelfde voertuig volgt (gelijkenis met de gelabelde uitsnede)."""
import sys, os, json, glob, numpy as np, cv2
from verkeerstelling.classifier import Classifier
W = '/home/user/work'; clf = Classifier(W + '/onnx_ci/clip_vision.onnx'); n = 0
for f in sorted(glob.glob(W + '/vote/*/*/info.json')):
    d = os.path.dirname(f)
    if os.path.exists(d + '/emb.npz'): continue
    info = json.load(open(f)); clip, key = d.split('/')[-2:]
    ps = [f'{W}/mined/{clip}/crops/{key}.jpg'] + [d + '/' + c['f'] for c in info['crops']]
    E = clf.embed([cv2.imread(p) for p in ps]); np.savez(d + '/emb.npz', E=E.astype(np.float16), cos=(E[1:] @ E[0]).astype(np.float32)); n += 1
    if n % 200 == 0: print(n, flush=True)
print('klaar', n, flush=True)
