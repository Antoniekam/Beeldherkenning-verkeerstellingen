"""hard1.py: kansen van beeldlaag (v4) en groot model voor alle nog niet beoordeelde uitsnedes van trainingscamera's
die het detectiemodel als vrachtwagen, bus of motor zag. Uitvoer hard1.npz (paden, kansen), om de moeilijke te vinden."""
import sys, json, glob, os, numpy as np, cv2
sys.path.insert(0, '/home/user/work/t'); import ft3; R = ft3.R; cat = ft3.cat
from verkeerstelling.classifier import Classifier, prepare
W = '/home/user/work'; L = json.load(open(W + '/labels3.json')); UIT = set(json.load(open(W + '/uitgesloten.json')))
todo = []
for f in sorted(glob.glob(W + '/mined/*/sel4.json')):
    clip = f.split('/')[-2]
    if clip in UIT or R.blind(R.camkey(clip)): continue
    for r in json.load(open(f)):
        if clip + '/' + r['f'] not in L and r['cls'] in (3, 5, 7) and os.path.exists(f'{W}/mined/{clip}/crops/{r["f"]}'): todo.append((clip, r['f'], r['cls']))
print(len(todo), flush=True)
clf = Classifier(W + '/onnx_v4/clip_vision.onnx', groot=W + '/onnx_groot/clip_groot.onnx'); A, B = [], []
for i in range(0, len(todo), 8):
    ims = [cv2.imread(f'{W}/mined/{c}/crops/{f}') for c, f, _ in todo[i:i + 8]]
    _, a = clf.embed(ims, with_classes=True, groot=False); b = clf.groot.run(None, {'image': np.stack([prepare(x) for x in ims])})[0]; A.append(a); B.append(b)
    if i % 400 == 0:
        print(i, flush=True); np.savez(W + '/hard1.npz', key=np.array([f'{c}/{f}' for c, f, _ in todo[:i + 8]]), coco=np.array([k for _, _, k in todo[:i + 8]]), A=np.concatenate(A), B=np.concatenate(B))
np.savez(W + '/hard1.npz', key=np.array([f'{c}/{f}' for c, f, _ in todo]), coco=np.array([k for _, _, k in todo]), A=np.concatenate(A), B=np.concatenate(B)); print('klaar', flush=True)
