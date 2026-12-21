"""vote3.py: per blind gelabeld spoor (vote/) de kansen van beeldlaag (A) en groot model (B) voor de gelabelde uitsnede en de 5 scherpste -> vote3.json"""
import sys, os, json, glob, numpy as np, cv2
sys.path.insert(0, '/home/user/work/t'); import ft3; R = ft3.R; cat = ft3.cat
from verkeerstelling.classifier import Classifier, prepare
W = '/home/user/work'; clf = Classifier(W + '/onnx_v4/clip_vision.onnx', groot=W + '/onnx_groot/clip_groot.onnx'); L = json.load(open(W + '/labels3.json')); out = []
fs = [f for f in sorted(glob.glob(W + '/vote/*/*/info.json')) if R.blind(R.camkey(f.split('/')[-3]))]
for n, f in enumerate(fs):
    p = f.split('/'); clip, crop = p[-3], p[-2]; v = L.get(clip + '/' + crop + '.jpg'); d = os.path.dirname(f)
    if v is None or not os.path.exists(d + '/emb.npz'): continue
    cos = np.load(d + '/emb.npz')['cos']
    if not len(cos) or cos.max() < 0.92: continue
    info = json.load(open(f)); cr = sorted([c for c in info['crops'] if os.path.exists(d + '/' + c['f'])], key=lambda c: -c['q'])[:5]
    sel = json.load(open(f'{W}/mined/{clip}/sel.json')); r0 = [r for r in sel if r['f'] == crop + '.jpg']
    if not r0: continue
    lab = f'{W}/mined/{clip}/crops/{crop}.jpg'; ims = [cv2.imread(lab)] + [cv2.imread(d + '/' + c['f']) for c in cr]
    _, A = clf.embed(ims, with_classes=True, groot=False); B = clf.groot.run(None, {'image': np.stack([prepare(x) for x in ims])})[0]
    out.append(dict(clip=clip, crop=crop, path=lab, y=cat.FINE.index(v), cls=r0[0]['cls'], A=A.tolist(), B=B.tolist(), q=[c['q'] for c in cr], files=[d + '/' + c['f'] for c in cr]))
    if n % 50 == 0: print(n, len(fs), len(out), flush=True); json.dump(out, open(W + '/vote3.json', 'w'))
json.dump(out, open(W + '/vote3.json', 'w')); print('klaar', len(out), flush=True)
