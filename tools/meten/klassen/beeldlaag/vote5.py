"""vote5.py [train]: per gelabeld spoor (vote/) de kansen van beide modellen (1.5.2) voor de gelabelde uitsnede en ALLE spooruitsnedes, met kader -> vote5.json / vote5_train.json"""
import sys, os, json, glob, numpy as np, cv2
sys.path.insert(0, '/home/user/work/t'); import ft3; R = ft3.R; cat = ft3.cat
from verkeerstelling.classifier import Classifier, prepare
W = '/home/user/work'; train = len(sys.argv) > 1; UIT = W + ('/vote5_train.json' if train else '/vote5.json')
clf = Classifier(W + '/onnx_1222/clip_vision.onnx', groot=W + '/onnx_1222/clip_groot.onnx'); out = []
Y = {r['path']: r['y'] for r in ft3.items()}
fs = [f for f in sorted(glob.glob(W + '/vote/*/*/info.json')) if R.blind(R.camkey(f.split('/')[-3])) != train]
for n, f in enumerate(fs):
    p = f.split('/'); clip, crop = p[-3], p[-2]; d = os.path.dirname(f); lab = f'{W}/mined/{clip}/crops/{crop}.jpg'
    if lab not in Y or not os.path.exists(d + '/emb.npz'): continue
    cos = np.load(d + '/emb.npz')['cos']
    if not len(cos) or cos.max() < 0.92: continue
    info = json.load(open(f)); cr = [c for c in info['crops'] if os.path.exists(d + '/' + c['f'])]
    sel = json.load(open(f'{W}/mined/{clip}/sel.json')); r0 = [r for r in sel if r['f'] == crop + '.jpg']
    if not r0 or not cr: continue
    ims = [cv2.imread(lab)] + [cv2.imread(d + '/' + c['f']) for c in cr]
    _, A = clf.embed(ims, with_classes=True, groot=False); B = clf.groot.run(None, {'image': np.stack([prepare(x) for x in ims])})[0]
    out.append(dict(clip=clip, crop=crop, path=lab, y=int(Y[lab]), cls=r0[0]['cls'], A=np.round(A, 5).tolist(), B=np.round(B, 5).tolist(), q=[c['q'] for c in cr], box=[c['box'] for c in cr], j=[c['j'] for c in cr], files=[d + '/' + c['f'] for c in cr]))
    if n % 25 == 0: print(n, len(fs), len(out), flush=True); json.dump(out, open(UIT, 'w'))
json.dump(out, open(UIT, 'w')); print('klaar', len(out), flush=True)
