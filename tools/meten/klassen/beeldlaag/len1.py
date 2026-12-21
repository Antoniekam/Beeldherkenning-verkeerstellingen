"""len1.py: per gelabeld spoor (vote/) de kansen van de beeldlaag per uitsnede en kadermaten t.o.v. personenauto's in hetzelfde stuk -> len1.npz"""
import sys, os, json, glob, numpy as np, cv2
sys.path.insert(0, '/home/user/work/t'); import ft3; R = ft3.R; cat = ft3.cat
from verkeerstelling.classifier import Classifier
W = '/home/user/work'; clf = Classifier(W + '/onnx_v4/clip_vision.onnx'); L = json.load(open(W + '/labels3.json'))
HEAVY = ('Bestelauto', 'Vrachtwagen', 'Trekker met oplegger', 'Losse trekker', 'Vrachtwagen met aanhanger', 'Auto met aanhanger', 'Personenauto', 'Bus', 'Landbouw-/werkvoertuig', 'Gelede bus')
carfit = {}
def cars(clip):
    if clip not in carfit:
        d = json.load(open(f'{W}/mined/{clip}/data.json')); c = np.array([r['box'] for r in d['rows'] if r['cls'] == 2 and r['score'] > 0.5], float).reshape(-1, 4)
        carfit[clip] = (c, d['w'], d['h'])
    return carfit[clip]
def rel(clip, b):
    c, w, h = cars(clip)
    if len(c) < 8: return [np.nan] * 3
    cy = (c[:, 1] + c[:, 3]) / 2; y = (b[1] + b[3]) / 2; cx = (c[:, 0] + c[:, 2]) / 2; x = (b[0] + b[2]) / 2
    dist = np.abs(cy - y) / h + 0.5 * np.abs(cx - x) / w; o = np.argsort(dist)[:15]
    if dist[o[min(7, len(o) - 1)]] > 0.15: return [np.nan] * 3
    cw = np.median(c[o, 2] - c[o, 0]); ch = np.median(c[o, 3] - c[o, 1])
    return [(b[2] - b[0]) / cw, (b[3] - b[1]) / ch, np.sqrt((b[2] - b[0]) * (b[3] - b[1]) / (cw * ch))]
out = []
fs = sorted(glob.glob(W + '/vote/*/*/info.json'))
for n, f in enumerate(fs):
    p = f.split('/'); clip, crop = p[-3], p[-2]; v = L.get(clip + '/' + crop + '.jpg'); d = os.path.dirname(f)
    if v not in HEAVY or not os.path.exists(d + '/emb.npz'): continue
    cos = np.load(d + '/emb.npz')['cos']
    if not len(cos) or cos.max() < 0.92: continue
    info = json.load(open(f)); cr = [c for c in info['crops'] if os.path.exists(d + '/' + c['f'])]
    lab = f'{W}/mined/{clip}/crops/{crop}.jpg'
    ims = [cv2.imread(lab)] + [cv2.imread(d + '/' + c['f']) for c in cr]
    sel = json.load(open(f'{W}/mined/{clip}/sel.json')); r0 = [r for r in sel if r['f'] == crop + '.jpg']
    if not r0: continue
    F = np.concatenate([clf.embed(ims[i:i + 16], with_classes=True)[1] for i in range(0, len(ims), 16)])
    boxes = [r0[0]['box']] + [c['box'] for c in cr]
    out.append(dict(clip=clip, crop=crop, y=cat.FINE.index(v), cls=r0[0]['cls'], F=F.tolist(), box=boxes, q=[0] + [c['q'] for c in cr], rel=[rel(clip, b) for b in boxes], blind=bool(R.blind(R.camkey(clip)))))
    if n % 100 == 0: print(n, len(fs), len(out), flush=True); json.dump(out, open(W + '/len1.json', 'w'))
json.dump(out, open(W + '/len1.json', 'w')); print('klaar', len(out), flush=True)
