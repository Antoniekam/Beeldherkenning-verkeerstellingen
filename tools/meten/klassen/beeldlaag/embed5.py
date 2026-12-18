"""embed3.py: voor elk gedolven stuk in mined/ zonder sel.json: selectie, ontdubbelen, beeldvector, voorlopige klasse."""
import sys, os, json, glob, random, numpy as np, cv2
sys.path.insert(0, '/home/user/beeldherkenning-verkeerstellingen'); os.environ['LOCALAPPDATA'] = '/home/user/work/models'
from verkeerstelling.classifier import Classifier
from verkeerstelling import categories as cat
clf = Classifier('/home/user/work/onnx_v2/clip_vision.onnx')
random.seed(1)
def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1); u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0
def nonstatic(rows):
    B = np.array([r['box'] for r in rows], float).reshape(-1, 4); T = np.array([r['t'] for r in rows]); out = []
    for i, r in enumerate(rows):
        far = np.abs(T - T[i]) > 12
        if far.any():
            b = B[far]; x1 = np.maximum(b[:, 0], B[i, 0]); y1 = np.maximum(b[:, 1], B[i, 1]); x2 = np.minimum(b[:, 2], B[i, 2]); y2 = np.minimum(b[:, 3], B[i, 3])
            inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None); u = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) + (B[i, 2] - B[i, 0]) * (B[i, 3] - B[i, 1]) - inter
            if ((inter / u) > 0.8).sum() >= 2: continue
        out.append(r)
    return out
def run(d):
    D = json.load(open(d + '/data.json')); rows = D['rows']
    rows = nonstatic(rows)
    cars = [r for r in rows if r['cls'] == 2]; oth = [r for r in rows if r['cls'] != 2]
    random.shuffle(cars); random.shuffle(oth)
    sel = sorted(cars[:60] + oth[:300], key=lambda r: r['t'])
    if not sel:
        json.dump([], open(d + '/sel.json', 'w')); return 0
    E, FI = clf.embed([cv2.imread(f"{d}/crops/{r['f']}") for r in sel], with_classes=True)
    names, P = clf.classify(E, [{str(r['cls']): 1.0} for r in sel], None, (), fine=FI)
    keep = []
    area = lambda r: (r['box'][2] - r['box'][0]) * (r['box'][3] - r['box'][1])
    order = sorted(range(len(sel)), key=lambda i: -area(sel[i]))
    for i in order:
        dup = False
        for j in keep:
            if abs(sel[i]['t'] - sel[j]['t']) <= 6 and float(E[i] @ E[j]) > 0.86: dup = True; break
        if not dup: keep.append(i)
    keep.sort()
    out = []
    for i in keep:
        r = dict(sel[i]); r['zs'] = names[i]; r['p'] = float(P[i].max()); pp = np.sort(P[i])[::-1]; r['p2'] = cat.FINE[int(np.argsort(-P[i])[1])]; r['pp'] = [round(float(x), 3) for x in P[i]]; out.append(r)
    np.save(d + '/emb.npy', E[keep]); json.dump(out, open(d + '/sel.json', 'w')); json.dump([r for r in out if r['cls'] != 2], open(d + '/sel4.json', 'w'))
    return len(out)
if __name__ == '__main__':
    import time
    while True:
        did = 0
        for f in sorted(glob.glob('mined/*/data.json')):
            d = os.path.dirname(f)
            if os.path.exists(d + '/sel.json'): continue
            n = run(d); did += 1; print(os.path.basename(d), n, flush=True)
        if len(sys.argv) > 1 and sys.argv[1] == 'once': break
        if not did: time.sleep(30)
