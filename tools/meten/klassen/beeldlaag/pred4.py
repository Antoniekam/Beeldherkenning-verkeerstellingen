"""pred4.py: voorsorteren van nog niet beoordeelde uitsnedes (geen personenauto-detecties) met het nieuwe model -> mined/*/sel4.json"""
import sys, os, json, glob, numpy as np, cv2
sys.path.insert(0, '/home/user/beeldherkenning-verkeerstellingen')
from verkeerstelling.classifier import Classifier
from verkeerstelling import categories as cat
W = '/home/user/work'; clf = Classifier(W + '/onnx_v2/clip_vision.onnx'); L = json.load(open(W + '/labels3.json'))
for f in sorted(glob.glob(W + '/mined/*/sel.json')):
    d = os.path.dirname(f); clip = os.path.basename(d)
    if os.path.exists(d + '/sel4.json'): continue
    rows = [r for r in json.load(open(f)) if r['cls'] != 2 and clip + '/' + r['f'] not in L]
    for i in range(0, len(rows), 16):
        b = rows[i:i + 16]; e, fi = clf.embed([cv2.imread(f"{d}/crops/{r['f']}") for r in b], with_classes=True)
        _, P = clf.classify(e, [{str(r['cls']): 1.0} for r in b], None, (), fine=fi)
        for r, p in zip(b, P):
            o = np.argsort(-p); r['zs'] = cat.FINE[o[0]]; r['p'] = float(p[o[0]]); r['p2'] = cat.FINE[o[1]]; r['pp'] = [round(float(x), 3) for x in p]
    json.dump(rows, open(d + '/sel4.json', 'w'))
print('klaar', flush=True)
