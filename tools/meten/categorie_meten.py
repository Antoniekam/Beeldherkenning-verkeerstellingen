import sys, json, numpy as np
sys.path.insert(0, '/home/claude/verkeerstellingen')
from verkeerstelling.classifier import Classifier
from verkeerstelling.categories import CATEGORIES
from collections import Counter
meta = json.load(open('pred_round2.json')); lab = json.load(open('labels.json'))
d = np.load('emb.npz'); E = dict(zip(d['names'], d['emb']))
rows = []
for m in meta:
    if m['file'] in lab:
        if lab[m['file']] and lab[m['file']] != 'geen_voertuig': rows.append((m, lab[m['file']], True))
    elif m['pred'] == 'Licht': rows.append((m, 'Licht', False))     # niet handmatig bekeken, aangenomen licht
clf = Classifier('/home/claude/work/clip_vision.onnx')
emb = np.stack([E[m['file']] for m, _, _ in rows]); y = [l for _, l, _ in rows]; votes = [m['votes'] for m, _, _ in rows]
vid = np.array([m['video'] for m, _, _ in rows])
def report(name, pred, conf=None):
    cm = Counter((t, p) for t, p in zip(y, pred)); cats = sorted(set(y))
    print(name, 'totaal', round(np.mean([t == p for t, p in zip(y, pred)]), 3))
    for c in cats:
        n = sum(1 for t in y if t == c); ok = cm[(c, c)]
        print(f'  {c:12s} n={n:4d} goed={ok/n:.2f}', {p: v for (t, p), v in cm.items() if t == c and p != c})
    if conf is not None:
        for thr in (0.5, 0.6, 0.7, 0.8):
            d_ = conf < thr; err = np.array([t != p for t, p in zip(y, pred)])
            print(f'  drempel {thr}: twijfel {d_.mean():.3f}, fouten buiten twijfel {(err & ~d_).sum()} van {(~d_).sum()}, fouten gevangen {(err & d_).sum()}/{err.sum()}')
clf.set_examples(np.zeros((0, 512), np.float32), [])
pred, p = clf.classify(emb, votes); report('zero-shot', pred, p.max(1))
# kruisvalidatie: voorbeelden uit de andere folds (5-fold, gestratificeerd willekeurig)
rng = np.random.default_rng(0); fold = rng.integers(0, 5, len(y)); pred2 = [None]*len(y); conf2 = np.zeros(len(y))
for f in range(5):
    tr = fold != f; te = np.where(fold == f)[0]
    clf.set_examples(emb[tr], [y[i] for i in np.where(tr)[0]])
    pr, pp = clf.classify(emb[te], [votes[i] for i in te])
    for i, a, b in zip(te, pr, pp): pred2[i] = a; conf2[i] = b.max()
report('met voorbeelden (5-fold)', pred2, conf2)
# leave-one-video-out
pred3 = [None]*len(y); conf3 = np.zeros(len(y))
for v in set(vid):
    tr = vid != v; te = np.where(vid == v)[0]
    clf.set_examples(emb[tr], [y[i] for i in np.where(tr)[0]])
    pr, pp = clf.classify(emb[te], [votes[i] for i in te])
    for i, a, b in zip(te, pr, pp): pred3[i] = a; conf3[i] = b.max()
report('met voorbeelden (andere camera)', pred3, conf3)
