"""vote2.py: vergelijkt op de sporen uit vote1 één uitsnede (scherpste, zoals nu) met stemmen over alle uitsnedes."""
import sys, os, json, glob, numpy as np, cv2
sys.path.insert(0, '/home/user/work/t'); import ft3; R = ft3.R; T = ft3.T; cat = ft3.cat
from verkeerstelling.classifier import Classifier
W = '/home/user/work'; clf = Classifier(sys.argv[1])
it = [r for r in ft3.items() if r['src'] == 'nieuw' and R.blind(r['cam'])]
rows = []
for r in it:
    clip, f = r['path'].split('/')[-3], r['path'].split('/')[-1]; d = f'{W}/vote/{clip}/{f[:-4]}'
    if not os.path.exists(d + '/emb.npz') or not len(np.load(d + '/emb.npz')['cos']) or np.load(d + '/emb.npz')['cos'].max() < 0.92: continue
    info = json.load(open(d + '/info.json'))
    paths = [r['path']] + [d + '/' + c['f'] for c in info['crops']]; q = [c['q'] for c in info['crops']]
    rows.append((r, paths, q))
allp = [p for _, ps, _ in rows for p in ps]; F = []; E = []
for i in range(0, len(allp), 16):
    e, f = clf.embed([cv2.imread(p) for p in allp[i:i + 16]], with_classes=True); E.append(e); F.append(f)
E = np.concatenate(E); F = np.concatenate(F)
votes = [{str(r['cls']): 1.0} for r, ps, _ in rows for _ in ps]
y = np.array([r['y'] for r, _, _ in rows]); k = 0
names = ('gelabelde uitsnede', 'scherpste (zoals 1.3.0)', 'stemmen: scherpste + 4 (ingebouwd)', 'stemmen: alle', 'stemmen: scherpste 3'); res = {n: [] for n in names}; EM = []; V = []
for r, ps, q in rows:
    f = F[k:k + len(ps)]; e = E[k:k + len(ps)]; k += len(ps); V.append({str(r['cls']): 1.0})
    if len(ps) == 1: f = np.concatenate([f, f]); q = [1.0]
    q = np.array(q); o = np.argsort(-q); tr = f[1:][o]; qs = q[o]
    res[names[0]].append(f[0]); res[names[1]].append(tr[0]); m = qs[:5] >= 0.25 * qs[0]
    res[names[2]].append(tr[:5][m].mean(0)); res[names[3]].append(tr.mean(0)); res[names[4]].append(tr[:3].mean(0)); EM.append(e[0])
EM = np.array(EM)
print('voertuigen', len(rows), 'gem. uitsnedes', np.mean([len(ps) - 1 for _, ps, _ in rows]))
for n in names:
    _, P = clf.classify(EM, V, None, (), fine=np.array(res[n]))
    for l in T.rapport(n, y, P.argmax(1), P.max(1)): print(l, flush=True)
