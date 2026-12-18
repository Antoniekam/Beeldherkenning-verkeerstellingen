"""train3.py: traint de klassenlaag op oude (data.npz) + nieuwe labels (labels3.json) en meet op blinde camera's.
Blind = camera's waarvan hash%4==0 (hele camera buiten training)."""
import sys, os, json, glob, hashlib, collections, numpy as np
sys.path.insert(0, '/home/user/beeldherkenning-verkeerstellingen'); sys.path.insert(0, '/home/user/beeldherkenning-verkeerstellingen/tools/meten/klassen')
import train as T
from verkeerstelling import categories as cat
K = len(cat.FINE)
def camkey(clip):
    p = clip.split('_'); return '_'.join(p[:-2])
def blind(cam): return int(hashlib.md5(cam.encode()).hexdigest(), 16) % 4 == 0
def load_new():
    L = json.load(open('labels3.json')); E, y, cam, cls, keys = [], [], [], [], []
    UIT = set(json.load(open('uitgesloten.json')))
    for f in sorted(glob.glob('mined/*/sel.json')):
        clip = f.split('/')[1]; S = json.load(open(f))
        if not S or clip in UIT: continue
        em = np.load(f'mined/{clip}/emb.npy')
        for i, r in enumerate(S):
            v = L.get(clip + '/' + r['f'])
            if v: E.append(em[i]); y.append(cat.FINE.index(v)); cam.append(camkey(clip)); cls.append(r['cls']); keys.append(clip + '/' + r['f'])
    return np.array(E, np.float64).reshape(-1, 512), np.array(y, int), np.array(cam), cls, keys
if __name__ == '__main__':
    d = np.load('/home/user/beeldherkenning-verkeerstellingen/tools/meten/klassen/data.npz', allow_pickle=False)
    Eo, yo = d['emb'].astype(np.float64), d['klasse'].astype(int); fo = d['fragment'].astype(str)
    PRo = T.prior([json.loads(v) for v in d['votes']], np.isin(d['camera'].astype(str), list(T.SNELWEG)))
    En, yn, camn, clsn, keys = load_new(); PRn = T.prior([{str(c): 1.0} for c in clsn], np.zeros(len(yn), bool))
    bl = np.array([blind(c) for c in camn]); ctl = np.isin(fo, list(T.CONTROLE))
    print(len(yn), 'nieuwe labels;', len(set(camn)), "camera's;", int(bl.sum()), 'blind uit', len(set(camn[bl])), "camera's")
    W0 = T.text_init()
    def ev(W, b, E, y, PR, titel):
        P = T.softmax(E @ W + b) * PR; P /= P.sum(1, keepdims=True)
        for l in T.rapport(titel, y, P.argmax(1), P.max(1)): print(l)
    old = np.load('/home/user/beeldherkenning-verkeerstellingen/verkeerstelling/klassen_model.npz')
    Wold, bold = old['W'].astype(np.float64), old['b'].astype(np.float64)
    ev(Wold, bold, En[bl], yn[bl], PRn[bl], 'HUIDIG model op blinde nieuwe camera\'s')
    W, b = T.train(np.concatenate([Eo[~ctl], En[~bl]]), np.concatenate([yo[~ctl], yn[~bl]]), W0)
    ev(W, b, En[bl], yn[bl], PRn[bl], 'NIEUW model op blinde nieuwe camera\'s')
    ev(Wold, bold, Eo[ctl], yo[ctl], PRo[ctl], 'HUIDIG model op oude controlestukken')
    ev(W, b, Eo[ctl], yo[ctl], PRo[ctl], 'NIEUW model op oude controlestukken')
    np.savez('model3.npz', W=W, b=b)
