"""len3.py: kadergrootte t.o.v. personenauto's (grootste in het spoor) als extra aanwijzing naast de beeldlaag; fit op bekende camera's, meting blind."""
import sys, json, numpy as np
sys.path.insert(0, '/home/user/work/t'); import ft3; T = ft3.T; cat = ft3.cat
D = json.load(open('/home/user/work/len1.json')); K = len(cat.FINE)
y = np.array([d['y'] for d in D]); bl = np.array([d['blind'] for d in D])
PR = T.prior([{str(d['cls']): 1.0} for d in D], np.zeros(len(D), bool))
norm = lambda P: P / P.sum(1, keepdims=True)
def size(d, how):
    r = np.array(d['rel'], float)[:, 2]
    if how == 'een': r = r[:1]
    return np.log(np.nanmax(r)) if np.isfinite(r).any() else np.nan
one = np.array([d['F'][0] for d in D]); sharp = np.array([d['F'][1 + int(np.argmax(d['q'][1:]))] if len(d['F']) > 1 else d['F'][0] for d in D]); allm = np.array([np.mean(d['F'][1:] if len(d['F']) > 1 else d['F'], 0) for d in D])
def top5(d):
    F = np.array(d['F'][1:] if len(d['F']) > 1 else d['F']); q = np.array(d['q'][1:] if len(d['F']) > 1 else [0]); return F[np.argsort(-q)[:5]].mean(0)
t5 = np.array([top5(d) for d in D])
for how in ('max', 'een'):
    S = np.array([size(d, how) for d in D]); par = {}
    for k in ('Bestelauto', 'Vrachtwagen', 'Trekker met oplegger', 'Losse trekker', 'Vrachtwagen met aanhanger', 'Auto met aanhanger', 'Bus', 'Personenauto'):
        m = (~bl) & (y == cat.FINE.index(k)) & np.isfinite(S)
        if m.sum() >= 4: par[k] = (float(np.mean(S[m])), float(max(np.std(S[m]), 0.2)))
    par.setdefault('Personenauto', (0.0, 0.2)); print(how, {k: (round(a, 2), round(b, 2)) for k, (a, b) in par.items()})
    LL = np.zeros((len(D), K))
    for k, (mu, sd) in par.items(): LL[:, cat.FINE.index(k)] = -0.5 * ((S - mu) / sd) ** 2 - np.log(sd)
    known = [cat.FINE.index(k) for k in par]; other = [i for i in range(K) if i not in known]
    LL[:, other] = LL[:, known].max(1, keepdims=True) - 1.0; LL[~np.isfinite(S)] = 0
    for naam, F in (('gelabeld', one), ('scherpste', sharp), ('scherpste 5', t5), ('alle', allm)):
        for w in (0, 0.5, 1.0):
            P = norm(F * PR * np.exp(w * LL)); ls = T.rapport(f'{how} {naam} w={w}', y[bl], P[bl].argmax(1), P[bl].max(1)); print(ls[0][:60], ls[-1])
            if naam == 'scherpste 5' and how == 'max' and w in (0, 1.0): print('\n'.join(ls[1:-1]))
