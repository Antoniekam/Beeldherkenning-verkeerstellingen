"""vote6.py [bestand]: spoorbeslissing op vote5.json: 1 uitsnede, stemmen, en wegen op zijaanzicht (breed kader) voor zware voertuigen."""
import sys, json, numpy as np
sys.path.insert(0, '/home/user/work/t'); import ft3; cat = ft3.cat; T = ft3.T
from verkeerstelling.classifier import PRIOR, K
D = json.load(open(sys.argv[1] if len(sys.argv) > 1 else '/home/user/work/vote5.json')); w = 0.4
ZW = [cat.FINE.index(c) for c in ('Vrachtwagen', 'Trekker met oplegger', 'Vrachtwagen met aanhanger', 'Losse trekker')]
def prior(cls):
    p = np.full(K, 0.02, np.float32)
    for c, x in PRIOR.get(int(cls), {}).items(): p[cat.FINE.index(c)] += x
    return p
def F(d):
    A, B = np.array(d['A']), np.array(d['B']); f = (A + 1e-6) ** (1 - w) * (B + 1e-6) ** w; return f / f.sum(1, keepdims=True)
def fin(p, d): p = p * prior(d['cls']); return p / p.sum()
def asp(d): b = np.array(d['box']); return (b[:, 2] - b[:, 0]) / (b[:, 3] - b[:, 1] + 1e-6)
def opp(d): b = np.array(d['box']); return (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
def m_een(d): return fin(F(d)[0], d)
def m_5(d):
    f = F(d); o = np.argsort(-np.array(d['q']))[:4] + 1; return fin(f[np.r_[0, o]].mean(0), d)
def m_alle(d): return fin(F(d)[1:].mean(0), d)
def m_log(d): f = F(d)[1:]; p = np.exp(np.log(f + 1e-4).mean(0)); return fin(p / p.sum(), d)
def mk_zij(macht, top):
    def m(d):
        f = F(d); p1 = m_5(d)
        if p1.argmax() not in ZW and p1[ZW].sum() < 0.3: return p1
        a = asp(d) * np.sqrt(opp(d)); o = np.argsort(-a)[:top]; g = a[o] ** macht; g /= g.sum()
        return fin((f[1:][o] * g[:, None]).sum(0), d)
    return m
y = np.array([d['y'] for d in D]); print(len(D), 'sporen; zwaar:', int(np.isin(y, ZW).sum()))
for naam, m in (('1 uitsnede', m_een), ('stemmen 5 scherpste', m_5), ('alle spoorbeelden', m_alle), ('alle, meetkundig', m_log), ('zwaar: breedste 1', mk_zij(1, 1)), ('zwaar: breedste 3', mk_zij(1, 3)), ('zwaar: breedste 5 gewogen', mk_zij(2, 5))):
    P = np.array([m(d) for d in D]); r = T.rapport(naam, y, P.argmax(1), P.max(1)); z = np.isin(y, ZW)
    print(r[0], '| zwaar goed', int((P.argmax(1)[z] == y[z]).sum()), 'van', int(z.sum())); print('   ' + r[-1])
    if '--v' in sys.argv: print('\n'.join(r[1:-1]))
