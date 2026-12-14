import sys, json, pickle, numpy as np
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__file__), '..', '..', '..'))
from verkeerstelling import snelheid as S
r = pickle.load(open(sys.argv[1], 'rb')); cal = S.Ijking.from_dict(json.load(open(sys.argv[2]))); ref = json.load(open(sys.argv[3]))
idx = {tuple(str(k) for k in key): v for key, v in r['log'].items()}
def m_of(key, rand):
    h, m, fps = r['log'][key]; lo, hi, _ = key
    return S.meet([(f, b) for f, b in h], cal, fps, lo, hi, rand=rand)
for rand in [0.25, 0.1, 0.0]:
    cov = np.mean([m_of(k, rand) is not None for k in r['log']])
    d, inm, mg = [], [], []
    for x in ref:
        key = next(k for k in r['log'] if tuple(str(a) for a in k) == tuple(x['key']))
        mm = m_of(key, rand)
        if mm: d.append((mm.kmh - x['ref']) / x['ref'] * 100); inm.append(abs(mm.kmh - x['ref']) <= mm.marge); mg.append(mm.marge / mm.kmh * 100)
    d = np.array(d); print(f'rand {rand}: met snelheid {cov*100:.1f}% van {len(r["log"])}; ref n {len(d)} dev {d.mean():+.2f} sd {d.std():.2f} |d| p95 {np.percentile(abs(d),95):.2f} binnen marge {np.mean(inm)*100:.0f}% gem marge {np.mean(mg):.2f}%')
