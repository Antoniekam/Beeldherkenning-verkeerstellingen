"""ens.py A.npz B.npz : twee modellen samen (product van kansen) op de blinde camera's."""
import sys, numpy as np
sys.path.insert(0, '/home/user/work/t'); import ft3; T = ft3.T
a, b = np.load(sys.argv[1]), np.load(sys.argv[2]); ib = {p: i for i, p in enumerate(b['path'].astype(str))}; o = [ib[p] for p in a['path'].astype(str)]
PA, PB, y = a['P'], b['P'][o], a['y']
for w in (0, 0.3, 0.4, 0.5, 0.6, 1):
    P = (PA + 1e-6) ** (1 - w) * (PB + 1e-6) ** w; P /= P.sum(1, keepdims=True); r = T.rapport(f'gewicht tweede {w}', y, P.argmax(1), P.max(1))
    print('\n'.join(r if w == float(sys.argv[3] if len(sys.argv) > 3 else 0.5) else [r[0], r[-1]]), flush=True)
np.savez('/home/user/work/pred_ens.npz', P=(PA + 1e-6) ** .5 * (PB + 1e-6) ** .5, y=y, path=a['path'])
