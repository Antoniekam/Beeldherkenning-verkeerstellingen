"""schoon.py PRED.npz ... : uitkomst op alle blinde labels en zonder de labels die bij de tweede ronde twijfelachtig waren."""
import sys, json, numpy as np
sys.path.insert(0, '/home/user/work/t'); import ft3; cat = ft3.cat
rp = json.load(open('/home/user/work/rev_paths.json')); tw = {rp[i] for i in json.load(open('/home/user/work/rev_twijfel.json'))}
GEWOON = ['Personenauto', 'Bestelauto', 'Vrachtwagen', 'Trekker met oplegger', 'Bus', 'Motor', 'Brom-/snorfiets', 'Fiets']
for f in sys.argv[1:]:
    d = np.load(f); P, y, path = d['P'], d['y'], d['path'].astype(str); pr = P.argmax(1); cf = P.max(1)
    for naam, m in (('alle labels', np.ones(len(y), bool)), ('zonder twijfellabels', np.array([p not in tw for p in path]))):
        ok = (pr == y) & m; z = m & (cf >= 0.7)
        print(f'{f} {naam}: {ok.sum()}/{m.sum()} = {100*ok.sum()/m.sum():.1f}%; zeker {z.sum()} waarvan fout {(z & (pr != y)).sum()} ({100*(z&(pr==y)).sum()/z.sum():.1f}%), twijfel {100*(m&~z).sum()/m.sum():.0f}%')
        for c in GEWOON:
            k = next(i for i, x in enumerate(cat.FINE) if x.startswith(c)); a = m & (y == k); b = m & (pr == k); bz = b & z; az = a & z
            print(f'   {c:22s} n={a.sum():3d} herkend {100*(a&(pr==k)).sum()/max(a.sum(),1):3.0f}% zuiver {100*(b&(y==k)).sum()/max(b.sum(),1):3.0f}% | zeker: herkend {100*(az&(pr==k)).sum()/max(az.sum(),1):3.0f}% zuiver {100*(bz&(y==k)).sum()/max(bz.sum(),1):3.0f}% (n={bz.sum()})')
