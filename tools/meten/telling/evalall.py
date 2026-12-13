import sys
from runcount import count; from evalgt import evaluate, report
FR = ['s61', 's27d', 's6mm', 's28']
def run(label, strides=(1, 2, 3), frs=FR, quiet=True, **kw):
    for st in strides:
        R = {}; D = {}
        for f in frs: R[f], D[f] = evaluate(f, count(f, stride=st, **kw))
        tot = {k: sum(r.get(k, 0) for res in R.values() for r in res.values()) for k in ('gt', 'goed', 'gemist', 'dubbel', 'vals', 'richting')}
        worst = min((r.get('goed', 0) / r['gt'], f + ' ' + s) for f, res in R.items() for s, r in res.items() if r.get('gt', 0) >= 20) if any(r.get('gt', 0) >= 20 for res in R.values() for r in res.values()) else (0, '-')
        print(f"{label:28s} st{st}: {tot['goed']}/{tot['gt']} = {100*tot['goed']/tot['gt']:.2f}%  gemist {tot['gemist']} dubbel {tot['dubbel']} vals {tot['vals']} richting {tot['richting']}  laagste {100*worst[0]:.1f}% ({worst[1]})")
        if not quiet: report(R)
    return R, D
if __name__ == '__main__':
    run('nu', quiet=False)
