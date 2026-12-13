import sys, json, collections
from gtbuild import *; from flagdup import flag
import gtstore
def prep(frag, variants=None, sc=3, per=3, drawit=True, **kw):
    """variants: {naam: kwargs voor count}. Toont alleen kandidaten die nog niet beslist zijn."""
    variants = variants or {f'st{s}': dict(stride=s) for s in (1, 2, 3)}
    V = {k: to_rows(frag, count(frag, **v, **kw)) for k, v in variants.items()}
    cl = union(frag, V); json.dump(cl, open(f'{GT}/{frag}_clusters.json', 'w')); n = len(V)
    pend = gtstore.pending(frag, cl); pid = {c['id'] for c in pend}
    print(frag, len(cl), 'kandidaten,', len(pend), 'nog te beslissen')
    for c in pend:
        nb = [(q['id'], q['frame'] - c['frame'], round(q['t'] - c['t'], 2)) for q in cl if q['line'] == c['line'] and q['id'] != c['id'] and abs(q['frame'] - c['frame']) <= fsc(frag, 30) and abs(q['t'] - c['t']) <= 0.25]
        print(' ', c['id'], c['line'], c['dir'], c['frame'], c['t'], 'kl', c['cls'], ','.join(c['in']), '| buren', nb)
    for c in cl: c['status'] = None if c['id'] in pid else 'gt'
    if drawit: print('\n'.join(draw(frag, [c for c in cl if c['id'] in pid] + [dict(r, id='', status='gt', **{'in': []}) for r in gtstore.rows(frag)], 0, f'{GT}/u_{frag}', sc=sc, per=per)))
    return cl, pend
if __name__ == '__main__': prep(sys.argv[1])
