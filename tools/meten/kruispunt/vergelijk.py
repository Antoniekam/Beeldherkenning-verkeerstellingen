"""Vergelijkt de kruispunttelling met de gewone tellijn-telling (per lijn gemeten op >=98%) op dezelfde lijnen."""
from kslit import *
import runcount
def compare(frag, verbose=True):
    lines = KL[frag]; ev, c, allt = kcount(frag); mk = marks(frag, ev, c, allt, lines)
    plain = runcount.count(frag, lines=lines, junction=False, stride=1)
    fps = fps_of(frag); res = []
    for n, a, b in lines:
        P = [(e.frame, e.stream, e) for e in plain if e.stream.startswith(n + ' (')]
        M = sorted(mk[n]); used = set()
        for f, st, e in P:
            best = None
            for k, m in enumerate(M):
                if k in used or abs(m[0] - f) > fps * 1.0: continue
                if best is None or abs(m[0] - f) < abs(M[best][0] - f): best = k
            if best is None: res.append(('alleen gewone telling', n, f, st, e.box))
            else: used.add(best)
        for k, m in enumerate(M):
            if k not in used: res.append(('alleen kruispunt', n, m[0], f'#{m[2]} {m[3]}', None))
        if verbose: print(n, 'gewoon', len(P), 'kruispunt', len(M), 'gekoppeld', len(used))
    return res, ev, c, allt, plain
if __name__ == '__main__':
    res, *_ = compare(sys.argv[1])
    for r in sorted(res, key=lambda r: r[2]): print(r[:4])
