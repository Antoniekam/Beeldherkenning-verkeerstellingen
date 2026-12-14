import sys, json, numpy as np, cv2
from common import *
def lamps(D, thr=120, minarea=2):
    n, lab, st, cen = cv2.connectedComponentsWithStats((D > thr).astype(np.uint8), connectivity=8)
    L = []
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in st[i])
        if a < minarea: continue
        L.append(dict(t0=x, t1=x + w - 1, v0=y, v1=y + h - 1, a=a, t=float(cen[i][0]), v=float(cen[i][1])))
    return sorted(L, key=lambda l: l['t0'])
def group(L, gap=9, dv=3):
    G = []
    for l in L:
        best = None
        for g in G[::-1]:
            if l['t0'] - g['t1'] > gap: 
                if l['t0'] - g['t1'] > 60: break
                continue
            if l['v0'] <= g['v1'] + dv and g['v0'] <= l['v1'] + dv: best = g; break
        if best is None: G.append(dict(t0=l['t0'], t1=l['t1'], v0=l['v0'], v1=l['v1'], n=1, a=l['a'], lamps=[l]))
        else:
            g = best; g['t1'] = max(g['t1'], l['t1']); g['v0'] = min(g['v0'], l['v0']); g['v1'] = max(g['v1'], l['v1']); g['n'] += 1; g['a'] += l['a']; g['lamps'].append(l)
    return G
def score(G, gt, tol=20):
    used = set(); miss = []
    for f in gt:
        c = [(max(0, g['t0'] - f, f - g['t1']), j) for j, g in enumerate(G) if j not in used and g['t0'] - tol <= f <= g['t1'] + tol]
        if c: used.add(min(c)[1])
        else: miss.append(f)
    return miss, [(g['t0'], g['t1'], g['n']) for j, g in enumerate(G) if j not in used]
if __name__ == '__main__':
    frag = sys.argv[1]; D = np.load(f'{GT}/{frag}_derot.npy')
    gt = sorted(e['frame'] for e in json.load(open(f'{GT}/GT_{frag}.json'))['vehicles'] if e['line'] == 'V')
    for thr in (80, 120, 160):
        L = lamps(D, thr)
        for gap in (6, 9, 12, 15):
            for dv in (1, 3, 16):
                m, x = score(group(L, gap, dv), gt); print(thr, gap, dv, 'gemist', len(m), 'extra', len(x))
    m, x = score(group(lamps(D, 120), 9, 3), gt); print(m, x)
