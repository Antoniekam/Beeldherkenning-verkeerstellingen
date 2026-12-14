"""Lampen op de verre rijbaan groeperen tot voertuigen: koplamp + achterlichten (paar), ketting bij vrachtwagens."""
import sys, json, numpy as np
from common import *
from lampgroep import lamps, score
P = dict(thr=120, vmax=24.5, dt0=2, dt1=9, dv0=-7, dv1=2, dtm=5.5, dvm=-3.0, ch=3, lane=4.0, minarea=2)
def vehicles(D, **kw):
    p = dict(P, **kw); L = [l for l in lamps(D, p['thr'], p['minarea']) if l['v'] <= p['vmax']]
    cand = []
    for i, a in enumerate(L):
        for j in range(i + 1, len(L)):
            b = L[j]; dt = b['t'] - a['t']
            if dt > p['dt1']: 
                if b['t0'] - a['t0'] > 30: break
                continue
            dv = b['v'] - a['v']
            if dt >= p['dt0'] and p['dv0'] <= dv <= p['dv1']: cand.append((abs(dt - p['dtm']) / 2 + abs(dv - p['dvm']) / 3, i, j))
    cand.sort(); used = {}; U = []
    for c, i, j in cand:
        if i in used or j in used: continue
        used[i] = used[j] = 1; a, b = L[i], L[j]
        U.append(dict(t0=a['t0'], t1=b['t1'], c=a['v'], n=2, kind='paar', tt=b['t']))
    for i, l in enumerate(L):
        if i not in used: U.append(dict(t0=l['t0'], t1=l['t1'], c=l['v'], n=1, kind='los', tt=l['t']))
    U.sort(key=lambda u: u['t0']); G = []
    for u in U:
        hit = False
        for g in G[::-1]:
            if u['t0'] - g['t1'] > 40: break
            if u['t0'] - g['t1'] <= p['ch'] and abs(u['c'] - g['c']) <= p['lane'] + (3 if 'los' in (u['kind'], g['kind']) else 0):
                g['t1'] = max(g['t1'], u['t1']); g['n'] += u['n']; g['kind'] = 'keten'; hit = True; break
        if not hit: G.append(dict(u))
    return G
if __name__ == '__main__':
    frag = sys.argv[1]; D = np.load(f'{GT}/{frag}_derot.npy')
    gt = sorted(e['frame'] for e in json.load(open(f'{GT}/GT_{frag}.json'))['vehicles'] if e['line'] == 'V')
    G = vehicles(D); m, x = score(G, gt); print(len(gt), len(G), 'gemist', m, 'extra', x)
