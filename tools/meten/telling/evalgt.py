"""Vergelijkt tellingen met de handtelling: gemist, dubbel, vals, verkeerde richting, per stroom."""
import json, collections
from common import *
from gtbuild import to_rows, fsc

def evaluate(frag, events, df=25, dt=0.3, verbose=False, rows=None):
    import numpy as np
    import gtstore
    df = fsc(frag, df)
    G = dict(vehicles=gtstore.rows(frag), ignore=gtstore.rows(frag, 'ignore')); rows = rows if rows is not None else to_rows(frag, events)
    n = np.load(f"{GT}/{frag}_{LINES[frag][0][0]}.npy", mmap_mode='r').shape[1]; edge = fsc(frag, 15)
    # Passages op de rand van het fragment tellen niet mee, ook niet als fout.
    allgt = [dict(g, ign=(g['frame'] < edge or g['frame'] > n - edge)) for g in G['vehicles']] + [dict(g, ign=True, dir='') for g in G.get('ignore', [])]
    cand = []
    for i, g in enumerate(allgt):
        for j, r in enumerate(rows):
            if g['line'] == r['line'] and abs(g['frame'] - r['frame']) <= df and abs(g['t'] - r['t']) <= dt:
                cand.append((abs(g['frame'] - r['frame']) / df + abs(g['t'] - r['t']) / dt + (1.0 if g.get('dir') and r['dir'] != g['dir'] else 0.0), i, j))
    cand.sort(); mg, mr = {}, {}
    for _, i, j in cand:
        if i not in mg and j not in mr: mg[i] = j; mr[j] = i
    keep_r = [j for j in range(len(rows)) if not (j in mr and allgt[mr[j]]['ign']) and edge <= rows[j]['frame'] <= n - edge]
    keep_g = [i for i, g in enumerate(allgt) if not g['ign']]
    ri = {j: k for k, j in enumerate(keep_r)}; gi = {i: k for k, i in enumerate(keep_g)}
    mg = {gi[i]: ri[j] for i, j in mg.items() if i in gi and j in ri}; mr = {v: k for k, v in mg.items()}
    gt = [allgt[i] for i in keep_g]; rows = [rows[j] for j in keep_r]
    res = collections.defaultdict(lambda: collections.Counter()); detail = dict(gemist=[], dubbel=[], vals=[], richting=[])
    for i, g in enumerate(gt):
        s = f"{g['line']} ({g['dir']})"; res[s]['gt'] += 1
        if i not in mg: res[s]['gemist'] += 1; detail['gemist'].append(g)
        elif rows[mg[i]]['dir'] != g['dir']: res[s]['richting'] += 1; detail['richting'].append(g)
        else: res[s]['goed'] += 1
    for j, r in enumerate(rows):
        if j in mr: continue
        near = [g for g in gt if g['line'] == r['line'] and abs(g['frame'] - r['frame']) <= 2 * df and abs(g['t'] - r['t']) <= 1.5 * dt]
        s = f"{r['line']} ({near[0]['dir'] if near else r['dir']})"; k = 'dubbel' if near else 'vals'
        res[s][k] += 1; detail[k].append(r)
    return {k: dict(v) for k, v in res.items()}, detail

def report(results):
    """results: {frag: res}. Drukt een tabel af en geeft de laagste recall terug."""
    worst = 1.0; tot = collections.Counter()
    print(f"{'fragment':7s} {'stroom':12s} {'echt':>5s} {'goed':>5s} {'gemist':>6s} {'richt':>5s} {'dubbel':>6s} {'vals':>5s} {'recall':>7s}")
    for frag, res in results.items():
        for s in sorted(res):
            r = collections.Counter(res[s]); 
            if not r['gt']:
                print(f"{frag:7s} {s:12s} {0:5d} {0:5d} {0:6d} {0:5d} {r['dubbel']:6d} {r['vals']:5d}     -"); tot.update(r); continue
            rec = r['goed'] / r['gt']; worst = min(worst, rec); tot.update(r)
            print(f"{frag:7s} {s:12s} {r['gt']:5d} {r['goed']:5d} {r['gemist']:6d} {r['richting']:5d} {r['dubbel']:6d} {r['vals']:5d} {100 * rec:6.1f}%")
    print(f"{'totaal':7s} {'':12s} {tot['gt']:5d} {tot['goed']:5d} {tot['gemist']:6d} {tot['richting']:5d} {tot['dubbel']:6d} {tot['vals']:5d} {100 * tot['goed'] / max(1, tot['gt']):6.1f}%   laagste stroom {100 * worst:.1f}%")
    return worst
