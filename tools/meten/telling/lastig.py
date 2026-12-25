"""Tellingen vergelijken met een handtelling in tijdvakken (handtelling/GTV_<fragment>.json).

In lastig beeld (file, stilstaand verkeer, voertuigen deels verborgen) ligt het moment van tellen niet op een
paar beelden vast. Deze handtelling geeft daarom per voertuig de tellijn, de rijrichting en het tijdvak waarin
het over de lijn gaat (eerste en laatste beeld van de vlek in het tijd-plak-beeld). Elke telling mag bij hooguit
één voertuig horen en omgekeerd. Wat overblijft is gemist (voertuig zonder telling), dubbel (telling in het
tijdvak van een voertuig dat al geteld is) of vals (telling waar geen voertuig reed).

    python lastig.py f01b yolox_s yolox_sw        # opgeslagen detecties (detcache.py), tracker en teller opnieuw
"""
import collections
import json
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

from common import *


def bestand(frag):
    return json.load(open(HERE / 'handtelling' / f'GTV_{frag}.json', encoding='utf-8'))


def handtelling(frag):
    return bestand(frag)['vehicles']


def rijen(events):
    """Tellingen als (lijn, richting, beeld)."""
    out = []
    for e in events:
        name, _, rest = e.stream.partition(' ')
        out.append((name, 'heen' if 'heen' in rest else 'terug', int(e.frame)))
    return out


def koppel(vehicles, rows, pad, same_dir=True):
    """Grootste koppeling van tellingen aan voertuigen: zelfde lijn (en richting), telling binnen het tijdvak."""
    if not vehicles or not rows:
        return {}
    cost = np.full((len(vehicles), len(rows)), 1e6)
    for i, v in enumerate(vehicles):
        for j, (line, way, frame) in enumerate(rows):
            if line == v['line'] and (way == v['dir'] or not same_dir) and v['f0'] - pad <= frame <= v['f1'] + pad:
                cost[i, j] = abs(frame - (v['f0'] + v['f1']) / 2) / 1e4
    a, b = linear_sum_assignment(cost)
    return {i: j for i, j in zip(a, b) if cost[i, j] < 1e5}


def vergelijk(frag, events, pad=None):
    """`pad`: zoveel beelden voor of na het tijdvak telt een telling nog mee (standaard uit het bestand, anders 25).
    Staat in het bestand "lines", dan zijn alleen die tellijnen met de hand geteld en doet de rest niet mee."""
    gt = bestand(frag)
    pad = gt.get('pad', 25) if pad is None else pad
    V, R = gt['vehicles'], [r for r in rijen(events) if r[0] in gt.get('lines', [r[0]])]
    m = koppel(V, R, pad)
    restv = [i for i in range(len(V)) if i not in m]
    restr = [j for j in range(len(R)) if j not in m.values()]
    # Wel geteld, maar in de verkeerde rijrichting.
    m2 = koppel([V[i] for i in restv], [R[j] for j in restr], pad, same_dir=False)
    wrong = {restv[i]: restr[j] for i, j in m2.items()}
    res = collections.defaultdict(collections.Counter)
    detail = dict(gemist=[], richting=[], dubbel=[], vals=[])
    for i, v in enumerate(V):
        if v.get('rand'):   # rijdt op het eerste of laatste moment van het stuk over de lijn: telt niet mee
            continue
        s = f"{v['line']} ({v['dir']})"
        res[s]['echt'] += 1
        if i in m:
            res[s]['goed'] += 1
        elif i in wrong:
            res[s]['richting'] += 1
            detail['richting'].append((v['line'], v['f0'], v.get('wat', '')))
        else:
            res[s]['gemist'] += 1
            detail['gemist'].append((v['line'], v['dir'], v['f0'], v.get('wat', '')))
    used = set(m.values()) | set(wrong.values())
    for j, (line, way, frame) in enumerate(R):
        if j in used:
            continue
        near = [v for v in V if v['line'] == line and v['f0'] - pad <= frame <= v['f1'] + pad]
        kind = 'dubbel' if near else 'vals'
        res[f"{line} ({near[0]['dir'] if near else way})"][kind] += 1
        detail[kind].append((line, way, frame))
    return {k: dict(v) for k, v in res.items()}, detail


def toon(frag, naam, res, detail, kort=False):
    tot = collections.Counter()
    for s in sorted(res):
        r = collections.Counter(res[s])
        tot.update(r)
        if not kort:
            print(f"  {frag:6s} {naam:10s} {s:10s} echt {r['echt']:3d}  geteld {r['goed'] + r['richting']:3d}  gemist {r['gemist']:2d}  "
                  f"verkeerde richting {r['richting']:2d}  dubbel {r['dubbel']:2d}  vals {r['vals']:2d}")
    n = max(1, tot['echt'])
    print(f"  {frag:6s} {naam:10s} {'totaal':10s} echt {tot['echt']:3d}  geteld {tot['goed'] + tot['richting']:3d} "
          f"({100 * (tot['goed'] + tot['richting']) / n:.1f}%)  gemist {tot['gemist']:2d}  verkeerde richting {tot['richting']:2d}  "
          f"dubbel {tot['dubbel']:2d}  vals {tot['vals']:2d}  ({100 * (tot['dubbel'] + tot['vals']) / n:.1f}% te veel)")
    if not kort:
        for k in ('gemist', 'richting', 'dubbel', 'vals'):
            if detail[k]:
                print('    ', k, detail[k])
    return tot


if __name__ == '__main__':
    from runcount import count
    frag = sys.argv[1]
    for model in sys.argv[2:]:
        res, detail = vergelijk(frag, count(frag, model=model))
        toon(frag, model, res, detail)
