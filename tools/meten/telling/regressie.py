"""Gaat er elders niets achteruit? Per fragment met een gewone handtelling (GT_<fragment>.json) drie tellingen:

    oud      de teller zonder inzittendenregel, zonder vangnet (zoals versie 1.6.0)
    nieuw    inzittendenregel + telvlak + vangnet, zelfde detecties
    venster  ook de kijkvensters rond de tellijnen (detecties uit `detcache.py FRAG yolox_s 1 w`), als die er zijn
    zwaarder model, zwaarder + venster: hetzelfde met YOLOX-M, als die detecties er zijn

    python regressie.py f01a c10b ...
"""
import collections
import os
import sys

from common import *
import net
from evalgt import evaluate
from runcount import count
from verkeerstelling.counting import Counter


def som(res):
    t = collections.Counter()
    for r in res.values():
        t.update(r)
    return t


def meet(frag, model='yolox_s'):
    out = {}
    echt = Counter._occupant
    Counter._occupant = lambda self, *a, **k: False
    try:
        out['oud'] = evaluate(frag, count(frag, model=model))
    finally:
        Counter._occupant = echt
    variants = [('nieuw', model)] + [(naam, m) for naam, m in (('venster', model + 'w'), ('zwaarder model', 'yolox_m'),
                                                           ('zwaarder + venster', 'yolox_mw'))
                                     if os.path.exists(f'{CACHE}/{frag}_{m}.npz')]
    for naam, m in variants:
        ev, ex, gone = net.met_net(frag, m)
        out[naam] = evaluate(frag, [e for e in ev if e not in gone] + ex)
        out[naam + ' (zonder vangnet)'] = evaluate(frag, ev)
        out[naam][1]['net'] = [(e.stream, e.frame) for e in ex]
        out[naam][1]['weg'] = [(e.stream, e.frame) for e in gone]
    return out


if __name__ == '__main__':
    tot = collections.defaultdict(collections.Counter)
    for frag in sys.argv[1:]:
        for naam, (res, det) in meet(frag).items():
            t = som(res); tot[naam].update(t)
            print(f"{frag:6s} {naam:26s} echt {t['gt']:4d}  goed {t['goed']:4d}  gemist {t['gemist']:3d}  richting {t['richting']:2d}  "
                  f"dubbel {t['dubbel']:3d}  vals {t['vals']:3d}", *(('  vangnet erbij', det['net'], 'vervallen', det['weg']) if 'net' in det else ()))
            if naam != 'oud' and 'zonder' not in naam:
                for k in ('gemist', 'vals'):
                    print('         ', k, [(g['line'], g['frame']) for g in det[k]])
    for naam, t in tot.items():
        print(f"totaal {naam:26s} echt {t['gt']:4d}  goed {t['goed']:4d}  gemist {t['gemist']:3d}  richting {t['richting']:2d}  dubbel {t['dubbel']:3d}  vals {t['vals']:3d}")
