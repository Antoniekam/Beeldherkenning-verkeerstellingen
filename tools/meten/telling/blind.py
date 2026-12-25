"""Blinde controle: wat leveren de aanpassingen op beeld dat nergens voor afstelling is gebruikt?

Per stuk drie tellingen op dezelfde detecties, tegen de handtelling in tijdvakken (GTV_<fragment>.json):

    1.6.0    zonder inzittendenregel, zonder vangnet
    PR 20    inzittendenregel en vangnet (met YOLOX-M als de tool dat voor dit beeld zou kiezen: FRAG:yolox_m)
    PR 21    ook berijdersregel en telvlak

    python blind.py b122a b122b r19 r192 r194 b54:yolox_m
"""
import collections
import sys

from common import *
import lastig
import net
from runcount import count
from verkeerstelling.counting import Counter


def tellingen(frag, model):
    zonder = lambda self, *a, **k: False
    echt, rider = Counter._occupant, Counter._rider
    Counter._occupant = zonder
    out = {'1.6.0': count(frag, model='yolox_s')}
    Counter._occupant = echt
    Counter._rider = zonder
    every, tracks = count(frag, model=model, keep_beside=True, ret_tracks=True)
    ex, gone = net.extra(frag, every, tracks)
    out['PR 20'] = [e for e in every if e.counted and e not in gone] + ex
    Counter._rider = rider
    ev, ex, gone = net.met_net(frag, model)
    out['PR 21'] = [e for e in ev if e not in gone] + ex
    return out


if __name__ == '__main__':
    tot = collections.defaultdict(collections.Counter)
    for a in sys.argv[1:]:
        frag, _, model = a.partition(':')
        for naam, ev in tellingen(frag, model or 'yolox_s').items():
            tot[naam].update(lastig.toon(frag, naam, *lastig.vergelijk(frag, ev)))
    for naam, t in tot.items():
        print(f"totaal {naam:6s} echt {t['echt']}  gemist {t['gemist']}  verkeerde richting {t['richting']}  dubbel {t['dubbel']}  vals {t['vals']}")
