"""Eindmeting: telt elk fragment met de standaardinstelling en vergelijkt met de handtelling.

    python eindmeting.py            alle fragmenten waarvan de detecties klaarstaan
"""
import collections, os
from common import *
from runcount import count
from evalgt import evaluate

GROEPEN = [
    ('Ontwikkelbeelden (hierop is de teller afgesteld)', ['s61', 's27d', 's6mm', 's28'], 'yolox_s'),
    ('Nieuwe beelden (niet gebruikt bij het afstellen)', ['s76', 'h61', 'h27', 'h28', 'h6mm'], 'yolox_s'),
    ('Nacht, gebalanceerd model', ['s27n'], 'yolox_m'),
    ('Nacht, zwaarste model', ['s27n'], 'yolox_x'),
    ('Nacht, snelste model', ['s27n'], 'yolox_s'),
]


def meet(titel, fragmenten, model):
    tot = collections.Counter()
    print(titel)
    for f in fragmenten:
        if not os.path.exists(f'{CACHE}/{f}_{model}.npz') or not os.path.exists(f'{GT}/GT_{f}.json'):
            print(f'  {f}: overgeslagen (geen detecties of handtelling)')
            continue
        res, _ = evaluate(f, count(f, model=model))
        for stroom, r in sorted(res.items()):
            for k in ('gt', 'goed', 'gemist', 'richting', 'dubbel', 'vals'):
                tot[k] += r.get(k, 0)
            n = max(1, r.get('gt', 0))
            print(f"  {f:5s} {stroom:12s} echt {r.get('gt', 0):4d}  geteld {r.get('goed', 0):4d}  gemist {r.get('gemist', 0):2d}"
                  f"  verkeerde richting {r.get('richting', 0):2d}  dubbel {r.get('dubbel', 0):2d}  vals {r.get('vals', 0):2d}"
                  f"  {100 * r.get('goed', 0) / n:5.1f}%")
    if tot['gt']:
        print(f"  totaal: {tot['goed']} van {tot['gt']} geteld = {100 * tot['goed'] / tot['gt']:.2f}%,"
              f" gemist {tot['gemist']}, verkeerde richting {tot['richting']}, dubbel {tot['dubbel']}, vals {tot['vals']}\n")


if __name__ == '__main__':
    for groep in GROEPEN:
        meet(*groep)
