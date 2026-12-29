"""Wat doet de regel voor een gekoppelde aanhanger (zelfde.coupled)? Per fragment de telling met de regel uit en aan.

    python aanhanger.py reo08 c10b dccb ...      tegen de handtelling, plus elke samenvoeging die erbij komt of wegvalt
    python aanhanger.py --beeld reo08            ook een blad met beelden van elke nieuwe samenvoeging (gt/aanh_<fragment>_N.jpg)
    python aanhanger.py --lijn "((1560,250),(1840,420))" reo08    met een andere tellijn, bijvoorbeeld ver weg in beeld

Per stroom staat erbij wat de teller leerde: het aantal paren gewone auto's na elkaar in dezelfde strook, en hoeveel
daarvan aansloten zoals een aanhanger. Is dat meer dan één op de vijftig, dan voegt de regel in die stroom niets samen.
"""
import collections
import os
import sys

from common import *
import mergeview
from evalgt import evaluate
from runcount import count
from verkeerstelling.counting import Counter, PART_HINT


def meet(frag, lines=None):
    """Geeft per variant (tellingen, samenvoegingen, uitkomst tegen de handtelling of None, wat de teller leerde)."""
    uit = {}
    for naam, aan in (('uit', False), ('aan', True)):
        Counter.COUPLED = aan
        try:
            ev = count(frag, lines=lines)
        finally:
            Counter.COUPLED = True
        c = count.last
        res = None
        if lines is None and os.path.exists(f'{GT}/GT_{frag}.json'):
            res = evaluate(frag, ev)
        uit[naam] = (ev, list(c.merges), res, {k: tuple(int(x) for x in v) for k, v in c._gap_seen.items()})
    return uit


if __name__ == '__main__':
    args = sys.argv[1:]
    beeld = '--beeld' in args
    lines = None
    if '--lijn' in args:
        lines = [('Lijn', *eval(args[args.index('--lijn') + 1]))]
        del args[args.index('--lijn'):args.index('--lijn') + 2]
    tot = {'uit': collections.Counter(), 'aan': collections.Counter()}
    for frag in [a for a in args if not a.startswith('--')]:
        uit = meet(frag, lines)
        for naam, (ev, merges, res, geleerd) in uit.items():
            twijfel = sum(PART_HINT in e.reasons for e in ev)
            if res is None:
                print(f"{frag:8s} regel {naam}  tellingen {len(ev):4d}  (geen handtelling)  ter controle {twijfel}")
                continue
            t = collections.Counter()
            for r in res[0].values():
                t.update(r)
            tot[naam].update(t)
            print(f"{frag:8s} regel {naam}  tellingen {len(ev):4d}  echt {t['gt']:4d}  goed {t['goed']:4d}  gemist {t['gemist']:2d}  "
                  f"richting {t['richting']:2d}  dubbel {t['dubbel']:2d}  vals {t['vals']:2d}  ter controle {twijfel}",
                  [(g['line'], g['frame']) for g in res[1]['gemist']])
        print('         geleerd per stroom (paren, aansluitend):', uit['aan'][3])
        sleutel = lambda m: (m[0].frame, m[1].frame)
        oud = {sleutel(m) for m in uit['uit'][1]}
        nieuw = {sleutel(m) for m in uit['aan'][1]}
        for k, d in uit['aan'][1]:
            if sleutel((k, d)) not in oud:
                print(f"         erbij: {k.stream}, beeld {d.frame} gaat op in beeld {k.frame} ({d.category} in {k.category})")
        for k, d in uit['uit'][1]:
            if sleutel((k, d)) not in nieuw:
                print(f"         niet meer: {k.stream}, beeld {d.frame} in beeld {k.frame}")
        if beeld and lines is None:
            on, pairs, T = mergeview.merged(frag)
            pairs = [(d, k) for d, k in pairs if (k.frame, d.frame) not in oud]
            print('        ', mergeview.sheet(frag, pairs, T, f'{GT}/aanh_{frag}', W=520, per=6))
    for naam, t in tot.items():
        if t:
            print(f"totaal   regel {naam}  echt {t['gt']:4d}  goed {t['goed']:4d}  gemist {t['gemist']:2d}  richting {t['richting']:2d}  "
                  f"dubbel {t['dubbel']:2d}  vals {t['vals']:2d}")
