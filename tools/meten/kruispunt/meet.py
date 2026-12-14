"""Kruispunttelling van een fragment naast de gewone tellijn-telling leggen en nakijkbladen maken.

    python meet.py k28d      (detecties eerst met ../telling/detcache.py k28d yolox_s)
"""
import collections, os, sys
from vergelijk import compare
import nakijkblad
if __name__ == '__main__':
    for frag in sys.argv[1:]:
        res, ev, c, allt, plain = compare(frag)
        for r in sorted(res, key=lambda r: r[2]): print('  ', r[:4])
        doubt = lambda e: any(k in r for r in e.reasons for k in ('geschat', 'gekoppeld', 'tellijn', 'dubbel'))
        t = collections.Counter((e.stream, 'twijfel' if doubt(e) else 'ok') for e in ev)
        for k, v in sorted(t.items()): print(f'{v:4d} {k[0]:16s} {k[1]}')
        os.makedirs(f'nakijk_{frag}', exist_ok=True)
        print(len(ev), 'tellingen;', len(nakijkblad.sheets(frag, ev, c, allt, f'nakijk_{frag}/blad')), 'nakijkbladen in', f'nakijk_{frag}/')
