"""Alleen licht (zonder model) tegen de handtelling, per lijn. python3 lonly.py FRAG [LIJN]"""
import sys, json, numpy as np
from common import *
from nachtcombi2 import light, nl
import gtstore
def run(frag, only=None, tol=12):
    lines, fps, P = light(frag); U = nl.unmatched(P, [], lines, fps)
    gt = json.load(open(f'{GT}/GT_{frag}.json')); gt = gt['vehicles']
    out = {}
    for li, l in enumerate(lines):
        if only and l.name != only: continue
        g = sorted(e['frame'] for e in gt if e['line'] == l.name); p = sorted(x.frame for x in U if x.line == li)
        used = set(); miss = []
        for f in g:
            c = [(abs(q - f), j) for j, q in enumerate(p) if j not in used and abs(q - f) <= tol]
            if c: used.add(min(c)[1])
            else: miss.append(f)
        out[l.name] = (len(g), len(p), miss, [q for j, q in enumerate(p) if j not in used])
    return out
if __name__ == '__main__':
    for k, v in run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None).items(): print(k, 'gt', v[0], 'licht', v[1], 'gemist', v[2], 'extra', v[3])
