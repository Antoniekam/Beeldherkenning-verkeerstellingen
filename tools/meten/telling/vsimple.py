"""Eenduidige losse voertuigen op de verre rijbaan (één koplamp + achterlichten, niets anders binnen 1 s): hoe vaak telt de app ze?"""
import sys, numpy as np
from vclus import clusters
from nachtcombi2 import combine
frag = sys.argv[1]; C, G = clusters(frag); rows, extra, P = combine(frag)
ev = sorted(r['frame'] for r in rows + extra if r['line'] == 'V'); S = [c for c in C if c['simple']]
n = {0: [], 1: [], 2: []}
for c in S:
    k = sum(1 for f in ev if c['t0'] - 15 <= f <= c['t1'] + 15); n[min(k, 2)].append(c['t0'])
print(frag, 'eenduidig', len(S), 'niet geteld', len(n[0]), n[0], 'een keer', len(n[1]), 'vaker', len(n[2]), n[2]); print('alle tellingen V', len(ev), 'groepen nieuwe methode', len(G), 'clusters', len(C))
