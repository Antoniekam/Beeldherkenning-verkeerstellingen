import sys, json, numpy as np, cv2
from common import *
from lampveh import vehicles
from lampgroep import lamps
def clusters(frag, sep=30):
    D = np.load(f'{GT}/{frag}_derot.npy'); G = vehicles(D); Lo = [l for l in lamps(D, 60, 2) if l['v'] <= 24.5]
    items = sorted([(g['t0'], g['t1'], 'g', g) for g in G] + [(l['t0'], l['t1'], 'l', l) for l in Lo], key=lambda x: x[0]); C = []
    for it in items:
        if C and it[0] - C[-1]['t1'] <= sep: C[-1]['t1'] = max(C[-1]['t1'], it[1]); C[-1]['items'].append(it)
        else: C.append(dict(t0=it[0], t1=it[1], items=[it]))
    for c in C:
        g = [i[3] for i in c['items'] if i[2] == 'g']; c['G'] = g; c['nl'] = sum(1 for i in c['items'] if i[2] == 'l')
        c['simple'] = len(g) == 1 and g[0]['kind'] == 'paar' and g[0]['t1'] - g[0]['t0'] <= 12 and c['nl'] <= 3 and c['t1'] - c['t0'] <= 16
    return C, G
if __name__ == '__main__':
    C, G = clusters(sys.argv[1]); print(len(C), 'clusters', sum(c['simple'] for c in C), 'eenvoudig', sum(len(c['G']) for c in C if not c['simple']), 'groepen in lastige', sum(1 for c in C if not c['G']), 'zonder groep')
    print([(c['t0'], c['t1'], len(c['G']), c['nl']) for c in C if not c['simple']])
