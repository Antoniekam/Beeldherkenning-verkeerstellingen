"""setlab3.py TAG STANDAARD "i:CODE i:CODE ..."  : legt labels vast voor vel TAG. STANDAARD = code voor alle niet-genoemde (of - om die over te slaan)."""
import sys, json, os
C = dict(P='Personenauto', B='Bestelauto', A='Auto met aanhanger', V='Vrachtwagen', T='Losse trekker', O='Trekker met oplegger', VA='Vrachtwagen met aanhanger',
         L='LZV', BU='Bus', GB='Gelede bus', LW='Landbouw-/werkvoertuig', F='Fiets', BF='Bakfiets', BR='Brom-/snorfiets', M='Motor', BM='Brommobiel/driewieler', VG='Voetganger', X=None)
tag, dflt = sys.argv[1], sys.argv[2]; keys = json.load(open(f'sheets/{tag}.json'))
L = json.load(open('labels3.json')) if os.path.exists('labels3.json') else {}
ex = {}
for t in (sys.argv[3].split() if len(sys.argv) > 3 else []):
    i, c = t.split(':'); 
    for j in i.split(','):
        if '-' in j: a, b = j.split('-'); 
        else: a = b = j
        for q in range(int(a), int(b) + 1): ex[q] = c
n = 0
for i, k in enumerate(keys):
    c = ex.get(i, dflt)
    if c == '-': continue
    L[k] = C[c]; n += 1
json.dump(L, open('labels3.json', 'w')); import collections
print(n, 'vastgelegd; totaal', len(L), collections.Counter(v or 'X' for v in L.values()).most_common())
