"""refauto.py RUN.pkl IJKING.json VIDEO BG.png LIJN_LAT IDX_A IDX_B [UIT.json]
Onafhankelijke referentie: tijd tussen twee dwarslijnen door het begin van streepje IDX_A en IDX_B (afstand =
aantal perioden x maat). Het moment van passeren komt niet uit het detectiekader maar uit achtergrondaftrek op
volle resolutie: de onderste rij van het voertuig (bandcontact) per beeld, lineair geïnterpoleerd tussen beelden."""
import sys, json, pickle, cv2, numpy as np
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__file__), '..', '..', '..'))
from verkeerstelling import snelheid as S
run, ijkf, video, bgf, lat, ia, ib = sys.argv[1:8]; out = sys.argv[8] if len(sys.argv) > 8 else None
lat, ia, ib = float(lat), int(ia), int(ib)
r = pickle.load(open(run, 'rb')); cal = S.Ijking.from_dict(json.load(open(ijkf)))
bg = cv2.GaussianBlur(cv2.imread(bgf, 0).astype(np.float32), (5, 5), 0)
lijn = next(l for l in cal.lijnen if abs(l.lateraal - lat) < .01)
if lijn.eigen:     # eigen afstand: de uiteinden van de lijn zelf (IDX_A en IDX_B doen dan niet mee)
    dist, pa, pb = lijn.streep, np.array(lijn.p1, float), np.array(lijn.p2, float)
else:
    P = {(i, k): (x, y) for i, k, x, y in lijn.punten}
    dist = (ib - ia) * (lijn.streep + lijn.gat)
    pa, pb = np.array(P[(ia, 'b')]), np.array(P[(ib, 'b')])
ya, yb = cal.naar_wereld([pa, pb])[:, 1]
cap = cv2.VideoCapture(video); fps = r['tfps']
cache = {}
def gray(f):
    if f not in cache:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, im = cap.read()
        cache[f] = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32), (5, 5), 0) if ok else None
    return cache[f]
def line_y(yy, x):
    g = cal.naar_beeld([(lat - 12, yy), (lat + 12, yy)])
    return g[0, 1] + (x - g[0, 0]) * (g[1, 1] - g[0, 1]) / (g[1, 0] - g[0, 0])
def bottom(f, box):
    """Onderste rij van het voertuig in de middelste helft van de kaderbreedte, via verschil met de achtergrond."""
    g = gray(f)
    x1, y1, x2, y2 = box; w, h = x2 - x1, y2 - y1
    c0, c1 = int(x1 + .25 * w), int(x2 - .25 * w)
    r0, r1 = int(y1 + .4 * h), int(min(g.shape[0] - 1, y2 + .35 * h))
    d = np.abs(g[r0:r1, c0:c1] - bg[r0:r1, c0:c1]) > 22
    frac = d.mean(1)
    rows = np.where(frac > 0.35)[0]
    return (r0 + rows.max() + 0.5, (c0 + c1) / 2) if len(rows) else None
res = []
for key, (hist, m, _) in r['log'].items():
    if m is None: continue
    hb = {h[0]: np.array(h[1]) for h in hist}
    fr = np.array(sorted(hb)); bc = np.array([((hb[f][0] + hb[f][2]) / 2, hb[f][3]) for f in fr])
    w = cal.naar_wereld(bc)
    if np.median(np.abs(w[:, 0] - lat)) > 3.6: continue
    if not (w[:, 1].min() < min(ya, yb) - 3 and w[:, 1].max() > max(ya, yb) + 3): continue
    tc = []
    for yy in (ya, yb):
        order = np.argsort(w[:, 1]); fc = np.interp(yy, w[order, 1], fr[order])
        pts = []
        for f in range(int(fc) - 4, int(fc) + 6):
            if f not in hb: continue
            b = bottom(f, hb[f])
            if b is None: continue
            pts.append((f, b[0] - line_y(yy, b[1])))
        pts = np.array(pts)
        z = None
        if len(pts) >= 4:
            s = np.sign(pts[:, 1])
            k = np.where(s[:-1] != s[1:])[0]
            if len(k) == 1 and pts[k[0] + 1, 0] - pts[k[0], 0] <= 2:
                (f0, d0), (f1, d1) = pts[k[0]], pts[k[0] + 1]
                z = f0 + d0 / (d0 - d1) * (f1 - f0)
        tc.append(z)
    if None in tc: continue
    v = dist / (abs(tc[1] - tc[0]) / fps) * 3.6
    res.append(dict(key=[str(k) for k in key], ref=round(v, 2), tool=m.kmh, marge=m.marge, fa=tc[0], fb=tc[1], lat=float(np.median(w[:, 0]))))
d = np.array([(x['tool'] - x['ref']) / x['ref'] * 100 for x in res])
print(f'{len(res)} voertuigen; afwijking tool-ref: gemiddeld {d.mean():+.2f}%, sd {d.std():.2f}%, mediaan {np.median(d):+.2f}%, '
      f'binnen marge {np.mean([abs(x["tool"]-x["ref"]) <= x["marge"] for x in res])*100:.0f}%')
if out: json.dump(res, open(out, 'w'), indent=1)
