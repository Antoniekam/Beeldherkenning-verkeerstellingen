"""Kandidatenlijst voor de handtelling: vereniging van tellingen uit meerdere varianten + bewegingsvlekken zonder telling."""
import sys, json, collections, numpy as np, cv2
from runcount import *; from suspects import blobs; from sheets import stack

def fsc(frag, df):
    """Beeldvenster omrekenen voor opnamen met weinig beelden per seconde."""
    fps = FPS.get(frag, 30.0); return df if fps >= 20 else max(3, round(df * fps / 30))

def to_rows(frag, events):
    rows = []
    for e in events:
        lp = linepos(frag, e)
        if lp: rows.append(dict(line=lp[0], frame=int(e.frame), t=round(lp[1], 3), dir=('heen' if 'heen' in e.stream else 'terug') if '(' in e.stream else e.stream, cls=max(e.votes, key=e.votes.get) if e.votes else '', box=e.box))
    return rows

def match(a, b, df=20, dt=0.15, need_dir=False):
    """Koppelt rijen a aan rijen b (zelfde lijn, dichtbij in tijd en plaats). Geeft lijst (ia, ib)."""
    cand = []
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            if x['line'] == y['line'] and abs(x['frame'] - y['frame']) <= df and abs(x['t'] - y['t']) <= dt and (not need_dir or x['dir'] == y['dir']):
                cand.append((abs(x['frame'] - y['frame']) / df + abs(x['t'] - y['t']) / dt, i, j))
    cand.sort(); ua, ub, out = set(), set(), []
    for _, i, j in cand:
        if i not in ua and j not in ub: ua.add(i); ub.add(j); out.append((i, j))
    return out

def union(frag, variants):
    """variants: {naam: rijen}. Geeft clusters met per cluster de varianten die hem hebben."""
    clusters = []
    for name, rows in variants.items():
        m = dict((i, j) for i, j in match(rows, clusters, df=fsc(frag, 20)))
        for i, r in enumerate(rows):
            if i in m: clusters[m[i]]['in'].append(name)
            else: clusters.append(dict(r, **{'in': [name]}))
    clusters.sort(key=lambda c: (c['line'], c['frame']))
    for i, c in enumerate(clusters): c['id'] = i
    return clusters

def draw(frag, clusters, nvar, out, sc=3, per=3, width=1200, extra=None):
    for name, p1, p2 in LINES[frag]:
        img = np.load(f'{GT}/{frag}_{name}.npy'); K, N = img.shape[:2]
        vs = max(1, round(240 / K)); K = K * vs
        img = cv2.resize(img, (N * sc, K), interpolation=cv2.INTER_NEAREST)
        img = np.vstack([np.zeros((16, img.shape[1], 3), np.uint8), img]); fps = FPS.get(frag, 30.0)
        for s in range(0, N, int(fps)):
            cv2.line(img, (s * sc, 8), (s * sc, 15), (0, 255, 255), 1); cv2.putText(img, str(s), (s * sc + 2, 9), 0, 0.3, (0, 255, 255), 1)
        for c in clusters:
            if c['line'] != name: continue
            x, y = c['frame'] * sc, 16 + int(c['t'] * (K - 1))
            st = c.get('status')
            if st == 'gt' or (st is None and len(c['in']) == nvar): col = (0, 255, 0) if c['dir'] == 'heen' else (255, 0, 255)
            elif st == 'weg': col = (128, 128, 128)
            else: col = (0, 255, 255)
            cv2.circle(img, (x, y), 5, col, 1); cv2.putText(img, str(c['id']), (x + 6, y + 4), 0, 0.38, col, 1)
        bl, K0 = blobs(frag, name)
        for (x, y, w, h, a) in bl:
            hit = any(c['line'] == name and x - 12 <= c['frame'] <= x + w + 12 and y / K0 - 0.08 <= c['t'] <= (y + h) / K0 + 0.08 for c in clusters)
            if not hit:
                cv2.rectangle(img, (x * sc, 16 + y * vs), ((x + w) * sc, 16 + (y + h) * vs), (0, 0, 255), 1)
                cv2.putText(img, f'{x + w // 2}', (x * sc, 16 + y * vs - 2), 0, 0.35, (0, 0, 255), 1)
        for s in range(0, img.shape[1], width):
            cv2.imwrite(f'{out}_{name}_{s // width:02d}.jpg', img[:, s:s + width], [cv2.IMWRITE_JPEG_QUALITY, 90])
    return stack(out, per)
