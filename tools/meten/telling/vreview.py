"""Nakijkvellen verre rijbaan: per stuk met lampen de lengte-plak (boven) en het lampenbeeld met voertuiggroepen (onder)."""
import sys, json, numpy as np, cv2
from common import *
from lampveh import vehicles
def windows(G, n, W=120):
    out = []; i = 0; G = sorted(G, key=lambda g: g['t0'])
    while i < len(G):
        a = max(0, G[i]['t0'] - 15); j = i
        while j + 1 < len(G) and G[j + 1]['t1'] + 10 <= a + W: j += 1
        out.append(a); i = j + 1
    return out
def sheets(frag, G=None, tag='vr', W=120, fx=3, old=True, marks=None):
    A = np.load(f'{GT}/{frag}_xt.npy'); D = np.load(f'{GT}/{frag}_derot.npy')
    if G is None: G = vehicles(D)
    gt = []
    if old:
        try: gt = sorted(e['frame'] for e in json.load(open(f'{GT}/GT_{frag}.json'))['vehicles'] if e['line'] == 'V')
        except Exception: pass
    tiles = []
    for a in windows(G, A.shape[1], W):
        b = a + W; x = np.zeros((220, W), np.uint8); seg = A[150:590:2, a:b]; x[:, :seg.shape[1]] = seg
        x = cv2.resize(cv2.cvtColor(x, cv2.COLOR_GRAY2BGR), None, fx=fx, fy=1, interpolation=cv2.INTER_NEAREST)
        cv2.line(x, (0, 95), (x.shape[1], 95), (0, 200, 200), 1)
        d = np.zeros((32, W), np.uint8); seg = D[:, a:b]; d[:, :seg.shape[1]] = seg
        d = cv2.resize(cv2.cvtColor(d, cv2.COLOR_GRAY2BGR), None, fx=fx, fy=3, interpolation=cv2.INTER_NEAREST)
        for k, g in enumerate(G):
            if g['t1'] >= a and g['t0'] < b:
                col = (0, 255, 0) if k % 2 else (255, 128, 0)
                cv2.rectangle(d, ((g['t0'] - a) * fx, 2 + (k % 3) * 3), ((g['t1'] - a + 1) * fx, 93 - (k % 3) * 3), col, 1)
                cv2.line(x, ((g['t0'] - a) * fx, 219), ((g['t1'] - a + 1) * fx, 219), col, 3)
                cv2.putText(x, str(g['t0']), ((g['t0'] - a) * fx - 10, 210 - (k % 2) * 12), 0, 0.38, col, 1)
        for f in gt:
            if a <= f < b: cv2.line(x, ((f - a) * fx + 1, 0), ((f - a) * fx + 1, 7), (0, 0, 255), 2)
        for f in (marks or []):
            if a <= f < b: cv2.circle(x, ((f - a) * fx + 1, 95), 5, (255, 0, 255), 1)
        tiles.append(np.vstack([x, d, np.full((6, x.shape[1], 3), 110, np.uint8)])); tiles.append(np.full((tiles[-1].shape[0], 4, 3), 110, np.uint8))
    per = 10; n = 0
    for s in range(0, len(tiles), per * 5):
        rows = []
        for r in range(s, min(len(tiles), s + per * 5), per):
            row = np.hstack(tiles[r:r + per]); full = (W * fx + 4) * 5
            if row.shape[1] < full: row = np.hstack([row, np.zeros((row.shape[0], full - row.shape[1], 3), np.uint8)])
            rows.append(row)
        cv2.imwrite(f'{GT}/{tag}_{frag}_{n:02d}.jpg', np.vstack(rows)); n += 1
    print(frag, len(G), 'groepen', len(tiles) // 2, 'vensters', n, 'vellen')
if __name__ == '__main__': sheets(sys.argv[1])
