"""Lastige clusters verre rijbaan groot: lengte-plak, lampenbeeld met groepen, en videobeelden van de rijbaan."""
import sys, json, numpy as np, cv2
from common import *
from vclus import clusters
def panel(frag, c, A, D, cap, G, fx=6, Wmax=125):
    a = max(0, c['t0'] - 12); b = min(A.shape[1], max(c['t1'] + 12, a + 50)); b = min(b, a + Wmax)
    x = cv2.resize(cv2.cvtColor(A[150:590, a:b], cv2.COLOR_GRAY2BGR), None, fx=fx, fy=1, interpolation=cv2.INTER_NEAREST)
    cv2.line(x, (0, 190), (x.shape[1], 190), (0, 200, 200), 1)
    d = cv2.resize(cv2.cvtColor(D[:, a:b], cv2.COLOR_GRAY2BGR), None, fx=fx, fy=5, interpolation=cv2.INTER_NEAREST)
    for k, g in enumerate(G):
        if g['t1'] >= a and g['t0'] < b:
            col = (0, 255, 0) if k % 2 else (255, 128, 0)
            cv2.rectangle(d, ((g['t0'] - a) * fx, 2 + (k % 3) * 4), ((g['t1'] - a + 1) * fx, 157 - (k % 3) * 4), col, 1)
            cv2.putText(x, str(g['t0']), ((g['t0'] - a) * fx - 10, 436 - (k % 2) * 14), 0, 0.45, col, 1)
    for k in range(0, b - a, 5): cv2.putText(d, str((a + k) % 1000), (k * fx, 158), 0, 0.3, (0, 220, 220), 1)
    left = np.vstack([x, d]); H = left.shape[0]; crops = []
    fs = list(range(c['t0'] + 2, min(c['t1'] + 8, a + Wmax), 6))[:16]
    for f in fs:
        cap.set(1, f); ok, im = cap.read()
        if not ok: continue
        cr = im[325:455, 640:1280].copy(); cv2.line(cr, (975 - 640, 25), (986 - 640, 125), (0, 255, 255), 1)
        cv2.putText(cr, str(f), (4, 14), 0, 0.45, (0, 255, 0), 1); crops.append(cr)
    cols = []
    n = (len(crops) + 1) // 2 if len(crops) > 4 else 4
    for i in range(0, len(crops), n):
        col = np.vstack(crops[i:i + n]); cols.append(col)
    HH = max([H] + [c.shape[0] for c in cols]); pad = lambda m: np.vstack([m, np.zeros((HH - m.shape[0], m.shape[1], 3), np.uint8)]); p = np.hstack([pad(left)] + [pad(c) for c in cols]); cv2.putText(p, f"{c['t0']}-{c['t1']}", (4, 16), 0, 0.5, (0, 255, 0), 1)
    return p
def run(frag, only=None, tag="vz", per=1):
    C, G = clusters(frag); A = np.load(f'{GT}/{frag}_xt.npy'); D = np.load(f'{GT}/{frag}_derot.npy'); cap = cv2.VideoCapture(f'{FRAG}/{frag}.mp4')
    todo = [c for c in C if not c['simple']] if only is None else [c for c in C if any(c['t0'] - 5 <= t <= c['t1'] + 5 for t in only)]
    P = [panel(frag, c, A, D, cap, G) for c in todo]; n = 0
    for i in range(0, len(P), per):
        W = max(p.shape[1] for p in P[i:i + per]); cv2.imwrite(f'{GT}/{tag}_{frag}_{n:02d}.jpg', np.vstack([np.hstack([p, np.zeros((p.shape[0], W - p.shape[1], 3), np.uint8)]) for p in P[i:i + per]] )); n += 1
    print(len(P), 'clusters', n, 'vellen')
if __name__ == '__main__': run(sys.argv[1], [int(v) for v in sys.argv[2:]] or None)
