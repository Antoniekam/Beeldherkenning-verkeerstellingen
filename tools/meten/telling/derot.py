"""Lampen op de verre rijbaan: alleen licht dat over 160 px weg meebeweegt blijft over. D[v, t] op de plaats van de tellijn."""
import numpy as np, cv2
from common import *
from xtv import XA, REF
LAGS = {-80: (2, 5), -40: (1, 3), 0: (0, 0), 40: (-3, -1), 80: (-4, -2)}
def derot(frag, half=6):
    V = np.load(f'{GT}/{frag}_xtv.npy'); nx, nv, nt = V.shape; D = None; r = REF - XA
    for d, (a, b) in LAGS.items():
        s = V[r + d - half:r + d + half + 1].max(0)                      # (v, t)
        p = np.pad(s, ((1, 1), (0, 0))); s = np.maximum(np.maximum(p[:-2], p[2:]), s)
        m = np.zeros_like(s)
        for k in range(a, b + 1): m = np.maximum(m, np.roll(s, -k, 1))
        D = m if D is None else np.minimum(D, m)
    return D
if __name__ == '__main__':
    import sys, json
    frag = sys.argv[1]; D = derot(frag); np.save(f'{GT}/{frag}_derot.npy', D)
    gt = [e['frame'] for e in json.load(open(f'{GT}/GT_{frag}.json'))['vehicles'] if e['line'] == 'V'] if len(sys.argv) > 2 else []
    W = 450
    for i in range(int(sys.argv[3]) if len(sys.argv) > 3 else 4):
        rows = []
        for j in range(6):
            a = (i * 6 + j) * W; im = cv2.cvtColor(D[:, a:a + W], cv2.COLOR_GRAY2BGR); im = cv2.resize(im, None, fx=4, fy=3, interpolation=cv2.INTER_NEAREST)
            for f in gt:
                if a <= f < a + W: cv2.line(im, ((f - a) * 4 + 2, 0), ((f - a) * 4 + 2, 8), (0, 0, 255), 2)
            cv2.putText(im, str(a), (3, 92), 0, 0.5, (0, 255, 0), 1); rows.append(im); rows.append(np.full((6, im.shape[1], 3), 90, np.uint8))
        cv2.imwrite(f'{GT}/dr_{frag}_{i:02d}.jpg', np.vstack(rows))
