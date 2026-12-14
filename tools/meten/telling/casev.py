import sys, json, numpy as np, cv2
from common import *
from lampgroep import lamps, group
def sheet(frag, cases, out, half=60, gap=9, dv=3):
    A = np.load(f'{GT}/{frag}_xt.npy'); D = np.load(f'{GT}/{frag}_derot.npy'); V = np.load(f'{GT}/{frag}_xtv.npy', mmap_mode='r')
    try: gt = sorted(e['frame'] for e in json.load(open(f'{GT}/GT_{frag}.json'))['vehicles'] if e['line'] == 'V')
    except Exception: gt = []
    G = group(lamps(D, 120), gap, dv); tiles = []
    for c in cases:
        a = max(0, c - half); b = a + 2 * half
        x = cv2.resize(cv2.cvtColor(A[150:480, a:b], cv2.COLOR_GRAY2BGR), None, fx=5, fy=1, interpolation=cv2.INTER_NEAREST)
        cv2.line(x, (0, 340 - 150), (x.shape[1], 340 - 150), (0, 255, 255), 1)
        s = cv2.resize(cv2.cvtColor(np.ascontiguousarray(V[120, :, a:b]), cv2.COLOR_GRAY2BGR), None, fx=5, fy=6, interpolation=cv2.INTER_NEAREST)
        d = cv2.resize(cv2.cvtColor(D[:, a:b], cv2.COLOR_GRAY2BGR), None, fx=5, fy=6, interpolation=cv2.INTER_NEAREST)
        for g in G:
            if g['t1'] >= a and g['t0'] < b: cv2.rectangle(d, ((g['t0'] - a) * 5, g['v0'] * 6), ((g['t1'] - a + 1) * 5, (g['v1'] + 1) * 6), (0, 255, 0), 1)
        for f in gt:
            if a <= f < b:
                for im in (x, d): cv2.line(im, ((f - a) * 5 + 2, 0), ((f - a) * 5 + 2, 10), (0, 0, 255), 3)
        cv2.putText(x, f'{c}', (4, 20), 0, 0.6, (0, 255, 0), 2)
        for k in range(0, 2 * half, 10): cv2.putText(d, str((a + k) % 1000), (k * 5, 94), 0, 0.3, (200, 200, 0), 1)
        tiles.append(np.vstack([x, s, d, np.full((8, x.shape[1], 3), 120, np.uint8)]))
    n = 3; rows = [np.hstack(tiles[i:i + n] + [np.zeros_like(tiles[0])] * (n - len(tiles[i:i + n]))) for i in range(0, len(tiles), n)]
    cv2.imwrite(out, np.vstack(rows))
if __name__ == '__main__':
    sheet(sys.argv[1], [int(v) for v in sys.argv[3:]], sys.argv[2])
