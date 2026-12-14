"""Evenwijdige tijd-plakken naast de tellijn (afstand d langs de normaal), zelfde bemonstering als de app. python3 slit5.py FRAG..."""
import sys, cv2, numpy as np
from common import *
OFFS = (-80, -40, 0, 40, 80); THICK = (-4, -2, 0, 2, 4)
def pts(l, d, h, w):
    p1, p2 = np.array(l[1], float), np.array(l[2], float); v = p2 - p1; n = np.array([-v[1], v[0]]) / np.hypot(*v)
    k = int(np.clip(np.hypot(*v), 20, 1200)); P = np.rint(p1[None] + np.linspace(0, 1, k)[:, None] * v[None] + n[None] * d).astype(int)
    return P[:, 1].clip(0, h - 1), P[:, 0].clip(0, w - 1)
def build(frag):
    cap = cv2.VideoCapture(f'{FRAG}/{frag}.mp4'); h, w = int(cap.get(4)), int(cap.get(3))
    S = {(l[0], d): ([pts(l, d + e, h, w) for e in THICK], []) for l in LINES[frag] for d in OFFS}
    while True:
        ok, im = cap.read()
        if not ok: break
        for P, cols in S.values(): cols.append(np.max([im[ys, xs].max(1) for ys, xs in P], 0))
    for (name, d), (_, cols) in S.items(): np.save(f'{GT}/{frag}_{name}_thick{d}.npy', np.stack(cols, 1))
    print(frag, 'klaar')
if __name__ == '__main__':
    for f in sys.argv[1:]: build(f)
