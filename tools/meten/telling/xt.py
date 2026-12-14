"""Lengte-plak langs de verre rijbaan (camera 26): rij = plaats langs de weg, kolom = beeld. python3 xt.py FRAG..."""
import sys, cv2, numpy as np
from common import *
X0, X1 = 640, 1270
def band():
    xs = np.arange(X0, X1); yc = 325 + (xs - 600) * 0.136; hw = 22 + (xs - 600) * 0.03
    return xs, yc, hw
def build(frag):
    xs, yc, hw = band(); cap = cv2.VideoCapture(f'{FRAG}/{frag}.mp4'); cols = []
    mask = np.zeros((720, 1280), bool)
    for x, c, h in zip(xs, yc, hw): mask[int(c - h):int(c + h) + 1, x] = True
    y0, y1 = int((yc - hw).min()), int((yc + hw).max()) + 1; m = mask[y0:y1, X0:X1]
    while True:
        ok, im = cap.read()
        if not ok: break
        g = im[y0:y1, X0:X1].max(2); g = np.where(m, g, 0); cols.append(g.max(0))
    A = np.stack(cols, 1); np.save(f'{GT}/{frag}_xt.npy', A); print(frag, A.shape)
if __name__ == '__main__':
    for f in sys.argv[1:]: build(f)
