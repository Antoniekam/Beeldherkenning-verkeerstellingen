"""Verre rijbaan camera 26 rechtgetrokken: vol[x, v, t], x = plaats langs de weg (XA..XB), v = plaats dwars (NV vakjes). python3 xtv.py FRAG..."""
import sys, cv2, numpy as np
from common import *
XA, XB, NV, REF = 860, 1080, 32, 980
def maps():
    xs = np.arange(XA, XB, dtype=np.float32); yc = 325 + (xs - 600) * 0.136; hw = 22 + (xs - 600) * 0.03
    vf = np.linspace(-1, 1, NV, dtype=np.float32)
    my = yc[:, None] + vf[None, :] * hw[:, None]; mx = np.repeat(xs[:, None], NV, 1)
    return mx, my
def build(frag):
    mx, my = maps(); cap = cv2.VideoCapture(f'{FRAG}/{frag}.mp4'); out = []; ker = np.ones((3, 1), np.uint8)
    while True:
        ok, im = cap.read()
        if not ok: break
        g = cv2.dilate(im[280:520, XA - 2:XB + 2].max(2), ker)
        out.append(cv2.remap(g, mx - (XA - 2), my - 280, cv2.INTER_NEAREST))
    V = np.stack(out, 2); np.save(f'{GT}/{frag}_xtv.npy', V); print(frag, V.shape)
if __name__ == '__main__':
    for f in sys.argv[1:]: build(f)
