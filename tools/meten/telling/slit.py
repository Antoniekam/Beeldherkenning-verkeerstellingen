"""Tijd-plak per tellijn: slit.py FRAGMENT -> gt/FRAG_LINE.npy (K x N x 3), en twee evenwijdige lijnen voor de rijrichting."""
import sys, numpy as np, cv2
from common import *
frag = sys.argv[1]
cap = cv2.VideoCapture(f'{FRAG}/{frag}.mp4')
samp = {}
for name, p1, p2 in LINES[frag]:
    P1, P2 = np.array(p1, float), np.array(p2, float); L = np.hypot(*(P2 - P1)); K = int(min(400, L * 0.6))
    ts = np.linspace(0, 1, K); pts = (P1[None] + ts[:, None] * (P2 - P1)[None])
    nrm = np.array([-(P2 - P1)[1], (P2 - P1)[0]]) / L   # normaal: kant 'heen' (side>0)
    samp[name] = [pts.astype(int), (pts + 12 * nrm).astype(int), (pts - 12 * nrm).astype(int), [], [], []]
H = int(cap.get(4)); W = int(cap.get(3))
while True:
    ok, f = cap.read()
    if not ok: break
    for name, (a, b, c, ca, cb, cc) in samp.items():
        for pts, cols in ((a, ca), (b, cb), (c, cc)):
            cols.append(f[pts[:, 1].clip(0, H - 1), pts[:, 0].clip(0, W - 1)])
for name, (a, b, c, ca, cb, cc) in samp.items():
    np.save(f'{GT}/{frag}_{name}.npy', np.stack(ca, 1))
    np.save(f'{GT}/{frag}_{name}_plus.npy', np.stack(cb, 1)[:, :, 1])
    np.save(f'{GT}/{frag}_{name}_min.npy', np.stack(cc, 1)[:, :, 1])
    print(frag, name, np.stack(ca, 1).shape)
