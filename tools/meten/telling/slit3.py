"""Tijd-plak op volle resolutie (1 beeldpunt per rij, grootste kleurkanaal): slit3.py FRAG... -> gt/FRAG_LINE_full.npy"""
import sys, numpy as np, cv2
from common import *
for frag in sys.argv[1:]:
    cap = cv2.VideoCapture(f'{FRAG}/{frag}.mp4'); H = int(cap.get(4)); W = int(cap.get(3)); samp = {}
    for name, p1, p2 in LINES[frag]:
        P1, P2 = np.array(p1, float), np.array(p2, float); K = int(np.clip(np.hypot(*(P2 - P1)), 20, 1200))
        pts = np.rint(P1[None] + np.linspace(0, 1, K)[:, None] * (P2 - P1)[None]).astype(int); samp[name] = (pts[:, 1].clip(0, H - 1), pts[:, 0].clip(0, W - 1), [])
    while True:
        ok, f = cap.read()
        if not ok: break
        for name, (ys, xs, cols) in samp.items(): cols.append(f[ys, xs].max(1))
    for name, (ys, xs, cols) in samp.items(): np.save(f'{GT}/{frag}_{name}_full.npy', np.stack(cols, 1))
    print(frag, 'ok', flush=True)
