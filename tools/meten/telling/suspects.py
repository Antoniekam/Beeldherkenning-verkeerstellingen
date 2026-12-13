"""Bewegingsvlekken in de tijd-plak die geen telling hebben (verdacht = mogelijk gemist), en tellingen zonder vlek."""
import numpy as np, cv2
from common import *
from runcount import linepos, FPS

def blobs(frag, name, thr=22, min_area=40):
    img = np.load(f'{GT}/{frag}_{name}.npy').astype(np.int16)
    K, N = img.shape[:2]
    # achtergrond per rij: lopende mediaan over tijd (belichting verandert)
    g = img.max(2) if img.ndim == 3 else img
    bg = np.empty_like(g); win = 900
    for s in range(0, N, 300):
        a, b = max(0, s + 150 - win // 2), min(N, s + 150 + win // 2)
        bg[:, s:s + 300] = np.median(g[:, a:b], axis=1, keepdims=True)
    d = (np.abs(g - bg) > thr).astype(np.uint8)
    d = cv2.morphologyEx(d, cv2.MORPH_CLOSE, np.ones((5, 7), np.uint8))
    d = cv2.morphologyEx(d, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(d)
    return [(int(st[i, 0]), int(st[i, 1]), int(st[i, 2]), int(st[i, 3]), int(st[i, 4])) for i in range(1, n) if st[i, 4] >= min_area], K

def unmatched(frag, events, margin_f=12, margin_k=0.08):
    res = {}
    for name, p1, p2 in LINES[frag]:
        bl, K = blobs(frag, name)
        evs = [(e.frame, linepos(frag, e)[1]) for e in events if e.stream.startswith(name + ' ')]
        out = []
        for (x, y, w, h, a) in bl:
            hit = any(x - margin_f <= f <= x + w + margin_f and y / K - margin_k <= t <= (y + h) / K + margin_k for f, t in evs)
            if not hit: out.append((x + w / 2, (y + h / 2) / K, f'?{len(out)}', (0, 0, 255), (x, y, w, h, a)))
        res[name] = out
    return res
