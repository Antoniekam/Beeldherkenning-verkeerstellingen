"""Beelden met de sporen van één variant, elk spoor gelabeld met het kandidaatnummer van zijn telling."""
import json, numpy as np, cv2
from common import *
from viewf import frames
from gtbuild import to_rows, match
COLS = [(0, 255, 0), (255, 0, 255), (0, 200, 255), (255, 255, 0), (0, 128, 255), (255, 128, 128), (128, 255, 128), (200, 100, 255)]

def tview(frag, items, runs, clusters, out, half=(150, 110), offs=(-9, -3, 3, 9), per=4, scale=1.15):
    """items: [(clusterid of label, line, frame, t, variant)]; runs: {variant: (events, tracks)}"""
    L = {n: (np.array(a, float), np.array(b, float)) for n, a, b in LINES[frag]}
    lab = {}   # (variant, track_id) -> cluster id
    for v, (ev, tr) in runs.items():
        rows = to_rows(frag, ev); ids = [e.track_id for e in ev if any(e.stream.startswith(n + ' ') for n in L)]
        for i, j in match(rows, clusters): lab[(v, ids[i])] = clusters[j]['id']
    need = sorted({max(0, f + o) for _, _, f, _, _ in items for o in offs}); fr = frames(frag, need); files = []
    H, W = next(iter(fr.values())).shape[:2]; last = max(fr)
    for k in range(0, len(items), per):
        rows_img = []
        for cid, line, f, t, v in items[k:k + per]:
            P1, P2 = L[line]; c = P1 + t * (P2 - P1); x0 = int(np.clip(c[0] - half[0], 0, W - 2 * half[0])); y0 = int(np.clip(c[1] - half[1] * 1.3, 0, H - 2 * half[1]))
            tiles = []
            for o in offs:
                i = min(max(0, f + o), last); im = fr[i].copy()
                cv2.line(im, tuple(P1.astype(int)), tuple(P2.astype(int)), (0, 0, 255), 1)
                for tr in runs[v][1]:
                    h = tr.history
                    if h[0][0] > i + 3 or h[-1][0] < i - 3: continue
                    o2 = min(h, key=lambda q: abs(q[0] - i))
                    if abs(o2[0] - i) > 3: continue
                    b = o2[1].astype(int); cl_id = lab.get((v, tr.id)); col = COLS[tr.id % len(COLS)] if cl_id is not None else (160, 160, 160)
                    cv2.rectangle(im, (b[0], b[1]), (b[2], b[3]), col, 1)
                    cv2.putText(im, str(cl_id) if cl_id is not None else '-', (b[0] + 2, b[1] + 11), 0, 0.42, col, 1)
                tl = im[y0:y0 + 2 * half[1], x0:x0 + 2 * half[0]]; cv2.putText(tl, f'{cid}:{v} f{i}', (3, 2 * half[1] - 5), 0, 0.42, (0, 255, 255), 1); tiles.append(tl)
            rows_img.append(np.hstack(tiles))
        img = np.vstack(rows_img)
        if scale != 1: img = cv2.resize(img, None, fx=scale, fy=scale)
        fn = f'{out}_{k // per}.jpg'; cv2.imwrite(fn, img, [cv2.IMWRITE_JPEG_QUALITY, 88]); files.append(fn)
    return files
