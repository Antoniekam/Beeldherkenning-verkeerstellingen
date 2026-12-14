"""Tellingen in beeld: evview.run(frag, [(lijn, beeld)], uit) -> tegel per telling met eigen kader (geel) en beeld breed."""
import cv2, numpy as np
from common import *; from runcount import count
def run(frag, items, out, stride=1, model='yolox_s', cols=4, pad=260, rows=None):
    ev = rows if rows is not None else count(frag, stride=stride, model=model); cap = cv2.VideoCapture(f'{FRAG}/{frag}.mp4'); tiles = []
    for line, fr in items:
        m = [e for e in ev if e.frame == fr and e.stream.startswith(line + ' ')] if not isinstance(fr, tuple) else []
        f = fr if not isinstance(fr, tuple) else fr[0]
        cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, img = cap.read(); H, W = img.shape[:2]
        for nm, a, b in LINES[frag]: cv2.line(img, tuple(map(int, a)), tuple(map(int, b)), (0, 0, 255), 1)
        boxes = [e.box for e in m] or ([fr[1]] if isinstance(fr, tuple) else [])
        for b in boxes: b = [int(v) for v in b]; cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), (0, 255, 255), 2)
        if boxes: b = boxes[0]; cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2; s = max(pad, 0.9 * max(b[2] - b[0], b[3] - b[1]))
        else: cx, cy, s = W / 2, H / 2, max(W, H)
        x0, y0, x1, y1 = int(max(0, cx - 1.4 * s)), int(max(0, cy - s)), int(min(W, cx + 1.4 * s)), int(min(H, cy + s))
        c = cv2.resize(img[y0:y1, x0:x1], (420, 300)); cv2.putText(c, f'{line} {f} {m[0].stream.split()[-1] if m else ""}', (6, 22), 0, 0.6, (255, 255, 255), 2); tiles.append(c)
    while len(tiles) % cols: tiles.append(np.zeros((300, 420, 3), np.uint8))
    cv2.imwrite(out, np.vstack([np.hstack(tiles[k:k + cols]) for k in range(0, len(tiles), cols)])); return out
