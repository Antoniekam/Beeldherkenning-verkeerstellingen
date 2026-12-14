"""Beelden rond een gebied: frv.run(frag, [beelden], (x0,y0,x1,y1), uit, boxes={beeld: [kader]})"""
import cv2, numpy as np
from common import *
def run(frag, frames, roi, out, boxes=None, cols=4, w=480):
    cap = cv2.VideoCapture(f'{FRAG}/{frag}.mp4'); tiles = []; x0, y0, x1, y1 = roi; h = int(w * (y1 - y0) / (x1 - x0))
    for f in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, img = cap.read()
        for nm, a, b in LINES[frag]: cv2.line(img, tuple(map(int, a)), tuple(map(int, b)), (0, 0, 255), 1)
        for b in (boxes or {}).get(f, []): b = [int(v) for v in b]; cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), (0, 255, 255), 2)
        c = cv2.resize(img[y0:y1, x0:x1], (w, h)); cv2.putText(c, str(f), (6, 22), 0, 0.7, (255, 255, 255), 2); tiles.append(c)
    while len(tiles) % cols: tiles.append(np.zeros((h, w, 3), np.uint8))
    cv2.imwrite(out, np.vstack([np.hstack(tiles[k:k + cols]) for k in range(0, len(tiles), cols)])); return out
