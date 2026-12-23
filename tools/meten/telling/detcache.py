"""Detecties per beeld opslaan: detcache.py FRAGMENT MODEL [STRIDE] [w] -> cache/FRAG_MODEL.npz

Met w erachter kijkt het model ook in de kijkvensters rond de tellijnen (cache/FRAG_MODELw.npz)."""
import sys, time, numpy as np, cv2
from common import *
from verkeerstelling.detector import Detector, line_windows
from verkeerstelling.counting import CountLine
frag, model = sys.argv[1], sys.argv[2]; stride = int(sys.argv[3]) if len(sys.argv) > 3 else 1
d = Detector(model, conf=0.05); win = None; wtag = 'w' if 'w' in sys.argv[4:] else ''
cap = cv2.VideoCapture(f'{FRAG}/{frag}.mp4'); i = 0; rows = []; t0 = time.time()
while True:
    if i % stride:
        if not cap.grab(): break
        i += 1; continue
    ok, f = cap.read()
    if not ok: break
    if win is None: win = line_windows([CountLine(*l) for l in LINES[frag]], f.shape) if wtag else []
    r = d.detect(f, win)
    for b, s, c in zip(r.boxes, r.scores, r.classes): rows.append((i, *b, s, c))
    i += 1
np.savez_compressed(f'{CACHE}/{frag}_{model}{wtag}.npz', det=np.array(rows, np.float32).reshape(-1, 7), n=i, stride=stride)
print(frag, model + wtag, win, i, 'frames', f'{i/stride/(time.time()-t0):.1f} det/s', flush=True)
