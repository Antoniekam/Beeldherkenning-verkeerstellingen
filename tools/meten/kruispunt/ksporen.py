"""Sporen uit opgeslagen detecties: tracks(frag) -> lijst Track (alle, ook ongeteld)."""
import sys, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'telling'))
from common import *
import numpy as np, cv2
from verkeerstelling.tracker import Tracker
from verkeerstelling.counting import anchor
FPS = {'k02a': 25.0, 'k02b': 25.0, 'rba': 25.0, 'rbb': 25.0, 'rbc': 25.0, 'rbd': 25.0, 'rbe': 25.0, 'rbf': 25.0, 'rbh': 25.0, 'rbi': 25.0, 'rbj': 25.0, 'rbm': 25.0, 'rbk': 25.0, 'rbn': 25.0, 'rbo': 25.0, 'rbp': 25.0, 'rbq': 25.0, 'rbr': 25.0, 'rbs': 25.0, 'rbt': 25.0, 'rbg': 25.0}
def fps_of(frag): return FPS.get(frag, 30.0)
def tracks(frag, model='yolox_s', stride=1, confidence=0.25, **kw):
    z = np.load(f'{CACHE}/{frag}_{model}.npz'); det, n = z['det'], int(z['n']); fps = fps_of(frag)
    tr = Tracker(high_thr=max(confidence, 0.3), max_missed=max(8, int(1.5 * fps / stride)), **kw)
    det = det[np.argsort(det[:, 0], kind='stable')]; starts = np.searchsorted(det[:, 0], np.arange(n + 1)); out = []
    for idx in range(0, n, stride):
        d = det[starts[idx]:starts[idx + 1]]
        _, fin = tr.update(idx, d[:, 1:5], d[:, 5], d[:, 6].astype(int)); out += fin
    out += tr.flush(); return [t for t in out if t.hits >= 3], n
def frame(frag, i):
    cap = cv2.VideoCapture(f'{FRAG}/{frag}.mp4'); cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, f = cap.read(); return f
if __name__ == '__main__':
    frag = sys.argv[1]; ts, n = tracks(frag); img = frame(frag, 100); rng = np.random.default_rng(0)
    for t in ts:
        pts = np.array([anchor(o[1]) for o in t.history], np.int32)
        if np.hypot(*(pts[-1] - pts[0])) < 40: continue
        col = tuple(int(c) for c in rng.integers(60, 255, 3))
        cv2.polylines(img, [pts], False, col, 1, cv2.LINE_AA); cv2.circle(img, tuple(pts[0]), 4, (0, 255, 0), -1); cv2.circle(img, tuple(pts[-1]), 4, (0, 0, 255), -1)
    cv2.imwrite(f'{frag}_tracks.jpg', img); print(len(ts), 'sporen')
