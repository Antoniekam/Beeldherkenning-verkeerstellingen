"""Bekijk samenvoegingen: welke tellingen zijn opgegaan in een andere, met beide sporen in beeld.

    python mergeview.py x61 yolox_s          -> gt/mv_x61_N.jpg (geel = weggevallen, groen = gebleven)
    python mergeview.py x27n yolox_m 0.5     nachtbeeld lichter maken
"""
import cv2, numpy as np, sys
from common import *; from runcount import count, FPS
def merged(frag, model='yolox_s', stride=None):
    """Telt het fragment en geeft (tellingen, [(weggevallen telling, telling die bleef)], sporen)."""
    on, tr = count(frag, model=model, stride=stride, ret_tracks=True)
    return on, [(d, k) for k, d in count.last.merges], {t.id: {h[0]: h[1] for h in t.history} for t in tr}
def sheet(frag, pairs, T, out, gamma=1.0, W=420, per=4):
    cap = cv2.VideoCapture(f'{FRAG}/{frag}.mp4'); outs = []; rows = []
    for n, (g, p) in enumerate(pairs):
        ids = [g.track_id] + ([p.track_id] if p else []); f0 = min(g.frame, p.frame if p else g.frame); f1 = max(g.frame, p.frame if p else g.frame)
        fr = sorted({f for i in ids for f in T[i] if f0 - 12 <= f <= f1 + 12}); fr = [fr[int(k)] for k in np.linspace(0, len(fr) - 1, 4)] if len(fr) >= 4 else fr
        B = np.array([T[i][f] for i in ids for f in fr if f in T[i]]); x0, y0, x1, y1 = B[:, 0].min() - 60, B[:, 1].min() - 60, B[:, 2].max() + 60, B[:, 3].max() + 60
        tiles = []
        for f in fr:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, img = cap.read()
            if not ok: continue
            if gamma != 1.0: img = (255 * (img / 255.0) ** gamma).astype(np.uint8)
            for nm, a, b in LINES[frag]: cv2.line(img, tuple(map(int, a)), tuple(map(int, b)), (0, 0, 255), 1)
            for i, col in zip(ids, ((0, 255, 255), (0, 255, 0))):
                if f in T[i]: b = [int(v) for v in T[i][f]]; cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), col, 2)
            H, Wd = img.shape[:2]; c = img[max(0, int(y0)):min(H, int(y1)), max(0, int(x0)):min(Wd, int(x1))]
            c = cv2.resize(c, (W, 260)); cv2.putText(c, f'{n}: f{f}', (6, 20), 0, 0.6, (255, 255, 255), 2); tiles.append(c)
        while len(tiles) < 4: tiles.append(np.zeros((260, W, 3), np.uint8))
        rows.append(np.hstack(tiles))
        if len(rows) == per or n == len(pairs) - 1:
            o = f'{out}_{len(outs)}.jpg'; cv2.imwrite(o, np.vstack(rows)); outs.append(o); rows = []
    return outs
if __name__ == '__main__':
    frag, model = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else 'yolox_s'
    on, pairs, T = merged(frag, model)
    print(frag, len(on), 'tellingen,', len(pairs), 'samengevoegd')
    print(sheet(frag, pairs, T, f'{GT}/mv_{frag}', gamma=float(sys.argv[3]) if len(sys.argv) > 3 else 1.0))
