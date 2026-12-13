"""viewf.py FRAG FRAME[,FRAME..] [x1,y1,x2,y2] [model] : beeld(en) met detecties en tellijnen"""
import sys, numpy as np, cv2
from common import *
def frames(frag, idxs):
    cap = cv2.VideoCapture(f'{FRAG}/{frag}.mp4'); out = {}; i = 0; want = set(idxs); last = max(idxs)
    while i <= last:
        ok, f = cap.read()
        if not ok: break
        if i in want: out[i] = f
        i += 1
    return out
def render(frag, idxs, roi=None, model='yolox_s', minscore=0.1, scale=None, out=None, lines=None):
    det = np.load(f'{CACHE}/{frag}_{model}.npz')['det'] if model else np.zeros((0, 7))
    fr = frames(frag, idxs); ims = []
    for i in idxs:
        f = fr[i].copy()
        for name, p1, p2 in (lines or LINES.get(frag, [])): cv2.line(f, p1, p2, (0, 0, 255), 1)
        for d in det[(det[:, 0] == i) & (det[:, 5] >= minscore)]:
            x1, y1, x2, y2 = d[1:5].astype(int); c = (0, 255, 0) if d[5] >= 0.3 else (0, 200, 255)
            cv2.rectangle(f, (x1, y1), (x2, y2), c, 1); cv2.putText(f, f'{int(d[6])}:{d[5]:.2f}', (x1, y1 - 2), 0, 0.4, c, 1)
        if roi: f = f[roi[1]:roi[3], roi[0]:roi[2]]
        cv2.putText(f, str(i), (4, 16), 0, 0.5, (255, 255, 0), 1); ims.append(f)
    cols = 2 if len(ims) > 1 else 1
    rows = [np.hstack(ims[r:r + cols] + [np.zeros_like(ims[0])] * (cols - len(ims[r:r + cols]))) for r in range(0, len(ims), cols)]
    img = np.vstack(rows)
    if scale: img = cv2.resize(img, None, fx=scale, fy=scale)
    out = out or f'{GT}/view_{frag}.jpg'; cv2.imwrite(out, img); return out
if __name__ == '__main__':
    roi = [int(v) for v in sys.argv[3].split(',')] if len(sys.argv) > 3 and sys.argv[3] else None
    print(render(sys.argv[1], [int(v) for v in sys.argv[2].split(',')], roi, sys.argv[4] if len(sys.argv) > 4 else 'yolox_s'))
