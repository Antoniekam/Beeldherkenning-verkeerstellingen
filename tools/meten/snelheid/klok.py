"""Vergelijkt de beeldsnelheid in het bestand met de klok die de camera in beeld zet (zwart vak bovenin)."""
import sys, cv2, numpy as np
f, secs = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 120
start = float(sys.argv[3]) if len(sys.argv) > 3 else 0
cap = cv2.VideoCapture(f); fps = cap.get(cv2.CAP_PROP_FPS)
cap.set(cv2.CAP_PROP_POS_FRAMES, int(start * fps))
ok, fr = cap.read(); H, W = fr.shape[:2]
g0 = cv2.cvtColor(fr[: int(H * .08)], cv2.COLOR_BGR2GRAY)
blk = g0 < 25
rows = np.where(blk.mean(1) > 0.08)[0]
r0, r1 = rows.min(), rows.max()
cols = np.where(blk[r0:r1 + 1].mean(0) > 0.3)[0]
c0, c1 = cols.min(), cols.max()
# rechter 45% van het vak: tijd en datum
c0 = int(c1 - 0.45 * (c1 - c0))
band = lambda im: cv2.cvtColor(im[r0:r1 + 1, c0:c1 + 1], cv2.COLOR_BGR2GRAY) > 128
prev = band(fr); ticks = []; i = 0
while i < secs * fps:
    ok, fr = cap.read(); i += 1
    if not ok: break
    b = band(fr); d = (b != prev).sum(); prev = b
    if d > 0.004 * b.size: ticks.append(i)
t = [ticks[0]]
for x in ticks[1:]:
    if x - t[-1] > max(2, fps * 0.4): t.append(x)
t = np.array(t); n = len(t) - 1; dd = np.diff(t)
print(f"{f.split('/')[-1]}: vak {r0}-{r1},{c0}-{c1}; fps bestand {fps:.3f}; klok {n} s in {t[-1]-t[0]} beelden = "
      f"{(t[-1]-t[0])/n:.3f} beelden/klokseconde; per seconde p5 {np.percentile(dd,5):.0f} p50 {np.median(dd):.0f} p95 {np.percentile(dd,95):.0f}")
