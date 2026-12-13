"""Draait het programma op een fragment en maakt per tellijn tijd-plak-beelden met de tellingen erop."""
import sys, json, os, cv2, numpy as np
os.environ.setdefault('LOCALAPPDATA', '/home/claude/gt/appdata')
sys.path.insert(0, '/home/claude/verkeerstellingen')
from verkeerstelling.project import Project
from verkeerstelling.counting import CountLine, anchor
from verkeerstelling.classifier import Classifier
from verkeerstelling import pipeline
video, lines, out = sys.argv[1], eval(sys.argv[2]), sys.argv[3]
import shutil; shutil.rmtree(os.path.splitext(video)[0] + '_telling', ignore_errors=True)
p = Project.for_video(video); p.lines = [CountLine(*l) for l in lines]; p.events = []
for k, v in (json.loads(os.environ.get('SET', '{}'))).items(): setattr(p.settings, k, v)
spd = pipeline.run(p, classifier=Classifier('/home/claude/work/clip_vision.onnx'))
json.dump([e.to_dict() for e in p.events], open(out + '_events.json', 'w'))
cap = cv2.VideoCapture(video); n = int(cap.get(7)); fps = cap.get(5)
samp = {}
for L in p.lines:
    P1, P2 = np.array(L.p1, float), np.array(L.p2, float); K = int(min(420, max(200, np.hypot(*(P2 - P1)) * 0.6)))
    ts = np.linspace(0, 1, K); samp[L.name] = ((P1[None] + ts[:, None] * (P2 - P1)[None]).astype(int), K, P1, P2, [])
while True:
    ok, f = cap.read()
    if not ok: break
    for name, (pts, K, P1, P2, cols) in samp.items(): cols.append(f[pts[:, 1], pts[:, 0]])
SC, W = int(os.environ.get('SC', 2)), 1500
for name, (pts, K, P1, P2, cols) in samp.items():
    img = np.stack(cols, 1); img = cv2.resize(img, (img.shape[1] * SC, K), interpolation=cv2.INTER_NEAREST)
    ev = [e for e in p.events if e.stream.startswith(name)]
    for e in ev:
        a = np.array(anchor(e.box)); t = float(np.clip(np.dot(a - P1, P2 - P1) / np.dot(P2 - P1, P2 - P1), 0, 1))
        x, y = e.frame * SC, int(t * (K - 1)); col = (0, 255, 0) if 'heen' in e.stream else (255, 0, 255)
        cv2.circle(img, (x, y), 7, col, 2); cv2.putText(img, str(e.id), (x + 8, y + 4), 0, 0.45, col, 1)
    for s in range(0, img.shape[1], int(fps * SC * 5)):   # maatstreep elke 5 s
        cv2.line(img, (s, 0), (s, 6), (0, 255, 255), 2)
    for s in range(0, img.shape[1], W):
        cv2.imwrite(f'{out}_{name}_{s // W}.jpg', img[:, s:s + W], [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(name, len(ev), 'tellingen', dict(__import__('collections').Counter(e.stream for e in ev)), 'strips', -(-img.shape[1] // W))
print(f'{spd:.1f} fps')
