"""Verzamelt per gevolgd object de scherpste uitsnede uit een clip (voor labelen en evaluatie)."""
import sys, json, os, cv2, numpy as np
sys.path.insert(0, '/home/claude/verkeerstellingen')
import onnxruntime as ort
from verkeerstelling.detector import Detector
from verkeerstelling.tracker import Tracker
from verkeerstelling.counting import track_speed
video, start, n, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
os.makedirs(out, exist_ok=True)
det = Detector('/home/claude/testdata/yolox_s.onnx', conf=0.1)
cap = cv2.VideoCapture(video); fps = cap.get(5) or 25; stride = max(1, round(fps/10))
cap.set(1, start)
tr = Tracker(max_missed=int(1.5*fps/stride)); best = {}; meta = []
name = os.path.splitext(os.path.basename(video))[0]
def crop(frame, b, pad):
    h, w = frame.shape[:2]; bw, bh = b[2]-b[0], b[3]-b[1]
    x1, y1 = int(max(0, b[0]-pad*bw)), int(max(0, b[1]-pad*bh)); x2, y2 = int(min(w, b[2]+pad*bw)), int(min(h, b[3]+pad*bh))
    return frame[y1:y2, x1:x2].copy()
def close(t):
    if t.hits < 6 or t.id not in best: return
    q, c, f, b = best[t.id]
    h = t.history; move = np.hypot(*( (h[-1][1][:2]+h[-1][1][2:])/2 - (h[0][1][:2]+h[0][1][2:])/2 ))
    if move < 40 or min(b[2]-b[0], b[3]-b[1]) < 24: return   # stilstaand of te klein
    fn = f"{name}_t{t.id:05d}.jpg"; cv2.imwrite(os.path.join(out, fn), c, [cv2.IMWRITE_JPEG_QUALITY, 92])
    votes = {}
    for _,_,s,k in h: votes[k] = votes.get(k,0)+s
    meta.append(dict(file=fn, video=name, frame=f, box=[float(v) for v in b], votes={str(k):round(v,2) for k,v in votes.items()}, hits=t.hits, speed=track_speed(t, fps)))
for i in range(n):
    idx = start+i
    if i % stride:
        if not cap.grab(): break
        continue
    ok, frame = cap.read()
    if not ok: break
    d = det.detect(frame); H, W = frame.shape[:2]
    tracks, fin = tr.update(idx, d.boxes, d.scores, d.classes)
    for t in tracks:
        if t.missed == 0 and t.history[-1][0] == idx:
            b = t.history[-1][1]; s = t.history[-1][2]
            inside = b[0] > 4 and b[1] > 4 and b[2] < W-4 and b[3] < H-4
            q = (b[2]-b[0])*(b[3]-b[1])*s*(1.0 if inside else 0.3)
            if t.id not in best or q > best[t.id][0]*1.15:
                best[t.id] = (q, crop(frame, b, 0.08), idx, b.copy())
    for t in fin: close(t); best.pop(t.id, None)
for t in tr.flush(): close(t)
json.dump(meta, open(os.path.join(out, name+'.json'), 'w'))
print(name, len(meta))
