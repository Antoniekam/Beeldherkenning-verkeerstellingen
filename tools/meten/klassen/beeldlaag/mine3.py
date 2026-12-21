"""mine3.py VIDEO UITMAP [fps]: 1 beeld/s, detecties -> uitsnedes + data.json. Auto's (klasse 2) alleen elk 4e beeld."""
import sys, os, json, subprocess, numpy as np, cv2
sys.path.insert(0, '/home/user/beeldherkenning-verkeerstellingen'); os.environ['LOCALAPPDATA'] = '/home/user/work/models'
from verkeerstelling.detector import Detector
video, out = sys.argv[1], sys.argv[2]; fps = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
os.makedirs(out + '/crops', exist_ok=True)
cap = cv2.VideoCapture(video); w, h = int(cap.get(3)), int(cap.get(4)); cap.release()
vf = f'fps={fps}'
if w > 1920: s = 1920 / w; w, h = 1920, int(h * s) // 2 * 2; vf += f',scale={w}:{h}'
det = Detector('yolox_s', conf=0.3)
p = subprocess.Popen(['ffmpeg', '-loglevel', 'error', '-skip_frame', 'nokey', '-i', video, '-vf', vf, '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'], stdout=subprocess.PIPE)
rows = []; n = 0; first = None
while True:
    buf = p.stdout.read(w * h * 3)
    if len(buf) < w * h * 3: break
    frame = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    if n == 5: cv2.imwrite(out + '/frame.jpg', frame)
    d = det.detect(frame)
    for box, score, cls in zip(d.boxes, d.scores, d.classes):
        cls = int(cls)
        if cls not in (0, 1, 2, 3, 5, 7): continue
        if cls == 2 and n % 4: continue
        x1, y1, x2, y2 = [int(v) for v in box]; bw, bh = x2 - x1, y2 - y1
        if max(bw, bh) < (40 if cls in (0, 1, 3) else 56) or x1 < 3 or y1 < 3 or x2 > w - 4 or y2 > h - 4: continue
        m = int(0.06 * max(bw, bh)); crop = frame[max(0, y1 - m):y2 + m, max(0, x1 - m):x2 + m]
        name = f'{n:05d}_{len(rows)}.jpg'; cv2.imwrite(f'{out}/crops/{name}', crop)
        rows.append(dict(f=name, t=n / fps, cls=cls, score=float(score), box=[x1, y1, x2, y2]))
    n += 1
json.dump(dict(video=os.path.basename(video), w=w, h=h, n=n, rows=rows), open(f'{out}/data.json', 'w')); print(os.path.basename(video), n, 'beelden', len(rows), 'uitsnedes', flush=True)
