"""vote1.py DEEL N [alle]: haalt rond elke gelabelde uitsnede (blinde camera's, of alle zware) het hele spoor van het
voertuig op (6 s, 12,5 beelden/s, zelfde detector) en bewaart per seconde de scherpste uitsnede, zoals de tool dat doet."""
import sys, os, json, subprocess, numpy as np, cv2
sys.path.insert(0, '/home/user/work/t'); os.environ['LOCALAPPDATA'] = '/home/user/work/models'
import ft3; R = ft3.R
from verkeerstelling.detector import Detector
from verkeerstelling.pipeline import best_crop
W = '/home/user/work'; V = '/mnt/user-data/uploads/Claude-testbeelden/train-1217/'
part, N = int(sys.argv[1]), int(sys.argv[2]); mode = sys.argv[3] if len(sys.argv) > 3 else 'blind'
it = [r for r in ft3.items() if r['src'] == 'nieuw']
from verkeerstelling import categories as cat
SKIP = {cat.FINE.index(c) for c in ('Personenauto', 'Fiets', 'Voetganger', 'Bestelauto', 'Bus', 'Brom-/snorfiets', 'Motor')}
it = [r for r in it if (R.blind(r['cam']) if mode == 'blind' else (not R.blind(r['cam']) and r['y'] not in SKIP))]
FPS = 12.5 if mode == 'blind' else 5.0
HALF = 3.5 if mode == 'blind' else 2.2
it = [r for i, r in enumerate(it) if i % N == part]
det = Detector('yolox_s', conf=0.25); meta = {}
def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1); return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i + 1e-9)
for r in it:
    clip, f = r['path'].split('/')[-3], r['path'].split('/')[-1]
    out = f'{W}/vote/{clip}/{f[:-4]}'
    if os.path.exists(out + '/info.json'): continue
    if clip not in meta:
        d = json.load(open(f'{W}/mined/{clip}/data.json')); meta[clip] = (d, {x['f']: x for x in d['rows']})
    d, rows = meta[clip]; row = rows[f]; w, h = d['w'], d['h']; video = V + clip + '.mp4'
    if not os.path.exists(video): print('geen video', clip, flush=True); continue
    t0 = max(0, row['t'] - HALF)
    p = subprocess.run(['ffmpeg', '-loglevel', 'error', '-ss', str(t0), '-i', video, '-t', str(2 * HALF), '-vf', f'fps={FPS},scale={w}:{h}', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'], stdout=subprocess.PIPE).stdout
    fr = np.frombuffer(p, np.uint8).reshape(-1, h, w, 3); dets = []
    for x in fr:
        dd = det.detect(x); dets.append([(list(map(float, b)), float(s)) for b, s in zip(dd.boxes, dd.scores)])
    best = (0, None, None)
    for j, ds in enumerate(dets):
        for b, s in ds:
            v = iou(b, row['box'])
            if v > best[0]: best = (v, j, b)
    os.makedirs(out, exist_ok=True)
    if best[0] < 0.6: json.dump(dict(anker=best[0], crops=[]), open(out + '/info.json', 'w')); print('geen anker', clip, f, round(best[0], 2), flush=True); continue
    track = {best[1]: (best[2], 1.0)}
    for step in (1, -1):
        last, miss, j = best[2], 0, best[1] + step
        while 0 <= j < len(dets) and miss < 4:
            c = max(dets[j], key=lambda q: iou(q[0], last), default=None)
            if c and iou(c[0], last) > 0.3: track[j] = c; last = c[0]; miss = 0
            else: miss += 1
            j += step
    per = {}
    for j, (b, s) in track.items():
        inside = b[0] > 4 and b[1] > 4 and b[2] < w - 4 and b[3] < h - 4
        q = (b[2]-b[0]) * (b[3]-b[1]) * s * (1.0 if inside else 0.3); sec = int(j // FPS)
        if sec not in per or q > per[sec][0]: per[sec] = (q, j, b)
    crops = []
    for sec, (q, j, b) in sorted(per.items()):
        cv2.imwrite(f'{out}/{sec}.jpg', best_crop(fr[j], b), [cv2.IMWRITE_JPEG_QUALITY, 92]); crops.append(dict(f=f'{sec}.jpg', q=q, j=j, box=b))
    json.dump(dict(anker=best[0], aj=best[1], n=len(track), crops=crops), open(out + '/info.json', 'w'))
print('klaar', part, flush=True)
