"""Nakijkbladen: per telling vier uitsnedes langs de rit plus een kaartje met de rijlijn."""
from kcount import *
def ride_hist(e, c, allt):
    ids = c.event_tracks.get(e.id, [e.track_id]); h = []
    for i in ids: h += allt[i].history
    h = [o for o in h if e.frame_start <= o[0] <= e.frame_end] or h
    return sorted(h, key=lambda o: o[0])
def sheets(frag, ev, c, allt, out, per=20, lines=None, which=None):
    lines = lines or KL[frag]; hs = [ride_hist(e, c, allt) for e in ev]
    need = {}
    for i, h in enumerate(hs):
        for k, q in enumerate((0.08, 0.36, 0.64, 0.92)):
            o = h[min(len(h) - 1, int(q * len(h)))]; need.setdefault(o[0], []).append((i, k, o[1]))
    cap = cv2.VideoCapture(f'{FRAG}/{frag}.mp4'); tiles = {}; f = 0; bg = None; last = max(need)
    while f <= last:
        if f in need:
            ok, img = cap.read()
            if not ok: break
            if bg is None: bg = img.copy()
            H, W = img.shape[:2]
            for i, k, b in need[f]:
                cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2; s = max(110, 2.4 * max(b[2] - b[0], b[3] - b[1])); 
                x0, y0 = int(np.clip(cx - s / 2, 0, max(0, W - s))), int(np.clip(cy - s / 2, 0, max(0, H - s)))
                crop = img[y0:y0 + int(s), x0:x0 + int(s)].copy()
                cv2.rectangle(crop, (int(b[0] - x0), int(b[1] - y0)), (int(b[2] - x0), int(b[3] - y0)), (0, 220, 255), 2)
                t = cv2.resize(crop, (150, 150)); cv2.putText(t, str(f), (3, 146), 0, 0.4, (255, 255, 255), 1); tiles[(i, k)] = t
        else:
            if not cap.grab(): break
        f += 1
    H, W = bg.shape[:2]; mw = 266; mh = int(H * mw / W); sc = mw / W; rows = []
    for i, (e, h) in enumerate(zip(ev, hs)):
        if which is not None and i not in which: continue
        m = cv2.resize(bg, (mw, mh)) // 2 + 50
        for n, a, b in lines: cv2.line(m, (int(a[0] * sc), int(a[1] * sc)), (int(b[0] * sc), int(b[1] * sc)), (0, 255, 255), 1)
        pts = np.array([(((o[1][0] + o[1][2]) / 2) * sc, o[1][3] * sc) for o in h], np.int32)
        cv2.polylines(m, [pts], False, (255, 200, 0), 1, cv2.LINE_AA); cv2.circle(m, tuple(pts[0]), 3, (0, 255, 0), -1); cv2.circle(m, tuple(pts[-1]), 3, (0, 0, 255), -1)
        m = cv2.copyMakeBorder(m, 0, 150 - mh, 0, 0, cv2.BORDER_CONSTANT) if mh < 150 else cv2.resize(m, (mw, 150))
        flag = '?' if any(('geschat' in r or 'gekoppeld' in r or 'tellijn' in r) for r in e.reasons) else ''
        cv2.putText(m, f'#{i + 1} {e.stream.replace(" → ", ">")}{flag}', (3, 14), 0, 0.5, (0, 255, 0) if not flag else (0, 160, 255), 1)
        rows.append(np.hstack([m] + [tiles.get((i, k), np.zeros((150, 150, 3), np.uint8)) for k in range(4)]))
    files = []
    for s in range(0, len(rows), per):
        part = rows[s:s + per]
        if len(part) % 2: part.append(np.zeros_like(rows[0]))
        img = np.vstack([np.hstack(part[j:j + 2]) for j in range(0, len(part), 2)])
        fn = f'{out}_{s // per:02d}.jpg'; cv2.imwrite(fn, img, [cv2.IMWRITE_JPEG_QUALITY, 85]); files.append(fn)
    return files
if __name__ == '__main__':
    frag = sys.argv[1]; ev, c, allt = kcount(frag); os.makedirs(f'rs_{frag}', exist_ok=True)
    print(len(ev), sheets(frag, ev, c, allt, f'rs_{frag}/r')[:3])
