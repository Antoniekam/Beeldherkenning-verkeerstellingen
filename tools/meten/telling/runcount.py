"""Tracker + teller op opgeslagen detecties (zelfde logica als pipeline.run, zonder uitsnedes)."""
import json, numpy as np, cv2
from common import *
from verkeerstelling.counting import CountLine, Counter, anchor
from verkeerstelling.tracker import Tracker
from verkeerstelling.pipeline import auto_stride
FPS = {'s0201': 25.0, 's6mm': 25.0, 'h6mm': 25.0, 'c10a': 10.0, 'c10b': 10.0, 'f01a': 25.0, 'f01b': 25.0, 'c122a': 25.0, 'c122b': 25.0, 'b122a': 25.0, 'b122b': 25.0, 'r19': 38.26, 'r192': 38.33,
       'r194': 38.06, 'reo08': 15.0, 'reo0805': 15.0, 'reo0830': 15.0, 'reo1300': 15.0, 'reo1500': 15.0, 'rtd1': 15.0, 'rtd2': 15.0, 'rtd3': 15.0, 'rts1': 15.0, 'rts2': 15.0}

class _Fps(dict):
    def get(self, naam, default=None):          # elk stuk van de ReoLink-camera: 15 beelden per seconde
        return dict.get(self, naam, 15.0 if naam.startswith(('reo', 'rt')) else default)


FPS = _Fps(FPS)


def load(frag, model):
    z = np.load(f'{CACHE}/{frag}_{model}.npz'); return z['det'], int(z['n']), int(z['stride'])

def count(frag, model='yolox_s', stride=None, confidence=0.25, lines=None, junction=False, tracker_kw=None, counter_kw=None, ret_tracks=False, keep_beside=False, dark=None):
    det, n, cstride = load(frag, model); fps = FPS.get(frag, 30.0)
    stride = stride or auto_stride(fps)
    assert stride % cstride == 0
    lines = [CountLine(*l) for l in (lines or LINES[frag])]; junction = junction or frag in JUNCTION
    tracker = Tracker(high_thr=max(confidence, 0.3), max_missed=max(8, int(1.5 * fps / stride)), **(tracker_kw or {}))
    counter = Counter(lines, 0.7, junction, **(counter_kw or {})); count.last = counter   # voor mergeview: counter.merges
    counter.dark = dark if dark is not None else frag in DARK
    events = []; alltracks = []
    order = np.argsort(det[:, 0], kind='stable'); det = det[order]
    starts = np.searchsorted(det[:, 0], np.arange(n + 1))
    def close(t):
        if ret_tracks: alltracks.append(t)
        events.extend(counter.finish(t, fps))
    for idx in range(0, n, stride):
        d = det[starts[idx]:starts[idx + 1]]
        tracks, fin = tracker.update(idx, d[:, 1:5], d[:, 5], d[:, 6].astype(int))
        for t in tracks: counter.observe(t, idx)
        for t in fin: close(t)
    for t in tracker.flush(): close(t)
    events = [e for e in events if e.id not in counter.dropped and (e.counted or keep_beside)]; events.sort(key=lambda e: e.frame)
    return (events, alltracks) if ret_tracks else events

def linepos(frag, ev, lines=None):
    for name, p1, p2 in (lines or LINES[frag]):
        if ev.stream.startswith(name + ' '):  # geldt ook voor 'A → B'
            P1, P2 = np.array(p1, float), np.array(p2, float); a = np.array(anchor(ev.box))
            return name, float(np.clip(np.dot(a - P1, P2 - P1) / np.dot(P2 - P1, P2 - P1), 0, 1))

def strips(frag, events, out, sc=3, width=1200, marks=None):
    """Tijd-plak met tellingen (cirkel+nummer). marks: extra punten {(lijn): [(frame, t, label, kleur)]}"""
    files = []
    for name, p1, p2 in LINES[frag]:
        img = np.load(f'{GT}/{frag}_{name}.npy'); K, N = img.shape[:2]
        vs = max(1, round(240 / K)); K0 = K; K = K * vs
        img = cv2.resize(img, (N * sc, K), interpolation=cv2.INTER_NEAREST)
        pad = np.zeros((16, img.shape[1], 3), np.uint8); img = np.vstack([pad, img])
        fps = FPS.get(frag, 30.0)
        for s in range(0, N, int(fps)):
            x = s * sc; cv2.line(img, (x, 8), (x, 15), (0, 255, 255), 1)
            cv2.putText(img, str(s), (x + 2, 9), 0, 0.3, (0, 255, 255), 1)
        for i, e in enumerate(events):
            lp = linepos(frag, e)
            if not lp or lp[0] != name: continue
            x, y = e.frame * sc, 16 + int(lp[1] * (K - 1)); col = (0, 255, 0) if 'heen' in e.stream else (255, 0, 255)
            cv2.circle(img, (x, y), 6, col, 1); cv2.putText(img, str(i + 1), (x + 7, y + 4), 0, 0.4, col, 1)
        for (fr, t, lab, col) in (marks or {}).get(name, []):
            x, y = int(fr * sc), 16 + int(t * (K - 1)); cv2.drawMarker(img, (x, y), col, cv2.MARKER_TILTED_CROSS, 10, 1)
            cv2.putText(img, lab, (x + 6, y - 5), 0, 0.4, col, 1)
        for s in range(0, img.shape[1], width):
            fn = f'{out}_{name}_{s // width:02d}.jpg'; cv2.imwrite(fn, img[:, s:s + width], [cv2.IMWRITE_JPEG_QUALITY, 90]); files.append(fn)
    return files
if __name__ == '__main__':
    import sys, collections
    frag = sys.argv[1]; ev = count(frag)
    print(frag, len(ev), dict(collections.Counter(e.stream for e in ev)))
    print(len(strips(frag, ev, f'{GT}/v0_{frag}')), 'strips')
