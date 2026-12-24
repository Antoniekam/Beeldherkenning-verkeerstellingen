"""Wat vindt het telvlak rond de tellijn (verkeerstelling/telvlak.py) erbij? Uitkomsten: docs/telvlak.md

    python telvlak.py dcca h27 c54o:yolox_m         # tellingen erbij per fragment
    python telvlak.py --beeld dcca                  # ook een blad met beelden per gevonden passage (WERKMAP/telvlak)
"""
import sys

import cv2
import numpy as np

from common import *
from runcount import FPS, count
from verkeerstelling.counting import CountLine
from verkeerstelling.telvlak import Telvlak


def zoek(frag, model='yolox_s', **kw):
    every, tracks = count(frag, model=model, ret_tracks=True, keep_beside=True, **kw)
    vlak = Telvlak([CountLine(*l) for l in LINES[frag]], FPS.get(frag, 30.0))
    for t in tracks:
        vlak.add(t)
    return every, vlak, vlak.find(every)


def blad(frag, every, vlak, found):
    counted = {e.track_id for e in every if e.counted}
    cap, rows = cv2.VideoCapture(f'{FRAG}/{frag}.mp4'), []
    for p in found:
        a, b = vlak.tracks[p.first], vlak.tracks[p.second]
        w = int(min(760, max(320, 4 * (p.box[2] - p.box[0]))))
        row = []
        for f in (max(min(a), p.f0 - 12), p.f0, (p.f0 + p.f1) // 2, p.f1, min(max(b), p.f1 + 15)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            im = cap.read()[1]
            for l in vlak.lines:
                cv2.line(im, tuple(map(int, l.p1)), tuple(map(int, l.p2)), (0, 255, 255), 1)
            for i, t in vlak.tracks.items():
                if f in t:
                    q, col = t[f].astype(int), (0, 0, 255) if i in (p.first, p.second) else (0, 200, 0) if i in counted else (255, 0, 0)
                    cv2.rectangle(im, (int(q[0]), int(q[1])), (int(q[2]), int(q[3])), col, 1)
                    cv2.putText(im, str(i), (int(q[0]), int(q[1]) - 3), 0, 0.5, col, 1)
            q = a.get(f, b.get(f, p.box))
            h = int(w * 0.6)
            x = int(min(max(0, (q[0] + q[2]) / 2 - w / 2), im.shape[1] - w))
            y = int(min(max(0, (q[1] + q[3]) / 2 - h / 2), im.shape[0] - h))
            row.append(cv2.resize(im[y:y + h, x:x + w], (400, 240)))
        cv2.putText(row[0], f'{frag} {p.first}>{p.second}', (4, 232), 0, 0.6, (0, 255, 255), 2)
        rows.append(np.hstack(row))
    if rows:
        out = WORK / 'telvlak'
        out.mkdir(exist_ok=True)
        cv2.imwrite(str(out / f'{frag}.png'), np.vstack(rows))


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if a != '--beeld']
    for arg in args:
        frag, _, model = arg.partition(':')
        every, vlak, found = zoek(frag, model or 'yolox_s')
        print(frag, 'geteld', sum(e.counted for e in every), 'telvlak erbij', len(found), flush=True)
        for p in found:
            print(f"   {vlak.lines[p.line].name} {'heen' if p.way > 0 else 'terug'} beeld {p.frame}  sporen {p.first}>{p.second}  "
                  f"onderbreking {(p.f1 - p.f0) / vlak.fps:.2f} s  afwijking {p.off:.2f}")
        if '--beeld' in sys.argv:
            blad(frag, every, vlak, found)
