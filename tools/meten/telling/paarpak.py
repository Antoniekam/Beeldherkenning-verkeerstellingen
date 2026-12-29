"""Alle paren tellingen waarvan de kaders aansluiten zoals bij een aanhanger, met uitsnedes: het pak voor de vraag
"is het achterste kader een aanhanger?" (tools/meten/telling/README.md, kleine aanhanger).

    python paarpak.py reo08 c10b ...     -> <werkmap>/paren/<fragment>/paren.json en uitsnedes

De regel voor een gekoppeld voertuig staat tijdens het tellen uit, zodat elk paar nog als twee tellingen bestaat. Per
paar (voorste a, achterste b; zelfde stroom, tot 6 s na elkaar, kaders sluiten aan volgens zelfde.coupled):
  - a.jpg / b.jpg       de scherpste uitsnede van elk spoor (grootste kader dat niet door de beeldrand is afgesneden)
  - b1.jpg, b2.jpg      het achterste op twee andere momenten
  - c0..c3.jpg          vier beelden van het paar samen, met beide kaders (geel = achterste, groen = voorste)
In paren.json staat per paar wat de teller ervan weet (kenmerken, klassen van het detectiemodel, kans van het
samenvoegmodel) en, waar een handtelling is, of één van de twee daar als dubbel uitkomt.
"""
import json
import os
import sys

import cv2
import numpy as np

from common import *
from runcount import count, FPS
from verkeerstelling import zelfde
from verkeerstelling.counting import Counter
from verkeerstelling.pipeline import best_crop

UIT = str(WORK / 'paren')


def kandidaten(frag):
    Counter.COUPLED = False
    try:
        ev, tr = count(frag, ret_tracks=True)
    finally:
        Counter.COUPLED = True
    c = count.last
    T = {t.id: {h[0]: h[1] for h in t.history} for t in tr}
    fps = FPS.get(frag, 30.0)
    line = {n: (a, b) for n, a, b in LINES[frag]}
    bad = None
    if os.path.exists(f'{GT}/GT_{frag}.json'):
        from evalgt import evaluate
        from gtbuild import to_rows
        rows = to_rows(frag, ev)
        for i, r in enumerate(rows):
            r['i'] = i
        _, det = evaluate(frag, ev, rows=rows)
        bad = {ev[r['i']].id for k in ('dubbel', 'vals') for r in det[k]}
    out = []
    for i, a in enumerate(ev):
        for b in ev[i + 1:]:
            if b.frame - a.frame > zelfde.COUPLED_SECONDS * fps:
                break
            if a.stream != b.stream or b.frame <= a.frame:
                continue
            ln = line.get(a.stream.rsplit(' (', 1)[0])
            if ln is None:
                continue
            A, B = T[a.track_id], T[b.track_id]
            f = zelfde.pair_features(A, B, a.box, b.box, a.frame, b.frame, a.votes, b.votes, ln[0], ln[1], fps,
                                     zelfde.COUPLED_SECONDS)
            if f is None:
                continue
            tight = zelfde.coupled(A, B, a.frame, b.frame, fps, f, c._extent)
            if not tight:
                continue
            out.append(dict(frag=frag, a=a.id, b=b.id, fa=a.frame, fb=b.frame, ta=a.track_id, tb=b.track_id,
                            stream=a.stream, ca=a.category, cb=b.category, va=a.votes, vb=b.votes,
                            zwaar_a=zelfde.heavy_share(a.votes), zwaar_b=zelfde.heavy_share(b.votes),
                            p=c.pair_model.probability(f) if b.frame - a.frame < zelfde.MAX_SECONDS * fps else None,
                            dubbel=None if bad is None else bool((a.id in bad) != (b.id in bad)),
                            beide_fout=None if bad is None else bool(a.id in bad and b.id in bad),
                            kenmerken={k: round(float(v), 4) for k, v in f.items()},
                            apart=(b.frame - a.frame) / fps))
    return out, T, fps


def scherpste(hist, w, h, n=3):
    """De grootste kaders van het spoor die niet tegen de beeldrand liggen, verspreid over het spoor."""
    fr = sorted(hist)
    vrij = [f for f in fr if hist[f][0] > 0.01 * w and hist[f][2] < 0.99 * w and hist[f][1] > 0.01 * h and hist[f][3] < 0.99 * h] or fr
    vrij.sort(key=lambda f: -(hist[f][2] - hist[f][0]) * (hist[f][3] - hist[f][1]))
    kies = [vrij[0]]
    for f in vrij[1:]:
        if len(kies) >= n:
            break
        if all(abs(f - g) >= 3 for g in kies):
            kies.append(f)
    return kies


def pak(frag):
    paren, T, fps = kandidaten(frag)
    map_ = f'{UIT}/{frag}'
    os.makedirs(map_, exist_ok=True)
    want = {}                                    # beeld -> [(soort, paarnummer, naam)]
    cap = cv2.VideoCapture(f'{FRAG}/{frag}.mp4')
    w, h = int(cap.get(3)), int(cap.get(4))
    for n, p in enumerate(paren):
        A, B = T[p['ta']], T[p['tb']]
        for k, f in enumerate(scherpste(B, w, h)):
            want.setdefault(f, []).append(('b', n, 'b.jpg' if k == 0 else f'b{k}.jpg'))
        want.setdefault(scherpste(A, w, h, 1)[0], []).append(('a', n, 'a.jpg'))
        com = sorted(set(A) & set(B))
        for k, f in enumerate([com[int(q)] for q in np.linspace(0, len(com) - 1, 4)]):
            want.setdefault(f, []).append(('c', n, f'c{k}.jpg'))
        p['map'] = f'{frag}/{n:03d}'
        os.makedirs(f'{map_}/{n:03d}', exist_ok=True)
    i, last = 0, max(want) if want else -1
    while i <= last:
        if i not in want:
            if not cap.grab():
                break
            i += 1
            continue
        ok, img = cap.read()
        if not ok:
            break
        for soort, n, naam in want[i]:
            p = paren[n]
            A, B = T[p['ta']], T[p['tb']]
            if soort in 'ab':
                crop = best_crop(img, (A if soort == 'a' else B)[i])
            else:
                bx = np.array([A[i], B[i]])
                x0, y0, x1, y1 = bx[:, 0].min(), bx[:, 1].min(), bx[:, 2].max(), bx[:, 3].max()
                m = 0.25 * max(x1 - x0, y1 - y0)
                x0, y0, x1, y1 = int(max(0, x0 - m)), int(max(0, y0 - m)), int(min(w, x1 + m)), int(min(h, y1 + m))
                crop = img[y0:y1, x0:x1].copy()
                for hist, col in ((A, (0, 255, 0)), (B, (0, 255, 255))):
                    b = [int(v) for v in hist[i]]
                    cv2.rectangle(crop, (b[0] - x0, b[1] - y0), (b[2] - x0, b[3] - y0), col, 2)
                s = 360 / max(crop.shape[:2])
                if s < 1:
                    crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            if crop.size:
                cv2.imwrite(f'{map_}/{n:03d}/{naam}', crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
        i += 1
    json.dump(paren, open(f'{map_}/paren.json', 'w'), indent=1)
    licht = [p for p in paren if max(p['zwaar_a'], p['zwaar_b']) < 0.5]
    print(f"{frag}: {len(paren)} aansluitende paren, waarvan {len(licht)} met twee lichte kaders"
          + (f", {sum(bool(p['dubbel']) for p in licht)} daarvan dubbel volgens de handtelling" if paren and paren[0]['dubbel'] is not None else ''),
          flush=True)


if __name__ == '__main__':
    for frag in sys.argv[1:]:
        pak(frag)
