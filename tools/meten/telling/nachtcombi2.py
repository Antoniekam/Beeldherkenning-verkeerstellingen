"""Nacht: tellingen van het detectiemodel + lichtpassages, met de code uit de app (verkeerstelling/nachtlicht.py), op opgeslagen tijd-plakken."""
import sys, numpy as np, cv2
from common import *
from runcount import count, FPS
from gtbuild import to_rows
from evalgt import evaluate
from verkeerstelling.counting import CountLine
from verkeerstelling import nachtlicht as nl
def light(frag, chunk=True, side=True):
    fps = FPS.get(frag, 30.0); lines = [CountLine(*l) for l in LINES[frag]]; S = [np.load(f'{GT}/{frag}_{l.name}_full.npy') for l in lines]
    lc = nl.LightCounter(lines, fps, (2000, 4000)); N = S[0].shape[1]
    if not chunk: lc.CHUNK_S = 1e9
    import os
    O = [{d: np.load(f'{GT}/{frag}_{l.name}_thick{d}.npy') for d in (0,) + tuple(nl.OFFSETS)} if side and os.path.exists(f'{GT}/{frag}_{l.name}_thick40.npy') else {} for l in lines]
    lc._side_pts = [dict.fromkeys(o, None) for o in O]; lc._side = [{d: [] for d in o} for o in O]
    for i in range(N):
        for li in range(len(lines)):
            lc._cols[li].append(S[li][:, i])
            for d, a in O[li].items(): lc._side[li][d].append(a[:, i])
        lc._idx.append(i)
        if len(lc._idx) >= int(lc.CHUNK_S * fps): lc._flush(False)
    return lines, fps, lc.finish()
def combine(frag, model='yolox_m', stride=None, chunk=True):
    lines, fps, P = light(frag, chunk); ev = count(frag, model=model, stride=stride or round(fps / 10)); rows = to_rows(frag, ev)
    cap = cv2.VideoCapture(f'{FRAG}/{frag}.mp4'); extra = []
    for p in nl.unmatched(P, ev, lines, fps):
        d, unsure = nl.direction(cap, lines[p.line], p)
        extra.append(dict(line=lines[p.line].name, frame=p.frame, t=round(p.t, 3), dir='heen' if d > 0 else 'terug', cls='licht', box=None))
    return rows, extra, P
if __name__ == '__main__':
    frag = sys.argv[1]; rows, extra, P = combine(frag); print('lichtpassages', len(P), 'extra', len(extra))
    for name, R in (('alleen model', rows), ('model + licht', rows + extra)):
        res, det = evaluate(frag, None, rows=sorted(R, key=lambda r: r['frame'])); print(name, len(R))
        for s, r in sorted(res.items()): print('  ', s, r)
        if name != 'alleen model': print('  gemist', [(g['line'], g['frame']) for g in det['gemist']], '\n  dubbel', [(g['line'], g['frame'], g.get('cls')) for g in det['dubbel']], '\n  vals', [(g['line'], g['frame'], g.get('cls')) for g in det['vals']], '\n  richting', [(g['line'], g['frame']) for g in det['richting']])
