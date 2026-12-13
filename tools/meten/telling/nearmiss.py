"""Sporen die dicht bij een tellijn komen maar geen telling opleverden: kandidaten voor 'door iedereen gemist'."""
import json, numpy as np
from runcount import *
from gtbuild import to_rows
def segdist(p, a, b):
    a, b, p = np.array(a, float), np.array(b, float), np.array(p, float); ab = b - a
    t = np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0, 1); return float(np.hypot(*(p - (a + t * ab)))), float(t)
def nearmiss(frag, clusters, near=0.6, min_hits=4, min_score=0.3, **kw):
    ev, tr = count(frag, ret_tracks=True, **kw); counted = {e.track_id for e in ev}; out = []
    for t in tr:
        if t.id in counted or t.hits < min_hits: continue
        sc = float(np.mean([o[2] for o in t.history]))
        if sc < min_score: continue
        for name, p1, p2 in LINES[frag]:
            best = None
            for o in t.history:
                d, u = segdist(anchor(o[1]), p1, p2); h = o[1][3] - o[1][1]
                if d < near * h and (best is None or d < best[0]): best = (d, u, o[0], h)
            if best is None: continue
            pts = np.array([anchor(o[1]) for o in t.history]); travel = float(np.hypot(*(pts[-1] - pts[0])))
            if travel < 1.0 * best[3]: continue    # stilstaand
            if any(c['line'] == name and abs(c['frame'] - best[2]) <= 25 and abs(c['t'] - best[1]) <= 0.2 for c in clusters): continue
            out.append((name, best[2], round(best[1], 3), t.id, t.hits, round(sc, 2)))
    return sorted(out, key=lambda x: (x[0], x[1]))
if __name__ == '__main__':
    import sys
    frag = sys.argv[1]; cl = json.load(open(f'{GT}/{frag}_clusters.json'))
    for s in (1, 3): print(s, nearmiss(frag, cl, stride=s))
