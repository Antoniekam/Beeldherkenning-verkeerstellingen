import json, numpy as np
from common import *; from runcount import count, linepos; from gtbuild import to_rows, match
def flag(frag, clusters, variant_kw, inside_thr=0.6, frac=0.25, lines=None):
    ev, tr = count(frag, ret_tracks=True, **variant_kw); T = {t.id: t for t in tr}
    evs = [e for e in ev if linepos(frag, e)]; rows = to_rows(frag, evs)
    m = dict(match(rows, clusters)); out = []
    for i, a in enumerate(evs):
        for j in range(i + 1, len(evs)):
            b = evs[j]
            if b.frame - a.frame > 75: break
            if rows[i]['line'] != rows[j]['line']: continue
            ha = {o[0]: o[1] for o in T[a.track_id].history}; hb = {o[0]: o[1] for o in T[b.track_id].history}
            common = [f for f in ha if f in hb]
            if len(common) < 3: continue
            hits = 0
            for f in common:
                p, q = ha[f], hb[f]; iw = min(p[2], q[2]) - max(p[0], q[0]); ih = min(p[3], q[3]) - max(p[1], q[1])
                if iw <= 0 or ih <= 0: continue
                sm = min((p[2] - p[0]) * (p[3] - p[1]), (q[2] - q[0]) * (q[3] - q[1]))
                hits += iw * ih / sm > inside_thr
            if hits >= 3 and hits >= frac * len(common):
                out.append((clusters[m[i]]['id'] if i in m else None, clusters[m[j]]['id'] if j in m else None, hits, len(common)))
    return out
if __name__ == '__main__':
    import sys
    frag = sys.argv[1]; cl = json.load(open(f'{GT}/{frag}_clusters.json'))
    for s in (1, 3): print(s, flag(frag, cl, dict(stride=s)))
