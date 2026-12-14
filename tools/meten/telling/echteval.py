"""Opgeslagen telling van de echte verwerking vergelijken met de handtelling (lampentellingen op hun plek op de lijn)."""
import sys
from common import *
from evalgt import evaluate
from gtbuild import to_rows
import gtstore
from verkeerstelling.project import Project
from collections import Counter as C
frag = sys.argv[1]; q = Project.for_video(f'{FRAG}/{frag}.mp4'); ev = [e for e in q.events if e.counted]; rows = []
for e in ev:
    r = to_rows(frag, [e])
    if not r: continue
    r = r[0]
    if e.track_id < 0: x1, y1, x2, y2 = e.box; r['t'] = gtstore._t(frag, r['line'], [(x1 + x2) / 2, (y1 + y2) / 2 + 20]); r['cls'] = 'licht'
    rows.append(r)
res, det = evaluate(frag, None, rows=rows); print(frag, len(ev), 'waarvan lampen', sum(e.track_id < 0 for e in ev))
for s, r in sorted(res.items()): print(' ', s, r)
for k in ('gemist', 'dubbel', 'vals', 'richting'): print(' ', k, [(g['line'], g['frame'], g.get('cls', '')) for g in det[k]])
print(C(e.stream for e in ev if e.track_id < 0), C(tuple(e.reasons) for e in ev if e.track_id < 0))
