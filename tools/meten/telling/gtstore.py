"""Handtelling per fragment, onafhankelijk van de precieze tellijn: elk voertuig is (lijn, beeld, x, y, richting)."""
import json, os, numpy as np
from common import *
def _xy(frag, line, t, lines=None):
    for n, a, b in (lines or LINES[frag]):
        if n == line: a, b = np.array(a, float), np.array(b, float); p = a + t * (b - a); return [round(float(p[0]), 1), round(float(p[1]), 1)]
def _t(frag, line, xy):
    for n, a, b in LINES[frag]:
        if n == line: a, b = np.array(a, float), np.array(b, float); return float(np.dot(np.array(xy) - a, b - a) / np.dot(b - a, b - a))
def path(frag): return f'{GT}/GT_{frag}.json'
def load(frag):
    if not os.path.exists(path(frag)): return dict(frag=frag, note='', vehicles=[], rejected=[], ignore=[])
    return json.load(open(path(frag)))
def store(frag, G):
    for k in ('vehicles', 'rejected', 'ignore'): G[k].sort(key=lambda r: (r['line'], r['frame']))
    json.dump(G, open(path(frag), 'w'), indent=0)
    import collections; print(frag, len(G['vehicles']), dict(collections.Counter((r['line'], r['dir']) for r in G['vehicles'])), 'afgewezen', len(G['rejected']))
def rows(frag, key='vehicles'):
    """Handtelling als rijen met t op de huidige tellijn."""
    return [dict(r, t=_t(frag, r['line'], r['xy'])) for r in load(frag)[key]]
def entry(frag, c, **kw):
    return dict(line=c['line'], frame=int(c['frame']), xy=_xy(frag, c['line'], c['t']), dir=c.get('dir', ''), **kw)
def pending(frag, clusters, df=25, dt=0.2):
    """Kandidaten die nog niet in de handtelling staan en ook niet zijn afgewezen."""
    from gtbuild import match, fsc
    df = fsc(frag, df)
    known = rows(frag) + rows(frag, 'rejected') + rows(frag, 'ignore')
    m = {i for i, _ in match(clusters, known, df=df, dt=dt)}
    return [c for i, c in enumerate(clusters) if i not in m]
def decide(frag, clusters, accept=(), reject=(), add=(), ignore=(), note=None, cat=None):
    """accept/reject: kandidaatnummers; add/ignore: (lijn, beeld, t, richting) met de hand."""
    G = load(frag); C = {c['id']: c for c in clusters}
    for i in accept: G['vehicles'].append(entry(frag, C[i], **({'cat': cat[i]} if cat and i in cat else {})))
    for i in reject: G['rejected'].append(entry(frag, C[i]))
    for line, f, t, d in add: G['vehicles'].append(dict(line=line, frame=f, xy=_xy(frag, line, t), dir=d, hand=True))
    for line, f, t in ignore: G['ignore'].append(dict(line=line, frame=f, xy=_xy(frag, line, t), dir=''))
    if note: G['note'] = note
    store(frag, G)
