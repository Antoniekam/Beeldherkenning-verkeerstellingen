"""Handtelling opbouwen vanuit de telling op elk beeld: wat mist (andere varianten zien het wel) en wat is mogelijk dubbel."""
import json, pickle, os, collections
from common import *; from runcount import count, FPS, linepos
from gtbuild import to_rows, match, fsc
def base(frag, variants, base_kw=None, redo=False):
    fn = f'{GT}/{frag}_base.pkl'
    if os.path.exists(fn) and not redo: return pickle.load(open(fn, 'rb'))
    ev, tr = count(frag, ret_tracks=True, **(base_kw or dict(stride=1))); c = count.last
    rows = to_rows(frag, ev)
    for i, r in enumerate(rows): r['id'] = i; r['in'] = ['b']; r['box'] = [float(v) for v in r['box']]
    extra = []
    for name, kw in variants.items():
        vr = to_rows(frag, count(frag, **kw))
        m = {j for _, j in match(rows + extra, vr, df=fsc(frag, 25), dt=0.3)}
        for j, r in enumerate(vr):
            if j not in m: r['in'] = [name]; r['box'] = [float(v) for v in r['box']]; extra.append(r)
    for k, r in enumerate(extra): r['id'] = 1000 + k
    fps = FPS.get(frag, 30.0); pairs = []
    for a in rows:
        for b in rows:
            if b['id'] <= a['id'] or a['line'] != b['line']: continue
            d = abs(a['frame'] - b['frame']) / fps; dt = abs(a['t'] - b['t'])
            A, B = a['box'], b['box']
            if d <= 0.35 and dt <= 0.12: pairs.append((a['id'], b['id'], 'dicht'))
            elif d <= 2.0 and dt <= 0.10 and {str(a['cls']), str(b['cls'])} & {'7', '5'}: pairs.append((a['id'], b['id'], 'vracht'))
    out = dict(rows=rows, extra=extra, pairs=pairs, merges=[(int(k.frame), int(d.frame), k.stream) for k, d in c.merges])
    pickle.dump(out, open(fn, 'wb'))
    json.dump(rows + extra, open(f'{GT}/{frag}_clusters.json', 'w'))
    return out
def info(frag, B):
    print(frag, len(B['rows']), 'basis', dict(collections.Counter((r['line'], r['dir']) for r in B['rows'])), '| alleen elders', len(B['extra']), '| paren', dict(collections.Counter(p[2] for p in B['pairs'])), '| samengevoegd', len(B['merges']))
    print(' elders:', [(r['id'], r['line'], r['frame'], round(r['t'], 2), r['in'][0]) for r in B['extra']])

def unsure(frag, lo=0.1, stride=1, model='yolox_s'):
    """Paren in de eindtelling waar het samenvoegmodel twijfelt (kans >= lo maar niet samengevoegd)."""
    from verkeerstelling import zelfde
    fn = f'{GT}/{frag}_unsure.pkl'
    if os.path.exists(fn): return pickle.load(open(fn, 'rb'))
    log = []; ev, tr = count(frag, stride=stride, model=model, ret_tracks=True, counter_kw=dict(pair_log=log)); c = count.last
    M = zelfde.load_default(); E = {e.id: e for e in ev}; out = {}
    for a, b, f in log:
        if a in E and b in E:
            p = M.probability(f); k = tuple(sorted((a, b)))
            if p >= lo: out[k] = max(out.get(k, 0), p)
    res = dict(pairs=[(E[a], E[b], p) for (a, b), p in sorted(out.items())], merges=[(d, k) for k, d in c.merges], T={t.id: {h[0]: h[1] for h in t.history} for t in tr}, n=len(ev))
    pickle.dump(res, open(fn, 'wb')); return res
def unsure_sheets(frag, U, gamma=1.0, per=6):
    from mergeview import sheet
    a = sheet(frag, U['merges'], U['T'], f'{GT}/um_{frag}', gamma=gamma, per=per)
    b = sheet(frag, [(x, y) for x, y, p in U['pairs']], U['T'], f'{GT}/up_{frag}', gamma=gamma, per=per)
    print(frag, 'samengevoegd', len(U['merges']), [(d.stream.split()[0], d.frame, k.frame) for d, k in U['merges']])
    print(frag, 'twijfel', len(U['pairs']), [(x.stream.split()[0], x.frame, y.frame, round(p, 2)) for x, y, p in U['pairs']])
    return a, b

def build(frag, drop=(), lost=(), extra=(), hand=(), note='', oneway=None):
    """Handtelling = basistelling - dubbelen (lijn, beeld) + onterecht samengevoegde (lijn, beeld van de weggevallen telling)
    + tellingen uit andere varianten (nummer) + met de hand (lijn, beeld, t, richting)."""
    import gtstore
    B = pickle.load(open(f'{GT}/{frag}_base.pkl', 'rb')); U = pickle.load(open(f'{GT}/{frag}_unsure.pkl', 'rb'))
    rows = list(B['rows']); G = dict(frag=frag, note=note, vehicles=[], rejected=[], ignore=[])
    for line, fr in drop:
        m = [r for r in rows if r['line'] == line and r['frame'] == fr]; assert len(m) >= 1, (line, fr, len(m))
        rows.remove(m[0]); G['rejected'].append(gtstore.entry(frag, m[0]))
    for r in rows: G['vehicles'].append(gtstore.entry(frag, r))
    for line, fr in lost:
        m = [d for d, k in U['merges'] if d.frame == fr and d.stream.startswith(line + ' ')]; assert len(m) == 1, (line, fr, len(m))
        r = to_rows(frag, m)[0]; G['vehicles'].append(dict(gtstore.entry(frag, r), hand=True))
    X = {r['id']: r for r in B['extra']}
    for i in extra: G['vehicles'].append(dict(gtstore.entry(frag, X[i]), hand=True))
    for line, f, t, d in hand: G['vehicles'].append(dict(line=line, frame=f, xy=gtstore._xy(frag, line, t), dir=d, hand=True))
    for line, d in (oneway or {}).items():
        for v in G['vehicles']:
            if v['line'] == line: v['dir'] = d
    gtstore.store(frag, G)
