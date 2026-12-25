"""Het vangnet (verkeerstelling/vangnet.py) op een fragment, uit het opgeslagen tijd-plak-beeld en opgeslagen detecties.

    python net.py f01b yolox_s        # telling van het model, wat het vangnet erbij vindt, en de uitkomst tegen de handtelling
"""
import sys
from types import SimpleNamespace

import numpy as np

from common import *
from runcount import FPS, count
from verkeerstelling import vangnet
from verkeerstelling.counting import CountLine
from verkeerstelling.telvlak import Telvlak


def passages(frag, tracks):
    """Het vangnet over het hele fragment, uit het tijd-plak-beeld van slit.py (gt/FRAG_LIJN.npy en de twee
    zijlijnen) en de kaders van de sporen. Geeft het MotionNet terug; .finish() is al aangeroepen."""
    fps = FPS.get(frag, 30.0)
    S = [np.load(f'{GT}/{frag}_{name}.npy') for name, _, _ in LINES[frag]]
    side = [np.stack([np.load(f'{GT}/{frag}_{name}_plus.npy'), np.load(f'{GT}/{frag}_{name}_min.npy')]) for name, _, _ in LINES[frag]]
    pts = []
    for (name, p1, p2), s in zip(LINES[frag], S):
        P1, P2 = np.array(p1, float), np.array(p2, float)
        pt = (P1[None] + np.linspace(0, 1, s.shape[0])[:, None] * (P2 - P1)[None]).astype(int)
        pts.append((pt[:, 0], pt[:, 1]))
    per_frame = {}
    for t in tracks:
        if t.hits >= 3:
            for f, b, *_ in t.history:
                per_frame.setdefault(f, []).append((t.id, b))
    net = vangnet.MotionNet.__new__(vangnet.MotionNet)
    net.fps, net.frames, net.done, net.passages = fps, [], 0, []
    net.cols, net.spans, net.sides, net.widths = ([[] for _ in S] for _ in range(4))
    net.widths, net.samples = [{} for _ in S], [s.shape[0] for s in S]
    for i in range(S[0].shape[1]):
        tr = per_frame.get(i, ())
        net.add(i, [s[:, i] for s in S], [vangnet.spans(xs, ys, tr) for xs, ys in pts], [sd[:, :, i] for sd in side])
    net.finish()
    return net


def is_vehicle(e):
    """Zag het detectiemodel hier vooral een auto, bus of vrachtwagen?"""
    return bool(e.votes) and max(e.votes, key=e.votes.get) in ('2', '5', '7')


def extra(frag, all_events, tracks):
    """Tellingen die het vangnet toevoegt (in de vorm die lastig.py en evalgt.py kennen) en tellingen die vervallen."""
    fps = FPS.get(frag, 30.0)
    lines = [CountLine(*l) for l in LINES[frag]]
    net = passages(frag, tracks)
    found, replaced = vangnet.unmatched(net.passages, all_events, lines, fps, is_vehicle, [net.vehicle_widths(i) for i in range(len(lines))])
    out = []
    for p in found:
        box = vangnet.net_box(lines[p.line], p, (10000, 10000))
        out.append(SimpleNamespace(stream=f"{lines[p.line].name} ({'terug' if p.way < 0 else 'heen'})", frame=p.frame, box=box,
                                   votes={}, net=True, passage=p, counted=True))
    return out, replaced


def verborgen(frag, every, tracks):
    """Tellingen die het telvlak rond de lijn erbij vindt (verkeerstelling/telvlak.py), alleen overdag."""
    if frag in DARK:
        return []
    vlak = Telvlak([CountLine(*l) for l in LINES[frag]], FPS.get(frag, 30.0))
    for t in tracks:
        vlak.add(t)
    return [SimpleNamespace(stream=f"{vlak.lines[p.line].name} ({'terug' if p.way < 0 else 'heen'})", frame=p.frame,
                            box=p.box, votes={'2': 1.0}, track_id=p.second, counted=True) for p in vlak.find(every)]


def met_net(frag, model, **kw):
    """Telling van het model met het telvlak, plus het vangnet: (tellingen van het model, erbij, vervallen)."""
    every, tracks = count(frag, model=model, keep_beside=True, ret_tracks=True, **kw)
    every += verborgen(frag, every, tracks)
    ex, gone = extra(frag, every, tracks)
    return [e for e in every if e.counted], ex, gone


if __name__ == '__main__':
    import lastig
    frag = sys.argv[1]
    for model in sys.argv[2:]:
        ev, ex, gone = met_net(frag, model)
        print(frag, model, 'model', len(ev), 'vangnet erbij', len(ex), [(e.stream, e.frame, e.passage.f1, round(e.passage.t0, 2), round(e.passage.t1, 2)) for e in ex], 'vervallen', [(e.stream, e.frame) for e in gone])
        if (HERE / 'handtelling' / f'GTV_{frag}.json').exists():
            lastig.toon(frag, model, *lastig.vergelijk(frag, ev), kort=True)
            lastig.toon(frag, model + '+net', *lastig.vergelijk(frag, [e for e in ev if e not in gone] + ex))
