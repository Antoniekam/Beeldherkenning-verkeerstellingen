"""Kruispunttelling op opgeslagen detecties, zelfde volgorde van aanroepen als pipeline.run."""
from kbasis import *
from verkeerstelling.counting import CountLine, Counter
from verkeerstelling.tracker import Tracker
from verkeerstelling.pipeline import auto_stride
def kcount(frag, lines=None, model='yolox_s', stride=None, confidence=0.25, counter_kw=None, every_s=2.0):
    z = np.load(f'{CACHE}/{frag}_{model}.npz'); det, n = z['det'], int(z['n']); fps = fps_of(frag)
    stride = stride or auto_stride(fps)
    tr = Tracker(high_thr=max(confidence, 0.3), max_missed=max(8, int(1.5 * fps / stride)))
    c = Counter([CountLine(*l) for l in (lines or KL[frag])], 0.7, True, **(counter_kw or {}))
    det = det[np.argsort(det[:, 0], kind='stable')]; starts = np.searchsorted(det[:, 0], np.arange(n + 1)); ev = []; allt = {}
    step = int(every_s * fps)
    for idx in range(0, n, stride):
        d = det[starts[idx]:starts[idx + 1]]
        tracks, fin = tr.update(idx, d[:, 1:5], d[:, 5], d[:, 6].astype(int))
        c.see(idx, fps, d[:, 1:5], d[:, 5])
        for t in tracks: c.observe(t, idx)
        for t in fin: allt[t.id] = t; ev += c.finish(t, fps)
        if idx % step == 0: ev += c.settle(idx, fps, tr.tracks)
    for t in tr.flush(): allt[t.id] = t; ev += c.finish(t, fps)
    ev += c.settle(n, fps, final=True)
    ev = [e for e in ev if e.id not in c.dropped and e.counted]; ev.sort(key=lambda e: e.frame)
    return ev, c, allt
if __name__ == '__main__':
    frag = sys.argv[1]; ev, c, allt = kcount(frag)
    t = collections.Counter((e.stream, 'twijfel' if any(('geschat' in r or 'gekoppeld' in r or 'één tellijn' in r) for r in e.reasons) else 'ok') for e in ev)
    for k, v in sorted(t.items()): print(f'{v:4d} {k[0]:16s} {k[1]}')
    print(len(ev), 'samengevoegd', len(c.merges))
