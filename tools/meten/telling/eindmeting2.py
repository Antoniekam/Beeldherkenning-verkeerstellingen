"""Eindmeting per stroom met de standaardinstelling van de app (overdag elk beeld, nacht ca. 10 analyses/s met YOLOX-M)."""
import sys, collections, json
from runcount import *; from evalgt import evaluate
from verkeerstelling.pipeline import auto_stride
TRAIN = ['s61', 's27d', 's6mm', 's28', 's76', 'h61', 'h27', 'h28', 'h6mm', 'c10a', 'dcca', 'd26a', 'f01a']
HOLD = [f for f in ['c10b', 'dccb', 'd26b'] if os.path.exists(f'{GT}/GT_{f}.json')]; NIGHT = [f for f in ['s27n', 'n26b'] if os.path.exists(f'{GT}/GT_{f}.json')]
def group(name, frags, night=False):
    tot = collections.Counter(); rows = []
    for f in frags:
        fps = FPS.get(f, 30.0); ev = count(f, model='yolox_m' if night else 'yolox_s', stride=auto_stride(fps, night)); res, det = evaluate(f, ev)
        for s, r in sorted(res.items()):
            extra = r.get('dubbel', 0) + r.get('vals', 0); g = r.get('gt', 0); ok = g - r.get('gemist', 0)
            rows.append((f, s, g, ok, 100 * ok / max(1, g) if g else 100.0, extra, 100 * extra / max(1, g), r.get('richting', 0)))
            tot.update(dict(gt=g, ok=ok, extra=extra, richting=r.get('richting', 0)))
    print(f'== {name}: {tot["gt"]} voertuigen, geteld {tot["ok"]} ({100 * tot["ok"] / max(1, tot["gt"]):.1f}%), dubbel/vals {tot["extra"]} ({100 * tot["extra"] / max(1, tot["gt"]):.1f}%), richting fout {tot["richting"]}')
    for r in rows: print(f'  {r[0]:5s} {r[1]:12s} {r[2]:4d} geteld {r[3]:4d} {r[4]:5.1f}%  dubbel {r[5]:2d} {r[6]:4.1f}%' + ('  <98' if r[4] < 98 else '') + ('  >2' if r[6] > 2 else ''))
    return rows
if __name__ == '__main__':
    group('training (dag)', TRAIN); group('controle (dag, niet in training)', HOLD); group('nacht', NIGHT, night=True)
