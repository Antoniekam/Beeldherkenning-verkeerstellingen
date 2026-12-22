"""cacheadd.py B|L : tussenuitkomsten voor NIEUWE gelabelde uitsnedes achteraan de bestaande cache plakken (geen kopie van de hele cache nodig)."""
import sys, os, json, time, numpy as np, cv2, torch
sys.path.insert(0, '/home/user/work/t'); import ft3, ft5
from verkeerstelling.classifier import prepare
W = ft3.W; big = sys.argv[1] == 'L'; C = ft5.C if big else ft3.C
paths = json.load(open(C + '/paths.json')); have = set(paths); todo = [r['path'] for r in ft3.items() if r['path'] and r['path'] not in have]
print(len(paths), 'in cache;', len(todo), 'nieuw', flush=True)
v = ft5.model() if big else ft3.model(); NB = ft5.NB if big else ft3.NB; t0 = time.time(); E = []
per = int(np.prod((ft5.SH if big else (2, 197, 768)))) * 2; assert os.path.getsize(C + '/tok.f16') == len(paths) * per
with torch.no_grad(), open(C + '/tok.f16', 'ab') as f:
    for i in range(0, len(todo), 32):
        ims = [cv2.imread(p) for p in todo[i:i + 32]]; k = len(ims)
        if big:
            h = ft3.blocks(v, ft3.stem(v, torch.from_numpy(np.stack([prepare(c) for c in ims]))), 0, NB)
            E.append((v.ln_post(ft3.blocks(v, h, NB, 24)[:, 0]) @ v.proj).numpy()); f.write(h.numpy().astype(np.float16).tobytes())
        else:
            h = ft3.blocks(v, ft3.stem(v, torch.from_numpy(np.stack([prepare(c) for c in ims] + [prepare(c[:, ::-1]) for c in ims]))), 0, NB).numpy().astype(np.float16)
            f.write(np.stack([h[:k], h[k:]], 1).tobytes())
        f.flush(); json.dump(paths + todo[:i + k], open(C + '/paths.json', 'w'))
        if i % 160 == 0: print(i, len(todo), round(time.time() - t0), 's', flush=True)
        if big:
            bp = json.load(open(W + '/big_paths.json')); B = np.load(W + '/big.npy'); new = [p for p in todo[i:i + k] if p not in set(bp)]
            if new: np.save(W + '/big.npy', np.concatenate([B, E[-1][[todo[i:i + k].index(p) for p in new]]])); json.dump(bp + new, open(W + '/big_paths.json', 'w'))
print('klaar', len(paths) + len(todo), flush=True)
