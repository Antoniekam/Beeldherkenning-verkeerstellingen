"""ft3.py cache | train [epochs] : traint het laatste blok van het beeldmodel (CLIP ViT-B/16) mee op de gelabelde uitsnedes.
cache: rekent per uitsnede (en gespiegeld) de tussenuitkomst na blok 11 uit en bewaart die (ftcache/).
train: traint blok 12 + eindlaag + klassenlaag op de bewaarde tussenuitkomsten; meet op controlestukken en blinde camera's.
Zelfde verdeling als train3.py (oude controlestukken en blinde nieuwe camera's buiten training)."""
import sys, os, json, glob, copy, time, numpy as np, cv2, torch
sys.path.insert(0, '/home/user/work/t'); import train3 as R
T, cat = R.T, R.cat
sys.path.insert(0, '/home/user/beeldherkenning-verkeerstellingen')
from verkeerstelling.classifier import prepare
W = '/home/user/work'; NB = int(os.environ.get('NB', '11')); C = W + ('/ftcache' if NB == 11 else f'/ftcache{NB}')  # aantal bevroren blokken
torch.set_num_threads(int(os.environ.get('THREADS', '4')))

SPOOR = os.environ.get('SPOOR', '0') == '1'   # ook de uitsnedes uit het spoor van gelabelde voertuigen (vote1.py) als training

def items():
    d = np.load('/home/user/beeldherkenning-verkeerstellingen/tools/meten/klassen/data.npz')
    out = []
    for i, s in enumerate(d['sleutel'].astype(str)):
        p = None
        f, rest = s.split('/', 1)
        for q in (f'{W}/klassen/proj/{f}/{f}_telling/{rest}', f'{W}/klassen/' + s.replace('/', '/crops/', 2).replace('mine/crops/', 'mine/', 1)):
            if os.path.exists(q): p = q; break
        out.append(dict(path=p, y=int(d['klasse'][i]), src='oud', frag=str(d['fragment'][i]), cam=str(d['camera'][i]), votes=str(d['votes'][i])))
    L = json.load(open(W + '/labels3.json')); UIT = set(json.load(open(W + '/uitgesloten.json')))
    for f in sorted(glob.glob(W + '/mined/*/sel.json')):
        clip = f.split('/')[-2]
        if clip in UIT: continue
        for r in json.load(open(f)):
            v = L.get(clip + '/' + r['f'])
            if v:
                out.append(dict(path=f'{W}/mined/{clip}/crops/{r["f"]}', y=cat.FINE.index(v), src='nieuw', cam=R.camkey(clip), cls=r['cls']))
                d = f'{W}/vote/{clip}/{r["f"][:-4]}'
                if SPOOR and not R.blind(R.camkey(clip)) and os.path.exists(d + '/emb.npz') and len(np.load(d + '/emb.npz')['cos']) and np.load(d + '/emb.npz')['cos'].max() >= 0.92:
                    for c in json.load(open(d + '/info.json'))['crops']:
                        b = c['box']
                        if (b[2] - b[0]) * (b[3] - b[1]) >= 3000:
                            out.append(dict(path=f'{d}/{c["f"]}', y=cat.FINE.index(v), src='nieuw', cam=R.camkey(clip), cls=r['cls'], spoor=True))
    if os.environ.get('FIX', '1') != '0' and os.path.exists(W + '/fix_labels.json'):
        # labels die op groot formaat opnieuw zijn beoordeeld (20 dec): ander label, of None = uit één beeld niet te bepalen
        fix = json.load(open(W + '/fix_labels.json')); res = []
        for r in out:
            if r['path'] in fix:
                if fix[r['path']] is None: continue
                r['y'] = cat.FINE.index(fix[r['path']])
            res.append(r)
        out = res
    return out

def model():
    import open_clip
    m, _, _ = open_clip.create_model_and_transforms('ViT-B-16', pretrained='laion400m_e32'); m.eval(); return m.visual

def stem(v, x):
    x = v.conv1(x); x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
    cls = v.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype)
    x = torch.cat([cls, x], 1) + v.positional_embedding.to(x.dtype)
    return v.ln_pre(x)

def blocks(v, x, a, b):
    bf = getattr(v.transformer, 'batch_first', True)
    if not bf: x = x.permute(1, 0, 2)
    for blk in v.transformer.resblocks[a:b]: x = blk(x)
    if not bf: x = x.permute(1, 0, 2)
    return x

def tail(v, x):  # na de blokken: eindnorm, klasse-token, projectie, normeren
    x = v.ln_post(x[:, 0]); x = x @ v.proj
    return x / x.norm(dim=-1, keepdim=True)

def cache():
    os.makedirs(C, exist_ok=True); it = items(); v = model()
    done = json.load(open(C + '/paths.json')) if os.path.exists(C + '/paths.json') else []
    todo = [r['path'] for r in it if r['path'] and r['path'] not in set(done)]
    print(len(it), 'voorbeelden;', sum(1 for r in it if not r['path']), 'zonder beeld;', len(todo), 'nog te doen', flush=True)
    n0 = len(done); N = n0 + len(todo)
    old = np.memmap(C + '/tok.f16', np.float16, 'r', shape=(n0, 2, 197, 768)) if n0 else None
    mm = np.lib.format.open_memmap(C + '/tok_new.npy', 'w+', np.float16, (N, 2, 197, 768))
    if n0: mm[:n0] = old
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(todo), 32):
            ims = [cv2.imread(p) for p in todo[i:i + 32]]
            x = torch.from_numpy(np.stack([prepare(c) for c in ims] + [prepare(c[:, ::-1]) for c in ims]))
            if i == 0 and n0 == 0:
                e1 = v(x[:2]); e1 = e1 / e1.norm(dim=-1, keepdim=True); e2 = tail(v, blocks(v, stem(v, x[:2]), 0, 12))
                print('controle zelfde uitkomst:', float((e1 * e2).sum(1).min()), flush=True)
            h = blocks(v, stem(v, x), 0, NB).numpy().astype(np.float16); k = len(ims)
            mm[n0 + i:n0 + i + k, 0] = h[:k]; mm[n0 + i:n0 + i + k, 1] = h[k:]
            if i % 320 == 0: print(i, len(todo), round(time.time() - t0), 's', flush=True)
    mm.flush(); del mm
    a = np.load(C + '/tok_new.npy', mmap_mode='r'); b = np.memmap(C + '/tok2.f16', np.float16, 'w+', shape=a.shape)
    for i in range(0, N, 256): b[i:i + 256] = a[i:i + 256]
    b.flush(); del a, b; os.replace(C + '/tok2.f16', C + '/tok.f16'); os.remove(C + '/tok_new.npy')
    json.dump(done + todo, open(C + '/paths.json', 'w')); print('klaar', N)

class Net(torch.nn.Module):
    def __init__(s, v, Wh, bh):
        super().__init__(); s.blk = copy.deepcopy(v.transformer.resblocks[NB:]); s.ln = copy.deepcopy(v.ln_post)
        s.proj = torch.nn.Parameter(v.proj.detach().clone()); s.bf = getattr(v.transformer, 'batch_first', True)
        s.head = torch.nn.Linear(512, Wh.shape[1]); s.head.weight.data = torch.tensor(Wh.T, dtype=torch.float32); s.head.bias.data = torch.tensor(bh, dtype=torch.float32)
    def forward(s, x):
        if not s.bf: x = x.permute(1, 0, 2)
        for b in s.blk: x = b(x)
        if not s.bf: x = x.permute(1, 0, 2)
        e = s.ln(x[:, 0]) @ s.proj; e = e / e.norm(dim=-1, keepdim=True)
        return s.head(e)

def train(epochs=6, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    it = items(); paths = json.load(open(C + '/paths.json')); idx = {p: i for i, p in enumerate(paths)}
    tok = np.memmap(C + '/tok.f16', np.float16, 'r', shape=(len(paths), 2, 197, 768))
    it = [r for r in it if r['path'] in idx]
    y = np.array([r['y'] for r in it]); ci = np.array([idx[r['path']] for r in it])
    ctl = np.array([r['src'] == 'oud' and r['frag'] in T.CONTROLE for r in it]); bl = np.array([r['src'] == 'nieuw' and R.blind(r['cam']) for r in it])
    PR = T.prior([json.loads(r['votes']) if r['src'] == 'oud' else {str(r['cls']): 1.0} for r in it],
                 np.array([r['src'] == 'oud' and r['cam'] in T.SNELWEG for r in it]))
    tr = np.where(~ctl & ~bl)[0]; print(len(tr), 'training;', int(ctl.sum()), 'controle;', int(bl.sum()), 'blind', flush=True)
    m3 = np.load(W + '/model3.npz'); v = model(); net = Net(v, m3['W'], m3['b']); del v
    cnt = np.bincount(y[tr], minlength=len(cat.FINE)).astype(float); cw = np.where(cnt > 0, (cnt.max() / np.maximum(cnt, 1)) ** 0.5, 0); cw = np.minimum(cw, 6)
    lossf = torch.nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32), label_smoothing=0.05)
    lr_b, lr_h = float(os.environ.get('LRB', '2e-5')), float(os.environ.get('LRH', '2e-4'))
    opt = torch.optim.AdamW([dict(params=[p for n, p in net.named_parameters() if not n.startswith('head')], lr=lr_b),
                             dict(params=net.head.parameters(), lr=lr_h)], weight_decay=0.05)
    B = 32; steps = epochs * ((len(tr) + B - 1) // B); sched = torch.optim.lr_scheduler.OneCycleLR(opt, [lr_b, lr_h], total_steps=steps, pct_start=0.1)
    def predict(sel):
        net.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(sel), 64):
                x = torch.from_numpy(np.asarray(tok[np.sort(ci[sel[i:i + 64]]), 0]).astype(np.float32))
                o = np.argsort(np.argsort(ci[sel[i:i + 64]])); out.append(torch.softmax(net(x), 1).numpy()[o])
        return np.concatenate(out)
    def ev(titel, mask, kort=False):
        sel = np.where(mask)[0]; P = predict(sel) * PR[sel]; P /= P.sum(1, keepdims=True); ls = T.rapport(titel, y[sel], P.argmax(1), P.max(1))
        for l in (ls[:1] if kort else ls): print(l, flush=True)
        return P
    ev('START controle', ctl, True); ev('START blind', bl, True)
    t0 = time.time(); st = 0
    for ep in range(epochs):
        net.train(); perm = np.random.permutation(tr); tot = 0
        for i in range(0, len(perm), B):
            b = perm[i:i + B]; o = np.argsort(ci[b]); b = b[o]; fl = np.random.randint(0, 2, len(b))
            x = torch.from_numpy(np.asarray(tok[ci[b], fl]).astype(np.float32))
            loss = lossf(net(x), torch.from_numpy(y[b])); opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += float(loss) * len(b); st += 1
            if st % 20 == 0: print('  stap', st, steps, round(time.time() - t0), 's', flush=True)
        print(f'ronde {ep + 1}: verlies {tot / len(perm):.3f} na {round(time.time() - t0)} s', flush=True)
        last = ep == epochs - 1; ev(f'ronde {ep + 1} controle', ctl, not last); ev(f'ronde {ep + 1} blind', bl, not last)
        torch.save(net.state_dict(), W + ('/ft3.pt' if NB == 11 else f'/ft3_nb{NB}.pt'))

if __name__ == '__main__':
    if sys.argv[1] == 'cache': cache()
    else: train(int(sys.argv[2]) if len(sys.argv) > 2 else 6)
