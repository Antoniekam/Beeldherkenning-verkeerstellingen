"""ft5.py cache | train [epochs] : als ft3.py maar met het grotere beeldmodel CLIP ViT-L/14 (datacomp_xl).
cache: tussenuitkomst na blok 23 per uitsnede (ftcacheL/). train: blok 24 + eindlaag + klassenlaag; meet op controlestukken en blinde camera's."""
import sys, os, json, copy, time, numpy as np, cv2, torch
sys.path.insert(0, '/home/user/work/t'); import ft3
R, T, cat, W = ft3.R, ft3.T, ft3.cat, ft3.W
from verkeerstelling.classifier import prepare
NB = int(os.environ.get('NB', '23')); C = W + '/ftcacheL'; SH = (257, 1024)
def model():
    import open_clip
    m, _, _ = open_clip.create_model_and_transforms('ViT-L-14', pretrained='datacomp_xl_s13b_b90k'); m.eval(); return m.visual
def cache():
    os.makedirs(C, exist_ok=True); it = [r for r in ft3.items() if r['path']]; v = model(); paths = [r['path'] for r in it]
    json.dump(paths, open(C + '/paths.json', 'w')); N = len(paths)
    mm = np.memmap(C + '/tok.f16', np.float16, 'r+' if os.path.exists(C + '/tok.f16') else 'w+', shape=(N,) + SH)
    st = int(open(C + '/done.txt').read()) if os.path.exists(C + '/done.txt') else 0; t0 = time.time()
    with torch.no_grad():
        for i in range(st, N, 32):
            x = torch.from_numpy(np.stack([prepare(cv2.imread(p)) for p in paths[i:i + 32]]))
            if i == 0:
                e1 = v(x[:2]); e1 = e1 / e1.norm(dim=-1, keepdim=True); e2 = ft3.tail(v, ft3.blocks(v, ft3.stem(v, x[:2]), 0, 24)); print('controle zelfde uitkomst:', float((e1 * e2).sum(1).min()), flush=True)
            mm[i:i + 32] = ft3.blocks(v, ft3.stem(v, x), 0, NB).numpy().astype(np.float16)
            if i % 320 == 0: mm.flush(); open(C + '/done.txt', 'w').write(str(i + 32)); print(i, N, round(time.time() - t0), 's', flush=True)
    mm.flush(); open(C + '/done.txt', 'w').write(str(N)); print('klaar', N, flush=True)
class Net(torch.nn.Module):
    def __init__(s, v, Wh, bh):
        super().__init__(); s.blk = copy.deepcopy(v.transformer.resblocks[NB:]); s.ln = copy.deepcopy(v.ln_post)
        s.proj = torch.nn.Parameter(v.proj.detach().clone()); s.bf = getattr(v.transformer, 'batch_first', True)
        s.head = torch.nn.Linear(Wh.shape[1], Wh.shape[0]); s.head.weight.data = torch.tensor(Wh, dtype=torch.float32); s.head.bias.data = torch.tensor(bh, dtype=torch.float32)
    def forward(s, x):
        if not s.bf: x = x.permute(1, 0, 2)
        for b in s.blk: x = b(x)
        if not s.bf: x = x.permute(1, 0, 2)
        e = s.ln(x[:, 0]) @ s.proj; e = e / e.norm(dim=-1, keepdim=True)
        return s.head(e)
def train(epochs=6, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    paths = json.load(open(C + '/paths.json')); idx = {p: i for i, p in enumerate(paths)}; tok = np.memmap(C + '/tok.f16', np.float16, 'r', shape=(len(paths),) + SH)
    it = [r for r in ft3.items() if r['path'] in idx]; y = np.array([r['y'] for r in it]); ci = np.array([idx[r['path']] for r in it])
    ctl = np.array([r['src'] == 'oud' and r['frag'] in T.CONTROLE for r in it]); bl = np.array([r['src'] == 'nieuw' and R.blind(r['cam']) for r in it])
    PR = T.prior([json.loads(r['votes']) if r['src'] == 'oud' else {str(r['cls']): 1.0} for r in it], np.array([r['src'] == 'oud' and r['cam'] in T.SNELWEG for r in it]))
    tr = np.where(~ctl & ~bl)[0]; print(len(tr), 'training;', int(ctl.sum()), 'controle;', int(bl.sum()), 'blind', flush=True)
    # startpunt klassenlaag: lineaire laag op de vectoren van big1.py
    from sklearn.linear_model import LogisticRegression
    bp = {p: i for i, p in enumerate(json.load(open(W + '/big_paths.json')))}; E = np.load(W + '/big.npy'); E = E / np.linalg.norm(E, axis=1, keepdims=True); E = E[[bp[r['path']] for r in it]]
    lr = LogisticRegression(C=30, max_iter=3000).fit(E[tr], y[tr]); Wh = np.zeros((len(cat.FINE), 768), np.float32); bh = np.full(len(cat.FINE), -20, np.float32); Wh[lr.classes_] = lr.coef_; bh[lr.classes_] = lr.intercept_
    v = model(); net = Net(v, Wh, bh); del v
    cnt = np.bincount(y[tr], minlength=len(cat.FINE)).astype(float); cw = np.where(cnt > 0, (cnt.max() / np.maximum(cnt, 1)) ** 0.5, 0); cw = np.minimum(cw, 6)
    lossf = torch.nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32), label_smoothing=0.05)
    lr_b, lr_h = float(os.environ.get('LRB', '2e-5')), float(os.environ.get('LRH', '2e-4'))
    opt = torch.optim.AdamW([dict(params=[p for n, p in net.named_parameters() if not n.startswith('head')], lr=lr_b), dict(params=net.head.parameters(), lr=lr_h)], weight_decay=0.05)
    B = 32; steps = epochs * ((len(tr) + B - 1) // B); sched = torch.optim.lr_scheduler.OneCycleLR(opt, [lr_b, lr_h], total_steps=steps, pct_start=0.1)
    def predict(sel):
        net.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(sel), 64):
                s = ci[sel[i:i + 64]]; o = np.argsort(s); x = torch.from_numpy(np.asarray(tok[s[o]]).astype(np.float32)); out.append(torch.softmax(net(x), 1).numpy()[np.argsort(o)])
        return np.concatenate(out)
    def ev(titel, mask, kort=False, bewaar=None):
        sel = np.where(mask)[0]; P = predict(sel) * PR[sel]; P /= P.sum(1, keepdims=True); ls = T.rapport(titel, y[sel], P.argmax(1), P.max(1))
        for l in (ls[:1] if kort else ls): print(l, flush=True)
        if bewaar: np.savez(bewaar, P=P, y=y[sel], path=np.array([it[i]['path'] for i in sel]))
    ev('START controle', ctl, True); ev('START blind', bl, True)
    t0 = time.time(); st = 0
    for ep in range(epochs):
        net.train(); perm = np.random.permutation(tr); tot = 0
        for i in range(0, len(perm), B):
            b = perm[i:i + B]; b = b[np.argsort(ci[b])]; x = torch.from_numpy(np.asarray(tok[ci[b]]).astype(np.float32))
            loss = lossf(net(x), torch.from_numpy(y[b])); opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += float(loss) * len(b); st += 1
            if st % 20 == 0: print('  stap', st, steps, round(time.time() - t0), 's', flush=True)
        print(f'ronde {ep + 1}: verlies {tot / len(perm):.3f} na {round(time.time() - t0)} s', flush=True)
        last = ep == epochs - 1; ev(f'ronde {ep + 1} controle', ctl, not last, W + f'/predL_ctl_{ep + 1}.npz'); ev(f'ronde {ep + 1} blind', bl, not last, W + f'/predL_{ep + 1}.npz')
        torch.save(net.state_dict(), W + '/ft5_L.pt')
if __name__ == '__main__':
    cache() if sys.argv[1] == 'cache' else train(int(sys.argv[2]) if len(sys.argv) > 2 else 6)
