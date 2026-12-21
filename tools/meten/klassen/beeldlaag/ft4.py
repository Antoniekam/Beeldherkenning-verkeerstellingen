"""ft4.py [epochs]: als ft3 train, maar met beeldvariatie tijdens het trainen (grijs, onscherp, lage resolutie, jpeg, andere uitsnede).
De elf vaste blokken worden per stap opnieuw doorgerekend; meting op de bewaarde tussenuitkomsten (zonder variatie). Hervat na onderbreking."""
import sys, os, json, time, numpy as np, cv2, torch
sys.path.insert(0, '/home/user/work/t'); import ft3
from ft3 import R, T, cat, W, C, NB, prepare
TAG = os.environ.get('TAG', 'aug'); CK = f'{W}/ft4_{TAG}.ck'; rng = np.random.default_rng(int(os.environ.get('SEED', '0')))

def aug(c, r):
    h, w = c.shape[:2]
    d = [int(r.uniform(-0.08, 0.08) * s) for s in (w, h, w, h)]  # randen verschuiven: afsnijden of aanvullen
    c = cv2.copyMakeBorder(c, max(0, -d[1]), max(0, d[3]), max(0, -d[0]), max(0, d[2]), cv2.BORDER_REPLICATE)
    c = c[max(0, d[1]):c.shape[0] - max(0, -d[3]), max(0, d[0]):c.shape[1] - max(0, -d[2])]
    if min(c.shape[:2]) < 8: c = cv2.resize(c, (max(8, c.shape[1]), max(8, c.shape[0])))
    if r.random() < 0.5: c = c[:, ::-1]
    if r.random() < 0.5:
        f = r.uniform(0.3, 0.9); s = cv2.resize(c, (max(6, int(c.shape[1] * f)), max(6, int(c.shape[0] * f))), interpolation=cv2.INTER_AREA); c = cv2.resize(s, (c.shape[1], c.shape[0]), interpolation=cv2.INTER_LINEAR)
    if r.random() < 0.2: c = cv2.GaussianBlur(c, (0, 0), r.uniform(0.5, 1.5))
    if r.random() < 0.4: g = cv2.cvtColor(np.ascontiguousarray(c), cv2.COLOR_BGR2GRAY); c = cv2.merge([g, g, g])
    x = c.astype(np.float32) / 255; x = np.clip((x - 0.5) * r.uniform(0.7, 1.35) + 0.5 + r.uniform(-0.12, 0.12), 0, 1) ** r.uniform(0.75, 1.35); c = (x * 255).astype(np.uint8)
    if r.random() < 0.4: c = cv2.imdecode(cv2.imencode('.jpg', c, [cv2.IMWRITE_JPEG_QUALITY, int(r.integers(15, 70))])[1], 1)
    return np.ascontiguousarray(c)

class DS(torch.utils.data.Dataset):
    def __init__(s, items): s.it = items
    def __len__(s): return len(s.it)
    def __getitem__(s, i):
        r = np.random.default_rng(); return torch.from_numpy(prepare(aug(cv2.imread(s.it[i]['path']), r))), s.it[i]['y']

def main(epochs):
    torch.manual_seed(0); np.random.seed(0)
    it = ft3.items(); paths = json.load(open(C + '/paths.json')); idx = {p: i for i, p in enumerate(paths)}
    tok = np.memmap(C + '/tok.f16', np.float16, 'r', shape=(len(paths), 2, 197, 768)); it = [r for r in it if r['path'] in idx]
    y = np.array([r['y'] for r in it]); ci = np.array([idx[r['path']] for r in it])
    ctl = np.array([r['src'] == 'oud' and r['frag'] in T.CONTROLE for r in it]); bl = np.array([r['src'] == 'nieuw' and R.blind(r['cam']) for r in it])
    PR = T.prior([json.loads(r['votes']) if r['src'] == 'oud' else {str(r['cls']): 1.0} for r in it], np.array([r['src'] == 'oud' and r['cam'] in T.SNELWEG for r in it]))
    tr = np.where(~ctl & ~bl)[0]; print(len(tr), 'training;', int(ctl.sum()), 'controle;', int(bl.sum()), 'blind', flush=True)
    m3 = np.load(W + '/model3.npz'); v = ft3.model(); net = ft3.Net(v, m3['W'], m3['b'])
    for p in v.parameters(): p.requires_grad = False
    cnt = np.bincount(y[tr], minlength=len(cat.FINE)).astype(float); cw = np.minimum(np.where(cnt > 0, (cnt.max() / np.maximum(cnt, 1)) ** 0.5, 0), 6)
    lossf = torch.nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32), label_smoothing=0.05)
    lr_b, lr_h = float(os.environ.get('LRB', '2e-5')), float(os.environ.get('LRH', '2e-4'))
    opt = torch.optim.AdamW([dict(params=[p for n, p in net.named_parameters() if not n.startswith('head')], lr=lr_b), dict(params=net.head.parameters(), lr=lr_h)], weight_decay=0.05)
    B = 32; spe = (len(tr) + B - 1) // B; steps = epochs * spe; sched = torch.optim.lr_scheduler.OneCycleLR(opt, [lr_b, lr_h], total_steps=steps, pct_start=0.1)
    ep0 = 0
    if os.path.exists(CK):
        ck = torch.load(CK); net.load_state_dict(ck['net']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched']); ep0 = ck['ep']; print('hervat na ronde', ep0, flush=True)
    def predict(sel):
        net.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(sel), 64):
                s = sel[i:i + 64]; x = torch.from_numpy(np.asarray(tok[np.sort(ci[s]), 0]).astype(np.float32)); o = np.argsort(np.argsort(ci[s])); out.append(torch.softmax(net(x), 1).numpy()[o])
        return np.concatenate(out)
    def ev(titel, mask, kort):
        sel = np.where(mask)[0]; P = predict(sel) * PR[sel]; P /= P.sum(1, keepdims=True); ls = T.rapport(titel, y[sel], P.argmax(1), P.max(1))
        for l in (ls[:1] if kort else ls): print(l, flush=True)
    dl = torch.utils.data.DataLoader(DS([it[i] for i in tr]), batch_size=B, shuffle=True, num_workers=2, drop_last=False)
    t0 = time.time()
    for ep in range(ep0, epochs):
        net.train(); tot = n = 0
        for st, (x, yy) in enumerate(dl):
            with torch.no_grad(): h = ft3.blocks(v, ft3.stem(v, x), 0, NB)
            loss = lossf(net(h), yy); opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += float(loss) * len(yy); n += len(yy)
            if st % 20 == 0: print('  stap', st, spe, round(time.time() - t0), 's', flush=True)
        print(f'ronde {ep + 1}: verlies {tot / n:.3f} na {round(time.time() - t0)} s', flush=True)
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), ep=ep + 1), CK + '.tmp'); os.replace(CK + '.tmp', CK)
        last = ep == epochs - 1; ev(f'ronde {ep + 1} controle', ctl, not last); ev(f'ronde {ep + 1} blind', bl, not last)
    torch.save(net.state_dict(), f'{W}/ft4_{TAG}.pt'); print('klaar', flush=True)
if __name__ == '__main__': main(int(sys.argv[1]) if len(sys.argv) > 1 else 6)
