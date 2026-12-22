"""predpt.py B|L MODEL.pt UIT : kansen van een bijgetraind model (uit de cache) op controlestukken en blinde camera's, bewaard als UIT_ctl.npz / UIT_blind.npz."""
import sys, json, numpy as np, torch
sys.path.insert(0, '/home/user/work/t'); import ft3, ft5
R, T, cat, W = ft3.R, ft3.T, ft3.cat, ft3.W; big = sys.argv[1] == 'L'; M = ft5 if big else ft3; C = M.C
paths = json.load(open(C + '/paths.json')); idx = {p: i for i, p in enumerate(paths)}
tok = np.memmap(C + '/tok.f16', np.float16, 'r', shape=(len(paths),) + (ft5.SH if big else (2, 197, 768)))
it = [r for r in ft3.items() if r['path'] in idx]; y = np.array([r['y'] for r in it]); ci = np.array([idx[r['path']] for r in it])
ctl = np.array([r['src'] == 'oud' and r['frag'] in T.CONTROLE for r in it]); bl = np.array([r['src'] == 'nieuw' and R.blind(r['cam']) for r in it])
PR = T.prior([json.loads(r['votes']) if r['src'] == 'oud' else {str(r['cls']): 1.0} for r in it], np.array([r['src'] == 'oud' and r['cam'] in T.SNELWEG for r in it]))
sd = torch.load(sys.argv[2]); v = M.model(); n = len(cat.FINE)
net = M.Net(v, np.zeros((n, 768), np.float32), np.zeros(n, np.float32)) if big else M.Net(v, np.zeros((512, n), np.float32), np.zeros(n, np.float32)); net.load_state_dict(sd); net.eval(); del v
for naam, mask in (('ctl', ctl), ('blind', bl)):
    sel = np.where(mask)[0]; out = []
    with torch.no_grad():
        for i in range(0, len(sel), 64):
            s = ci[sel[i:i + 64]]; o = np.argsort(s); x = np.asarray(tok[s[o]]); x = torch.from_numpy((x if big else x[:, 0]).astype(np.float32)); out.append(torch.softmax(net(x), 1).numpy()[np.argsort(o)])
    P = np.concatenate(out) * PR[sel]; P /= P.sum(1, keepdims=True); print(T.rapport(f'{sys.argv[2]} {naam}', y[sel], P.argmax(1), P.max(1))[0], flush=True)
    np.savez(f'{W}/{sys.argv[3]}_{naam}.npz', P=P, y=y[sel], path=np.array([it[i]['path'] for i in sel]))
