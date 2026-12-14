"""Meet de periode van onderbroken markering op de luchtfoto (PDOK, 8 cm) rond RD-punten.
Ketens van streepjes (3 m) op één lijn; periode = helling van middens tegen volgnummer."""
import sys, cv2, numpy as np, subprocess, os
R = .08
def blobs_of(g):
    bg = cv2.medianBlur(g, 31)
    bw = (((g.astype(int) - bg) > 45) * 255).astype(np.uint8)
    num, lab, st, cen = cv2.connectedComponentsWithStats(bw)
    out = []
    for k in range(1, num):
        if not (15 < st[k, 4] < 400): continue
        x, y, w, h = st[k, :4]
        ys, xs = np.where(lab[y:y+h, x:x+w] == k); P = np.c_[xs + x, ys + y].astype(float); m = P.mean(0)
        vt = np.linalg.svd(P - m, full_matrices=False)[2]; d = vt[0]
        t = (P - m) @ d; w2 = (P - m) @ vt[1]
        L, Wd = (np.ptp(t) + 1) * R, (np.ptp(w2) + 1) * R
        if 2.5 < L < 3.6 and 0.08 < Wd < 0.5:
            out.append((m, d if d[0] >= 0 else -d, L))
    return out
def chains(bl):
    res = []
    used = set()
    for i, (m, d, L) in enumerate(bl):
        if i in used: continue
        n = np.array([-d[1], d[0]])
        mem = [j for j, (m2, d2, L2) in enumerate(bl) if abs((m2 - m) @ n) * R < 0.3 and abs(d @ d2) > 0.995]
        if len(mem) < 4: continue
        used |= set(mem)
        s = np.array(sorted(((bl[j][0] - m) @ d) * R for j in mem))
        idx = np.round((s - s[0]) / 12.1).astype(int)
        if len(set(idx)) < len(idx): continue
        p = np.polyfit(idx, s, 1); r = s - np.polyval(p, idx)
        if np.abs(r).max() < 0.6 and idx.max() >= 3:
            res.append((p[0], len(idx), idx.max(), float(np.std(r)), np.median([bl[j][2] for j in mem])))
    return res
def meet(X, Y, half=70):
    W = int(2 * half / R)
    f = os.path.join(os.environ.get('LF_CACHE', 'luchtfoto_cache'), f'{int(X)}_{int(Y)}.png')
    if not os.path.exists(f):
        subprocess.run(['curl', '-s', '-o', f, f'https://service.pdok.nl/hwh/luchtfotorgb/wms/v1_0?SERVICE=WMS&VERSION=1.3.0&REQUEST=GetMap&LAYERS=Actueel_orthoHR&STYLES=&CRS=EPSG:28992&BBOX={X-half},{Y-half},{X+half},{Y+half}&WIDTH={W}&HEIGHT={W}&FORMAT=image/png'])
    g = cv2.imread(f, 0)
    return chains(blobs_of(g)) if g is not None else []
os.makedirs(os.environ.get('LF_CACHE', 'luchtfoto_cache'), exist_ok=True)
allc = []
for a in sys.argv[1:]:
    lab, xy = a.split(':') if ':' in a else ('', a)
    X, Y = map(float, xy.split(','))
    c = meet(X, Y); allc += [(lab,) + x for x in c]
    print(lab, f'{X:.0f},{Y:.0f}:', ' '.join(f'{p:.3f}({n},sd{sd:.2f},streep{L:.2f})' for p, n, mx, sd, L in c), flush=True)
pp = np.array([c[1] for c in allc]); w = np.array([c[3] for c in allc])
if len(pp): print('KETENS', len(pp), 'mediaan %.3f, gewogen gemiddelde %.3f, p10 %.3f p90 %.3f' % (np.median(pp), np.average(pp, weights=w), np.percentile(pp, 10), np.percentile(pp, 90)))
