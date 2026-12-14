"""Tijd-plak per armlijn met de binnenkomsten (groen) en vertrekken (paars) van de tellingen erop."""
from nakijkblad import *
from verkeerstelling.kruispunt import crossings_of
def slit_pixels(frag, lines, every=2):
    cap = cv2.VideoCapture(f'{FRAG}/{frag}.mp4'); cols = {n: [] for n, _, _ in lines}; samp = {}
    for n, a, b in lines:
        L = int(np.hypot(b[0] - a[0], b[1] - a[1])); t = np.linspace(0, 1, L)
        samp[n] = ((a[0] + (b[0] - a[0]) * t).astype(int), (a[1] + (b[1] - a[1]) * t).astype(int))
    f = 0
    while True:
        if f % every:
            if not cap.grab(): break
        else:
            ok, img = cap.read()
            if not ok: break
            for n in cols: cols[n].append(img[samp[n][1], samp[n][0]])
        f += 1
    return {n: np.stack(v, 1) for n, v in cols.items()}
def marks(frag, ev, c, allt, lines):
    L = [CountLine(*l) for l in lines]; out = {l.name: [] for l in L}
    for i, e in enumerate(ev):
        h = ride_hist(e, c, allt)
        for cr in crossings_of(h, L, 0.0):
            l = next(x for x in L if x.name == cr[1]); p = np.array(((cr[3][0] + cr[3][2]) / 2, cr[3][3])); a, b = np.array(l.p1, float), np.array(l.p2, float)
            t = float(np.clip(np.dot(p - a, b - a) / np.dot(b - a, b - a), 0, 1)); out[cr[1]].append((cr[0], t, i + 1, e.stream))
    return out
def render(frag, ev, c, allt, out, lines=None, every=2, width=1300, minh=200):
    lines = lines or KL[frag]; px = slit_pixels(frag, lines, every); mk = marks(frag, ev, c, allt, lines); files = []
    for n, a, b in lines:
        img = px[n]; K = img.shape[0]; vs = max(1, round(minh / K)); img = cv2.resize(img, (img.shape[1], K * vs), interpolation=cv2.INTER_NEAREST).copy()
        img = np.vstack([np.zeros((14, img.shape[1], 3), np.uint8), img])
        for s in range(0, img.shape[1], 150 // every): cv2.putText(img, str(s * every), (s + 1, 10), 0, 0.33, (0, 255, 255), 1); cv2.line(img, (s, 10), (s, 14), (0, 255, 255), 1)
        for (f, t, num, st) in mk[n]:
            x, y = f // every, 14 + int(t * (K * vs - 1)); o, d = (st.split(' → ') + [''])[:2] if ' → ' in st else (None, None)
            col = (0, 255, 0) if o == n else (255, 0, 255) if d == n else (0, 200, 255)
            cv2.circle(img, (x, y), 5, col, 1); cv2.putText(img, f'{num}', (x + 6, y + 4), 0, 0.36, col, 1)
        for s in range(0, img.shape[1], width):
            fn = f'{out}_{n}_{s // width}.jpg'; cv2.imwrite(fn, img[:, s:s + width], [cv2.IMWRITE_JPEG_QUALITY, 88]); files.append(fn)
    return files
if __name__ == '__main__':
    frag = sys.argv[1]; ev, c, allt = kcount(frag); os.makedirs(f'sl_{frag}', exist_ok=True)
    print(render(frag, ev, c, allt, f'sl_{frag}/s'))
