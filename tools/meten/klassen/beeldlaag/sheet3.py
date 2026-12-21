"""sheet3.py KLASSE [start] [n] [filter]: contactvel van voorlopig als KLASSE gesorteerde uitsnedes (over alle stukken), genummerd.
Schrijft sheets/<tag>.jpg en sheets/<tag>.json (nummer -> sleutel)."""
import sys, os, json, glob, numpy as np, cv2
def load():
    L = json.load(open('labels3.json')) if os.path.exists('labels3.json') else {}
    rows = []
    for f in sorted(glob.glob('mined/*/sel.json')):
        clip = f.split('/')[1]
        for r in json.load(open(f)): r['clip'] = clip; r['key'] = clip + '/' + r['f']; rows.append(r)
    return rows, L
def sheet(items, tag, cols=10, cell=150):
    n = len(items); rowsn = (n + cols - 1) // cols
    img = np.full((rowsn * cell, cols * cell, 3), 40, np.uint8)
    for i, r in enumerate(items):
        c = cv2.imread(f"mined/{r['clip']}/crops/{r['f']}")
        if c is None: continue
        h, w = c.shape[:2]; s = (cell - 4) / max(h, w); c = cv2.resize(c, (max(1, int(w * s)), max(1, int(h * s))))
        y, x = (i // cols) * cell + 2, (i % cols) * cell + 2
        img[y:y + c.shape[0], x:x + c.shape[1]] = c
        cv2.putText(img, str(i), (x + 2, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3); cv2.putText(img, str(i), (x + 2, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
    os.makedirs('sheets', exist_ok=True); cv2.imwrite(f'sheets/{tag}.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    json.dump([r['key'] for r in items], open(f'sheets/{tag}.json', 'w'))
if __name__ == '__main__':
    rows, L = load(); k = sys.argv[1]; start = int(sys.argv[2]) if len(sys.argv) > 2 else 0; n = int(sys.argv[3]) if len(sys.argv) > 3 else 80
    flt = sys.argv[4] if len(sys.argv) > 4 else ''
    CAP = int(os.environ.get('CAP', '0'))
    it = [r for r in rows if (r['zs'] == k or (k.endswith('*') and r['zs'].startswith(k[:-1]))) and r['key'] not in L and flt in r['clip']]
    if CAP:
        import collections; cnt = collections.Counter(); Lc = collections.Counter('_'.join(k2.split('/')[0].split('_')[:-2]) + '|' + (v or 'X') for k2, v in L.items()); out = []
        for r in it:
            ck = '_'.join(r['clip'].split('_')[:-2])
            if cnt[ck] + Lc.get(ck + '|' + k, 0) < CAP: out.append(r); cnt[ck] += 1
        it = out
    print(len(it), 'onbeoordeeld van', k)
    tag = f"{k.replace('/', '_').replace(' ', '_')[:26]}_{start}"; sheet(it[start:start + n], tag); print('sheets/' + tag + '.jpg')
