"""sheetk.py NAAM sleutels.json [per] [tegel]: contactvel(len) /tmp/NAAM_<start>.jpg voor een lijst sleutels 'stuk/uitsnede' of paden."""
import sys, json, numpy as np, cv2
keys = json.load(open(sys.argv[2])); per = int(sys.argv[3]) if len(sys.argv) > 3 else 48; S = int(sys.argv[4]) if len(sys.argv) > 4 else 225; cols = 1800 // S
for s in range(0, len(keys), per):
    tiles = []
    for n, k in enumerate(keys[s:s + per]):
        p = k if k.startswith('/') else '/home/user/work/mined/' + k.replace('/', '/crops/', 1); im = cv2.imread(p); h, w = im.shape[:2]; f = min(S / w, (S - 20) / h)
        im = cv2.resize(im, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_CUBIC); t = np.full((S, S, 3), 40, np.uint8); t[20:20 + im.shape[0], :im.shape[1]] = im
        cv2.putText(t, str(s + n), (2, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1); tiles.append(t)
    while len(tiles) % cols: tiles.append(np.full((S, S, 3), 40, np.uint8))
    cv2.imwrite(f'/tmp/{sys.argv[1]}_{s}.jpg', np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]))
print(len(keys))
