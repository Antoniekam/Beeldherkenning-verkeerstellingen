"""Beelden met spoorkaders en nummers voor een reeks beeldnummers (uitsnede optioneel)."""
from kcount import *
def look(frag, allt, frames, out, roi=None, ids=None, cols=4, w=420):
    cap = cv2.VideoCapture(f'{FRAG}/{frag}.mp4'); tiles = []
    for f in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, img = cap.read()
        if not ok: break
        for t in allt.values():
            if ids and t.id not in ids: continue
            for o in t.history:
                if o[0] == f:
                    b = [int(v) for v in o[1]]; col = (0, 220, 255) if not ids or len(ids) > 6 else [(0,220,255),(0,255,0),(255,100,0),(255,0,255),(0,0,255),(255,255,0)][sorted(ids).index(t.id)]
                    cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), col, 1); cv2.putText(img, str(t.id), (b[0], b[1] - 2), 0, 0.45, col, 1)
        for n, a, b in KL[frag]: cv2.line(img, a, b, (0, 255, 255), 1)
        if roi: img = img[roi[1]:roi[3], roi[0]:roi[2]]
        img = cv2.resize(img, (w, int(img.shape[0] * w / img.shape[1]))); cv2.putText(img, str(f), (3, 14), 0, 0.5, (255, 255, 255), 2); tiles.append(img)
    while len(tiles) % cols: tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(out, np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]), [cv2.IMWRITE_JPEG_QUALITY, 85])
