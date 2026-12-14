import sys, cv2, json, numpy as np
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__file__), '..', '..', '..'))
from verkeerstelling import snelheid as S
bg = cv2.imread(sys.argv[1], 0)
spec = json.loads(sys.argv[2])
lijnen = [S.IjkLijn(tuple(a), tuple(b), lat, st, gp) for a, b, lat, st, gp in spec]
cal = S.ijk(lijnen, bg)
for l in lijnen:
    print('lijn', l.lateraal, 'punten', len(l.punten), [p[0] for p in l.punten if p[1] == 'b'])
print('rest px', cal.rest_px, '|', cal.controle, '| rel', cal.rel_fout, 'y', cal.y_min, cal.y_max)
vis = cv2.cvtColor(bg, cv2.COLOR_GRAY2BGR)
for l in lijnen:
    for i, k, x, y in l.punten:
        cv2.circle(vis, (int(x), int(y)), 3, {'b': (0, 0, 255), 'e': (0, 255, 0), 'l': (255, 0, 255)}[k], -1)
for yy in np.arange(cal.y_min - 12, cal.y_max + 13, 6):
    p = cal.naar_beeld([(cal.x_min - 7, yy), (cal.x_max + 7, yy)]).astype(int)
    cv2.line(vis, tuple(p[0]), tuple(p[1]), (255, 200, 0), 1)
cv2.imwrite(sys.argv[3], vis)
json.dump(cal.to_dict(), open(sys.argv[3] + '.json', 'w'))
