"""sheet4.py KLASSE [start] [n] [minp]: contactvel van nog niet beoordeelde uitsnedes die het nieuwe model als KLASSE ziet (sel4.json).
KLASSE '?' = laagste zekerheid eerst. Volgorde: per stuk. Schrijft sheets/<tag>.jpg + .json."""
import sys, os, json, glob
sys.path.insert(0, '/home/user/work/t'); import sheet3
L = json.load(open('labels3.json')); rows = []
for f in sorted(glob.glob('mined/*/sel4.json')):
    clip = f.split('/')[1]
    for r in json.load(open(f)):
        r['clip'] = clip; r['key'] = clip + '/' + r['f']
        if r['key'] not in L and 'zs' in r: rows.append(r)
if __name__ == '__main__':
    k = sys.argv[1]; start = int(sys.argv[2]) if len(sys.argv) > 2 else 0; n = int(sys.argv[3]) if len(sys.argv) > 3 else 80
    if k == 'tel':
        import collections; print(len(rows), collections.Counter(r['zs'] for r in rows).most_common()); sys.exit()
    area = lambda r: (r['box'][2] - r['box'][0]) * (r['box'][3] - r['box'][1])
    it = sorted(rows, key=lambda r: r['p']) if k == '?' else [r for r in rows if r['zs'] == k or (k == 'rest' and r['zs'] not in ('Trekker met oplegger', 'Bestelauto', 'Personenauto', 'Vrachtwagen', 'Voetganger', 'Fiets'))]
    if k == 'BV': it = sorted([r for r in rows if r['zs'] == 'Bestelauto' and r['p2'] in ('Vrachtwagen', 'Trekker met oplegger', 'Vrachtwagen met aanhanger', 'Losse trekker')], key=lambda r: r['p'])
    if k == 'OV': it = sorted([r for r in rows if r['zs'] == 'Trekker met oplegger'], key=lambda r: r['p'])
    if k == 'OW': it = sorted([r for r in rows if r['zs'] in ('Trekker met oplegger', 'Vrachtwagen met aanhanger', 'Bestelauto')], key=lambda r: -(r['box'][2] - r['box'][0]) / (r['box'][3] - r['box'][1]))
    it = [r for r in it if area(r) >= int(os.environ.get('MINA', '0'))]
    print(len(it), 'onbeoordeeld', k); tag = f"n4_{k.replace('/', '_').replace(' ', '_').replace('?', 'twijfel')[:20]}_{start}"
    sheet3.sheet(it[start:start + n], tag); print('sheets/' + tag + '.jpg')
