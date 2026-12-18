"""sheetmix.py TAG KLASSE1,KLASSE2,... [n] : vel met onbeoordeelde uitsnedes van meerdere voorlopige klassen."""
import sys, os, collections
sys.path.insert(0, 't'); import sheet3
rows, L = sheet3.load(); tag = sys.argv[1]; ks = sys.argv[2].split(','); n = int(sys.argv[3]) if len(sys.argv) > 3 else 100
CAP = int(os.environ.get('CAP', '0')); cnt = collections.Counter(); it = []
for r in rows:
    if r['zs'] in ks and r['key'] not in L:
        ck = '_'.join(r['clip'].split('_')[:-2]) + r['zs']
        if CAP and cnt[ck] >= CAP: continue
        cnt[ck] += 1; it.append(r)
it.sort(key=lambda r: ks.index(r['zs'])); print(len(it)); sheet3.sheet(it[:n], tag)
