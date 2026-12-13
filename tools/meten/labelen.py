"""lab.py PREDFILE 'Z:1 2 3' 'M:4 5' ...  -> labels.json (per bestandsnaam)"""
import sys, json, os
K = {'Z':'Zwaar','M':'Middelzwaar','L':'Licht','B':'Bus','O':'Motor','R':'Brom-/snorfiets','F':'Fiets','V':'Voetganger','A':'Landbouwvoertuig','X':None,'G':'geen_voertuig'}
meta = json.load(open(sys.argv[1])); lab = json.load(open('labels.json')) if os.path.exists('labels.json') else {}
for a in sys.argv[2:]:
    k, ids = a.split(':')
    for i in ids.split(): lab[meta[int(i)]['file']] = K[k]
json.dump(lab, open('labels.json', 'w'), indent=0)
from collections import Counter; print(Counter(v or 'X' for v in lab.values()))
