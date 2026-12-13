"""Gedeelde instellingen voor het meten van de telnauwkeurigheid.

Werkmap (fragmenten, detecties, tijd-plak-beelden): omgevingsvariabele METEN_WERKMAP, standaard ./meetwerk.
De handtellingen (GT_*.json) staan in de map handtelling naast dit bestand.
"""
import os, shutil, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))            # de map met het pakket verkeerstelling
WORK = Path(os.environ.get('METEN_WERKMAP', 'meetwerk')).resolve()
FRAG, CACHE, GT = str(WORK / 'frag'), str(WORK / 'cache'), str(WORK / 'gt')
for _d in (FRAG, CACHE, GT):
    os.makedirs(_d, exist_ok=True)
for _f in (HERE / 'handtelling').glob('*.json'):      # handtellingen klaarzetten in de werkmap
    if not (Path(GT) / _f.name).exists():
        shutil.copy(_f, Path(GT) / _f.name)

# tellijnen per fragment (bronresolutie)
LINES = {
 's61':  [('L', (380, 585), (930, 585)), ('R', (915, 530), (1025, 430))],
 's76':  [('A', (650, 470), (1150, 470))],
 's0201':[('L', (200, 700), (1000, 700)), ('R', (1100, 700), (1800, 700))],
 's28':  [('NW', (330, 262), (330, 500)), ('ZO', (900, 470), (722, 718)), ('AF', (1035, 335), (1155, 295))],
 's27d': [('A', (0, 610), (900, 430))],
 's27n': [('A', (0, 610), (900, 430))],
 's6mm': [('A', (380, 660), (1380, 814)), ('B', (1400, 775), (1640, 545))],
}

JUNCTION = set()

# Verse fragmenten voor de eindmeting: zelfde camera en dus dezelfde tellijnen, ander tijdvak.
# x61, x27n en y27n hebben geen handtelling: daarop is met mergeview.py elke samenvoeging nagekeken.
for _h, _s in (('h61', 's61'), ('h28', 's28'), ('h27', 's27d'), ('h6mm', 's6mm'), ('x61', 's61'), ('x27n', 's27n'), ('y27n', 's27n')):
    LINES[_h] = LINES[_s]

# Fragmenten met een donker beeld (nacht): de teller let daar op dubbele kaders door koplampen.
DARK = {'s27n', 'x27n', 'y27n'}
