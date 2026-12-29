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

# Nieuwe camera's (13 december 2026): A1 (10 beelden/s), A15, camera 26 en een fietspad met de weg ernaast.
# De b-stukken zijn een later tijdvak van dezelfde opname en zitten niet in de training van het samenvoegmodel.
LINES.update({
 'c10a': [('L', (40, 470), (880, 470)), ('R', (900, 560), (1740, 560))],
 'dcca': [('A', (150, 650), (960, 650)), ('B', (1560, 440), (1680, 640))],
 'd26a': [('N', (200, 420), (680, 400)), ('V', (975, 350), (990, 480))],
 'f01a': [('F', (0, 520), (620, 520)), ('W', (810, 620), (1450, 300))],
})
for _h, _s in (('c10b', 'c10a'), ('dccb', 'dcca'), ('d26b', 'd26a'), ('f01b', 'f01a'), ('n26a', 'd26a'), ('n26b', 'd26a')):
    LINES[_h] = LINES[_s]

JUNCTION = set()

# Verse fragmenten voor de eindmeting: zelfde camera en dus dezelfde tellijnen, ander tijdvak.
# x61, x27n en y27n hebben geen handtelling: daarop is met mergeview.py elke samenvoeging nagekeken.
for _h, _s in (('h61', 's61'), ('h28', 's28'), ('h27', 's27d'), ('h6mm', 's6mm'), ('x61', 's61'), ('x27n', 's27n'), ('y27n', 's27n')):
    LINES[_h] = LINES[_s]

# Fragmenten met een donker beeld (nacht): de teller let daar op dubbele kaders door koplampen.
DARK = {'s27n', 'x27n', 'y27n', 'n26a', 'n26b'}

# Lastig beeld (22 december 2026): tegenlicht, overbelichting, voertuigen deels achter een reling of hek.
# f01b = fietspad met de weg achter een reling in overbelicht regenbeeld; c54o = snelweg, verre rijbaan achter de
# vangrail (voertuigen daar rijden ook achter vrachtwagens op de voorste rijbaan langs).
LINES['c54o'] = [('N', (60, 330), (560, 400)), ('V', (845, 170), (870, 300))]

# Blinde proef van het telvlak (23 december 2026): camera 122, verre rijbaan deels achter vrachtwagens op de voorste.
LINES['c122a'] = LINES['c122b'] = [('V', (400, 290), (330, 450)), ('N', (420, 525), (1420, 800))]

# Blinde meting van 23 december 2026 (vangnet en telvlak): tijdvakken en camera's die niet voor het afstellen zijn gebruikt.
# b54 = camera 54 in de avondspits, b122a/b122b = camera 122 in twee andere kwartieren, r19/r192/r194 = drie buitenwegen.
LINES['b54'] = LINES['c54o']
LINES['b122a'] = LINES['b122b'] = LINES['c122a']
LINES['r19'] = [('A', (1120, 540), (460, 840))]
LINES['r192'] = [('A', (740, 640), (1130, 890))]
LINES['r194'] = [('A', (1040, 540), (100, 830))]

# ReoLink-camera van dichtbij (26 december 2026): 2560x1440, 15 beelden per seconde, schemer. Hierop is gevonden dat
# een bestelbus met aanhanger dubbel telde (bus en aanhanger kruisen de lijn meer dan 2 seconden na elkaar).
LINES['reo08'] = [('Weg', (640, 830), (2060, 770)), ('Fietspad links', (690, 480), (690, 630)), ('Fietspad rechts', (2200, 800), (2480, 800))]
for _h in ('reo0805', 'reo0830', 'reo1300', 'reo1500', 'rtd1', 'rtd2', 'rtd3', 'rts1', 'rts2'):   # andere tijdvakken van dezelfde camera; rt* = stukken uit de telmeting van 26 december (testdeel)
    LINES[_h] = LINES['reo08']


class _Lijnen(dict):
    """Elk ander stuk van de ReoLink-camera (naam begint met reo of rt, bijvoorbeeld reo_1126_093006) heeft dezelfde tellijnen."""

    def __missing__(self, naam):
        if naam.startswith(('reo', 'rt')):
            return self['reo08']
        raise KeyError(naam)

    def __contains__(self, naam):
        return dict.__contains__(self, naam) or (isinstance(naam, str) and naam.startswith(('reo', 'rt')))


LINES = _Lijnen(LINES)
