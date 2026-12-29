"""ReoLink-opnamen (bestanden van 5 minuten, RecM0A_<datum>_<begin>_<eind>_...mp4) klaarzetten voor de meting van de
aanhangerregel: kopiëren naar de werkmap, detecties opslaan en het pak met aansluitende paren maken (paarpak.py).

    python reopak.py <bronmap> 1125:1200-1600 1126:0845-1200          detecties en paren
    python reopak.py <bronmap> --alleen-detectie 1126:1200-1715       alleen detecties (voor een blinde meting later)
    python reopak.py <bronmap> ... --zonder 1126:1520,1126:1550       bestanden overslaan waarin dit tijdstip valt

Een bestand doet mee als zijn begintijd in het tijdvak valt. De stukken heten reo_<MMDD>_<UUMMSS>.
"""
import os
import re
import shutil
import subprocess
import sys

from common import *


def kies(bron, vakken, zonder=()):
    uit = []
    for naam in sorted(os.listdir(bron)):
        m = re.match(r'RecM0A_\d{4}(\d{4})_(\d{6})_(\d{6})_.*\.mp4$', naam)
        if not m:
            continue
        dag, begin, eind = m.group(1), m.group(2), m.group(3)
        if not any(d == dag and a + '00' <= begin < b + '00' for d, a, b in vakken):
            continue
        if any(d == dag and begin <= t + '00' < (eind if eind > begin else '240000') for d, t in zonder):
            continue
        uit.append((naam, f'reo_{dag}_{begin}'))
    return uit


if __name__ == '__main__':
    args = sys.argv[1:]
    alleen = '--alleen-detectie' in args
    zonder = []
    if '--zonder' in args:
        zonder = [tuple(z.split(':')) for z in args[args.index('--zonder') + 1].split(',')]
        del args[args.index('--zonder'):args.index('--zonder') + 2]
    args = [a for a in args if not a.startswith('--')]
    bron = args[0]
    vakken = [(v.split(':')[0], *v.split(':')[1].split('-')) for v in args[1:]]
    lijst = kies(bron, vakken, zonder)
    print(len(lijst), 'bestanden', flush=True)
    here = os.path.dirname(os.path.abspath(__file__))
    for naam, frag in lijst:
        doel = f'{FRAG}/{frag}.mp4'
        if not os.path.exists(doel):
            shutil.copy(os.path.join(bron, naam), doel + '.deel')
            os.replace(doel + '.deel', doel)
        if not os.path.exists(f'{CACHE}/{frag}_yolox_s.npz'):
            subprocess.run([sys.executable, os.path.join(here, 'detcache.py'), frag, 'yolox_s', '1'], check=True, cwd=here)
        if not alleen and not os.path.exists(f'{WORK}/paren/{frag}/paren.json'):
            import paarpak
            paarpak.pak(frag)
    print('KLAAR', len(lijst), flush=True)
