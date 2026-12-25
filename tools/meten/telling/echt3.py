"""Echte verwerking (pipeline.run, met klassen) op opgeslagen detecties, tegen een handtelling in tijdvakken.

Geeft de telling zoals het programma haar levert en de klasse per voertuig, als die in de handtelling staat ("klasse").

    python echt3.py r19 r192 b54:yolox_m
"""
import collections
import shutil
import sys

import numpy as np

from common import *
import lastig
from verkeerstelling import categories as cat
from verkeerstelling import pipeline
from verkeerstelling.classifier import Classifier
from verkeerstelling.counting import CountLine
from verkeerstelling.detector import Detections
from verkeerstelling.project import Project


class Opgeslagen:
    """Speelt de detecties van detcache.py af (elk beeld), in plaats van het model opnieuw te draaien."""

    def __init__(self, frag, model):
        z = np.load(f'{CACHE}/{frag}_{model}.npz')
        assert int(z['stride']) == 1
        self.det = z['det'][z['det'][:, 5] >= 0.1]
        self.at = np.searchsorted(self.det[:, 0], np.arange(int(z['n']) + 1))
        self.n = 0

    def detect(self, frame, windows=None):
        d = self.det[self.at[self.n]:self.at[self.n + 1]]
        self.n += 1
        return Detections(d[:, 1:5].copy(), d[:, 5].copy(), d[:, 6].astype(int))


if __name__ == '__main__':
    goed, soort = collections.Counter(), collections.Counter()
    klassemodel = Classifier()
    assert klassemodel.has_fine and klassemodel.groot is not None, "klassemodellen ontbreken (clip_vision.onnx, clip_groot.onnx)"
    for a in sys.argv[1:]:
        frag, _, model = a.partition(':')
        p = Project.for_video(f'{FRAG}/{frag}.mp4')
        shutil.rmtree(p.folder, ignore_errors=True)
        p.lines = [CountLine(*l) for l in LINES[frag]]
        pipeline.run(p, detector=Opgeslagen(frag, model or "yolox_s"), classifier=klassemodel)
        ev = [e for e in p.events if e.counted]
        lastig.toon(frag, 'echt', *lastig.vergelijk(frag, ev))
        gt = lastig.bestand(frag)
        V = [v for v in gt['vehicles'] if v.get('klasse')]
        for i, j in lastig.koppel(V, lastig.rijen(ev), gt.get('pad', 25)).items():
            k, e = V[i]['klasse'], ev[j]
            goed['n'] += 1
            goed['klasse'] += k == e.category
            goed['ndw'] += cat.NDW[k] == cat.NDW.get(e.category)
            goed['twijfel'] += e.doubt
            goed['fout zonder twijfel'] += k != e.category and not e.doubt
            soort[k, k == e.category] += 1
            if k != e.category:
                print('   klasse', frag, V[i]['f0'], 'echt:', k, ' tool:', e.category, round(e.confidence, 2), 'twijfel' if e.doubt else 'ZEKER', e.reasons, p.folder / e.crop)
    if goed['n']:
        print('klasse:', dict(goed))
        for k in sorted({k for k, _ in soort}):
            print(f'  {k}: {soort[k, True]} van {soort[k, True] + soort[k, False]} goed')
