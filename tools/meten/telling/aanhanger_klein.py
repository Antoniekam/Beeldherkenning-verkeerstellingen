"""Kleine aanhanger achter een personenauto of bestelauto: wat doet de stap met het soortenmodel (pipeline.koppel_aanhangers)?

    python aanhanger_klein.py reo08 c10b dccb ...     echte verwerking op opgeslagen detecties, stap uit tegen stap aan
    python aanhanger_klein.py --beeld rtd2            ook een blad met beelden van elk beoordeeld paar (gt/klein_<fragment>_N.jpg)

De verwerking draait één keer. 'Uit' is dezelfde uitkomst met de vervallen tellingen er weer bij. Per fragment staat
elk paar dat het soortenmodel beoordeelde erbij, met de score; vanaf pipeline.AANHANGER_ZEKER vervalt de achterste telling.
"""
import collections
import os
import shutil
import sys

from common import *
import mergeview
from echt3 import Opgeslagen
from evalgt import evaluate
from verkeerstelling import pipeline
from verkeerstelling.classifier import Classifier
from verkeerstelling.counting import CountLine, PART_HINT
from verkeerstelling.project import Project


def meet(frag, klassemodel, model='yolox_s'):
    p = Project.for_video(f'{FRAG}/{frag}.mp4')
    shutil.rmtree(p.folder, ignore_errors=True)
    p.lines = [CountLine(*l) for l in LINES[frag]]
    pipeline.AANHANGER_LOG = log = []
    try:
        pipeline.run(p, detector=Opgeslagen(frag, model), classifier=klassemodel)
    finally:
        pipeline.AANHANGER_LOG = None
    aan = [e for e in p.events if e.counted]
    weg = [f for _, f, _ in p.aanhangers]
    uit = sorted(aan + weg, key=lambda e: e.frame)
    return p, {'uit': uit, 'aan': aan}, log


if __name__ == '__main__':
    args = sys.argv[1:]
    beeld = '--beeld' in args
    klassemodel = Classifier(groot=False)
    assert klassemodel.has_fine and klassemodel.trailer_text is not None, "beeldlaag of aanhanger_tekst.npz ontbreekt"
    tot = {'uit': collections.Counter(), 'aan': collections.Counter()}
    for frag in [a for a in args if not a.startswith('--')]:
        p, uitkomst, log = meet(frag, klassemodel)
        for naam, ev in uitkomst.items():
            twijfel = sum(PART_HINT in e.reasons for e in ev)
            if not os.path.exists(f'{GT}/GT_{frag}.json'):
                print(f"{frag:16s} stap {naam}  tellingen {len(ev):4d}  (geen handtelling)  ter controle {twijfel}", flush=True)
                continue
            res, det = evaluate(frag, ev)
            t = collections.Counter()
            for r in res.values():
                t.update(r)
            tot[naam].update(t)
            print(f"{frag:16s} stap {naam}  tellingen {len(ev):4d}  echt {t['gt']:4d}  goed {t['goed']:4d}  gemist {t['gemist']:2d}  "
                  f"richting {t['richting']:2d}  dubbel {t['dubbel']:2d}  vals {t['vals']:2d}  ter controle {twijfel}",
                  [(g['line'], g['frame']) for g in det['gemist']], flush=True)
        for lead, follow, apart, score in log:
            print(f"         paar: {lead.stream}, beeld {lead.frame} en {follow.frame} ({apart:.1f} s), score {score:.2f}"
                  f"{'  -> een telling' if score >= pipeline.AANHANGER_ZEKER else ''}", flush=True)
        if beeld and log:
            from verkeerstelling.sporen import Sporen
            s = Sporen.load(p.folder)
            T = {i: {int(f): [float(v) for v in k] for f, k in zip(fr, ka)} for i, fr, ka in zip(s.ids, s.beelden, s.kaders)} if s else {}
            paren = [(f, l) for l, f, _, _ in log if l.track_id in T and f.track_id in T]
            if paren:
                print('        ', mergeview.sheet(frag, paren, T, f'{GT}/klein_{frag}', W=520, per=6))
    for naam, t in tot.items():
        if t:
            print(f"totaal   stap {naam}  echt {t['gt']:4d}  goed {t['goed']:4d}  gemist {t['gemist']:2d}  richting {t['richting']:2d}  "
                  f"dubbel {t['dubbel']:2d}  vals {t['vals']:2d}")
