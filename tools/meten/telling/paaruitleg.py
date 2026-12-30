"""Waarom blijft een aansluitend paar dubbel? Per paar uit het pak van paarpak.py wat de teller en het soortenmodel zien.

    python paaruitleg.py rtd2 reo_1126_092654 ...

Per paar: seconden ertussen, kans van het samenvoegmodel, aandeel 'zwaar' van beide kaders, wat de teller aan het eind
over de ruimte tussen voertuigen weet (paren, aansluitend), en per uitsnede van het achterste kader (b, b1, b2) en van
het voorste (a): de score van de beschrijvingen, de drie best passende beschrijvingen, de kans 'auto met aanhanger' van
de beeldlaag en de drie waarschijnlijkste klassen.
"""
import json
import os
import sys

import cv2
import numpy as np

from common import *
from runcount import count
from verkeerstelling import categories as cat
from verkeerstelling.classifier import Classifier
from verkeerstelling.counting import Counter

clf = Classifier(groot=False)
AA = cat.FINE.index(cat.AUTO_AANHANGER)
for frag in sys.argv[1:]:
    pad = f'{WORK}/paren/{frag}'
    if not os.path.exists(f'{pad}/paren.json'):
        continue
    Counter.COUPLED = True
    count(frag)
    geleerd = {k: tuple(int(x) for x in v) for k, v in count.last._gap_seen.items()}
    for n, p in enumerate(json.load(open(f'{pad}/paren.json'))):
        print(f"{frag} {n:03d} beeld {p['fa']}/{p['fb']} {p['stream']} apart {p['apart']:.2f} s  model {p['p'] if p['p'] is None else round(p['p'], 3)}  "
              f"zwaar a {p['zwaar_a']:.2f} b {p['zwaar_b']:.2f}  geleerd {geleerd.get(p['stream'])}  "
              f"kaderverhouding b/a {p['kenmerken']['arab']:.2f}", flush=True)
        for naam in ('b', 'b1', 'b2', 'a'):
            f = f'{pad}/{n:03d}/{naam}.jpg'
            if not os.path.exists(f):
                continue
            img = cv2.imread(f)
            emb, fine = clf.embed([img], with_classes=True, groot=False)
            logits = clf.scale * (emb @ clf.trailer_text.T)
            e = np.exp(logits - logits.max(1, keepdims=True))
            e /= e.sum(1, keepdims=True)
            prompts = np.load(os.path.join(os.path.dirname(cat.__file__), 'aanhanger_tekst.npz'))['prompt']
            top = ', '.join(f"{prompts[i]} {e[0, i]:.2f}" for i in np.argsort(-e[0])[:3])
            kl = ', '.join(f"{cat.FINE[i]} {fine[0, i]:.2f}" for i in np.argsort(-fine[0])[:3])
            print(f"     {naam:2s} {img.shape[1]}x{img.shape[0]}  tekst {e[0, clf.trailer_is].sum():.2f} ({top})  beeldlaag AA {fine[0, AA]:.2f} ({kl})  score {clf.aanhanger([img]):.2f}", flush=True)
