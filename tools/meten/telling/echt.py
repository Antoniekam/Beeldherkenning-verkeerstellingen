"""Echte verwerking (pipeline.run) op een fragment, daarna vergelijken met de handtelling.

    python echt.py s27n yolox_s
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from evalgt import evaluate
from verkeerstelling.project import Project
from verkeerstelling.counting import CountLine
from verkeerstelling import pipeline
frag, model = sys.argv[1], sys.argv[2]
p = Project.for_video(f'{FRAG}/{frag}.mp4')
p.lines = [CountLine(*l) for l in LINES[frag]]
p.settings.model = model
t = time.time(); pipeline.run(p)
ev = [e for e in p.events if e.counted]
print(frag, model, 'tellingen', len(ev), 'alle events', len(p.events), f'{time.time()-t:.0f}s')
res, det = evaluate(frag, ev)
for s, r in sorted(res.items()): print(' ', s, r)
