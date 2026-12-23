"""Echte verwerking (pipeline.run) op een fragment met een handtelling in tijdvakken (zie lastig.py).

    python echt2.py f01b yolox_s [aantal beelden] [venster]     # 'venster' = met kijkvensters rond de tellijnen
"""
import sys, time, shutil
from common import *
import lastig
from verkeerstelling.project import Project
from verkeerstelling.counting import CountLine
from verkeerstelling import pipeline, vangnet

frag, model = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3].isdigit() else None
p = Project.for_video(f'{FRAG}/{frag}.mp4')
shutil.rmtree(p.folder, ignore_errors=True)
p.lines = [CountLine(*l) for l in LINES[frag]]
p.settings.model = model
p.settings.line_zoom = 'venster' in sys.argv
t = time.time(); pipeline.run(p, max_frames=n)
ev = [e for e in p.events if e.counted]
net = [e for e in ev if vangnet.NET_HINT in e.reasons]
print(frag, model, 'tellingen', len(ev), 'waarvan vangnet', [(e.stream, e.frame) for e in net], f'{time.time() - t:.0f}s')
if n is None:
    lastig.toon(frag, model + (' venster' if p.settings.line_zoom else ''), *lastig.vergelijk(frag, ev))
