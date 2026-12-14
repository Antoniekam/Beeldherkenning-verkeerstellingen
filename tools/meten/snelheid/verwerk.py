"""run.py VIDEO IJKING.json LIJNEN.json UIT.pkl [max_frames] : verwerkt en bewaart per telling snelheid en spoor."""
import sys, json, pickle, time
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__file__), '..', '..', '..'))
from verkeerstelling import snelheid, pipeline
from verkeerstelling.project import Project
from verkeerstelling.counting import CountLine
video, ijk, lines, out = sys.argv[1:5]
mx = int(sys.argv[5]) if len(sys.argv) > 5 else None
p = Project(video=video)
p.lines = [CountLine(n, tuple(a), tuple(b)) for n, a, b in json.load(open(lines))]
p.ijking = snelheid.Ijking.from_dict(json.load(open(ijk)))
log = {}
orig = snelheid.meet
def meet(history, ijking, fps, lo=None, hi=None, **k):
    m = orig(history, ijking, fps, lo, hi, **k)
    log[(lo, hi, history[0][0])] = ([(f, [float(v) for v in b]) for f, b, *_ in history], m, fps)
    return m
snelheid.meet = meet
t0 = time.time()
pipeline.run(p, max_frames=mx)
print('klaar', time.time() - t0, 's;', p.tijd_uitleg, '; tijd_fps', p.tijd_fps)
pickle.dump({'events': [e.to_dict() for e in p.events], 'log': log, 'tfps': p.time_fps}, open(out, 'wb'))
ks = [e.kmh for e in p.events if e.kmh]
print(len(p.events), 'tellingen,', len(ks), 'met snelheid')
