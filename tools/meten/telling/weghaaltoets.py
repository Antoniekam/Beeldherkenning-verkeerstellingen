"""Weghaaltoets voor de rode kaders in de controlevideo:  python weghaaltoets.py video.mp4 [video2.mp4 ...]

De video's moeten al verwerkt zijn (sporen.npz in de map _telling). Er verandert niets aan de telling. Per video:
- rood: hoeveel rode kaders er nu in de controlevideo staan, met de beelden;
- gewoon: haal een telling weg; het kader op dat voertuig moet dan rood zijn;
- zwaar: haal ook het spoor rond de tellijn weg, alsof het voertuig daar achter een ander schuilging; minstens een van
  de twee overgebleven stukken moet dan rood zijn.
Een telling die zelf een dubbeltelling is, hoort niet rood te worden: het voertuig is dan nog steeds geteld."""
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from verkeerstelling import controlevideo as cv  # noqa: E402
from verkeerstelling.project import Project  # noqa: E402
from verkeerstelling.sporen import Sporen  # noqa: E402

ROND_S = 12          # alleen dit stuk rond de telling opnieuw bepalen: veel sneller, zelfde uitkomst


def rond(s: Sporen, a: float, z: float) -> Sporen:
    q = Sporen()
    q.tot, q.hoort_bij = s.tot, s.hoort_bij
    for i, klasse, beelden, kaders in zip(s.ids, s.klassen, s.beelden, s.kaders):
        if beelden[-1] >= a and beelden[0] <= z:
            q.ids.append(i), q.klassen.append(klasse), q.beelden.append(beelden), q.kaders.append(kaders)
    return q


def toets(video: str) -> None:
    p = Project.for_video(video)
    s = Sporen.load(p.folder)
    rood = [b.rood_vanaf for b in cv.banen(p, s, p.fps) if b.rood_vanaf is not None]
    tellingen = [e for e in p.events if e.counted and e.track_id >= 0]
    gewoon, zwaar, n_zwaar, w = [], [], 0, ROND_S * p.fps
    for e in tellingen:
        d = rond(s, e.frame - w, e.frame + w)
        q = copy.copy(p)
        q.events = [x for x in p.events if x is not e and (x.track_id in d.ids or abs(x.frame - e.frame) < w)]
        b = max((b for b in cv.banen(q, d, p.fps) if b.beelden[0] <= e.frame <= b.beelden[-1]),
                key=lambda b: cv._zelfde_plek(b.kader(e.frame), e.box), default=None)
        if b is None or b.rood_vanaf is None or cv._zelfde_plek(b.kader(e.frame), e.box) < 0.3:
            gewoon.append(e.id)
        if e.track_id not in d.ids:
            continue
        i = d.ids.index(e.track_id)
        beelden, kaders, klasse, gat = d.beelden[i], d.kaders[i], d.klassen[i], max(3, int(0.25 * p.fps))
        voor, na = beelden < e.frame - gat, beelden > e.frame + gat
        if max(voor.sum(), na.sum()) < 5:
            continue
        n_zwaar += 1
        for lijst in (d.ids, d.klassen, d.beelden, d.kaders):
            lijst.pop(i)
        resten = set()
        for k, m in enumerate((voor, na)):
            if m.sum() >= 2:
                d.ids.append(10 ** 7 + k), d.klassen.append(klasse), d.beelden.append(beelden[m]), d.kaders.append(kaders[m])
                resten.add((int(beelden[m][0]), tuple(kaders[m][0].tolist())))
        if not any(b.rood_vanaf is not None and (b.start, tuple(b.kaders[0].tolist())) in resten for b in cv.banen(q, d, p.fps)):
            zwaar.append(e.id)
    print(f"{Path(video).name}: {len(tellingen)} tellingen | {len(rood)} rood {rood}\n"
          f"  gewoon {len(tellingen) - len(gewoon)}/{len(tellingen)}, niet rood: {gewoon}\n"
          f"  zwaar {n_zwaar - len(zwaar)}/{n_zwaar}, niet rood: {zwaar}", flush=True)


if __name__ == "__main__":
    for v in sys.argv[1:]:
        toets(v)
