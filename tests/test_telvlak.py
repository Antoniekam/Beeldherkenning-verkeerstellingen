"""Voertuigen die precies op de tellijn achter een ander voertuig schuilgaan (verkeerstelling/telvlak.py)."""
from types import SimpleNamespace

import numpy as np

from verkeerstelling import categories as cat
from verkeerstelling.counting import CountLine, Counter, Event
from verkeerstelling.telvlak import HIDDEN_HINT, Telvlak

LINE = CountLine("A", (300, 0), (300, 400))
FPS = 25.0


def _track(i, frames, x0, v, y=(100, 140), w=60, cls=cat.COCO_CAR):
    """Een kader dat met v beeldpunten per beeld naar rechts rijdt; x0 = links op beeld 0."""
    h = [(f, np.array([x0 + v * f, y[0], x0 + v * f + w, y[1]], float), 0.9, cls) for f in frames]
    return SimpleNamespace(id=i, history=h, hits=len(h))


def _event(i, frame, stream="A (heen)"):
    return Event(id=i, track_id=i, frame=frame, time_s=frame / FPS, stream=stream, category_auto="Personenauto",
                 category="Personenauto", confidence=0.9, doubt=False)


def _stukken():
    """Auto 1/2 kruist de lijn rond beeld 45 terwijl hij van 38 tot 53 achter bestelbus 3 schuilgaat."""
    return [_track(1, range(10, 38), 0, 6), _track(2, range(53, 90), 0, 6)]


BUS = dict(y=(80, 160), w=130)                        # staat lager in beeld (dichterbij) en is hoger en breder


def _vlak(tracks):
    v = Telvlak([LINE], FPS)
    for t in tracks + [_track(99, range(0, 200), 0, 0, y=(380, 399), w=10)]:      # houdt de opname lang genoeg
        v.add(t)
    return v


def _way():
    a, b = LINE.side((200, 140)), LINE.side((400, 140))
    return "A (heen)" if b > a else "A (terug)"


def test_auto_achter_bestelbus_op_de_lijn_telt_alsnog():
    v = _vlak(_stukken() + [_track(3, range(0, 100), 100, 3, **BUS)])
    found = v.find([_event(3, 40, _way())])
    assert [(p.first, p.second) for p in found] == [(1, 2)]
    p = found[0]
    assert 40 <= p.frame <= 50 and abs(p.place - 0.35) < 0.02 and _way() == ("A (heen)" if p.way > 0 else "A (terug)")


def test_zonder_voertuig_ervoor_alleen_als_het_precies_klopt():
    a, b = _stukken()
    assert len(_vlak([a, b]).find([])) == 1                          # exact in het verlengde
    elders = _track(2, range(53, 90), 50, 6)                         # ruim een kaderhoogte ernaast, niets ervoor
    assert _vlak([a, elders]).find([]) == []


def test_los_kader_op_een_geteld_voertuig_telt_niet():
    # Voertuig 4 is de auto zelf, gewoon geteld; de losse stukken liggen er steeds bovenop.
    v = _vlak(_stukken() + [_track(4, range(5, 95), -2, 6, y=(98, 142), w=64)])
    assert v.find([_event(4, 45, _way())]) == []


def test_tegenligger_of_lange_onderbreking_wordt_niet_verbonden():
    a, _ = _stukken()
    bus = _track(3, range(0, 190), 100, 3, **BUS)
    terug = _track(2, range(53, 90), 900 - 230, -6)                  # rijdt de andere kant op
    laat = _track(2, range(38 + 60, 180), -230, 6)                   # ruim 2,2 s later
    assert _vlak([a, terug, bus]).find([_event(3, 40, _way())]) == []
    assert _vlak([a, laat, bus]).find([_event(3, 40, _way())]) == []


def test_elk_stuk_telt_hooguit_een_keer():
    a, b = _stukken()
    tweede = _track(5, range(54, 90), 6, 6)
    assert len(_vlak([a, b, tweede, _track(3, range(0, 100), 100, 3, **BUS)]).find([_event(3, 40, _way())])) == 1


def test_telling_krijgt_beeld_uitsnede_en_twijfelvlag(tmp_path):
    import cv2
    from verkeerstelling import pipeline
    from verkeerstelling.project import Project
    path = str(tmp_path / "v.avi")
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 25, (600, 400))
    for _ in range(100):
        w.write(np.full((400, 600, 3), 120, np.uint8))
    w.release()
    p = Project(video=path, lines=[LINE])
    (p.folder / "snapshots").mkdir(parents=True, exist_ok=True)
    p.events = [_event(3, 40, _way())]
    v = _vlak(_stukken() + [_track(3, range(0, 100), 100, 3, **BUS)])
    loose = {1: (5.0, "crops/v000001_0.jpg", [], cat.COCO_CAR, 0.8, {"2": 3.0}),
             2: (9.0, "crops/v000002_0.jpg", [], cat.COCO_CAR, 0.9, {"2": 4.0})}
    ((e, _),) = pipeline.hidden_events(p, v, loose, Counter([LINE]), FPS)
    assert e.counted and e.doubt and e.reasons == [HIDDEN_HINT] and e.stream == _way()
    assert e.crop == "crops/v000002_0.jpg" and e.votes == {"2": 7.0} and (p.folder / e.snapshot).exists()
    assert e.frame_start == 10 and e.frame_end == 89 and 0.3 < e.plek["A"] < 0.4
