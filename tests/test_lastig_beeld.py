"""Lastig beeld: kijkvensters rond de tellijnen, de inzittendenregel en het vangnet overdag."""
import numpy as np

from verkeerstelling import categories as cat
from verkeerstelling import vangnet
from verkeerstelling.counting import Counter, CountLine, Event
from verkeerstelling.detector import Detector, line_windows
from verkeerstelling.tracker import Tracker


def test_kijkvenster_rond_korte_tellijn_en_niet_rond_lange():
    kort, lang = CountLine("W", (800, 400), (1000, 400)), CountLine("A", (100, 900), (1800, 900))
    wins = line_windows([kort, lang], (1080, 1920))
    assert len(wins) == 1                               # de lange lijn beslaat het beeld al: een venster wint niets
    x1, y1, x2, y2 = wins[0]
    assert (x2 - x1, y2 - y1) == (480, 480) and x1 <= 800 and x2 >= 1000 and y1 <= 400 <= y2
    assert line_windows([kort], (480, 640)) == []       # klein beeld: het model ziet alles al op volle scherpte


def test_kijkvenster_blijft_binnen_het_beeld_en_dubbele_vallen_samen():
    wins = line_windows([CountLine("A", (10, 20), (150, 20)), CountLine("B", (20, 40), (160, 40))], (1080, 1920))
    assert wins == [(0, 0, 480, 480)]


class _Nep(Detector):
    """Detector zonder model: `_raw` geeft per aanroep vooraf opgegeven kaders."""

    def __init__(self, per_call):
        self.conf, self.iou, self.keep, self.night_boost = 0.25, 0.5, cat.COCO_RELEVANT, False
        self.per_call, self.seen = list(per_call), []

    def _raw(self, frame):
        self.seen.append(frame.shape[:2])
        b = self.per_call.pop(0)
        b = np.array(b, np.float32).reshape(-1, 4)
        return b, np.full(len(b), 0.8, np.float32), np.full(len(b), cat.COCO_CAR)


def test_detectie_in_venster_komt_terug_op_de_plek_in_het_hele_beeld():
    frame = np.zeros((1080, 1920, 3), np.uint8)
    d = _Nep([[], [[100, 100, 200, 180], [0, 50, 60, 120]]])
    out = d.detect(frame, [(800, 300, 1280, 780)])
    assert d.seen == [(1080, 1920), (480, 480)]
    # Het kader tegen de vensterrand is een afgesneden voertuig en vervalt; het andere schuift mee met het venster.
    assert out.boxes.round().tolist() == [[900, 400, 1000, 480]]


def test_zelfde_voertuig_in_beeld_en_venster_is_een_kader():
    frame = np.zeros((1080, 1920, 3), np.uint8)
    d = _Nep([[[900, 400, 1000, 480]], [[102, 101, 199, 181]]])
    assert len(d.detect(frame, [(800, 300, 1280, 780)]).boxes) == 1


def _rij(counter, tracker, f, boxes, classes):
    tracks, done = tracker.update(f, np.array(boxes, np.float32).reshape(-1, 4), np.full(len(boxes), 0.9), np.array(classes))
    for t in tracks:
        counter.observe(t, f)
    return done


def _tel(paden, fps=25.0):
    """paden: [(klasse, functie beeld -> kader of None)]. Geeft de tellingen."""
    lines = [CountLine("A", (0, 100), (400, 100))]
    tracker, counter, events = Tracker(), Counter(lines), []
    for f in range(40):
        cur = [(c, p(f)) for c, p in paden]
        cur = [(c, b) for c, b in cur if b is not None]
        for t in _rij(counter, tracker, f, [b for _, b in cur], [c for c, _ in cur]):
            events.extend(counter.finish(t, fps))
    for t in tracker.flush():
        events.extend(counter.finish(t, fps))
    return [e for e in events if e.id not in counter.dropped and e.counted]


def test_bestuurder_achter_de_voorruit_telt_niet_als_voetganger():
    auto = lambda f: [100, 20 + 5 * f, 220, 80 + 5 * f]
    bestuurder = lambda f: [150, 30 + 5 * f, 180, 60 + 5 * f]          # rijdt mee binnen het kader van de auto
    ev = _tel([(cat.COCO_CAR, auto), (cat.COCO_PERSON, bestuurder)])
    assert len(ev) == 1 and ev[0].category == cat.PERSONENAUTO


def test_voetganger_naast_de_auto_telt_wel():
    auto = lambda f: [100, 20 + 5 * f, 220, 80 + 5 * f]
    voetganger = lambda f: [300, 30 + 5 * f, 330, 90 + 5 * f]
    assert len(_tel([(cat.COCO_CAR, auto), (cat.COCO_PERSON, voetganger)])) == 2


def _plak(K=120, N=600, fps=25.0):
    """Tijd-plak met rustige achtergrond: grijs met wat ruis en een vaste streep (belijning)."""
    rng = np.random.default_rng(1)
    S = np.full((K, N, 3), 110, np.uint8)
    S[40:44] = 200
    return (S.astype(np.int16) + rng.integers(-4, 5, S.shape)).clip(0, 255).astype(np.uint8)


def _net(S, spans_per_frame=None, fps=25.0):
    net = vangnet.MotionNet([CountLine("A", (0, 0), (0, S.shape[0] / 0.6))], fps, (2000, 2000))
    side = np.full((2, S.shape[0]), 110, np.uint8)
    for i in range(S.shape[1]):
        net.add(i, [S[:, i]], [(spans_per_frame or {}).get(i, [])], [side])
    net.finish()
    return net


def test_vangnet_vindt_beweging_zonder_kader():
    S = _plak()
    S[20:70, 200:230] = 30                       # donker voertuig, 1,2 s over de lijn, het model zag niets
    net = _net(S)
    assert len(net.passages) == 1
    p = net.passages[0]
    assert abs(p.f0 - 200) <= 3 and abs(p.f1 - 229) <= 3 and 0.1 < p.t0 < 0.25 and 0.5 < p.t1 < 0.65
    line = CountLine("A", (0, 0), (0, 200))
    found, replaced = vangnet.unmatched(net.passages, [], [line], 25.0)
    assert len(found) == 1 and not replaced


def test_vangnet_zwijgt_als_het_model_het_voertuig_volgde():
    S = _plak()
    S[20:70, 200:230] = 30
    net = _net(S, {i: [(7, 18, 72)] for i in range(198, 232)})
    assert net.passages == []
    assert net.vehicle_widths(0)[7] > 0.3        # en het leert hoe breed een voertuig op deze lijn is


def test_vangnet_negeert_belichtingssprong_en_smalle_vlek():
    S = _plak()
    S[:, 300:340] = np.clip(S[:, 300:340].astype(np.int16) + 60, 0, 255).astype(np.uint8)   # camera stelt belichting bij
    S[90:94, 400:430] = 30                                                                    # vogel, blad, regendruppel
    net = _net(S)
    line = CountLine("A", (0, 0), (0, 200))
    found, _ = vangnet.unmatched(net.passages, [], [line], 25.0)
    assert found == []


def _ev(frame, box, cls, stream="A (heen)", n=1):
    return Event(id=n, track_id=n, frame=frame, time_s=frame / 25, stream=stream, category_auto="", category="", confidence=0.9,
                 doubt=False, box=box, votes={str(cls): 5.0})


def test_vangnet_telling_van_model_dekt_de_vlek_en_kielzog_telt_niet():
    line = CountLine("A", (0, 0), (0, 200))
    voertuig = lambda e: max(e.votes, key=e.votes.get) in ("2", "5", "7")
    vlek = vangnet.Passage(0, 200, 200, 230, 0.2, 0.6, 3000, width=0.4, way=1)
    geteld = _ev(210, [-30, 40, 30, 110], cat.COCO_CAR)             # telling midden in de vlek
    assert vangnet.unmatched([vlek], [geteld], [line], 25.0, voertuig)[0] == []
    kielzog = vangnet.Passage(0, 240, 240, 270, 0.2, 0.6, 3000, width=0.4, way=1)   # weerschijn 1,2 s achter de auto
    assert vangnet.unmatched([kielzog], [geteld], [line], 25.0, voertuig)[0] == []
    later = vangnet.Passage(0, 400, 400, 430, 0.2, 0.6, 3000, width=0.4, way=1)
    assert len(vangnet.unmatched([later], [geteld], [line], 25.0, voertuig)[0]) == 1


def test_vangnet_vervangt_persoon_in_vlek_van_voertuigformaat():
    line = CountLine("A", (0, 0), (0, 200))
    voertuig = lambda e: max(e.votes, key=e.votes.get) in ("2", "5", "7")
    vlek = vangnet.Passage(0, 200, 200, 230, 0.2, 0.6, 3000, width=0.4, way=1)
    persoon = _ev(212, [-10, 50, 10, 90], cat.COCO_PERSON)          # stuk voertuig tussen de spijlen van een reling
    found, replaced = vangnet.unmatched([vlek], [persoon], [line], 25.0, voertuig)
    assert len(found) == 1 and replaced == [persoon]


def _video(tmp_path, n=300):
    import cv2
    path = str(tmp_path / "dag.avi")
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for _ in range(n):
        w.write(np.full((48, 64, 3), 120, np.uint8))
    w.release()
    return path


class _Vast:
    """Nepmodel dat op elk beeld dezelfde kaders ziet."""

    def __init__(self, boxes, score=0.8):
        self.boxes, self.score, self.calls = np.array(boxes, np.float32).reshape(-1, 4), score, 0

    def detect(self, frame):
        from verkeerstelling.detector import Detections
        self.calls += 1
        return Detections(self.boxes.copy(), np.full(len(self.boxes), self.score, np.float32),
                          np.full(len(self.boxes), cat.COCO_CAR))


def test_lastig_beeld_schakelt_overdag_naar_het_zwaardere_model(tmp_path):
    from verkeerstelling import pipeline
    from verkeerstelling.project import Project
    p = Project(video=_video(tmp_path), lines=[CountLine("A", (0, 24), (64, 24))])
    # Het zware model ziet op elk beeld een auto op de tellijn, het snelle ziet niets: lastig beeld.
    det = {"yolox_s": _Vast([]), "yolox_m": _Vast([[20, 10, 40, 26]])}
    seen = []
    pipeline.run(p, on_progress=lambda pr: seen.append(pr.model), detectors=det)
    assert p.lastig == (pipeline.HARD_SAMPLES, pipeline.HARD_SAMPLES) and pipeline.is_hard(*p.lastig)
    assert set(seen) - {""} == {"yolox_m"} and det["yolox_s"].calls == pipeline.HARD_SAMPLES


def test_gewoon_beeld_blijft_op_het_snelle_model(tmp_path):
    from verkeerstelling import pipeline
    from verkeerstelling.project import Project
    p = Project(video=_video(tmp_path), lines=[CountLine("A", (0, 24), (64, 24))])
    # Beide modellen zien dezelfde auto; een auto ver van de tellijn die alleen het zware ziet telt niet mee.
    det = {"yolox_s": _Vast([[20, 10, 40, 26]]), "yolox_m": _Vast([[21, 10, 41, 26]])}
    seen = []
    pipeline.run(p, on_progress=lambda pr: seen.append(pr.model), detectors=det)
    assert p.lastig == (0, pipeline.HARD_SAMPLES) and set(seen) - {""} == {"yolox_s"}
    assert det["yolox_m"].calls == pipeline.HARD_SAMPLES


def test_te_weinig_voertuigen_zegt_niets():
    from verkeerstelling import pipeline
    assert not pipeline.is_hard(5, 5) and pipeline.is_hard(4, 20) and not pipeline.is_hard(2, 20)


def test_berijder_hoort_bij_zijn_fiets():
    """Een los gevolgde berijder ligt zijn hele leven in het kader van de fiets; een voetganger ernaast niet."""
    from verkeerstelling.counting import Counter
    teller = Counter([])
    fiets = {f: (100 + f, 40, 140 + f, 100) for f in range(40)}
    berijder = {f: (104 + f, 38, 136 + f, 80) for f in range(5, 35)}
    ernaast = {f: (125 + f, 40, 160 + f, 95) for f in range(5, 35)}
    kruist = {f: (60 + 3 * f, 45, 90 + 3 * f, 90) for f in range(5, 35)}       # loopt achter de fiets langs
    kort = {f: b for f, b in berijder.items() if f < 12}
    assert teller._rider(berijder, fiets)
    assert not teller._rider(ernaast, fiets) and not teller._rider(kruist, fiets) and not teller._rider(kort, fiets)
