import numpy as np

from verkeerstelling import instelcheck
from verkeerstelling.counting import CountLine
from verkeerstelling.detector import Detections


def test_geen_lijn():
    assert instelcheck.geometrie([], 1280, 720)[0].ernst == 2


def test_lijn_aan_beeldrand_en_vlak_bij_onderrand():
    pts = instelcheck.geometrie([CountLine("Lijn A", (0, 700), (600, 705))], 1280, 720)
    teksten = " ".join(p.tekst for p in pts)
    assert "beeldrand" in teksten and "rand van het beeld" in teksten


def test_goede_lijn_geen_punten():
    assert instelcheck.geometrie([CountLine("Lijn A", (60, 400), (1200, 420))], 1280, 720) == []


def test_kruispunt_te_weinig_armen_en_standaardnamen():
    pts = instelcheck.geometrie([CountLine("Arm 1", (0, 300), (0, 500))], 1280, 720, junction=True)
    assert [p.ernst for p in pts] == [2, 1]


def test_een_ijklijn():
    pts = instelcheck.geometrie([CountLine("A", (60, 400), (1200, 420))], 1280, 720, ijklijnen=1)
    assert len(pts) == 1 and "ijklijn" in pts[0].tekst


class FakeDet:
    def __init__(self, per_frame):
        self.per_frame = iter(per_frame)

    def detect(self, frame):
        b = np.array(next(self.per_frame), np.float32).reshape(-1, 4)
        return Detections(b, np.ones(len(b)), np.zeros(len(b), int))


def test_proefbeelden_langs_lijneinde_en_stilstaand():
    line = CountLine("Lijn A", (100, 400), (500, 400))
    parked = [700, 300, 760, 402]                 # staat in elk beeld op dezelfde plek, net naast het lijneinde
    frames = [
        [[200, 330, 280, 405], parked],           # op de lijn: telt
        [[540, 340, 600, 398], parked],           # net voorbij het rechter einde: langs de lijn
        [[900, 100, 960, 150], parked],           # ver weg
    ]
    pr = instelcheck.proefbeelden([np.zeros((720, 1280, 3), np.uint8)] * 3, FakeDet(frames), [line])
    assert pr.over == {"Lijn A": 1}
    assert len(pr.langs["Lijn A"]) == 1
    assert instelcheck.proef_punten(pr)[0].ernst == 2
