"""Het venster 'Wat telt mee?' zonder scherm: kiezen, slepen, tekenen, bewaren en annuleren."""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)

import numpy as np  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from verkeerstelling import categories as cat  # noqa: E402
from verkeerstelling.counting import CountLine, Event  # noqa: E402
from verkeerstelling.gui.telkeuze import TelkeuzeVenster  # noqa: E402
from verkeerstelling.project import Project  # noqa: E402


@pytest.fixture
def venster(tmp_path):
    app = QApplication.instance() or QApplication([])
    events = [Event(i, i, i, i / 25, "A (heen)", c, c, 0.9, False, plek={"A": x})
              for i, (x, c) in enumerate([(0.2, cat.PERSONENAUTO), (0.21, cat.BUS), (0.8, cat.PERSONENAUTO)], 1)]
    p = Project(video=str(tmp_path / "v.mp4"), lines=[CountLine("A", (100, 200), (500, 200))], events=events, processed=True)
    w = TelkeuzeVenster(p, np.full((360, 640, 3), 90, np.uint8))
    w.show()
    app.processEvents()
    yield w
    w.close()


def _klik(w, punt, knop=Qt.LeftButton):
    QTest.mouseClick(w.beeld, knop, pos=w.beeld.naar_scherm(punt).toPoint())


def test_strook_uitzetten_en_bewaren(venster):
    venster.strook_aantal["A"].setValue(2)
    venster.strook_vakjes["A"].itemAt(1).widget().setChecked(False)
    assert venster.uitkomst.text().startswith("2 van 3")
    assert all(e.counted for e in venster.project.events)      # nog niet bewaard: het project is onveranderd
    venster.accept()
    assert sum(e.counted for e in venster.project.events) == 2


def test_strookgrens_slepen(venster):
    venster.strook_aantal["A"].setValue(2)
    van, naar = (venster.beeld.naar_scherm(q).toPoint() for q in ((300, 200), (440, 210)))
    QTest.mousePress(venster.beeld, Qt.LeftButton, pos=van)
    QTest.mouseMove(venster.beeld, naar)
    QTest.mouseRelease(venster.beeld, Qt.LeftButton, pos=naar)
    assert abs(venster.keuze.stroken["A"].grenzen[0] - 0.85) < 0.01


def test_vlak_tekenen(venster):
    venster.vlak_knop.click()
    for q in ((120, 150), (250, 150), (250, 250), (120, 250), (120, 150)):       # sluiten op het eerste punt
        _klik(venster, q)
    assert len(venster.keuze.vlakken) == 1 and venster.uitkomst.text().startswith("1 van 3")
    venster.wis_knop.click()
    assert venster.uitkomst.text().startswith("3 van 3")


def test_voertuig_en_alles_mee(venster):
    venster.klasse_vakjes[cat.PERSONENAUTO].setChecked(False)
    assert venster.uitkomst.text().startswith("1 van 3")
    venster.alles_mee()
    assert venster.uitkomst.text().startswith("3 van 3") and not venster.keuze.actief


def test_annuleren_verandert_niets(venster):
    venster.route_vakjes["A (heen)"].setChecked(False)
    assert venster.uitkomst.text().startswith("0 van 3")
    venster.reject()
    assert not venster.project.telkeuze.actief and all(e.counted for e in venster.project.events)


def test_hoofdscherm(tmp_path, monkeypatch):
    """Vanuit het controlescherm: keuze maken, telling en lijst passen zich aan, een correctie telt meteen mee."""
    import cv2

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "app"))
    app = QApplication.instance() or QApplication([])
    from verkeerstelling.gui import main
    video = str(tmp_path / "weg.avi")
    uit = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"MJPG"), 10, (640, 360))
    for _ in range(5):
        uit.write(np.full((360, 640, 3), 90, np.uint8))
    uit.release()
    p = Project.for_video(video)
    p.lines, p.processed = [CountLine("A", (100, 200), (500, 200))], True
    p.events = [Event(i, i, i, i / 10, "A (heen)", cat.BUS, cat.BUS, 0.9, False, plek={"A": x}) for i, x in ((1, 0.2), (2, 0.8))]
    p.save()

    class Keuze(TelkeuzeVenster):
        def exec(self):
            self.klasse_vakjes[cat.BUS].setChecked(False)
            self.accept()
            return self.result()

    monkeypatch.setattr(main, "TelkeuzeVenster", Keuze)
    w = main.MainWindow()
    w.add_video(video)
    app.processEvents()
    w.kies_wat_telt()
    assert w.review_status.text().startswith("0 geteld") and "2 buiten je keuze" in w.review_status.text()
    w.filter.setCurrentIndex(w.filter.findData("buiten"))
    assert w.table.rowCount() == 2
    w.table.selectRow(0)
    w.set_category(cat.PERSONENAUTO)
    assert w.review_status.text().startswith("1 geteld")
    assert Project.for_video(video).telkeuze.klassen_uit == [cat.BUS]
    w.close()
