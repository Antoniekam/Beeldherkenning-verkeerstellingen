"""Het scherm Controleren: pijltjes keuren goed, cijfers kiezen een soort, R draait de richting om."""
import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
cv2 = pytest.importorskip("cv2")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

from verkeerstelling import categories as cat  # noqa: E402
from verkeerstelling.counting import CountLine, Event  # noqa: E402
from verkeerstelling.project import Project  # noqa: E402


@pytest.fixture
def venster(tmp_path, monkeypatch):
    from verkeerstelling.gui import main
    monkeypatch.setattr(main.MainWindow, "_list_file", staticmethod(lambda: tmp_path / "lijst.json"))
    monkeypatch.setattr(main.training, "record", lambda *a: None)
    monkeypatch.setattr(main.bibliotheek, "oogst", lambda *a: None)
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    video = str(tmp_path / "weg.avi")
    w = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 240))
    for _ in range(60):
        w.write(np.full((240, 320, 3), 90, np.uint8))
    w.release()
    p = Project(video=video, lines=[CountLine("Lijn A", (20, 120), (300, 120))], start="2026-01-05T08:00:00")
    p.processed = True
    p.events = [Event(i, i, 10 * i, float(i), "Lijn A (heen)", cat.PERSONENAUTO, cat.PERSONENAUTO, 0.5, i != 4,
                      ["rijrichting onzeker"] if i != 4 else [], box=[100, 100, 160, 140], frame_start=10 * i - 5,
                      frame_end=10 * i + 5) for i in range(1, 5)]
    p.save()
    win = main.MainWindow()
    win.show()
    win.add_video(video)
    app.processEvents()
    yield win, win.project
    win.player.close_video()
    win.close()


def test_pijl_omlaag_keurt_goed_en_rij_blijft_staan(venster):
    win, p = venster
    assert win.tabs.currentIndex() == 2 and win.filter.currentData() == "todo"
    assert len(win.visible_events) == 3
    QTest.keyClick(win.table, Qt.Key_Down)
    assert p.events[0].status == "bevestigd"
    assert win.table.rowCount() == 3 and win.table.item(0, 0).text() == "✓"      # niet verdwenen: groen vinkje
    assert win.table.currentRow() == 1
    assert win.review_sub.text().startswith("1 van 3 gecontroleerd")
    QTest.keyClick(win.table, Qt.Key_Up)                                          # terug wijzigt niets
    assert win.table.currentRow() == 0 and p.events[1].status == "auto"


def test_cijfer_kiest_soort_en_r_draait_richting(venster):
    win, p = venster
    QTest.keyClick(win.table, Qt.Key_2)                                           # 2 = bestelauto
    assert p.events[0].category == cat.BESTEL and p.events[0].status == "gecorrigeerd"
    assert win.table.currentRow() == 1
    QTest.keyClick(win.table, Qt.Key_R)
    e = p.events[1]
    assert e.stream == "Lijn A (terug)" and e.stroom_auto == "Lijn A (heen)" and e.status == "auto"
    assert win.table.currentRow() == 1 and win.player.richting == -1              # blijft staan, pijl draait mee
    QTest.keyClick(win.table, Qt.Key_Down)
    assert e.status == "gecorrigeerd"
    QTest.keyClick(win.table, Qt.Key_X)
    assert p.events[2].status == "verwijderd" and not p.events[2].counted
    assert win.klaar.isVisible() and not win.review_split.isVisible()             # alles nagekeken
    opnieuw = Project.for_video(p.video)
    assert opnieuw.events[1].stream == "Lijn A (terug)" and opnieuw.events[1].stroom_auto == "Lijn A (heen)"


def test_bladeren_in_alle_tellingen_keurt_niets_goed(venster):
    win, p = venster
    win.filter.setCurrentIndex(win.filter.findData("all"))
    assert win.table.rowCount() == 4
    QTest.keyClick(win.table, Qt.Key_Down)
    QTest.keyClick(win.table, Qt.Key_Down)
    assert win.table.currentRow() == 2 and all(e.status == "auto" for e in p.events)


def test_richting_twee_keer_omdraaien_herstelt():
    e = Event(1, 1, 5, 0.5, "Dorpsstraat (west) (terug)", cat.FIETS, cat.FIETS, 0.9, False)
    e.keer_om()
    assert e.stream == "Dorpsstraat (west) (heen)" and e.stroom_auto == "Dorpsstraat (west) (terug)"
    e.keer_om()
    assert e.stream == "Dorpsstraat (west) (terug)" and e.stroom_auto == ""
    kruis = Event(2, 2, 5, 0.5, "Noord → Oost", cat.FIETS, cat.FIETS, 0.9, False)
    kruis.keer_om()
    assert kruis.stream == "Noord → Oost"
