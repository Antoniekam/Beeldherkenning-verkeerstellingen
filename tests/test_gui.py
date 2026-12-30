"""Opent het echte venster zonder scherm: opmaakbestanden aanwezig, alle tabbladen tekenen, knoppen werken."""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from verkeerstelling.categories import CATEGORIES  # noqa: E402
from verkeerstelling.counting import CountLine, Event  # noqa: E402
from verkeerstelling.gui import stijl  # noqa: E402


@pytest.fixture
def venster(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "app"))
    app = QApplication.instance() or QApplication([])
    from verkeerstelling.gui import main
    from verkeerstelling.gui.main import MainWindow
    monkeypatch.setattr(main, "vraag", lambda *a, **k: True)
    monkeypatch.setattr(main, "melding", lambda *a, **k: None)
    w = MainWindow()
    w.resize(1360, 820)
    w.show()
    app.processEvents()
    yield w
    w.close()


@pytest.fixture
def video(tmp_path):
    pad = str(tmp_path / "weg.avi")
    uit = cv2.VideoWriter(pad, cv2.VideoWriter_fourcc(*"MJPG"), 10, (640, 360))
    for i in range(20):
        beeld = np.full((360, 640, 3), 90, np.uint8)
        cv2.rectangle(beeld, (20 * i, 150), (20 * i + 60, 190), (250, 250, 250), -1)
        uit.write(beeld)
    uit.release()
    return pad


def test_opmaakbestanden_compleet(venster):
    assert stijl.ontbrekend() == []
    assert (stijl.MIDDELEN / "Inter-LICENSE.txt").exists()
    assert QApplication.font().family() == "Inter"


def test_past_op_klein_laptopscherm(venster):
    maat = venster.minimumSizeHint()
    assert maat.width() <= 1280 and maat.height() <= 680


def test_lijn_tekenen_en_controleren(venster, video):
    w = venster
    w.add_video(video)
    w.add_line((300, 50), (300, 340))
    assert w.start_btn.isEnabled() and w.line_list.count() == 1
    assert w.line_row.isVisible()                             # de nieuwe lijn is meteen gekozen
    w.kies_lijn(-1)
    assert not w.line_row.isVisible()
    w.kies_lijn(0)
    w.line_list.item(0).setText("Dorpsstraat")                # naam wijzigen in de lijst zelf
    QApplication.processEvents()
    assert w.project.lines[0].name == "Dorpsstraat"
    w.junction.setChecked(True)
    assert w.project.settings.junction and not w.grab().isNull()

    p = w.project
    p.lines = [CountLine("Lijn A", (300, 50), (300, 340))]
    p.events = [Event(i, i, 5, 0.5, "Lijn A (heen)", "Personenauto", "Personenauto", 0.6, i < 3, box=[100, 150, 160, 190],
                      frame_start=2, frame_end=8) for i in range(1, 5)]
    p.processed = True
    w.project = None
    w.open_video(p.video)
    assert w.tabs.currentIndex() == 2 and w.table.rowCount() == 2
    w.confirm()
    # De nagekeken telling blijft in de lijst staan, met een vinkje; de volgende is gekozen.
    assert p.events[0].status == "bevestigd" and w.table.rowCount() == 2 and w.table.item(0, 0).text() == "✓"
    assert w.table.currentRow() == 1
    w.set_category("Bestelauto")
    assert p.events[1].status == "gecorrigeerd" and p.events[1].category == "Bestelauto"
    w.filter.setCurrentIndex(w.filter.findData("all"))
    w.table.selectRow(1)
    gekozen = [c for c, b in zip(CATEGORIES, w.cat_buttons) if b.gekozen]
    assert gekozen == ["Bestelauto"] and w.table.item(1, 6).text() == "Gecorrigeerd"
    w.tabs.setCurrentIndex(3)
    assert not w.grab().isNull()


def _video(pad, maat=(320, 240)):
    w = cv2.VideoWriter(str(pad), cv2.VideoWriter_fourcc(*"MJPG"), 10, maat)
    for _ in range(20):
        w.write(np.full((maat[1], maat[0], 3), 90, np.uint8))
    w.release()
    return str(pad)


def test_keuzelijsten_bij_instellen_worden_niet_afgekapt(venster, tmp_path):
    """Elke keuze moet helemaal te lezen zijn; de maat van de streep staat voluit in de regel eronder."""
    from PySide6.QtWidgets import QComboBox, QStyle, QStyleOptionComboBox
    venster.add_videos([_video(tmp_path / "a.avi")])
    venster.ijk_kop.setChecked(True)
    venster.meer_kop.setChecked(True)
    QApplication.processEvents()
    lijsten = [c for c in venster.setup_side.findChildren(QComboBox) if c.isVisible()]
    assert venster.ijk_patroon in lijsten
    for c in lijsten:
        o = QStyleOptionComboBox()
        c.initStyleOption(o)
        ruimte = c.style().subControlRect(QStyle.CC_ComboBox, o, QStyle.SC_ComboBoxEditField, c).width()
        for i in range(c.count()):
            assert c.fontMetrics().horizontalAdvance(c.itemText(i)) <= ruimte, (c.itemText(i), ruimte)
    venster.ijk_patroon.setCurrentIndex(0)
    assert venster.patroon_uitleg.text() == "Streep 3 m, tussenruimte 9 m."


def test_lijnen_overnemen_is_altijd_te_vinden(venster, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog
    from verkeerstelling.gui import main
    from verkeerstelling.project import Project
    eerder = Project(video=_video(tmp_path / "eerder.avi"), lines=[CountLine("Weg", (20, 120), (300, 120))])
    eerder.save()
    venster.add_videos([_video(tmp_path / "nieuw.avi")])
    # Ook als geen enkele video in de lijst lijnen heeft: de knop staat er en zegt wat er wel kan.
    assert venster.copy_btn.isVisible()
    acties = [a for a in venster._kopieermenu().actions() if a.text()]
    assert [a.isEnabled() for a in acties] == [False, True]
    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: (eerder.video, "")))
    venster._copy_van_schijf()
    assert [l.name for l in venster.project.lines] == ["Weg"]
    # Met lijnen in de lijst staat de video met naam in het menu.
    venster.add_videos([_video(tmp_path / "derde.avi"), _video(tmp_path / "groot.avi", (640, 480))])
    derde, groot = (str(tmp_path / n) for n in ("derde.avi", "groot.avi"))
    venster.follow.clear()
    venster.open_video(groot)
    venster.project.lines.clear()
    assert "nieuw.avi  (1 lijn)" in [a.text() for a in venster._kopieermenu().actions()]
    meldingen = []
    monkeypatch.setattr(main, "melding", lambda *a, **k: meldingen.append(a[1]))
    venster._copy_from(venster.projects[str(tmp_path / "nieuw.avi")])
    assert not venster.project.lines and meldingen == ["Deze video heeft een andere beeldmaat"]
    venster.open_video(derde)
    venster._copy_from(venster.projects[str(tmp_path / "nieuw.avi")])
    assert len(venster.project.lines) == 1
