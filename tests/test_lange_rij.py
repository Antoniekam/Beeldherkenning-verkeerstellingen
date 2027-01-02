"""Een lange rij video's: toevoegen, opnieuw starten en verwerken mogen niet per video het venster ophouden."""
import json
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from verkeerstelling import versie  # noqa: E402


def _videos(map_, n):
    paden = []
    for i in range(n):
        pad = str(map_ / f"RecM0A_20261125_12{i:02d}02_12{i:02d}59_0_{i:03d}.avi")
        uit = cv2.VideoWriter(pad, cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 240))
        for _ in range(12):
            uit.write(np.full((240, 320, 3), 90, np.uint8))
        uit.release()
        paden.append(pad)
    return paden


def _venster(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "app"))
    app = QApplication.instance() or QApplication([])
    from verkeerstelling.gui import main
    monkeypatch.setattr(main, "vraag", lambda *a, **k: True)
    w = main.MainWindow()
    w.resize(1360, 820)
    w.show()
    app.processEvents()
    return w, main


def test_lange_rij_toevoegen_en_opnieuw_starten(tmp_path, monkeypatch):
    w, main = _venster(tmp_path, monkeypatch)
    meldingen = []
    monkeypatch.setattr(main, "melding", lambda *a, **k: meldingen.append(a[1]))
    paden = _videos(tmp_path, 9)
    kapot = str(tmp_path / "kapot.avi")
    open(kapot, "wb").write(b"geen video")
    w.add_videos(paden + [kapot])
    assert list(w.projects) == paden and meldingen == ["Deze video gaat niet open"]
    assert len(w.follow) == 8 and set(w.follow.values()) == {paden[0]}        # zelfde standpunt: de eerste is het voorbeeld
    assert w.projects[paden[5]].start == "2026-11-25T12:05:02" and w.start_bron.text() == "Uit de bestandsnaam"
    w.add_line((20, 120), (300, 120))
    w.store_setup()
    assert all(len(p.lines) == 1 for p in w.projects.values())
    # De volgers krijgen de lijn in het geheugen; er wordt niet per volger een bestand weggeschreven.
    assert [p.file.exists() for p in w.projects.values()] == [True] + [False] * 8
    w.close()

    # Opnieuw starten: de lijst komt terug zonder ook maar één video te openen, de volgers hebben hun lijn weer.
    def niet_openen(*a, **k):
        raise AssertionError("bij het starten wordt een video geopend")
    monkeypatch.setattr(main.cv2, "VideoCapture", niet_openen)
    w2 = main.MainWindow()
    monkeypatch.undo()
    assert list(w2.projects) == paden and len(w2.follow) == 8
    assert all(len(p.lines) == 1 and p.fps == 10 for p in w2.projects.values())
    w2.close()


def test_lijst_van_oudere_versie_wordt_gelezen(tmp_path, monkeypatch):
    paden = _videos(tmp_path, 3)
    (tmp_path / "app" / "Verkeerstelling").mkdir(parents=True)
    (tmp_path / "app" / "Verkeerstelling" / "videolijst.json").write_text(json.dumps(paden + [str(tmp_path / "weg.avi")]))
    w, main = _venster(tmp_path, monkeypatch)
    # Een video die er niet meer is blijft staan: is de Drive-map even niet aangesloten, dan mag de rij niet leeg raken.
    assert list(w.projects) == paden + [str(tmp_path / "weg.avi")]
    assert w.projects[paden[1]].start_bron == "bestandsnaam+jaar"
    monkeypatch.setattr(main, "melding", lambda *a, **k: None)
    w._ruim_ontbrekend()                   # opruimen doe je zelf, via het menu van de rij
    assert list(w.projects) == paden
    w.close()


def test_lijncontrole_een_keer_per_standpunt(tmp_path, monkeypatch):
    """Video's die dezelfde lijnen volgen delen één controle met proefbeelden."""
    w, main = _venster(tmp_path, monkeypatch)
    monkeypatch.setattr(main, "melding", lambda *a, **k: None)
    w.add_videos(_videos(tmp_path, 6))
    w.add_line((20, 120), (300, 120))
    bekeken = []

    class Draad(main.ProefDraad):
        def run(self):
            for p in self.projects:
                bekeken.append(p.video)
                uit = main.instelcheck.Proef()
                uit.lijnen = main.MainWindow._sig(p)
                self.klaar.emit(p.video, uit)

    monkeypatch.setattr(main, "ProefDraad", Draad)
    klaar = []
    w._controleer(list(w.projects.values()), lambda: klaar.append(1))
    for _ in range(200):
        QTest.qWait(10)
        if klaar:
            break
    assert klaar and bekeken == [list(w.projects)[0]]
    assert all(w._proef(p) is not None for p in w.projects.values())
    w.close()


def test_mislukte_video_legt_de_rij_niet_stil(tmp_path, monkeypatch):
    w, main = _venster(tmp_path, monkeypatch)
    meldingen = []
    monkeypatch.setattr(main, "melding", lambda *a, **k: meldingen.append(a[1]))
    paden = _videos(tmp_path, 5)
    w.add_videos(paden)
    w.add_line((20, 120), (300, 120))
    pogingen = []

    def nep_run(p, *a, **k):
        pogingen.append(p.video)
        if p.video == paden[1]:
            raise RuntimeError("Kan de video niet openen")
        p.events, p.processed = [], True
        p.save()

    monkeypatch.setattr(main.pipeline, "run", nep_run)
    monkeypatch.setattr(main, "Classifier", lambda: None)
    monkeypatch.setattr(main, "Detector", lambda *a, **k: type("D", (), {"device_label": "test"})())
    monkeypatch.setattr(main.Worker, "msleep", lambda self, ms: None)
    monkeypatch.setattr(w, "_controleer", lambda todo, verder: verder())
    monkeypatch.setattr(w, "confirm_start", lambda todo: True)
    w.start_all()
    for _ in range(400):
        QTest.qWait(10)
        if not w.bezig():
            break
    QTest.qWait(50)
    assert pogingen.count(paden[1]) == 2                    # één keer opnieuw geprobeerd
    assert [p.processed for p in w.projects.values()] == [True, False, True, True, True]
    assert meldingen == ["Eén video is niet gelukt"]
    assert "Niet gelukt" in w.video_list.item(1).text()
    w.close()


def test_versie_in_de_titelbalk(tmp_path, monkeypatch):
    w, _ = _venster(tmp_path, monkeypatch)
    assert w.windowTitle() == f"Verkeerstelling {versie()}" and versie() in w.versie_lbl.text()
    w.close()


def test_verwerk_alle_zonder_gekozen_video(tmp_path, monkeypatch):
    """In 1.9.2 liep de lijncontrole stuk als er geen video gekozen was, en begon het verwerken daarna nooit."""
    w, main = _venster(tmp_path, monkeypatch)
    monkeypatch.setattr(main, "melding", lambda *a, **k: None)
    w.add_videos(_videos(tmp_path, 4))
    w.add_line((20, 120), (300, 120))
    w.store_setup()
    w.project = None

    class Draad(main.ProefDraad):
        def run(self):
            for p in self.projects:
                uit = main.instelcheck.Proef()
                uit.lijnen = main.MainWindow._sig(p)
                self.klaar.emit(p.video, uit)

    monkeypatch.setattr(main, "ProefDraad", Draad)
    gestart = []
    monkeypatch.setattr(w, "confirm_start", lambda todo: True)
    monkeypatch.setattr(w, "_start", lambda todo, *a: gestart.append(len(todo)))
    w.proef.clear()
    w.start_all()
    for _ in range(200):
        QTest.qWait(10)
        if gestart:
            break
    assert gestart == [4]
    w.close()


def test_gestopte_video_geldt_niet_als_af(tmp_path, monkeypatch):
    """Onderweg gestopt: wat geteld is blijft staan, maar de video staat als gestopt en gaat bij Verwerk alle weer mee."""
    from verkeerstelling.counting import CountLine
    from verkeerstelling.project import Project
    paden = _videos(tmp_path, 3)
    for i, pad in enumerate(paden):
        p = Project(video=pad, lines=[CountLine("Lijn A", (20, 120), (300, 120))], processed=i < 2)
        p.gestopt, p.proef_s = i == 1, 120.0 if i == 1 else 0.0
        p.save()
    w, main = _venster(tmp_path, monkeypatch)
    monkeypatch.setattr(main, "melding", lambda *a, **k: None)
    w.add_videos(paden)
    assert w.projects[paden[1]].gestopt
    assert "Gestopt na 2 min" in w.video_list.item(1).text() and "Gestopt" not in w.video_list.item(0).text()
    assert w.run_all_btn.text() == "Verwerk alle 2"
    gestart = []
    monkeypatch.setattr(w, "_controleer", lambda todo, verder: verder())
    monkeypatch.setattr(w, "confirm_start", lambda todo: True)
    monkeypatch.setattr(w, "_start", lambda todo, *a: gestart.append([q.video for q in todo]))
    w.start_all()
    assert gestart == [paden[1:]]
    w.close()
