"""Rij- en projectbeheer: direct starten met een lange rij, leegmaken, meer tegelijk weghalen, filteren, projecten."""
import json
import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from test_lange_rij import _venster, _videos  # noqa: E402
from verkeerstelling import categories as cat  # noqa: E402
from verkeerstelling.counting import CountLine, Event  # noqa: E402
from verkeerstelling.project import Project  # noqa: E402


def _telling(pad: str, n: int = 3, twijfel: int = 1) -> Project:
    """Een verwerkte video met `n` getelde passages, waarvan `twijfel` nog na te kijken."""
    p = Project(video=pad, lines=[CountLine("Lijn A", (20, 120), (300, 120))], start="2026-11-25T12:00:02")
    p.processed = True
    p.events = [Event(i, i, 10 * i, float(i), "Lijn A (heen)", cat.PERSONENAUTO, cat.PERSONENAUTO, 0.5, i <= twijfel,
                      ["rijrichting onzeker"] if i <= twijfel else [], box=[100, 100, 160, 140], frame_start=10 * i - 5,
                      frame_end=10 * i + 5) for i in range(1, n + 1)]
    p.save()
    return p


def _namen(w) -> list[str]:
    return [os.path.basename(w.video_list.item(i).data(Qt.UserRole)) for i in range(w.video_list.count())]


def test_starten_leest_geen_enkele_telling(tmp_path, monkeypatch):
    """Na het bijwerken van de rij staat de stand in het projectbestand: opnieuw starten raakt de map met de
    video's niet meer aan, ook niet bij 435 verwerkte video's."""
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "app"))
    from verkeerstelling import projecten
    paden = [str(tmp_path / "drive" / f"RecM0A_20261125_{i // 60 + 10:02d}{i % 60:02d}02_x_{i:03d}.mp4") for i in range(435)]
    (tmp_path / "drive").mkdir()
    for q in paden[:300]:
        _telling(q)
    # Lijst zoals versie 1.9.5 hem bewaarde: zonder de stand van de telling.
    (tmp_path / "app" / "Verkeerstelling").mkdir(parents=True)
    (tmp_path / "app" / "Verkeerstelling" / "videolijst.json").write_text(json.dumps(
        {"videos": [{"pad": q, "fps": 15.0, "camera": "", "start": "2026-11-25T12:00:02", "start_bron": "bestandsnaam+jaar"}
                    for q in paden], "volgt": {}}))
    w, main = _venster(tmp_path, monkeypatch)
    QTest.qWait(50)                        # eenmalig: de stand ophalen, met het venster al in beeld
    for _ in range(400):
        if not w._onbekend:
            break
        QTest.qWait(20)
    assert not w._onbekend and len(w.projects) == 435
    assert w.video_list.item(0).text().endswith("3 geteld, 1 te controleren")
    assert w.video_list.item(434).text().endswith("Nog tellijnen tekenen")
    assert w.telling_lbl.text() == "435 video's, 300 verwerkt" and w.project_btn.text() == projecten.STANDAARD
    w.close()

    gelezen = []
    echt = main.Project.for_video
    monkeypatch.setattr(main.Project, "for_video", classmethod(lambda cls, v: gelezen.append(v) or echt(v)))
    echt_bestaat = main.Path.exists
    monkeypatch.setattr(main.Path, "exists", lambda self: (gelezen.append(str(self)) if "drive" in str(self) else None) or echt_bestaat(self))
    t0 = time.perf_counter()
    w2 = main.MainWindow()
    duur = time.perf_counter() - t0
    w2.show()
    QApplication.processEvents()
    assert gelezen == [] and duur < 2.0, (len(gelezen), duur)
    assert w2.video_list.count() == 435 and w2.video_list.item(0).text().endswith("3 geteld, 1 te controleren")
    assert sum(p.lui for p in w2.projects.values()) == 435
    # Pas bij het openen van een video wordt zijn telling gelezen, en alleen die ene.
    monkeypatch.setattr(main, "melding", lambda *a, **k: None)
    w2.open_video(paden[7])                # de video zelf bestaat niet in deze test; de telling wel
    p = w2._laad(w2.projects[paden[7]])
    assert not p.lui and len(p.events) == 3 and [q for q in gelezen if q.endswith(".mp4")] == [paden[7]]
    w2.close()


def test_rij_leegmaken_en_meer_tegelijk_weghalen(tmp_path, monkeypatch):
    w, main = _venster(tmp_path, monkeypatch)
    monkeypatch.setattr(main, "melding", lambda *a, **k: None)
    paden = _videos(tmp_path, 9)
    w.add_videos(paden)
    w.add_line((20, 120), (300, 120))
    w.store_setup()
    # Shift of Ctrl: meer video's aanwijzen en met Delete in één keer uit de lijst halen. Het voorbeeld gaat mee
    # weg; de volgers houden hun lijnen en volgen voortaan de eerste die blijft.
    for i in (0, 1, 2):
        w.video_list.item(i).setSelected(True)
    assert w.gekozen() == paden[:3]
    w.activateWindow()
    w.video_list.setFocus()
    QTest.keyClick(w.video_list, Qt.Key_Delete)
    assert list(w.projects) == paden[3:] and all(len(p.lines) == 1 for p in w.projects.values())
    assert set(w.follow.values()) == {paden[3]} and len(w.follow) == 5 and w.projects[paden[3]].file.exists()
    assert w.project is w.projects[paden[3]]           # de volgende staat meteen open
    # Annuleren laat alles staan.
    monkeypatch.setattr(main, "vraag", lambda *a, **k: False)
    assert not w._haal_weg(list(w.projects), leeg=True) and len(w.projects) == 6
    monkeypatch.setattr(main, "vraag", lambda *a, **k: True)
    acties = {a.text().split(" (")[0]: a for a in w._rijmenu().actions() if a.text()}
    assert acties["Rij leegmaken"].isEnabled() and not acties["Verwerkte video's uit de lijst halen"].isEnabled()
    w._haal_weg(list(w.projects), leeg=True)
    assert not w.projects and not w.follow and w.project is None and w.video_list.count() == 0
    assert w.telling_lbl.text() == "Nog geen video's"
    assert all(os.path.exists(q) for q in paden)       # de video's zelf blijven staan
    w.close()
    w2 = main.MainWindow()                 # en leeg blijft leeg
    assert not w2.projects
    w2.close()


def test_zoeken_filteren_sorteren_en_verwerkte_weghalen(tmp_path, monkeypatch):
    w, main = _venster(tmp_path, monkeypatch)
    monkeypatch.setattr(main, "melding", lambda *a, **k: None)
    monkeypatch.setattr(main, "vraag", lambda *a, **k: False)      # niet hetzelfde standpunt: elk apart
    paden = _videos(tmp_path, 10)
    for q in paden[:4]:
        _telling(q, twijfel=1 if q == paden[0] else 0)
    w.add_videos(list(reversed(paden)))
    assert not w.zoekrij.isHidden()        # vanaf acht video's: zoeken en filteren
    kies = lambda soort: w.rijfilter.setCurrentIndex(w.rijfilter.findData(soort))
    kies("verwerkt")
    assert len(_namen(w)) == 4 and w.telling_lbl.text() == "4 van 10 video's"
    kies("controleren")
    assert _namen(w) == [os.path.basename(paden[0])]
    kies("instellen")
    assert len(_namen(w)) == 6
    kies("")
    w.zoek.setText("1205")
    assert _namen(w) == [os.path.basename(paden[5])]
    w.zoek.setText("")
    w._sorteer("start")
    assert list(w.projects) == paden
    w._sorteer("naam")
    assert list(w.projects) == paden
    monkeypatch.setattr(main, "vraag", lambda *a, **k: True)
    w._haal_weg([q for q, p in w.projects.items() if p.processed])
    assert list(w.projects) == paden[4:] and all(Project(video=q).file.exists() for q in paden[:4])
    assert w.zoekrij.isHidden()            # weer een korte lijst
    w.close()


def test_projecten_maken_wisselen_verplaatsen_verwijderen(tmp_path, monkeypatch):
    w, main = _venster(tmp_path, monkeypatch)
    from verkeerstelling import projecten
    monkeypatch.setattr(main, "melding", lambda *a, **k: None)
    paden = _videos(tmp_path, 6)
    w.add_videos(paden[:4])
    w.add_line((20, 120), (300, 120))
    w.store_setup()
    eerste = w.rij_id
    namen = iter(["Heerlen", "Heerlen", "Best"])
    monkeypatch.setattr(w, "_vraag_naam", lambda *a, **k: next(namen))
    assert w._nieuw_project() and w.rij_id != eerste and not w.projects and w.project is None
    assert w.project_btn.text() == "Heerlen"
    w.add_videos(paden[4:])
    tweede = w.rij_id
    assert w._nieuw_project() and w.project_btn.text() == "Heerlen 2"     # dezelfde naam krijgt een volgnummer
    derde = w.rij_id
    assert [(r["naam"], r["aantal"]) for r in projecten.overzicht()] == [(projecten.STANDAARD, 4), ("Heerlen", 2), ("Heerlen 2", 0)]
    w._hernoem_project()
    assert w.project_btn.text() == "Best"
    # Terug naar het eerste project: de rij, de lijnen en wie wie volgt staan er weer.
    assert w.wissel_project(eerste)
    assert list(w.projects) == paden[:4] and len(w.follow) == 3 and all(len(p.lines) == 1 for p in w.projects.values())
    # Twee volgers verhuizen naar Best en nemen hun lijnen mee.
    w._verplaats(paden[2:4], derde)
    assert list(w.projects) == paden[:2]
    w.wissel_project(derde)
    assert list(w.projects) == paden[2:4] and all(len(p.lines) == 1 for p in w.projects.values())
    assert w.follow == {paden[3]: paden[2]}
    w.open_video(paden[3])
    assert len(w.project.lines) == 1
    # Verwijderen haalt alleen de rij weg; het programma gaat verder in een ander project.
    w._verwijder_project()
    assert [r["naam"] for r in projecten.overzicht()] == [projecten.STANDAARD, "Heerlen"] and w.rij_id == eerste
    assert all(os.path.exists(q) for q in paden)
    w.close()
    # Opnieuw starten opent het project dat het laatst open stond.
    w2 = main.MainWindow()
    w2.wissel_project(tweede)
    w2.close()
    w3 = main.MainWindow()
    assert w3.rij_id == tweede and list(w3.projects) == paden[4:]
    w3._verwijder_project()
    w3._verwijder_project()                # het laatste project weg: er komt een leeg voor terug
    assert [r["naam"] for r in projecten.overzicht()] == [projecten.STANDAARD] and not w3.projects
    w3.close()


def test_project_van_een_map(tmp_path, monkeypatch):
    w, main = _venster(tmp_path, monkeypatch)
    monkeypatch.setattr(main, "melding", lambda *a, **k: None)
    (tmp_path / "DC26A.002 Heerlen").mkdir()
    paden = _videos(tmp_path / "DC26A.002 Heerlen", 5)
    (tmp_path / "DC26A.002 Heerlen" / "notitie.txt").write_text("x")
    monkeypatch.setattr(main.QFileDialog, "getExistingDirectory", lambda *a, **k: str(tmp_path / "DC26A.002 Heerlen"))
    w._project_van_map()
    assert w.project_btn.text() == "DC26A.002 Heerlen" and list(w.projects) == paden and len(w.follow) == 4
    w.close()


def test_uit_de_wachtrij_halen_tijdens_het_verwerken(tmp_path, monkeypatch):
    """Een video die nog moet, kan onderweg uit de wachtrij; een video die alleen uit de lijst bekend is, wordt op
    zijn beurt gelezen en krijgt de instellingen van zijn voorbeeld."""
    w, main = _venster(tmp_path, monkeypatch)
    monkeypatch.setattr(main, "melding", lambda *a, **k: None)
    paden = _videos(tmp_path, 5)
    w.add_videos(paden)
    w.add_line((20, 120), (300, 120))
    w.motorway.setChecked(True)
    w.store_setup()
    w.close()
    w = main.MainWindow()                  # na een herstart kent het venster de video's alleen uit de lijst
    w.show()
    assert all(p.lui for p in w.projects.values())
    monkeypatch.setattr(main, "Classifier", lambda: None)
    monkeypatch.setattr(main, "Detector", lambda *a, **k: type("D", (), {"device_label": "proef"})())
    monkeypatch.setattr(w, "_controleer", lambda todo, verder: verder())
    monkeypatch.setattr(w, "confirm_start", lambda todo: True)
    gedaan = []

    def run(p, *a, **k):
        gedaan.append((p.video, p.settings.motorway, len(p.lines)))
        if p.video == paden[0]:
            w._uit_wachtrij([paden[2], paden[3]])      # terwijl de eerste loopt
        p.processed = True
        p.save()
        return 1.0
    monkeypatch.setattr(main.pipeline, "run", run)
    monkeypatch.setattr(main.Worker, "start", lambda self: None)
    monkeypatch.setattr(w, "_loopt", lambda: True)
    w.start_all()
    w.worker.run()                         # in deze draad, zodat de volgorde vaststaat
    monkeypatch.undo()
    QApplication.processEvents()
    assert gedaan == [(paden[0], True, 1), (paden[1], True, 1), (paden[4], True, 1)]
    assert [p.processed for p in w.projects.values()] == [True, True, False, False, True]
    assert w.video_list.item(2).text().endswith("Klaar om te verwerken") and w.run_all_btn.text() == "Verwerk alle 2"
    w.close()
