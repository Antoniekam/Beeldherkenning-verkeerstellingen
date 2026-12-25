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
from verkeerstelling.counting import BESIDE, CountLine, Event  # noqa: E402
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


def _video(pad, n=40):
    w = cv2.VideoWriter(str(pad), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 240))
    for _ in range(n):
        w.write(np.full((240, 320, 3), 90, np.uint8))
    w.release()
    return str(pad)


def test_controlevideo_heeft_alle_beelden_en_een_teller(tmp_path):
    from verkeerstelling import controlevideo
    video = _video(tmp_path / "weg.avi")
    p = Project(video=video, lines=[CountLine("Lijn A", (20, 120), (300, 120))])
    p.events = [Event(1, 1, 10, 1.0, "Lijn A (heen)", cat.BUS, cat.BUS, 0.9, False, box=[100, 100, 160, 140]),
                Event(2, 2, 20, 2.0, "Lijn A (terug)", cat.FIETS, cat.FIETS, 0.9, False, box=[100, 100, 160, 140],
                      status="verwijderd")]
    stappen = []
    uit = controlevideo.maak(p, tmp_path / "controle.mp4", lambda f, n: stappen.append((f, n)))
    cap = cv2.VideoCapture(str(uit))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 40 and stappen[0] == (0, 40)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 10)
    ok, beeld = cap.read()
    cap.release()
    assert ok and beeld[100:140, 98:103].mean() > 120          # het gele kader op het moment van tellen
    p.proef_s = 2.0                                              # proefrun: alleen het verwerkte deel
    uit = controlevideo.maak(p, tmp_path / "proef.mp4")
    cap = cv2.VideoCapture(str(uit))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 20
    cap.release()
    assert controlevideo.maak(p, tmp_path / "weg.mp4", should_stop=lambda: True) is None
    assert not (tmp_path / "weg.mp4").exists()


def test_videos_van_hetzelfde_standpunt_delen_de_tellijnen(venster, tmp_path, monkeypatch):
    from verkeerstelling.gui import main
    win, _ = venster
    gevraagd = []
    monkeypatch.setattr(main, "vraag", lambda *a, **k: gevraagd.append(a[1]) or True)
    a, b, c = (_video(tmp_path / f"opname{k}.avi") for k in "abc")
    win.add_videos([a, b, c])
    assert len(gevraagd) == 1 and "3 video's" in gevraagd[0]
    assert win.project.video == a
    win.locatie_edit.setText("Dorpsstraat")
    win.camera_edit.setText("130")
    win.add_line((20, 100), (300, 100))
    win.store_setup()
    for v in (b, c):
        q = win.projects[v]
        assert [l.name for l in q.lines] == ["Lijn A"] and (q.locatie, q.camera) == ("Dorpsstraat", "130")
    # Een latere video van dezelfde camera krijgt de lijnen zonder vragen.
    d = _video(tmp_path / "130-1125120024-1.avi")
    win.add_videos([d])
    assert len(gevraagd) == 1 and win.projects[d].lines and win.projects[d].camera == "130"


def test_slepen_van_videos_naar_het_venster(venster, tmp_path):
    from PySide6.QtCore import QMimeData, QPoint, QUrl
    from PySide6.QtGui import QDropEvent
    win, _ = venster
    v = _video(tmp_path / "gesleept.avi")
    data = QMimeData()
    data.setUrls([QUrl.fromLocalFile(v), QUrl.fromLocalFile(str(tmp_path / "notitie.txt"))])
    win.dropEvent(QDropEvent(QPoint(10, 10), Qt.CopyAction, data, Qt.LeftButton, Qt.NoModifier))
    assert v in win.projects and len(win.projects) == 2


def test_locatie_en_camera_in_de_ruwe_data(tmp_path):
    from verkeerstelling import export
    p = Project(video=str(tmp_path / "v.mp4"), locatie="Dorpsstraat", camera="130")
    e = Event(1, 1, 5, 0.5, "Lijn A (heen)", cat.BUS, cat.BUS, 0.9, False)
    e.keer_om()
    p.events = [e]
    rij = dict(zip(export.RAW_COLUMNS, export.raw_rows(p)[0]))
    assert (rij["locatie"], rij["camera"]) == ("Dorpsstraat", "130")
    assert rij["stroom"] == "Lijn A (terug)" and rij["richting"] == "terug" and rij["stroom_automatisch"] == "Lijn A (heen)"
    assert Project.for_video(p.video).camera == "" and (p.save() or Project.for_video(p.video).camera == "130")


def test_twijfelgeval_toont_tellingen_vlakbij(venster):
    """Is het voertuig van een twijfelgeval al geteld? De tellingen vlak ervoor en erna staan in beeld en in de tekst."""
    win, p = venster
    p.events[0].time_s, p.events[1].time_s, p.events[1].doubt = 1.0, 2.0, False
    p.events[2].time_s, p.events[3].time_s = 30.0, 40.0
    win.fill_table()
    win.table.selectRow(0)
    assert [b.id for b, _ in win._buren(p.events[0])] == [2]
    assert win._buren(p.events[0])[0][1] == "al geteld, 1 s later"
    assert "al 1 voertuig geteld" in win.ev_info.text() and len(win.player.buren) == 1
    p.events[1].status = "verwijderd"                           # een weggehaalde telling is geen buur meer
    assert win._buren(p.events[0]) == []


def test_galerij_keurt_een_scherm_vol_in_een_keer_goed(venster):
    """Eerste ronde: foto's per soort. Wat niet is aangeklikt is goedgekeurd; de rest komt één voor één terug."""
    win, p = venster
    (p.folder / "snapshots").mkdir(parents=True, exist_ok=True)
    p.events = []
    for i in range(1, 13):
        naam = f"snapshots/s{i}.jpg"
        cv2.imwrite(str(p.folder / naam), np.full((120, 160, 3), 100, np.uint8))
        soort = cat.BESTEL if i > 8 else cat.PERSONENAUTO
        p.events.append(Event(i, i, 5 * i, 10.0 * i, "Lijn A (heen)", soort, soort, 0.5, True, ["lage zekerheid"],
                              box=[100, 100, 160, 140], snapshot=naam))
    p.events[0].reasons = ["rijrichting onzeker"]               # niet voor de galerij: dat zie je niet op een foto
    p.events[1].time_s = p.events[2].time_s                     # twee tellingen tegelijk: mogelijk dubbel
    win.load_review()
    assert win.galerij.isVisible() and not win.review_split.isVisible()
    assert {e.id for e in win.galerij_tellingen()} == set(range(4, 13))
    assert "Personenauto" in win.galerij.vraag.text() and len(win.galerij.tegels) == 5
    QTest.keyClick(win, Qt.Key_2)                                # sneltoetsen van de lijst doen hier niets
    QTest.keyClick(win, Qt.Key_Space)                            # nog niets aangeklikt: je kunt niet verder
    assert all(e.status == "auto" for e in p.events) and "Nog 5 aanklikken" in win.galerij.ok_knop.text()
    for t in win.galerij.tegels:
        QTest.mouseClick(t, Qt.LeftButton)                       # één klik = klopt
    QTest.mouseClick(win.galerij.tegels[1], Qt.LeftButton)       # nog een klik: telling 5 klopt niet
    assert win.galerij.tegels[1].fout and win.galerij.ok_knop.isEnabled()
    QTest.keyClick(win, Qt.Key_Space)
    assert [e.status for e in p.events[3:8]] == ["bevestigd", "auto", "bevestigd", "bevestigd", "bevestigd"]
    assert "Bestelauto" in win.galerij.vraag.text()
    win.galerij.verplicht.setChecked(False)                      # verplichte klik uit: niet aangeklikt = goed
    win.galerij.volgende()
    assert not win.galerij.isVisible() and win.review_split.isVisible()
    assert [e.id for e in win.visible_events] == [1, 2, 3, 5]    # wat overblijft: één voor één


def test_galerij_met_weinig_fotos_vult_het_scherm(venster):
    """Na een vol scherm houden de kolommen van dat scherm geen ruimte bezet: één foto staat dan groot in beeld."""
    win, p = venster
    (p.folder / "snapshots").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(p.folder / "snapshots/s.jpg"), np.full((160, 160, 3), 100, np.uint8))
    p.events = [Event(i, i, 5 * i, 10.0 * i, "Lijn A (heen)", soort, soort, 0.5, True, ["lage zekerheid"],
                      box=[100, 100, 160, 140], snapshot="snapshots/s.jpg")
                for i, soort in enumerate([cat.PERSONENAUTO] * 6 + [cat.BESTEL], 1)]
    win.resize(1500, 900)
    win.load_review()
    assert len(win.galerij.tegels) == 6
    win.galerij.verplicht.setChecked(False)
    win.galerij.volgende()
    QTest.qWait(20)                                              # de indeling krijgt pas na een ronde zijn maat
    assert len(win.galerij.tegels) == 1 and win.galerij.tegels[0].width() > 0.9 * win.galerij.vlak.width()


def test_voortgang_telt_langs_de_lijn_niet_mee(venster):
    """Wat naast de tellijn reed, hoef je niet na te kijken en telt dus ook niet als gecontroleerd."""
    win, p = venster
    p.events[1].status = BESIDE
    win.update_status()
    assert win.review_sub.text().startswith("0 van 2 gecontroleerd")
    win._vul_filter("all")
    win.fill_table()
    assert win.table.item(1, 0).text() == "–"                    # geen vinkje: niemand heeft ernaar gekeken
    win.table.selectRow(1)
    assert "naast de tellijn" in win.ev_info.text()


def test_stroom_is_leesbaar_in_alle_tellingen(venster):
    win, p = venster
    p.events[1].stream = "Lijn A (terug)"
    p.events[0].status, p.events[0].category = "gecorrigeerd", cat.BESTEL
    win.resize(1536, 864)
    win._vul_filter("all")
    win.fill_table()
    QTest.qWait(20)
    nodig = win.table.fontMetrics().horizontalAdvance("Lijn A (terug)")
    assert not win.table.isColumnHidden(2) and win.table.columnWidth(2) > nodig


def test_twee_tegelijk_vanuit_het_venster(venster, tmp_path, monkeypatch):
    """Met de schakelaar aan lopen twee video's naast elkaar in eigen processen en komt elk verwerkt terug."""
    import sys
    from verkeerstelling.gui import main
    from test_core import _nep_proces
    win, p = venster
    echt = main.tegelijk.run_many
    nep = _nep_proces(tmp_path, "goed")
    monkeypatch.setattr(main.tegelijk, "POLL", 0.02)
    monkeypatch.setattr(main.tegelijk, "gpu_available", lambda: True)
    monkeypatch.setattr(main.tegelijk, "run_many", lambda *a, **k: echt(*a, make_command=nep, **k))
    monkeypatch.setattr(win, "_controleer", lambda todo, verder: verder())
    monkeypatch.setattr(win, "confirm_start", lambda todo: True)
    for naam in ("b", "c"):
        v = str(tmp_path / f"{naam}.avi")
        w = cv2.VideoWriter(v, cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 240))
        for _ in range(10):
            w.write(np.full((240, 320, 3), 90, np.uint8))
        w.release()
        Project(video=v, lines=[CountLine("Lijn A", (20, 120), (300, 120))]).save()
        win.add_video(v)
    win.refresh_list()
    assert not win.tegelijk.isHidden() and not win.tegelijk.isChecked()        # te kiezen, staat standaard uit
    win.tegelijk.setChecked(True)
    win.start_all()
    assert win.worker.naast_elkaar
    for _ in range(400):
        QTest.qWait(25)
        if not win.bezig():
            break
    assert not win.bezig()
    assert all(q.processed for q in win.projects.values())


def test_snelheid_ijken_met_eigen_afstand(venster, monkeypatch):
    """Gewone weg zonder bruikbare streepjes: een lijn met een bekende lengte en een kantlijn geven een ijking."""
    from verkeerstelling.gui import main
    win, p = venster
    antwoorden = iter([(24.0, True), (3.0, True)])
    monkeypatch.setattr(main.QInputDialog, "getDouble", lambda *a, **k: next(antwoorden))
    win.ijk_patroon.setCurrentIndex(win.ijk_patroon.findData("eigen"))
    win.add_ijk((150, 220), (165, 120))
    assert p.ijking is None and win.canvas.ijklijnen[0].eigen
    win.ijk_patroon.setCurrentIndex(win.ijk_patroon.findText("Doorgetrokken", Qt.MatchStartsWith))
    assert win.ijk_patroon.currentData() == (0.0, 0.0)
    win.add_ijk((260, 220), (200, 120))
    assert p.ijking is not None and p.ijking.wijze == "horizon"
    w = p.ijking.naar_wereld([(150, 220), (165, 120)])
    assert abs(abs(w[1, 1] - w[0, 1]) - 24) < 0.5
