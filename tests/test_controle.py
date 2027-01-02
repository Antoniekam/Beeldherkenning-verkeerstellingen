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
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "app"))     # eigen projecten en instellingen per test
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


class _Spoor:
    def __init__(self, i, history):
        self.id, self.history = i, history


def _rijdt(i, van, tot, x=100, klasse=2, y=60, stap=4):
    """Een spoor dat van boven naar beneden rijdt; de tellijn ligt op y = 120 (onderkant van het kader)."""
    return _Spoor(i, [(f, np.array([x, y + stap * k - 30, x + 40, y + stap * k], np.float32), 0.9, klasse)
                      for k, f in enumerate(range(van, tot))])


def _beelden(pad):
    cap, uit = cv2.VideoCapture(str(pad)), []
    while True:
        ok, b = cap.read()
        if not ok:
            return uit
        uit.append(b)


def _kleur_bij(beeld, bgr, vak, ruim=60) -> int:
    """Aantal beeldpunten van (ongeveer) deze kleur in het vak (x1, y1, x2, y2)."""
    x1, y1, x2, y2 = vak
    stuk = beeld[y1:y2, x1:x2].astype(int)
    return int((np.abs(stuk - np.array(bgr)).max(2) < ruim).sum())


def test_controlevideo_heeft_alle_beelden_ook_zonder_sporen(tmp_path):
    from verkeerstelling import controlevideo
    video = _video(tmp_path / "weg.avi")
    p = Project(video=video, lines=[CountLine("Lijn A", (20, 120), (300, 120))])
    p.events = [Event(1, 1, 10, 1.0, "Lijn A (heen)", cat.BUS, cat.BUS, 0.9, False, box=[100, 100, 160, 140]),
                Event(2, 2, 20, 2.0, "Lijn A (terug)", cat.FIETS, cat.FIETS, 0.9, False, box=[100, 100, 160, 140],
                      status="verwijderd")]
    stappen = []
    uit = controlevideo.maak(p, tmp_path / "controle.mp4", lambda f, n: stappen.append((f, n)))
    beelden = _beelden(uit.pad)
    assert len(beelden) == 40 and stappen[0] == (0, 40) and not uit.met_sporen and uit.niet_geteld == []
    assert beelden[0].shape == (720, 960 + controlevideo.PANEEL, 3)                # klein beeld wordt vergroot
    assert _kleur_bij(beelden[10], controlevideo.KLEUREN[0][::-1], (290, 290, 490, 430)) > 200
    p.proef_s = 2.0                                              # proefrun: alleen het verwerkte deel
    assert len(_beelden(controlevideo.maak(p, tmp_path / "proef.mp4").pad)) == 20
    assert controlevideo.maak(p, tmp_path / "weg.mp4", should_stop=lambda: True) is None
    assert not list(tmp_path.glob("weg*.mp4"))
    with pytest.raises(RuntimeError):                            # nooit over de opname zelf heen
        controlevideo.maak(p, video)
    assert len(_beelden(video)) == 40


def test_controlevideo_zonder_ffmpeg(tmp_path, monkeypatch):
    from verkeerstelling import controlevideo
    monkeypatch.setattr(controlevideo, "codeerder", lambda: None)
    p = Project(video=_video(tmp_path / "weg.avi"), lines=[CountLine("Lijn A", (20, 120), (300, 120))])
    assert len(_beelden(controlevideo.maak(p, tmp_path / "controle.mp4").pad)) == 40


def test_banen_wat_niet_geteld_is_wordt_rood(tmp_path):
    """Spoor 1 telt; 2 is een los stuk daarvan (samengevoegd); 3 kruist de lijn zonder telling; 4 rijdt elders;
    5 staat stil; 6 ligt helemaal in het kader van 1; 7 verdwijnt vlak voor de lijn."""
    from verkeerstelling import controlevideo
    from verkeerstelling.sporen import Sporen
    s = Sporen()
    for t in (_rijdt(1, 5, 35), _rijdt(2, 5, 35, x=110), _rijdt(3, 0, 30, x=200), _rijdt(4, 0, 10, x=250, y=31, stap=2),
              _rijdt(5, 0, 40, x=20, stap=0), _rijdt(7, 0, 13, x=150)):
        s.add(t)
    binnen = _rijdt(6, 5, 35)
    binnen.history = [(f, b + np.array([5, 5, -5, -2], np.float32), c, k) for f, b, c, k in binnen.history]
    s.add(binnen)
    s.koppel(2, 1)
    s.tot = 40
    p = Project(video=_video(tmp_path / "weg.avi"), lines=[CountLine("Lijn A", (20, 120), (300, 120))])
    p.events = [Event(1, 1, 21, 2.1, "Lijn A (heen)", cat.BUS, cat.BUS, 0.9, False, box=[100, 94, 140, 124])]
    p.folder.mkdir()
    s.save(p.folder)
    terug = Sporen.load(p.folder)
    assert terug.ids == s.ids and terug.eigenaar(2) == 1 and terug.tot == 40
    assert all((a == b).all() for a, b in zip(terug.kaders, s.kaders))
    b = {int(x.kaders[0][0]): x for x in controlevideo.banen(p, terug, 10.0)}
    assert set(b) == {100, 110, 200, 250, 150, 105}                                # geen kader om de stilstaande
    assert b[100].tellingen and not b[100].los
    assert b[110].los and b[105].los
    assert b[200].rood_vanaf == 16 and b[150].rood_vanaf == 12
    assert b[250].rood_vanaf is None and not b[250].tellingen
    uit = controlevideo.maak(p, tmp_path / "controle.mp4")
    assert uit.met_sporen and uit.niet_geteld == [1.2, 1.6]
    beelden, rood = _beelden(uit.pad), controlevideo.ROOD[::-1]
    vak = (590, 200, 760, 480)                                                      # rond spoor 3 (beeld 3x vergroot)
    assert _kleur_bij(beelden[12], rood, vak) == 0 and _kleur_bij(beelden[20], rood, vak) > 200


def test_banen_tweede_kader_op_geteld_voertuig_wordt_niet_rood(tmp_path):
    """Het volgen raakt een voertuig soms kwijt en gaat verder onder een nieuw spoor. Het oude spoor (2) houdt vlak
    voor de lijn op, op de plek van het getelde spoor (1): dat is hetzelfde voertuig, dus niet rood. Spoor 3 houdt
    ook vlak voor de lijn op, maar als klein kader in de hoek van een groot geteld voertuig (4), zoals een auto die
    achter een vrachtwagen verdwijnt: dat blijft rood. Spoor 5 trilt op zijn plek (paaltje) en krijgt geen kader."""
    from verkeerstelling import controlevideo
    from verkeerstelling.sporen import Sporen
    s = Sporen()
    oud = _rijdt(2, 0, 13)
    oud.history = [(f, b + np.array([8, 0, 8, 0], np.float32), c, k) for f, b, c, k in oud.history]
    groot = _rijdt(4, 0, 30, x=200)
    groot.history = [(f, b + np.array([0, -60, 60, 0], np.float32), c, k) for f, b, c, k in groot.history]
    klein = _rijdt(3, 0, 13, x=290)
    klein.history = [(f, b + np.array([0, 10, -22, 0], np.float32), c, k) for f, b, c, k in klein.history]
    paal = _Spoor(5, [(f, np.array([20 + (30 if f == 20 else f % 3), 70, 40 + (30 if f == 20 else f % 3), 110 + (f % 2)],
                                   np.float32), 0.9, 2) for f in range(40)])
    for t in (_rijdt(1, 0, 35), oud, klein, groot, paal):
        s.add(t)
    s.tot = 40
    p = Project(video=_video(tmp_path / "weg.avi"), lines=[CountLine("Lijn A", (20, 120), (320, 120))])
    p.events = [Event(1, 1, 16, 1.6, "Lijn A (heen)", cat.PERSONENAUTO, cat.PERSONENAUTO, 0.9, False, box=[100, 94, 140, 124]),
                Event(2, 4, 16, 1.6, "Lijn A (heen)", cat.BUS, cat.BUS, 0.9, False, box=[200, 34, 300, 124])]
    b = {int(x.kaders[0][0]): x for x in controlevideo.banen(p, s, 10.0)}
    assert set(b) == {100, 108, 200, 290}
    assert b[108].los and b[108].rood_vanaf is None and b[108].tellingen == b[100].tellingen
    assert b[290].rood_vanaf == 12 and not b[290].tellingen


def test_banen_kader_dat_van_voertuig_naar_voertuig_springt_wordt_niet_rood(tmp_path):
    """Een tweede kader (3) begint vlak achter de lijn op geteld voertuig 1, wordt maar af en toe gezien en springt
    later naar geteld voertuig 2: niet rood. Spoor 5 neemt geteld voertuig 4 over, dat ophoudt: ook niet rood. Spoor 6
    komt net zo vlak achter de lijn tevoorschijn, maar rijdt daarna vrij: gemist voertuig, dus rood."""
    from verkeerstelling import controlevideo
    from verkeerstelling.sporen import Sporen

    def schuif(spoor, dx):
        spoor.history = [(f, b + np.array([dx(f), 0, dx(f), 0], np.float32), c, k) for f, b, c, k in spoor.history]
        return spoor
    s = Sporen()
    springt = schuif(_rijdt(3, 18, 60, x=20, y=132), lambda f: 6 if f < 40 else 66)
    springt.history = springt.history[::3]
    vrij = schuif(_rijdt(6, 18, 60, x=270, y=132), lambda f: 2 if f < 22 else 30)
    for t in (_rijdt(1, 0, 60, x=20), _rijdt(2, 0, 60, x=80), springt, _rijdt(4, 0, 32, x=200),
              schuif(_rijdt(5, 18, 60, x=200, y=132), lambda f: 5), _rijdt(7, 0, 60, x=270), vrij):
        s.add(t)
    s.tot = 70
    p = Project(video=_video(tmp_path / "weg.avi"), lines=[CountLine("Lijn A", (0, 120), (340, 120))])
    p.events = [Event(i, i, 16, 1.6, "Lijn A (heen)", cat.PERSONENAUTO, cat.PERSONENAUTO, 0.9, False,
                      box=[x, 94, x + 40, 124]) for i, x in ((1, 20), (2, 80), (4, 200), (7, 270))]
    b = {int(x.kaders[0][0]): x for x in controlevideo.banen(p, s, 10.0) if x.start == 18}
    assert b[26].los and b[26].rood_vanaf is None
    assert b[205].los and b[205].rood_vanaf is None and b[205].tellingen[0].id == 4
    assert b[272].rood_vanaf == 18 and not b[272].tellingen


def test_banen_bestuurder_van_motor_die_achter_de_lijn_opduikt_wordt_rood(tmp_path):
    """Een motor reed op de lijn achter een bestelbus; het model ziet daarna alleen de bestuurder (klasse persoon)
    en het spoor begint vlak achter de lijn. Dat is een gemist voertuig en hoort rood te worden, wat de klasse ook is."""
    from verkeerstelling import controlevideo
    from verkeerstelling.sporen import Sporen
    s = Sporen()
    s.add(_rijdt(1, 20, 35, klasse=0, y=130))
    s.tot = 40
    p = Project(video=_video(tmp_path / "weg.avi"), lines=[CountLine("Lijn A", (20, 120), (320, 120))])
    (b,) = controlevideo.banen(p, s, 10.0)
    assert b.rood_vanaf == 20 and not b.tellingen


def test_kader_schuift_mee_tussen_twee_waarnemingen():
    from verkeerstelling.controlevideo import Baan
    b = Baan(np.array([10, 14]), np.array([[0, 0, 10, 10], [40, 0, 50, 10]], np.int16))
    assert b.kader(12)[0] == 20 and b.kader(10)[0] == 0 and b.kader(99)[0] == 40


def test_controlevideo_maken_vanuit_het_venster(venster, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication
    from verkeerstelling.gui import main
    win, p = venster
    doel, gezegd = tmp_path / "mijn controle.mp4", []
    monkeypatch.setattr(main.QFileDialog, "getSaveFileName", staticmethod(lambda *a: (str(doel), "")))
    monkeypatch.setattr(main, "melding", lambda *a: gezegd.append(a[1:3]))
    win.do_controlevideo()
    assert not win.video_actie.isEnabled()                                          # één tegelijk, venster blijft vrij
    assert win._video_draad.wait(30000)
    QApplication.processEvents()
    assert doel.exists() and win.video_actie.isEnabled()
    assert gezegd[0][0] == "Opgeslagen" and "oudere versie" in gezegd[0][1]


def test_controlevideo_meteen_na_het_verwerken(venster, tmp_path, monkeypatch):
    from verkeerstelling import controlevideo
    from verkeerstelling.gui import main
    win, p = venster
    monkeypatch.setattr(main, "Classifier", lambda: None)
    monkeypatch.setattr(main, "Detector", lambda *a, **k: type("D", (), {"device_label": "proef"})())
    monkeypatch.setattr(main.pipeline, "run", lambda *a, **k: 1.0)
    fasen = []
    p.settings.controlevideo = True
    w = main.Worker([p])
    w.progress.connect(lambda pr: fasen.append(pr.phase))
    w.run()
    assert controlevideo.standaardpad(p).exists() and set(fasen) == {"controlevideo"}
    controlevideo.standaardpad(p).unlink()
    p.settings.controlevideo = False
    main.Worker([p]).run()
    assert not controlevideo.standaardpad(p).exists()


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
