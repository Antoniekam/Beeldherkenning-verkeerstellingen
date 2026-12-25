"""Tabblad 4. Leren met een gedeelde bibliotheek: map kiezen, zien welke pc wat deed, verschillen nakijken."""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from verkeerstelling import bibliotheek as B  # noqa: E402
from verkeerstelling import categories as cat  # noqa: E402


def beeld(tmp, naam, kleur):
    f = tmp / "bron" / naam
    f.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((40, 60, 3), kleur % 256, np.uint8)
    img[:4, :4] = (kleur // 256) % 256
    cv2.imwrite(str(f), img)
    return f


@pytest.fixture
def tab(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "app"))
    monkeypatch.setenv("COMPUTERNAME", "KANTOOR")
    app = QApplication.instance() or QApplication([])
    from verkeerstelling.gui import leren
    gevraagd = []
    monkeypatch.setattr(leren, "vraag", lambda o, kop, *a, **k: gevraagd.append(kop) or True)
    monkeypatch.setattr(leren, "keuze", lambda o, kop, *a, **k: gevraagd.append(kop) or 0)
    monkeypatch.setattr(leren, "melding", lambda o, kop, *a, **k: gevraagd.append(kop))
    t = leren.LerenTab()
    t.resize(1300, 800)
    t.show()
    t.gevraagd = gevraagd
    t.laad()
    app.processEvents()
    yield t
    t.close()


def test_lokale_bibliotheek_naar_gedeelde_map_en_tweede_pc_doet_mee(tab, tmp_path, monkeypatch):
    train = next(c for c in (f"p/c{i}" for i in range(40)) if not B.blinde_camera(c))
    ids = [tab.bib.voeg_toe(beeld(tmp_path, f"{i}.jpg", 10 + i), "telling", train, "s", reden=B.TWIJFEL,
                            model=(cat.BESTEL, 0.5, "v")) for i in range(6)]
    tab.bib.zet_label(ids[0], cat.BESTEL, "jan")
    tab.bib.bewaar()
    drive = tmp_path / "drive" / "Trainingsbibliotheek"
    drive.mkdir(parents=True)
    tab.gebruik_map(drive)                                          # lege map: de huidige bibliotheek gaat mee
    assert "Deze map is nog leeg" in tab.gevraagd and tab.bib.root == drive and len(tab.bib.items) == 6
    assert B.standaard_map() == drive and tab.map_tekst.text() == str(drive)
    assert tab.pc_lijst.item(0).text().startswith("KANTOOR (deze pc)\njan  ·  1 label  ·  6 beelden erbij")

    # Een tweede pc kiest dezelfde map, ziet wat er is en labelt hetzelfde beeld anders en een ander beeld erbij.
    laptop = B.Bibliotheek(drive, pc="LAPTOP-bbbb")
    laptop.labels.pop(ids[0])                                       # alsof de schijf het label van jan nog niet had gebracht
    laptop.zet_label(ids[0], cat.VRACHT, "piet")
    laptop.zet_label(ids[1], cat.BUS, "piet")
    laptop.bewaar()
    tab.laad()
    assert tab.stand.text().endswith("1 verschillend gelabeld")
    assert [tab.pc_lijst.item(i).text().split("\n")[0] for i in range(tab.pc_lijst.count())] == ["KANTOOR (deze pc)", "LAPTOP"]
    assert tab.pc_lijst.item(1).text().split("\n")[1].startswith("piet  ·  2 labels")
    tab.toon.setCurrentIndex(tab.toon.findData("verschil"))
    tegel = tab.tegels[0]
    assert tegel.item["id"] == ids[0] and tegel.tekst == "Bestelauto of Vrachtwagen?"
    assert "jan op KANTOOR" in tegel.toolTip() and "piet op LAPTOP" in tegel.toolTip()
    tab.kies_kwast(cat.VRACHT)
    tab.klik(0, False)
    tab.opslaan()
    assert not B.Bibliotheek(drive, pc="LAPTOP-bbbb").verschil and "verschillend" not in tab.stand.text()

    # De map met andere bestanden erin: de bibliotheek krijgt een eigen submap; een bestaande wordt gewoon gebruikt.
    tab.gevraagd.clear()
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "app2"))
    monkeypatch.setenv("COMPUTERNAME", "THUIS")
    tab.gebruik_map(tmp_path / "drive")
    assert tab.gevraagd == [] and tab.bib.root == drive                                   # dezelfde map: niets te doen
    B.kies_map(tmp_path / "app2" / "leeg")
    tab.laad()
    tab.gebruik_map(tmp_path / "drive")
    assert tab.gevraagd == ["Deze bibliotheek gebruiken?"] and tab.bib.root == drive and tab.bib.pc == "THUIS"


def test_ander_model_gekozen_op_een_andere_pc_wordt_gevraagd_en_opgehaald(tab, tmp_path):
    ander = B.Bibliotheek(pc="LAPTOP-bbbb")
    d = ander.schrijf_kaart({"versie": "v2", "gemaakt": B.nu(), "pc": "LAPTOP", "door": "piet", "advies": "overnemen"})
    (d / "clip_vision.onnx").write_bytes(b"model")
    tab.controleer_model()
    assert tab.gevraagd == []                                       # nog niets gekozen: geen vraag
    ander.neem_over("v2", "blind beter", "piet", doel=tmp_path / "laptop-modellen")
    tab.laad()
    assert "gekozen, nog niet op deze pc" in tab.versies.item(0).text()
    tab.controleer_model()
    assert tab.gevraagd == ["Er is een ander model gekozen"] and B.model_op_deze_pc() == "v2"
    assert tab.versies.item(0).text().endswith("in gebruik")
    tab.controleer_model()
    assert len(tab.gevraagd) == 1                                   # daarna is het gelijk en wordt er niets meer gevraagd
