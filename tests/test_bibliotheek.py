"""De trainingsbibliotheek: herkomst van labels, de vaste meetset, de wachtrij en de modelkaart."""
import csv
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from verkeerstelling import bibliotheek as B
from verkeerstelling import categories as cat


def beeld(tmp: Path, naam: str, kleur: int) -> Path:
    f = tmp / naam
    f.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((40, 60, 3), kleur % 256, np.uint8)
    img[:4, :4] = (kleur // 256) % 256
    cv2.imwrite(str(f), img)
    return f


def blind_en_training():
    namen = [f"proj/cam{i}" for i in range(60)]
    return next(n for n in namen if B.blinde_camera(n)), next(n for n in namen if not B.blinde_camera(n))


def test_zelfde_beeld_komt_er_een_keer_in_en_label_heeft_historie(tmp_path):
    bib = B.Bibliotheek(tmp_path / "bib")
    f = beeld(tmp_path, "a.jpg", 10)
    a = bib.voeg_toe(f, "telling", "proj/cam", "stuk1")
    assert bib.voeg_toe(f, "telling", "proj/cam", "stuk2") == a and len(bib.items) == 1
    assert bib.zet_label(a, cat.BESTEL, "jan")
    assert not bib.zet_label(a, cat.BESTEL, "piet")          # zelfde label: geen wijziging
    assert bib.zet_label(a, cat.VRACHT, "piet", "bij nader inzien")
    bib.bewaar()
    opnieuw = B.Bibliotheek(tmp_path / "bib")
    assert opnieuw.labels[a]["klasse"] == cat.VRACHT and opnieuw.labels[a]["door"] == "piet"
    assert opnieuw.pad(a).exists()
    with open(tmp_path / "bib" / "historie.csv", encoding="utf-8-sig") as fh:
        rijen = list(csv.DictReader(fh, delimiter=";"))
    assert [(r["oud"], r["nieuw"], r["door"]) for r in rijen] == [("", cat.BESTEL, "jan"), (cat.BESTEL, cat.VRACHT, "piet")]
    with pytest.raises(ValueError):
        bib.zet_label(a, "Zeppelin")


def test_blinde_camera_blijft_blind_en_komt_nooit_in_de_training(tmp_path):
    bib = B.Bibliotheek(tmp_path / "bib")
    blind, train = blind_en_training()
    a = bib.voeg_toe(beeld(tmp_path, "a.jpg", 1), "telling", blind, "s")
    b = bib.voeg_toe(beeld(tmp_path, "b.jpg", 2), "telling", train, "s")
    c = bib.voeg_toe(beeld(tmp_path, "c.jpg", 3), "telling", blind, "s", rol=B.TRAINING)   # opgegeven rol telt niet
    for i in (a, b, c):
        bib.zet_label(i, cat.PERSONENAUTO, "x")
    assert bib.rol_van_camera(blind, B.TRAINING) == B.BLIND                                # eenmaal vast blijft vast
    assert {it["id"] for it, _ in bib.voorbeelden((B.TRAINING,))} == {b}
    assert {it["id"] for it, _ in bib.voorbeelden((B.BLIND,))} == {a, c}
    # Hetzelfde beeld in een controlefragment hoort bij de meting.
    d = bib.voeg_toe(beeld(tmp_path, "b.jpg", 2), "eerste-set", train, "s2", rol=B.CONTROLE)
    assert d == b and bib.items[b]["rol"] == B.CONTROLE
    # Niet te bepalen en geen voertuig tellen nergens mee.
    bib.zet_label(a, B.ONBEPAALD, "x")
    assert {it["id"] for it, _ in bib.voorbeelden((B.BLIND,))} == {c}


def test_wachtrij_zet_zeldzame_klasse_en_lage_zekerheid_voorop(tmp_path):
    bib = B.Bibliotheek(tmp_path / "bib")
    _, train = blind_en_training()
    for i in range(60):
        k = bib.voeg_toe(beeld(tmp_path, f"p{i}.jpg", 1000 + i), "telling", train, "s")
        bib.zet_label(k, cat.PERSONENAUTO, "x")
    zeker = bib.voeg_toe(beeld(tmp_path, "q1.jpg", 1), "telling", train, "s", reden=B.TWIJFEL, model=(cat.PERSONENAUTO, 0.65, "v"))
    onzeker = bib.voeg_toe(beeld(tmp_path, "q2.jpg", 2), "telling", train, "s", reden=B.TWIJFEL, model=(cat.PERSONENAUTO, 0.35, "v"))
    zeldzaam = bib.voeg_toe(beeld(tmp_path, "q3.jpg", 3), "telling", train, "s", reden=B.TWIJFEL, model=(cat.GELEDE_BUS, 0.65, "v"))
    assert [it["id"] for it in bib.wachtrij(10)] == [zeldzaam, onzeker, zeker]
    bib.zet_label(zeldzaam, cat.GELEDE_BUS, "x")
    assert [it["id"] for it in bib.wachtrij(10)] == [onzeker, zeker]
    assert bib.stand()["wachtrij_twijfel"] == 2


def test_oogst_neemt_twijfel_en_een_kleine_steekproef(tmp_path):
    map_ = tmp_path / "klus" / "27-1109175557_telling"
    events = []
    for i in range(400):
        beeld(map_, f"crops/t{i}.jpg", 5000 + i)
        twijfel = i < 20
        events.append(SimpleNamespace(crop=f"crops/t{i}.jpg", category=cat.BESTEL, category_auto=cat.BESTEL,
                                      confidence=0.5 if twijfel else 0.95, frame=i, track_id=i, votes={2: 3.0},
                                      reasons=["lage zekerheid, mogelijk ook Vrachtwagen"] if twijfel else
                                      (["maar één tellijn gekruist"] if i == 30 else []), oneens=i == 25, status="auto"))
    project = SimpleNamespace(video=str(tmp_path / "klus" / "27-1109175557.mp4"), folder=map_, events=events,
                              settings=SimpleNamespace(motorway=True))
    bib = B.Bibliotheek(tmp_path / "bib")
    n = B.oogst(project, bib)
    soort = [it["reden"] for it in bib.items.values()]
    assert soort.count(B.TWIJFEL) == 21                    # 20 lage zekerheid + 1 waar de modellen het oneens zijn
    assert 1 <= soort.count(B.STEEKPROEF) <= 30            # ca. 3% van de 379 zekere
    assert n == len(bib.items) and not bib.labels          # oogsten geeft nooit zelf een label
    it = next(iter(bib.items.values()))
    assert it["camera"] == "klus/27" and it["snelweg"] == "1" and it["model_klasse"] == cat.BESTEL
    assert B.oogst(project, bib) == 0                      # opnieuw verwerken geeft geen dubbelen
    # Een beoordeling in het controlescherm wordt een label met naam en tijd.
    events[0].category, events[0].status = cat.VRACHT, "gecorrigeerd"
    B.beoordeeld(project, events[0], bib)
    events[1].status = "verwijderd"
    B.beoordeeld(project, events[1], bib)
    assert sorted(l["klasse"] for l in bib.labels.values()) == sorted([cat.VRACHT, B.GEEN])


def _m(juist, aantal, fout_zeker=2, per=None):
    return {"aantal": aantal, "juist": juist, "procent": 100 * juist / aantal, "zeker": aantal - 10, "fout_zeker": fout_zeker,
            "twijfel_procent": 5.0, "per_klasse": per or {}}


def test_advies_alleen_overnemen_bij_aantoonbare_winst():
    oud = {B.BLIND: _m(960, 1000), B.CONTROLE: _m(980, 1000)}
    assert B.advies({B.BLIND: _m(970, 1000), B.CONTROLE: _m(981, 1000)}, oud)[0] == "overnemen"
    assert B.advies({B.BLIND: _m(960, 1000), B.CONTROLE: _m(990, 1000)}, oud)[0] == "niet overnemen"      # blind gelijk
    assert B.advies({B.BLIND: _m(970, 1000), B.CONTROLE: _m(960, 1000)}, oud)[0] == "niet overnemen"      # controle zakt
    assert B.advies({B.BLIND: _m(963, 1000, fout_zeker=9)}, oud)[0] == "niet overnemen"                   # meer zekere fouten
    assert B.advies({B.CONTROLE: _m(999, 1000)}, oud)[0] == "niet overnemen"                              # geen blinde meting
    k = lambda j: {cat.BUS: {"aantal": 50, "juist": j, "voorspeld": 50, "herkend": "", "zuiver": ""}}
    assert B.advies({B.BLIND: _m(970, 1000, per=k(44))}, {B.BLIND: _m(960, 1000, per=k(49))})[0] == "niet overnemen"


def test_meting_en_modelkaart_en_overnemen(tmp_path):
    bib = B.Bibliotheek(tmp_path / "bib")
    y, pred, conf = [6, 6, 7, 7], [6, 6, 7, 6], [0.9, 0.9, 0.5, 0.95]
    m = B.meting(y, pred, conf)
    assert (m["juist"], m["aantal"], m["fout_zeker"], m["zeker"]) == (3, 4, 1, 3)
    assert m["per_klasse"][cat.BESTEL]["herkend"] == "50%" and m["per_klasse"][cat.PERSONENAUTO]["zuiver"] == "67%"
    d = bib.schrijf_kaart({"versie": "v1", "gemaakt": B.nu(), "training": {"aantal": 4, "cameras": 1, "per_klasse": {}},
                           "meting": {B.BLIND: m}, "vorige_meting": {B.BLIND: m}, "advies": "niet overnemen", "advies_redenen": ["x"]})
    assert "MODELVERSIE v1" in (d / "kaart.txt").read_text(encoding="utf-8") and bib.versies()[0]["versie"] == "v1"
    (d / "clip_vision.onnx").write_bytes(b"model")
    doel = tmp_path / "models" / "eigen"
    bib.neem_over("v1", "proef", "jan", doel=doel)
    assert (doel / "clip_vision.onnx").read_bytes() == b"model" and bib.actief() == "v1"
    assert bib.kaart("v1")["overgenomen_door"] == "jan"
    bib.neem_over("", "terug", "jan", doel=doel)
    assert not doel.exists() and bib.actief() == ""
    with pytest.raises(FileNotFoundError):
        bib.neem_over("bestaat-niet", "x", doel=doel)
