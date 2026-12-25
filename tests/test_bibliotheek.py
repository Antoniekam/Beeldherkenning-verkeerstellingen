"""De trainingsbibliotheek: herkomst van labels, de vaste meetset, de wachtrij en de modelkaart."""
import csv
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from verkeerstelling import bibliotheek as B
from verkeerstelling import categories as cat


@pytest.fixture(autouse=True)
def eigen_appmap(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "app"))
    monkeypatch.setenv("COMPUTERNAME", "PC-TEST")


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
    assert [(r["oud"], r["nieuw"], r["door"], r["pc"]) for r in opnieuw.historie()] == [
        ("", cat.BESTEL, "jan", "PC-TEST"), (cat.BESTEL, cat.VRACHT, "piet", "PC-TEST")]
    assert opnieuw.labels[a]["pc"] == "PC-TEST"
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


# ---------------------------------------------------------------------- meerdere pc's op één gedeelde map
def test_twee_pcs_tegelijk_overschrijven_elkaar_niet(tmp_path):
    """Twee pc's openen dezelfde map, werken allebei en bewaren pas daarna: alles van allebei blijft."""
    root = tmp_path / "drive"
    _, train = blind_en_training()
    a, b = B.Bibliotheek(root, pc="KANTOOR-aaaa"), B.Bibliotheek(root, pc="LAPTOP-bbbb")
    ia = [a.voeg_toe(beeld(tmp_path, f"a{i}.jpg", 100 + i), "telling", train, "s", f"f{i}.jpg") for i in range(5)]
    ib = [b.voeg_toe(beeld(tmp_path, f"b{i}.jpg", 200 + i), "telling", train, "s", f"f{i}.jpg") for i in range(5)]   # zelfde namen
    zelfde = beeld(tmp_path, "zelfde.jpg", 999)
    assert a.voeg_toe(zelfde, "telling", train, "s") == b.voeg_toe(zelfde, "telling", train, "s")
    for i in ia:
        a.zet_label(i, cat.BESTEL, "jan")
    for i in ib:
        b.zet_label(i, cat.VRACHT, "piet")
    a.bewaar()
    b.bewaar()
    for pc in ("KANTOOR-aaaa", "LAPTOP-bbbb", "DERDE-cccc"):
        s = B.Bibliotheek(root, pc=pc)
        assert len(s.items) == 11 and all(s.pad(i).exists() for i in s.items)
        assert [s.klasse(i) for i in ia] == [cat.BESTEL] * 5 and [s.klasse(i) for i in ib] == [cat.VRACHT] * 5
        assert not s.verschil
    o = {r["pc"]: r for r in B.Bibliotheek(root, pc="KANTOOR-aaaa").overzicht()}
    assert o["KANTOOR"]["deze"] and o["KANTOOR"]["labels"] == 5 and o["KANTOOR"]["wie"] == ["jan"]
    assert o["LAPTOP"]["labels"] == 5 and o["LAPTOP"]["uitsnedes"] == 5 and o["LAPTOP"]["wie"] == ["piet"]
    assert sorted(p.name for p in (root / "pcs").iterdir()) == ["KANTOOR-aaaa", "LAPTOP-bbbb"]
    assert not (root / "labels.csv").exists()                       # er is geen gezamenlijk bestand dat iemand herschrijft


def test_verschillend_gelabeld_valt_op_en_is_na_nakijken_weg(tmp_path):
    root = tmp_path / "drive"
    _, train = blind_en_training()
    a = B.Bibliotheek(root, pc="KANTOOR-aaaa")
    x = a.voeg_toe(beeld(tmp_path, "x.jpg", 1), "telling", train, "s", reden=B.TWIJFEL)
    y = a.voeg_toe(beeld(tmp_path, "y.jpg", 2), "telling", train, "s", reden=B.TWIJFEL)
    a.bewaar()
    b = B.Bibliotheek(root, pc="LAPTOP-bbbb")                       # ziet de uitsnedes, nog geen labels
    a.zet_label(x, cat.BESTEL, "jan", wanneer="2026-12-25 10:00:00")
    a.zet_label(y, cat.BUS, "jan", wanneer="2026-12-25 10:00:01")
    b.zet_label(x, cat.VRACHT, "piet", wanneer="2026-12-25 10:05:00")      # ander label, zonder dat van jan te kennen
    b.zet_label(y, cat.BUS, "piet", wanneer="2026-12-25 10:05:01")         # zelfde label: geen verschil
    a.bewaar()
    b.bewaar()
    s = B.Bibliotheek(root, pc="KANTOOR-aaaa")
    assert set(s.verschil) == {x} and s.klasse(x) == cat.VRACHT and s.stand()["verschil"] == 1
    eerste, tweede = s.verschil[x]
    assert (eerste["klasse"], eerste["pc"], tweede["klasse"], tweede["pc"]) == (cat.BESTEL, "KANTOOR", cat.VRACHT, "LAPTOP")
    assert [r["nieuw"] for r in s.historie() if r["id"] == x] == [cat.BESTEL, cat.VRACHT]      # beide blijven bewaard
    assert s.zet_label(x, cat.VRACHT, "jan")                        # nagekeken, ook al blijft het label gelijk
    s.bewaar()
    assert not B.Bibliotheek(root, pc="LAPTOP-bbbb").verschil
    # Wie het label van de ander wel kende en het wijzigt, maakt geen verschil maar een gewone wijziging.
    c = B.Bibliotheek(root, pc="LAPTOP-bbbb")
    c.zet_label(y, cat.GELEDE_BUS, "piet")
    c.bewaar()
    assert not B.Bibliotheek(root, pc="KANTOOR-aaaa").verschil


def test_stand_van_voor_het_delen_blijft_gelden_en_ongemoeid(tmp_path):
    """Een bibliotheek uit versie 1.7 (alles in vier bestanden bovenin) wordt meegelezen en niet meer gewijzigd."""
    root = tmp_path / "bib"
    blind, train = blind_en_training()
    f1, f2 = beeld(root, "uitsnedes/t/s/a.jpg", 1), beeld(root, "uitsnedes/t/s/b.jpg", 2)
    kop = lambda k: ";".join(k) + "\n"
    (root / "uitsnedes.csv").write_text(kop(B._ITEM) + f"id1;uitsnedes/t/s/a.jpg;t;{train};s;training;{{}};;2026-12-20 10:00;;;;\n"
                                        f"id2;uitsnedes/t/s/b.jpg;t;{blind};s;blind;{{}};;2026-12-20 10:00;;;;\n", encoding="utf-8-sig")
    (root / "labels.csv").write_text(kop(B._LABEL) + f"id1;{cat.BESTEL};Claude;2026-12-20 10:01;\n", encoding="utf-8-sig")
    (root / "historie.csv").write_text(kop(B._HIST) + f"2026-12-20 10:01;id1;;{cat.BESTEL};Claude;\n", encoding="utf-8-sig")
    (root / "cameras.csv").write_text(kop(B._CAM) + f"{train};training;2026-12-20\n{blind};blind;2026-12-20\n", encoding="utf-8-sig")
    voor = {n: (root / n).read_bytes() for n in ("uitsnedes.csv", "labels.csv", "historie.csv", "cameras.csv")}
    bib = B.Bibliotheek(root)
    assert bib.klasse("id1") == cat.BESTEL and bib.herkomst.get("id1") is None and bib.stand()["blinde_cameras"] == 1
    bib.zet_label("id1", cat.VRACHT, "jan")
    bib.zet_label("id2", cat.BUS, "jan")
    nieuw = bib.voeg_toe(beeld(tmp_path, "c.jpg", 3), "telling", train, "s")
    bib.bewaar()
    assert voor == {n: (root / n).read_bytes() for n in voor}
    s = B.Bibliotheek(root)
    assert (s.klasse("id1"), s.klasse("id2"), len(s.items), s.herkomst[nieuw]) == (cat.VRACHT, cat.BUS, 3, "PC-TEST")
    assert [(r["oud"], r["nieuw"]) for r in s.historie() if r["id"] == "id1"] == [("", cat.BESTEL), (cat.BESTEL, cat.VRACHT)]
    uit = tmp_path / "alles.csv"
    s.schrijf_labels(uit)
    with open(uit, encoding="utf-8-sig") as fh:
        assert {r["id"]: r["klasse"] for r in csv.DictReader(fh, delimiter=";")} == {"id1": cat.VRACHT, "id2": cat.BUS}


def test_blind_gaat_voor_als_twee_pcs_een_camera_anders_zien(tmp_path):
    root = tmp_path / "drive"
    a, b = B.Bibliotheek(root, pc="A-aaaa"), B.Bibliotheek(root, pc="B-bbbb")
    a.rol_van_camera("proj/nieuw", B.TRAINING)
    ia = a.voeg_toe(beeld(tmp_path, "a.jpg", 1), "telling", "proj/nieuw", "s")
    a.zet_label(ia, cat.BUS, "jan")
    b.rol_van_camera("proj/nieuw", B.BLIND)
    a.bewaar()
    b.bewaar()
    s = B.Bibliotheek(root, pc="A-aaaa")
    assert s.rol_van_camera("proj/nieuw") == B.BLIND and not s.voorbeelden((B.TRAINING,)) and len(s.voorbeelden((B.BLIND,))) == 1


def test_twee_pcs_krijgen_elk_een_eigen_deel_van_de_wachtrij(tmp_path):
    root = tmp_path / "drive"
    _, train = blind_en_training()
    a = B.Bibliotheek(root, pc="A-aaaa")
    for i in range(80):
        a.voeg_toe(beeld(tmp_path, f"w{i}.jpg", 300 + i), "telling", train, "s", reden=B.TWIJFEL, model=(cat.BESTEL, 0.5, "v"))
    klaar = a.voeg_toe(beeld(tmp_path, "k.jpg", 5), "telling", train, "s")
    a.zet_label(klaar, cat.BESTEL, "jan")
    a.bewaar()
    alleen = [it["id"] for it in B.Bibliotheek(root, pc="A-aaaa").wachtrij(20)]
    b = B.Bibliotheek(root, pc="B-bbbb")
    b.zet_label(klaar, cat.VRACHT, "piet")
    b.bewaar()
    a, b = B.Bibliotheek(root, pc="A-aaaa"), B.Bibliotheek(root, pc="B-bbbb")
    assert a.actieve_pcs() == ["A", "B"]
    va, vb = {it["id"] for it in a.wachtrij(20)}, {it["id"] for it in b.wachtrij(20)}
    assert len(va) == len(vb) == 20 and not va & vb and len(alleen) == 20
    assert len(a.wachtrij(80)) == 80                               # is het eigen deel op, dan volgt de rest


def test_model_kiezen_geldt_voor_alle_pcs(tmp_path, monkeypatch):
    root = tmp_path / "drive"
    a = B.Bibliotheek(root, pc="KANTOOR-aaaa")
    d = a.schrijf_kaart({"versie": "v1", "gemaakt": B.nu(), "pc": "KANTOOR", "door": "jan", "advies": "overnemen"})
    (d / "clip_vision.onnx").write_bytes(b"model")
    assert B.gekozen_model(root) is None and B.model_loopt_achter(root) is None
    a.neem_over("v1", "blind beter", "jan")                         # zet hem ook op "deze pc" klaar
    assert B.model_op_deze_pc() == "v1" and B.model_loopt_achter(root) is None
    # Een andere pc (eigen gebruikersgegevens) ziet de keuze en haalt het model op.
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "app2"))
    g = B.model_loopt_achter(root)
    assert (g["versie"], g["door"], g["pc"]) == ("v1", "jan", "KANTOOR")
    b = B.Bibliotheek(root, pc="LAPTOP-bbbb")
    assert b.actief() == "v1" and b.kaart("v1")["overgenomen_pc"] == "KANTOOR"
    b.haal_model(g["versie"])
    assert B.model_op_deze_pc() == "v1" and B.model_loopt_achter(root) is None
    b.neem_over("", "terug", "piet")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "app"))
    assert B.model_loopt_achter(root)["versie"] == "" and B.Bibliotheek(root, pc="KANTOOR-aaaa").actief() == ""


def test_reservekopie_overleeft_een_verdwenen_bibliotheek(tmp_path):
    import shutil
    root = tmp_path / "drive"
    _, train = blind_en_training()
    bib = B.Bibliotheek(root)
    ids = [bib.voeg_toe(beeld(tmp_path, f"r{i}.jpg", 400 + i), "telling", train, "s") for i in range(12)]
    for i in ids[:8]:
        bib.zet_label(i, cat.BESTEL, "jan")
    bib.bewaar()
    assert B.reserve_stand(root) is None
    s = B.reservekopie(bib)
    assert s["uitsnedes"] == 12 and B.reserve_stand(root)["labels"] == 8
    shutil.rmtree(root)                                             # de hele gedeelde map is weg
    leeg = B.Bibliotheek(root)
    assert not leeg.items
    assert B.reservekopie(leeg)["uitsnedes"] == 12                  # een lege bibliotheek wist de reservekopie niet
    shutil.rmtree(root)
    assert B.inhoud(root) == {"uitsnedes": 0, "pcs": [], "anders": False, "bestaat": False}
    assert [r['uitsnedes'] for r in B.reservekopieen()] == [12]
    assert B.zet_reserve_terug(root, root) >= 13
    terug = B.Bibliotheek(root)
    assert len(terug.items) == 12 and all(terug.pad(i).exists() for i in ids) and terug.klasse(ids[0]) == cat.BESTEL
    assert B.inhoud(root)["uitsnedes"] == 12 and B.inhoud(root)["pcs"] == ["PC-TEST"]


def test_bibliotheek_naar_de_gedeelde_map_kopieren(tmp_path):
    _, train = blind_en_training()
    lokaal = B.Bibliotheek(tmp_path / "lokaal")
    i = lokaal.voeg_toe(beeld(tmp_path, "a.jpg", 1), "telling", train, "s")
    lokaal.zet_label(i, cat.BUS, "jan")
    lokaal.bewaar()
    (tmp_path / "lokaal" / "cache").mkdir()
    (tmp_path / "lokaal" / "cache" / "groot.f16").write_bytes(b"x" * 100)
    assert B.kopieer_bibliotheek(tmp_path / "lokaal", tmp_path / "drive") >= 3
    d = B.Bibliotheek(tmp_path / "drive", pc="ANDER-cccc")
    assert d.klasse(i) == cat.BUS and d.pad(i).exists() and not (tmp_path / "drive" / "cache").exists()
    assert B.kopieer_bibliotheek(tmp_path / "lokaal", tmp_path / "drive") == 0
