"""Kiezen wat telt: stroken, routes, voertuigen en uitgesloten vlakken (telkeuze.py)."""
import csv

import numpy as np
import pytest
from openpyxl import load_workbook

from verkeerstelling import categories as cat
from verkeerstelling import export, telkeuze
from verkeerstelling.counting import BESIDE, Counter, CountLine, Event
from verkeerstelling.project import Project
from verkeerstelling.telkeuze import Stroken, Telkeuze
from verkeerstelling.tracker import Tracker

LIJN = CountLine("A", (0, 100), (300, 100))


def _rijd(paden, lijnen=(LIJN,), junction=False):
    """Laat voertuigen rijden; elk pad is een lijst voetpunten (x, y), één per beeld."""
    lijnen = list(lijnen)
    tracker, counter, events = Tracker(), Counter(lijnen, junction=junction), []
    for f in range(max(map(len, paden))):
        kaders = np.array([[p[f][0] - 15, p[f][1] - 25, p[f][0] + 15, p[f][1]] for p in paden if f < len(p)], np.float32)
        tracks, klaar = tracker.update(f, kaders, np.full(len(kaders), 0.9), np.full(len(kaders), cat.COCO_CAR))
        for t in tracks:
            counter.observe(t, f)
        for t in klaar:
            events += counter.finish(t, 25.0)
    for t in tracker.flush():
        events += counter.finish(t, 25.0)
    return events + counter.settle(999, 25.0, final=True)


def _project(tmp_path, events, lijnen=(LIJN,)):
    p = Project(video=str(tmp_path / "weg.mp4"), lines=list(lijnen), events=events, processed=True)
    return p


def _drie_stroken():
    return _rijd([[(x, 40 + 8 * i) for i in range(20)] for x in (50, 150, 250)])


def test_strook_volgt_uit_de_plek_op_de_lijn(tmp_path):
    ev = _drie_stroken()
    assert sorted(round(e.plek["A"], 2) for e in ev) == [0.17, 0.5, 0.83]
    p = _project(tmp_path, ev)
    p.telkeuze.stroken["A"] = Stroken([0.333, 0.667])
    telkeuze.toepassen(p)
    assert sorted(e.stroken["A"] for e in ev) == [1, 2, 3] and all(e.counted for e in ev)
    p.telkeuze.stroken["A"].uit = [1, 3]                 # alleen de middelste strook
    telkeuze.toepassen(p)
    mee = [e for e in ev if e.counted]
    assert [e.stroken["A"] for e in mee] == [2]
    assert {e.buiten for e in ev if not e.counted} == {telkeuze.STROOK}
    p.telkeuze.stroken["A"].uit = []                     # terugdraaien kost niets
    telkeuze.toepassen(p)
    assert sum(e.counted for e in ev) == 3


def test_schuine_rit_gebruikt_het_echte_kruispunt():
    """Tussen twee beelden schuift een snel voertuig opzij: het snijpunt met de lijn telt, niet het volgende beeld."""
    assert telkeuze.plek_op_lijn(LIJN, (100, 80), (160, 140)) == pytest.approx(0.4)
    assert telkeuze.plek_op_lijn(LIJN, (100, 80)) == pytest.approx(1 / 3)


def test_elke_plek_hoort_bij_precies_een_strook():
    s = Stroken([0.3, 0.7])
    assert [s.nummer(t)[0] for t in (0, 0.29, 0.3, 0.69, 0.7, 1)] == [1, 1, 2, 2, 3, 3]
    assert s.nummer(0.31)[1] and not s.nummer(0.5)[1]
    assert not s.nummer(0.0)[1] and not s.nummer(1.0)[1]      # het einde van de lijn is geen strookgrens


def test_uitgesloten_vlak_geldt_alleen_op_de_tellijn(tmp_path):
    ev = _drie_stroken()
    p = _project(tmp_path, ev)
    p.telkeuze.vlakken = [[(0, 60), (100, 60), (100, 140), (0, 140)]]
    telkeuze.toepassen(p)
    assert [e.buiten for e in sorted(ev, key=lambda e: e.plek["A"])] == [telkeuze.VLAK, "", ""]
    p.telkeuze.vlakken = [[(0, 0), (300, 0), (300, 50), (0, 50)]]      # alleen vóór de lijn: verandert niets
    telkeuze.toepassen(p)
    assert all(e.counted for e in ev)
    assert not telkeuze.raakt_lijn(p.telkeuze.vlakken[0], LIJN)


def test_hol_vlak():
    u = [(0, 0), (30, 0), (30, 30), (20, 30), (20, 10), (10, 10), (10, 30), (0, 30)]
    assert telkeuze.in_vlak((5, 20), u) and telkeuze.in_vlak((25, 20), u) and not telkeuze.in_vlak((15, 20), u)


def test_route_op_kruispunt(tmp_path):
    lijnen = [LIJN, CountLine("B", (0, 200), (300, 200)), CountLine("C", (320, 60), (320, 260))]
    rechtdoor = [(100, 40 + 8 * i) for i in range(30)]
    afslag = [(200, 40 + 8 * i) for i in range(12)] + [(200 + 9 * i, 136) for i in range(1, 25)]
    ev = _rijd([rechtdoor, afslag], lijnen, junction=True)
    assert sorted(e.stream for e in ev) == ["A → B", "A → C"]
    p = _project(tmp_path, ev, lijnen)
    p.telkeuze.routes_uit = ["A → C"]
    telkeuze.toepassen(p)
    assert [e.stream for e in ev if e.counted] == ["A → B"]


def test_voertuigsoort_en_correctie(tmp_path):
    ev = _drie_stroken()
    ev[0].category = cat.BUS
    p = _project(tmp_path, ev)
    p.telkeuze.klassen_uit = [cat.PERSONENAUTO]
    telkeuze.toepassen(p)
    assert [e.category for e in ev if e.counted] == [cat.BUS]
    ev[1].category = cat.BUS                              # de gebruiker corrigeert de soort
    telkeuze.toepassen(p)
    assert sum(e.counted for e in ev) == 2


def test_verwijderd_en_langs_de_lijn_blijven_buiten_de_telling(tmp_path):
    ev = _drie_stroken()
    ev[0].status, ev[1].status = "verwijderd", BESIDE
    telkeuze.toepassen(_project(tmp_path, ev))
    assert sum(e.counted for e in ev) == 1


def test_buiten_keuze_is_geen_openstaande_twijfel():
    e = Event(1, 1, 0, 0.0, "A (heen)", cat.BUS, cat.BUS, 0.4, True, ["lage zekerheid"])
    assert e.open_twijfel
    e.buiten = telkeuze.ROUTE
    assert not e.open_twijfel


def test_telling_uit_oudere_versie_zonder_plek(tmp_path):
    e = Event(1, 1, 0, 0.0, "A (heen)", cat.BUS, cat.BUS, 0.9, False, box=[235, 70, 265, 102])
    p = _project(tmp_path, [e])
    p.telkeuze.stroken["A"] = Stroken([0.5], [2])
    telkeuze.toepassen(p)
    assert e.stroken == {"A": 2} and e.buiten == telkeuze.STROOK


def test_bewaren_en_openen(tmp_path):
    p = _project(tmp_path, _drie_stroken())
    p.telkeuze = Telkeuze([[(0, 60), (90, 60), (90, 140)]], {"A": Stroken([0.4], [2])}, ["X"], [cat.BUS])
    telkeuze.toepassen(p)
    p.save()
    q = Project.for_video(p.video)
    assert q.telkeuze == p.telkeuze and [e.buiten for e in q.events] == [e.buiten for e in p.events]


def test_lijn_hernoemen_en_omdraaien():
    k = Telkeuze(stroken={"A": Stroken([0.2, 0.6], [1])})
    k.keer_lijn_om("A")
    k.hernoem_lijn("A", "Noord")
    assert k.stroken == {"Noord": Stroken([0.4, 0.8], [3])}


def test_stroken_vinden():
    r = np.random.default_rng(1)
    t = np.concatenate([r.normal(m, 0.03, n) for m, n in ((0.2, 60), (0.5, 40), (0.8, 25))])
    g = telkeuze.stel_stroken_voor(t)
    assert len(g) == 2 and 0.28 < g[0] < 0.42 and 0.58 < g[1] < 0.72
    assert telkeuze.stel_stroken_voor(r.normal(0.5, 0.05, 80)) == []          # één strook: geen grens verzinnen
    assert telkeuze.stel_stroken_voor([0.2, 0.8] * 5) == []                   # te weinig voertuigen
    assert telkeuze.stel_stroken_voor(np.append(r.normal(0.3, 0.03, 80), [0.8, 0.81])) == []    # uitschieters


def test_export_toont_de_keuze(tmp_path):
    ev = _drie_stroken()
    p = _project(tmp_path, ev)
    p.telkeuze.stroken["A"] = Stroken([0.333, 0.667], [3])
    telkeuze.toepassen(p)
    wb = load_workbook(export.export_excel(p, tmp_path / "t.xlsx"))
    assert "alleen strook 1, 2 van 3" in wb["Samenvatting"]["B6"].value and "niet meegeteld: 1" in wb["Samenvatting"]["B6"].value
    rijen = [r[:3] for r in wb["Per strook"].iter_rows(min_row=2, values_only=True)]
    assert [(r[0], r[1]) for r in rijen] == [("A", 1), ("A", 2), ("A", 3)] and rijen[2][2] == "telt niet mee"
    with open(export.export_csv(p, tmp_path / "t.csv"), encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    assert sorted((r["strook"], r["telt_mee"], r["buiten_telkeuze"]) for r in rows) == [
        ("1", "ja", ""), ("2", "ja", ""), ("3", "nee", telkeuze.STROOK)]
