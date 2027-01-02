import sys
import time

import pytest
import numpy as np

from verkeerstelling import categories as cat
from verkeerstelling.counting import Counter, CountLine, Event
from verkeerstelling.project import parse_start_from_filename
from verkeerstelling.tracker import Tracker


def test_line_crossing_direction_and_bounds():
    line = CountLine("A", (0, 10), (10, 10))
    assert line.crossed((5, 5), (5, 15)) == -line.crossed((5, 15), (5, 5)) != 0
    assert line.crossed((5, 5), (5, 8)) == 0          # blijft aan één kant
    assert line.crossed((20, 5), (20, 15)) == 0       # passeert naast het lijnstuk


def test_filename_start():
    dt = parse_start_from_filename("27-1109175557-148.m4v", 2021)
    assert (dt.month, dt.day, dt.hour, dt.minute, dt.second) == (11, 9, 17, 55, 57)
    assert parse_start_from_filename("6mm_aquaduct_test.mp4") is None


def _drive(lines, junction, path, cls=cat.COCO_CAR):
    tracker, counter, events = Tracker(), Counter(lines, junction=junction), []
    for f, (x, y) in enumerate(path):
        box = np.array([[x - 20, y - 30, x + 20, y]], np.float32)
        tracks, done = tracker.update(f, box, np.array([0.9]), np.array([cls]))
        for t in tracks:
            counter.observe(t, f)
    for t in tracker.flush():
        events.extend(counter.finish(t, 25.0))
    events.extend(counter.settle(len(path), 25.0, final=True))
    return events


def test_one_vehicle_counted_once_per_line():
    lines = [CountLine("A", (0, 100), (200, 100))]
    ev = _drive(lines, False, [(100, 40 + 8 * i) for i in range(20)])
    assert len(ev) == 1 and ev[0].category == cat.PERSONENAUTO and not ev[0].doubt


def test_junction_stream_and_doubt_for_motorcycle():
    lines = [CountLine("A", (0, 100), (200, 100)), CountLine("B", (0, 200), (200, 200))]
    ev = _drive(lines, True, [(100, 40 + 8 * i) for i in range(30)], cat.COCO_MOTORCYCLE)
    assert len(ev) == 1 and ev[0].stream == "A → B"
    assert ev[0].category == cat.MOTOR and ev[0].doubt


def test_partial_detection_of_same_vehicle_counted_once():
    """Een vrachtwagen waarvan ook de cabine los wordt gevolgd, telt één keer."""
    lines = [CountLine("A", (0, 100), (400, 100))]
    tracker, counter, events = Tracker(), Counter(lines), []
    for f in range(25):
        y = 40 + 6 * f
        boxes = np.array([[100, y - 120, 220, y], [130, y - 60, 200, y - 2]], np.float32)   # geheel + deel
        tracks, done = tracker.update(f, boxes, np.array([0.9, 0.8]), np.array([cat.COCO_TRUCK, cat.COCO_CAR]))
        for t in tracks:
            counter.observe(t, f)
    for t in tracker.flush():
        events.extend(counter.finish(t, 25.0))
    events = [e for e in events if e.id not in counter.dropped]
    assert len(events) == 1 and cat.COCO_TRUCK in {int(k) for k in events[0].votes}


def test_two_vehicles_side_by_side_both_counted():
    lines = [CountLine("A", (0, 100), (400, 100))]
    tracker, counter, events = Tracker(), Counter(lines), []
    for f in range(25):
        y = 40 + 6 * f
        boxes = np.array([[100, y - 40, 160, y], [170, y - 40, 230, y]], np.float32)
        tracks, _ = tracker.update(f, boxes, np.array([0.9, 0.9]), np.array([cat.COCO_CAR, cat.COCO_CAR]))
        for t in tracks:
            counter.observe(t, f)
    for t in tracker.flush():
        events.extend(counter.finish(t, 25.0))
    assert len([e for e in events if e.id not in counter.dropped]) == 2


def test_track_that_returns_over_the_same_line_counts_twice():
    """Keert een voertuig om (of springt het spoor over op een tegenligger), dan zijn het twee passages."""
    lines = [CountLine("A", (0, 100), (200, 100))]
    path = [(100, 40 + 8 * i) for i in range(20)] + [(100, 192 - 8 * i) for i in range(20)]
    ev = _drive(lines, False, path)
    assert sorted(e.stream for e in ev) == ["A (heen)", "A (terug)"]


def test_jitter_on_the_line_counts_once():
    lines = [CountLine("A", (0, 100), (200, 100))]
    path = [(100, 60 + 8 * i) for i in range(5)] + [(100, 98 + 5 * (i % 2)) for i in range(20)]
    assert len(_drive(lines, False, path)) == 1


def test_vehicle_just_beside_line_end_is_reported_but_not_counted():
    lines = [CountLine("A", (0, 100), (200, 100))]
    # Het voetpunt gaat 10 beeldpunten voorbij het lijneinde (kader is 40 breed): voorstel, telt niet mee.
    ev = _drive(lines, False, [(210, y) for y in range(40, 170, 8)])
    assert len(ev) == 1 and not ev[0].counted and ev[0].doubt
    # Ruim naast de lijn: helemaal niets.
    assert _drive(lines, False, [(260, y) for y in range(40, 170, 8)]) == []
    # Op de lijn: gewoon geteld.
    ev = _drive(lines, False, [(150, y) for y in range(40, 170, 8)])
    assert len(ev) == 1 and ev[0].counted


def test_beside_one_line_but_over_another_counts_only_the_other():
    lines = [CountLine("L", (0, 100), (200, 100)), CountLine("R", (205, 100), (400, 100))]
    ev = _drive(lines, False, [(212, y) for y in range(40, 170, 8)])
    assert [(e.stream.split(" ")[0], e.counted) for e in ev] == [("R", True)]


def _drive_with_glare(dark):
    """Een auto in het donker: het model ziet de auto en, een stukje ervoor, kort de lichtvlek van de koplampen."""
    lines = [CountLine("A", (0, 100), (200, 100))]
    # Zonder het samenvoegmodel van overdag: hier gaat het om de regel voor het donker.
    tracker, counter, events = Tracker(), Counter(lines, pair_model=None), []
    counter.dark = dark
    for f in range(24):
        y = 30 + 6 * f
        boxes = [[70, y - 50, 130, y]]
        if 4 <= f <= 14:
            boxes.append([75, y - 30, 125, y + 15])
        tracks, done = tracker.update(f, np.array(boxes, np.float32), np.full(len(boxes), 0.9), np.full(len(boxes), cat.COCO_CAR))
        for t in tracks:
            counter.observe(t, f)
        for t in done:
            events.extend(counter.finish(t, 25.0))
    for t in tracker.flush():
        events.extend(counter.finish(t, 25.0))
    return [e for e in events if e.id not in counter.dropped and e.counted]


def test_headlight_glare_in_the_dark_is_not_counted_as_second_vehicle():
    assert len(_drive_with_glare(dark=False)) == 2      # de regel voor het donker geldt overdag niet
    assert len(_drive_with_glare(dark=True)) == 1


def test_nachtbeeld_gebruikt_minstens_yolox_m(tmp_path):
    import cv2
    import numpy as np
    from verkeerstelling import pipeline
    from verkeerstelling.project import Project

    def video(name, level):
        path = str(tmp_path / name)
        w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
        for _ in range(30):
            w.write(np.full((48, 64, 3), level, np.uint8))
        w.release()
        return path

    nacht, dag = Project(video=video("nacht.avi", 10)), Project(video=video("dag.avi", 120))
    assert pipeline.model_for(nacht) == "yolox_m"
    assert pipeline.model_for(dag) == "yolox_s"
    nacht.settings.model = "yolox_x"
    assert pipeline.model_for(nacht) == "yolox_x"     # een zwaarder gekozen model blijft staan


def _two_boxes(second, dark=False, frames=40):
    """Een voertuig rijdt naar beneden over lijn A; `second(f, y)` geeft per beeld een tweede kader of None."""
    lines = [CountLine("A", (0, 200), (400, 200))]
    tracker, counter, events = Tracker(), Counter(lines), []
    counter.dark = dark
    for f in range(frames):
        y = 40 + 8 * f
        boxes = [[150, y - 60, 230, y]]
        extra = second(f, y)
        if extra is not None:
            boxes.append(extra)
        tracks, done = tracker.update(f, np.array(boxes, np.float32), np.full(len(boxes), 0.9), np.full(len(boxes), cat.COCO_CAR))
        for t in tracks:
            counter.observe(t, f)
        for t in done:
            events.extend(counter.finish(t, 25.0))
    for t in tracker.flush():
        events.extend(counter.finish(t, 25.0))
    return [e for e in events if e.id not in counter.dropped and e.counted]


def test_samenvoegmodel_laat_twee_volgende_autos_staan():
    """Twee auto's met ruimte ertussen in dezelfde strook: het model mag ze nooit samenvoegen."""
    from verkeerstelling import zelfde
    assert zelfde.load_default() is not None        # het model hoort bij de app
    follower = lambda f, y: [150, y - 60 - 150, 230, y - 150] if y - 150 > 60 else None
    assert len(_two_boxes(follower)) == 2


def test_samenvoegmodel_kenmerken_en_kans():
    from verkeerstelling import zelfde
    ha = {f: [100, 100 + 10 * f, 180, 160 + 10 * f] for f in range(10)}
    hb = {f: [100, 30 + 10 * f, 180, 100 + 10 * f] for f in range(10)}          # sluit direct aan achter a
    far = {f: [100, -400 + 10 * f, 180, -340 + 10 * f] for f in range(10)}      # ver erachter
    args = ([100, 140, 180, 200], [100, 130, 180, 200], 4, 11, {"7": 3.0}, {"7": 3.0}, (0, 200), (400, 200), 25.0)
    feats = zelfde.pair_features(ha, hb, *args)
    assert feats is not None and set(feats) == set(zelfde.FEATURES)
    assert 0.0 <= zelfde.load_default().probability(feats) <= 1.0
    assert zelfde.pair_features(ha, far, *args) is None                          # raken elkaar nooit
    assert zelfde.pair_features(ha, hb, *args[:2], 4, 4 + 3 * 25, *args[4:]) is None   # te lang na elkaar


def test_koplampgloed_voor_de_auto_wordt_in_het_donker_niet_apart_geteld():
    """De gloed ligt vlak vóór de auto (kaders raken elkaar) en kruist de lijn een fractie eerder."""
    glare = lambda f, y: [155, y, 225, y + 45] if 6 <= f <= 22 else None
    assert len(_two_boxes(glare, dark=True)) == 1


def test_auto_stride_dag_elk_beeld_nacht_tien_per_seconde():
    from verkeerstelling.pipeline import auto_stride
    assert [auto_stride(f) for f in (10, 25, 30, 50, 60)] == [1, 1, 1, 2, 2]
    assert [auto_stride(f, True) for f in (10, 25, 30, 50)] == [1, 2, 3, 5]


def _junction_run(paths, lines, fps=25.0, gap_frames=()):
    """Rijdt meerdere voertuigen (elk een lijst (beeld, x, y)) over een kruispunt; in `gap_frames` is niets te zien."""
    tracker, counter, events = Tracker(max_missed=8), Counter(lines, junction=True), []
    last = max(p[-1][0] for p in paths)
    for f in range(last + 1):
        boxes = [[x - 20, y - 30, x + 20, y] for p in paths for (pf, x, y) in p if pf == f and f not in gap_frames]
        b = np.array(boxes, np.float32).reshape(-1, 4)
        tracks, done = tracker.update(f, b, np.full(len(b), 0.9), np.full(len(b), cat.COCO_CAR))
        for t in tracks:
            counter.observe(t, f)
        for t in done:
            events.extend(counter.finish(t, fps))
    for t in tracker.flush():
        events.extend(counter.finish(t, fps))
    events.extend(counter.settle(last + 1, fps, final=True))
    return [e for e in events if e.id not in counter.dropped and e.counted]


CROSS = [CountLine("Noord", (100, 100), (300, 100)), CountLine("Zuid", (100, 500), (300, 500)),
         CountLine("West", (50, 200), (50, 400)), CountLine("Oost", (350, 200), (350, 400))]


def test_turning_movement_survives_broken_track():
    """Een voertuig dat midden op het kruispunt een seconde uit beeld is, telt één keer met de juiste beweging."""
    path = [(f, 200, 40 + 6 * f) for f in range(45)] + [(45 + f, 200 + 6 * f, 310) for f in range(35)]   # Noord -> Oost
    ev = _junction_run([path], CROSS, gap_frames=set(range(38, 60)))
    assert [e.stream for e in ev] == ["Noord → Oost"]


def test_direction_decides_origin_and_destination():
    """Herkomst is de arm waar het voertuig het kruispunt op reed, ook als het spoor daarna nog een lijn raakt."""
    path = [(f, 20 + 6 * f, 300) for f in range(65)]            # West -> Oost
    ev = _junction_run([path], CROSS)
    assert [e.stream for e in ev] == ["West → Oost"]


def test_round_trip_over_the_same_arm_counts_once():
    """Een voertuig dat rond het eiland rijdt en over dezelfde arm vertrekt, is één beweging West → West."""
    path = [(f, 10 + 6 * f, 340) for f in range(50)] + [(50 + f, 304, 340 - 6 * f) for f in range(1, 14)]
    path += [(63 + f, 304 - 6 * f, 262) for f in range(1, 50)]
    ev = _junction_run([path], CROSS)
    assert [e.stream for e in ev] == ["West → West"]
    assert any("gekeerd" in r for r in ev[0].reasons)


def test_export_has_turning_sheets(tmp_path):
    from openpyxl import load_workbook
    from verkeerstelling.counting import Event
    from verkeerstelling.export import export_excel
    from verkeerstelling.project import Project
    p = Project(video=str(tmp_path / "v.mp4"), lines=CROSS)
    for i, s in enumerate(["Noord → Oost", "Noord → Oost", "West → Zuid"], 1):
        p.events.append(Event(i, i, i * 10, i * 1.0, s, cat.LICHT, cat.LICHT, 0.9, False))
    wb = load_workbook(export_excel(p, tmp_path / "t.xlsx"))
    ws = wb["Afslagbewegingen"]
    head = [c.value for c in ws[2]]
    row = next(r for r in ws.iter_rows(min_row=3, values_only=True) if r[0] == "Noord")
    assert row[head.index("Oost")] == 2 and "Afslag per interval" in wb.sheetnames


def _slit(rows=200, frames=300):
    return np.full((rows, frames), 10, np.uint8)


def test_lichtkern_scherpe_lamp_telt_gloed_niet():
    from verkeerstelling import nachtlicht as nl
    S = _slit()
    S[60:120, 100:104] = 255                      # lamp: van het ene op het andere beeld verzadigd
    for k in range(40):                           # gloed: loopt in 40 beelden geleidelijk op en weer af
        S[60:120, 200 + k] = 10 + int(245 * (1 - abs(k - 20) / 20))
    cores = nl.find_cores(S, 30.0)
    assert len(cores) == 1 and cores[0][0] == 100


def test_lichtkern_liggende_band_is_geen_passage():
    from verkeerstelling import nachtlicht as nl
    S = _slit()
    S[5:9, 50:120] = 255                          # bord dat ruim twee seconden oplicht
    assert nl.find_cores(S, 30.0) == []


def test_lichtteller_blokken_tellen_elke_passage_een_keer():
    from verkeerstelling import nachtlicht as nl
    line = CountLine("A", (0, 100), (199, 100))
    lc = nl.LightCounter([line], 30.0, (200, 200))
    lc.CHUNK_S, lc.EDGE_S = 4.0, 1.0
    at = set(range(50, 900, 47))                  # ook passages precies op de grens van twee blokken
    for i in range(900):
        f = np.full((200, 200, 3), 10, np.uint8)
        if i in at or i - 1 in at:
            f[100, 40:90] = 255
        lc.observe(i, f)
    assert len(lc.finish()) == len(at)


def test_lichtpassage_naast_telling_van_model_valt_weg():
    from verkeerstelling import nachtlicht as nl
    line = CountLine("A", (0, 100), (200, 100))
    seen = nl.Passage(0, 100, 98, 102, 0.2, 0.4, 50)
    alone = nl.Passage(0, 400, 398, 402, 0.2, 0.4, 50)
    ev = Event(id=1, track_id=1, frame=110, time_s=3.7, stream="A (heen)", category_auto="Licht", category="Licht",
               confidence=0.9, doubt=False, box=[30, 60, 90, 110])
    assert nl.unmatched([seen, alone], [ev], [line], 30.0) == [alone]


def test_nachtlicht_belijning_die_oplicht_telt_niet():
    """Vlak voor de lampen licht de belijning op in de lichtbundel: vager, kleiner, en geen eigen passage."""
    from verkeerstelling import nachtlicht as nl
    S = np.zeros((200, 300), np.float32)
    for k, v in enumerate((120, 240, 240, 240, 120)):   # belijning: loopt in stappen op en af
        S[80:95, 96 + k] = v
    S[120:170, 110:113] = 255                             # de lampen zelf, 8 beelden later
    cores = nl.find_cores(S, 30.0)
    assert len(cores) == 1 and cores[0][0] == 110
    S2 = S.copy()
    S2[120:170, 110:113] = 0               # zonder lampen erna blijft de vlek een passage
    assert len(nl.find_cores(S2, 30.0)) == 1


def test_nachtlicht_zwakke_lamp_telt_als_hij_meebeweegt():
    """Een zwakke lamp telt alleen mee als hij ook op de evenwijdige lijnen naast de tellijn langskomt."""
    from verkeerstelling import nachtlicht as nl
    from verkeerstelling.counting import CountLine
    lc = nl.LightCounter([CountLine("A", (100, 50), (100, 250))], 30.0, (300, 400))
    assert lc._side_pts[0]                                  # de evenwijdige lijnen passen in het beeld
    cars = [(40 + 60 * i, 255) for i in range(8)] + [(600, 130)]     # (beeld waarop de lamp de lijn raakt, helderheid)
    for idx in range(700):
        frame = np.zeros((300, 400), np.uint8)
        for t0, val in cars:
            x = 100 + (idx - t0) * 20                       # rijdt 20 beeldpunten per beeld naar rechts
            if 0 <= x < 392:
                frame[140:160, x:x + 8] = val
        if idx == 650:
            frame[140:160, 96:104] = 130                    # zwakke flits alleen op de tellijn: geen voertuig
        lc.observe(idx, frame)
    P = lc.finish()
    assert len(P) == 9
    assert [p.weak for p in P] == [False] * 8 + [True] and abs(P[-1].frame - 600) <= 2


def test_model_wisselt_mee_met_dag_en_nacht_binnen_een_video(tmp_path, monkeypatch):
    """Een opname die licht begint en donker eindigt: het donkere deel draait op het nachtmodel, ook als dat
    deel te kort is om de hele opname als nachtopname te zien."""
    import cv2
    from verkeerstelling import pipeline
    from verkeerstelling.detector import Detections
    from verkeerstelling.project import Project

    path = str(tmp_path / "dagnacht.avi")
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for f in range(1100):
        w.write(np.full((48, 64, 3), 120 if f < 1000 else 10, np.uint8))     # 100 s dag, 10 s nacht
    w.release()

    class Fake:
        def __init__(self):
            self.frames = []

        def detect(self, frame):
            self.frames.append(int(frame.mean()))
            return Detections(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, int))

    p = Project(video=path, lines=[CountLine("A", (0, 24), (64, 24))])
    assert pipeline.model_for(p) == "yolox_s"                    # minder dan 20% donker
    seen = []
    det = {"yolox_s": Fake(), "yolox_m": Fake()}
    # De proef vooraf op lastig beeld (beide modellen op een aantal beelden) staat hier los van: zie test_lastig_beeld.
    monkeypatch.setattr(pipeline, "hard_share", lambda *a, **k: (0, 0))
    pipeline.run(p, on_progress=lambda pr: seen.append((pr.dark, pr.model)), detectors=det)
    assert det["yolox_s"].frames and max(det["yolox_m"].frames) < 45 < min(det["yolox_s"].frames)
    assert len(det["yolox_m"].frames) >= 15                      # het nachtdeel is echt met het nachtmodel bekeken
    assert (False, "yolox_s") in seen and (True, "yolox_m") in seen

    vast = Fake()                                                # een opgegeven model ligt vast
    pipeline.run(p, detector=vast)
    assert len(vast.frames) > 1000


def test_schemering_klappert_niet():
    from verkeerstelling import pipeline
    grey = lambda v: np.full((48, 64, 3), v, np.uint8)
    assert not pipeline.is_dark(grey(50)) and pipeline.is_dark(grey(50), was_dark=True)
    assert pipeline.is_dark(grey(40)) and not pipeline.is_dark(grey(60), was_dark=True)


def _raw_project(tmp_path):
    from verkeerstelling.counting import Event
    from verkeerstelling.project import Project
    p = Project(video=str(tmp_path / "cam1.mp4"), start="2026-11-25T16:58:00", processed=True)
    p.events = [
        Event(1, 7, 30, 1.0, "A (heen)", cat.PERSONENAUTO, cat.PERSONENAUTO, 0.93, False, box=[1.0, 2.0, 30.5, 40.0],
              kmh=48.25, kmh_marge=2.5, model="yolox_s", frame_start=10, frame_end=60, snapshot="snapshots/a.jpg"),
        Event(2, -1, 3700, 123.4, "A (terug)", cat.LICHT, cat.LICHT, 0.5, True, reasons=["alleen lampen gezien (nacht), categorie niet te bepalen"],
              dark=True, model="yolox_m"),
        Event(3, 9, 4000, 133.0, "Noord → Oost", cat.VRACHT, cat.OPLEGGER, 0.6, True, reasons=["soort vrachtwagen onzeker", "x"],
              status="verwijderd"),
    ]
    return p


def test_ruwe_data_een_rij_per_passage(tmp_path):
    import csv
    from datetime import datetime
    from openpyxl import load_workbook
    from verkeerstelling import export
    p = _raw_project(tmp_path)
    ws = load_workbook(export.export_excel(p, tmp_path / "t.xlsx"))["Ruwe data"]
    rows = list(ws.iter_rows(values_only=True))
    assert list(rows[0]) == export.RAW_COLUMNS and len(set(rows[0])) == len(rows[0]) and len(rows) == 4
    assert ws.tables["RuweData"].ref == f"A1:{ws.cell(row=4, column=len(rows[0])).coordinate}"
    r = [dict(zip(rows[0], x)) for x in rows[1:]]
    assert r[0]["tijdstip"] == datetime(2026, 11, 25, 16, 58, 1) and r[0]["uur"] == 16 and r[0]["weekdag"] == "woensdag"
    assert (r[0]["tellijn"], r[0]["richting"], r[0]["snelheid_kmh"], r[0]["dag_nacht"]) == ("A", "heen", 48.25, "dag")
    assert (r[0]["driedeling"], r[0]["rdw"], r[0]["beeldnummer"], r[0]["track_id"]) == ("Licht", "M1", 30, 7)
    assert (r[1]["dag_nacht"], r[1]["gezien_door"], r[1]["model"], r[1]["richting"]) == ("nacht", "lampen", "yolox_m", "terug")
    assert (r[2]["herkomst"], r[2]["bestemming"], r[2]["telt_mee"], r[2]["driedeling"]) == ("Noord", "Oost", "nee", "Zwaar")
    assert r[2]["ndw_lengteklasse"] == "Gelede vrachtauto (>12,20 m)" and r[2]["reden"] == "soort vrachtwagen onzeker; x"

    assert r[0]["ndw_lengteklasse"] == "Personen-/bestelauto (2,40-5,60 m)"
    assert (r[0]["ndw_3_lengteklassen"], r[0]["ndw_bepaald_op"]) == ("Licht (<5,6 m)", "voertuigsoort")
    assert r[2]["ndw_3_lengteklassen"] == "Zwaar (>12,2 m)"

    with open(export.export_csv(p, tmp_path / "t.csv"), encoding="utf-8-sig", newline="") as f:
        c = list(csv.reader(f, delimiter=";"))
    assert c[0] == export.RAW_COLUMNS and len(c) == 4
    first = dict(zip(c[0], c[1]))
    assert first["tijdstip"] == "25-11-2026 16:58:01" and first["snelheid_kmh"] == "48,25" and first["kader_x2"] == "30,5"


def test_ndw_per_interval(tmp_path):
    """Aantallen zoals een NDW-lus ze geeft: vijf en drie klassen, langzaam verkeer en verwijderde tellingen erbuiten."""
    from openpyxl import load_workbook
    from verkeerstelling import export
    p = _raw_project(tmp_path)
    soorten = [cat.MOTOR, cat.PERSONENAUTO, cat.BESTEL, cat.VRACHT, cat.BUS, cat.OPLEGGER, cat.LZV, cat.FIETS]
    p.events = [Event(i, i, 30, 130.0, "A (heen)", k, k, 0.9, False) for i, k in enumerate(soorten, 1)]
    p.events += [Event(20, 20, 30, 1.0, "A (terug)", cat.BUS, cat.BUS, 0.9, False),
                 Event(21, 21, 30, 1.0, "A (terug)", cat.BUS, cat.BUS, 0.9, False, status="verwijderd")]
    wb = load_workbook(export.export_excel(p, tmp_path / "t.xlsx"))
    rows = list(wb["NDW per interval"].iter_rows(min_row=2, values_only=True))
    assert [r[:2] for r in rows] == [("25-11-2026 16:45", "A (terug)"), ("25-11-2026 17:00", "A (heen)")]
    assert rows[0][3:8] == (0, 0, 0, 1, 0) and rows[1][3:8] == (1, 2, 1, 1, 2) and rows[1][11] == 1
    assert rows[1][2] == "=SUM(D3:H3)" and rows[1][8:11] == ("=D3+E3", "=F3+G3", "=H3")
    kop, eerste = list(wb["Tellingen"].iter_rows(values_only=True))[:2]
    t = dict(zip(kop, eerste))
    assert t["NDW 5 lengteklassen"].startswith("Motor/scooter") and t["NDW 3 lengteklassen"].startswith("Licht") and t["RDW-categorie"] == "L3e, L4e"


def test_ruwe_data_alle_videos_in_een_bestand(tmp_path):
    from openpyxl import load_workbook
    from verkeerstelling import export
    from verkeerstelling.project import Project
    a, b = _raw_project(tmp_path), _raw_project(tmp_path)
    b.video = str(tmp_path / "cam2.mp4")
    niet = Project(video=str(tmp_path / "cam3.mp4"))             # nog niet verwerkt: doet niet mee
    ws = load_workbook(export.export_raw_all([a, b, niet], tmp_path / "alles.xlsx"))["Ruwe data"]
    video = [r[export.RAW_COLUMNS.index("video")] for r in ws.iter_rows(min_row=2, values_only=True)]
    assert video == ["cam1.mp4"] * 3 + ["cam2.mp4"] * 3
    text = export.export_raw_all([a, b], tmp_path / "alles.csv").read_text(encoding="utf-8-sig")
    assert text.count("\n") == 7


def test_beeldlaag_gaat_voor_op_klassenlaag():
    """Geeft het beeldmodel zelf kansen per klasse (bijgetrainde beeldlaag), dan bepalen die de klasse."""
    import numpy as np
    from verkeerstelling import categories as cat
    from verkeerstelling.classifier import Classifier, K
    clf = Classifier.__new__(Classifier)
    clf.examples, clf.example_cat = np.zeros((0, 512), np.float32), np.zeros(0, int)
    W = np.zeros((512, K), np.float32)
    b = np.zeros(K, np.float32)
    b[cat.FINE.index(cat.PERSONENAUTO)] = 5.0          # de klassenlaag zegt altijd personenauto
    clf.head = (W, b)
    emb = np.zeros((2, 512), np.float32)
    fine = np.full((2, K), 0.01, np.float32)
    fine[0, cat.FINE.index(cat.BESTEL)] = 0.9
    fine[1, cat.FINE.index(cat.VRACHT)] = 0.9
    votes = [{str(cat.COCO_CAR): 1.0}, {str(cat.COCO_TRUCK): 1.0}]
    assert clf.classify(emb, votes)[0] == [cat.PERSONENAUTO, cat.PERSONENAUTO]
    names, p = clf.classify(emb, votes, fine=fine)
    assert names == [cat.BESTEL, cat.VRACHT]
    assert np.allclose(p.sum(1), 1.0, atol=1e-4)


def test_stemmen_over_meerdere_uitsnedes(tmp_path):
    """De klasse volgt uit het gemiddelde over de uitsnedes van één voertuig, niet alleen uit de scherpste."""
    import cv2
    from verkeerstelling import pipeline
    from verkeerstelling.classifier import Classifier, K
    from verkeerstelling.project import Project
    p = Project(video=str(tmp_path / "v.mp4"))
    (p.folder / "crops").mkdir(parents=True)
    # De scherpste uitsnede (donker) lijkt een oplegger, de twee andere (licht) tonen een ongelede vrachtwagen.
    for name, grey in (("a", 20), ("a_x1", 200), ("a_x2", 200), ("b", 20)):
        cv2.imwrite(str(p.folder / "crops" / f"{name}.jpg"), np.full((40, 80, 3), grey, np.uint8))

    def ev(i, crop, extra):
        return Event(id=i, track_id=i, frame=1, time_s=0.0, stream="A", category_auto="", category="", confidence=0.0,
                     doubt=False, crop=crop, crops_extra=extra, votes={str(cat.COCO_TRUCK): 1.0})
    p.events = [ev(1, "crops/a.jpg", ["crops/a_x1.jpg", "crops/a_x2.jpg", "crops/weg.jpg"]), ev(2, "crops/b.jpg", [])]

    clf = Classifier.__new__(Classifier)
    clf.examples, clf.example_cat, clf.head = np.zeros((0, 512), np.float32), np.zeros(0, int), None

    def embed(crops, with_classes=False, groot=True):
        fine = np.full((len(crops), K), 0.01, np.float32)
        for i, c in enumerate(crops):
            fine[i, cat.FINE.index(cat.OPLEGGER if c.mean() < 100 else cat.VRACHT)] = 0.8
        return np.zeros((len(crops), 512), np.float32), fine
    clf.embed = embed
    pipeline.categorize(p, clf)
    assert [e.category for e in p.events] == [cat.VRACHT, cat.OPLEGGER]
    assert np.load(p.folder / "embeddings.npy").shape == (2, 512)      # één vector per telling, zoals voorheen


def test_groot_beeldmodel_beslist_mee():
    """Het grote beeldmodel en de beeldlaag beslissen samen; zonder het grote model blijft de beeldlaag gelden."""
    from verkeerstelling.classifier import Classifier, K
    v, o = cat.FINE.index(cat.VRACHT), cat.FINE.index(cat.OPLEGGER)

    class Sessie:
        def __init__(self, kansen, met_vector):
            self.kansen, self.met_vector = kansen, met_vector

        def run(self, _, feed):
            n = len(feed["image"])
            k = np.tile(np.asarray(self.kansen, np.float32), (n, 1))
            return [np.zeros((n, 512), np.float32), k] if self.met_vector else [k]

    klein = np.full(K, 0.01, np.float32); klein[v], klein[o] = 0.45, 0.40      # beeldlaag: net vrachtwagen
    groot = np.full(K, 0.001, np.float32); groot[v], groot[o] = 0.10, 0.88     # groot model: duidelijk oplegger
    clf = Classifier.__new__(Classifier)
    clf.session, clf.has_fine = Sessie(klein, True), True
    clf.groot, clf.groot_provider = Sessie(groot, False), "CPUExecutionProvider"
    crops = [np.zeros((40, 80, 3), np.uint8)] * 6
    emb, kansen = clf.embed(crops, with_classes=True)
    assert emb.shape == (6, 512) and kansen.shape == (6, K)
    assert np.allclose(kansen.sum(1), 1.0, atol=1e-5) and (kansen.argmax(1) == o).all()
    _, zonder = clf.embed(crops, with_classes=True, groot=False)
    assert (zonder.argmax(1) == v).all()
    assert not clf.groot_snel                                   # op de processor: niet voor de extra uitsnedes
    clf.groot = None
    assert (clf.embed(crops, with_classes=True)[1].argmax(1) == v).all()


def test_framereader_geeft_dezelfde_beelden_in_volgorde():
    """Vooruit lezen in een eigen draad mag niets veranderen aan welke beelden de verwerking krijgt."""
    from verkeerstelling.pipeline import FrameReader

    class Cap:
        def __init__(self):
            self.i, self.released = 0, False

        def read(self):
            self.i += 1
            return (True, self.i) if self.i <= 40 else (False, None)

        def release(self):
            self.released = True

    cap = Cap()
    reader = FrameReader(cap, ahead=3)
    got = []
    for k in range(40):
        if k % 3 == 1:
            assert reader.grab()
        else:
            ok, frame = reader.read()
            assert ok
            got.append(frame)
    assert got == [k + 1 for k in range(40) if k % 3 != 1]
    assert reader.read()[0] is False
    reader.release()
    reader.release()        # twee keer loslaten mag
    assert cap.released

    # Halverwege stoppen: de leesdraad mag niet blijven hangen op een volle wachtrij.
    cap = Cap()
    reader = FrameReader(cap, ahead=2)
    reader.read()
    reader.release()
    assert not reader.thread.is_alive() and cap.released


def test_rekendraad_geeft_dezelfde_stappen_in_volgorde():
    """Het model rekent in een eigen draad vooruit; de hoofddraad moet elk beeld in volgorde krijgen, met het
    klaargezette beeld overdag en met de overgeslagen beelden in het donker."""
    from types import SimpleNamespace
    from verkeerstelling.detector import letterbox
    from verkeerstelling.pipeline import Analyser, FrameReader, auto_stride

    class Cap:
        def __init__(self, level):
            self.i, self.level = 0, level

        def read(self):
            self.i += 1
            return (True, np.full((90, 160, 3), self.level, np.uint8)) if self.i <= 30 else (False, None)

        def release(self):
            pass

    class Det:
        def detect(self, frame):
            return int(frame[0, 0, 0])

    def run(level):
        s = SimpleNamespace(model="yolox_s", junction=False, frame_stride=0, line_zoom=False)
        reader = FrameReader(Cap(level), prepare=letterbox)
        a = Analyser(reader, 25, 1, 30.0, s, [], Det(), None, "yolox_s")
        items = []
        while not items or items[-1][0] not in ("einde", "fout"):
            items.append(a.get())
        a.release(), reader.release()
        return items

    day = run(200)
    assert [i[1] for i in day[:-1]] == list(range(25)) and day[-1] == ("einde", 25)
    assert all(i[0] == "beeld" and i[3] == 200 and i[4] is False for i in day[:-1])
    night = run(10)
    step = auto_stride(30.0, True)
    assert step > 1 and [i[1] for i in night[:-1]] == list(range(25))
    assert [i[0] for i in night[:-1]] == ["beeld" if k % step == 0 else "donker" for k in range(25)]
    assert night[0][4] is True and night[0][6] == step


def test_fout_in_rekendraad_komt_bij_de_hoofddraad():
    from types import SimpleNamespace
    from verkeerstelling.pipeline import Analyser, FrameReader

    class Cap:
        def read(self):
            return True, np.zeros((90, 160, 3), np.uint8)

        def release(self):
            pass

    class Det:
        def detect(self, frame):
            raise RuntimeError("stuk")

    s = SimpleNamespace(model="yolox_s", junction=False, frame_stride=1, line_zoom=False)
    reader = FrameReader(Cap())
    a = Analyser(reader, 10, 1, 30.0, s, [], Det(), None, "yolox_s")
    kind, exc = a.get()
    a.release(), reader.release()
    assert kind == "fout" and isinstance(exc, RuntimeError)


def test_static_box_is_learned_and_cut_out_of_a_track():
    """Een zwak kader dat minutenlang op dezelfde plek terugkomt (middeneiland) is geen voertuig: een spoor dat
    erop blijft hangen wordt daar geknipt. Een voertuig dat er alleen langs rijdt, wordt niet geraakt."""
    from types import SimpleNamespace
    from verkeerstelling.kruispunt import Clutter, Junction
    fps = 25.0
    island = [400.0, 200.0, 600.0, 280.0]
    cl = Clutter()
    for f in range(0, 2000):
        boxes, scores = [], []
        if f % 3:                                   # flikkert, lage score
            boxes.append(island); scores.append(0.12)
        x = 100.0 + (f % 200) * 4.0                 # elke 8 s rijdt er een auto voorbij
        boxes.append([x, 300.0, x + 120.0, 360.0]); scores.append(0.8)
        cl.update(f, fps, np.array(boxes), np.array(scores))
    assert len(cl._static) == 1
    assert cl.on([island])[0] and not cl.on([[300.0, 300.0, 420.0, 360.0]])[0]

    j = Junction([CountLine("W", (50, 100), (50, 500)), CountLine("O", (900, 100), (900, 500))])
    j.clutter, j.fps = cl, fps
    hist = [(f, [100.0 + 8 * f, 210.0, 220.0 + 8 * f, 270.0], 0.8, 2) for f in range(30)]
    hist += [(f, list(island), 0.2, 2) for f in range(30, 80)]              # blijft op het eiland hangen
    hist += [(f, [300.0 + 8 * (f - 80), 210.0, 420.0 + 8 * (f - 80), 270.0], 0.8, 2) for f in range(80, 110)]
    parts = j._off_clutter(SimpleNamespace(id=1, history=hist))
    assert [len(p) for p in parts] == [30, 30]


def test_track_born_on_static_box_loses_that_start():
    """Een spoor dat op het vaste kader begon en daarna met een auto meeging: het eind van het stuk op het eiland
    schuift al mee, maar het begin hoort niet bij die auto."""
    from types import SimpleNamespace
    from verkeerstelling.kruispunt import Clutter, Junction
    island = [400.0, 200.0, 600.0, 280.0]
    j = Junction([CountLine("W", (50, 100), (50, 500)), CountLine("O", (900, 100), (900, 500))])
    j.clutter = Clutter()
    j.clutter._static, j.fps = np.array([island]), 25.0
    hist = [(f, list(island), 0.15, 2) for f in range(60)]
    hist += [(60 + k, [400.0 - 12 * k, 200.0, 600.0 - 12 * k, 280.0], 0.5, 2) for k in range(1, 6)]   # schuift mee
    hist += [(66 + k, [330.0 - 10 * k, 205.0, 470.0 - 10 * k, 275.0], 0.8, 2) for k in range(25)]
    parts = j._off_clutter(SimpleNamespace(id=1, history=hist))
    assert len(parts) == 1 and parts[0][0][0] > 60

    # Midden in een spoor, met hoge score: een rijdende auto die langs een geparkeerde auto schuift blijft heel.
    hist = [(f, [100.0 + 6 * f, 200.0, 300.0 + 6 * f, 280.0], 0.8, 2) for f in range(100)]
    assert len(j._off_clutter(SimpleNamespace(id=2, history=hist))) == 1


def test_reentry_after_hanging_in_the_street_counts_when_it_drives_on():
    """Een kader dat na een vertrek in de straat bleef hangen en later met een binnenkomende auto tot voorbij het
    midden van het kruispunt meerijdt: die binnenkomst is een nieuw voertuig."""
    from verkeerstelling.kruispunt import Junction, Ride
    lines = [CountLine("W", (100, 100), (100, 500)), CountLine("O", (900, 100), (900, 500)),
             CountLine("Z", (300, 700), (700, 700))]
    j = Junction(lines)
    j.fps = 25.0
    box = lambda x, y: [x - 40.0, y - 30.0, x + 40.0, y + 30.0]
    hist = [(f, box(400.0 - 10 * f, 300.0), 0.8, 2) for f in range(40)]                    # rijdt over W weg
    hist += [(f, box(0.0, 300.0), 0.15, 2) for f in range(40, 200)]                        # blijft in de straat hangen
    stay = [(200 + k, box(0.0 + 10 * k, 300.0), 0.8, 2) for k in range(15)]                # schuift alleen terug
    on = [(200 + k, box(0.0 + 10 * k, 300.0), 0.8, 2) for k in range(70)]                  # rijdt door tot voorbij het midden

    def ride_of(h):
        return Ride(ids=[1], history=h)

    assert sum(m.origin == "W" for m in j.movements([ride_of(hist + stay)], now=1000)) == 0
    j = Junction(lines); j.fps = 25.0
    assert sum(m.origin == "W" for m in j.movements([ride_of(hist + on)], now=1000)) == 1


def test_second_box_on_same_vehicle_at_arm_line_is_a_twin():
    """Twee kaders op één voertuig (fietser als persoon én als fiets, auto met een tweede kader) gaan vlak na elkaar
    op dezelfde plek over dezelfde armlijn: de tweede halve rit telt niet. Een volgauto een eind erachter wel."""
    from verkeerstelling.kruispunt import Junction
    lines = [CountLine("W", (100, 100), (100, 500)), CountLine("O", (900, 100), (900, 500)),
             CountLine("Z", (300, 700), (700, 700))]
    j = Junction(lines)
    j.fps = 25.0
    box = lambda x, y, s=1.0: [x - 40.0 * s, y - 30.0 * s, x + 40.0 * s, y + 30.0 * s]
    first = [(f, box(400.0 - 10 * (f - 100), 300.0), 0.8, 2) for f in range(100, 140)]
    second = [(f + 3, box(405.0 - 10 * (f - 100), 305.0, 0.8), 0.5, 2) for f in range(100, 140)]
    follower = [(f + 20, box(400.0 - 10 * (f - 100), 300.0), 0.8, 2) for f in range(100, 140)]
    assert not j._twin(first, (130, "W", 1))
    assert not j._twin(first, (130, "W", 1))            # dezelfde halve rit opnieuw aangeboden is geen tweeling
    assert j._twin(second, (133, "W", 1))
    assert not j._twin(follower, (150, "W", 1))
    assert not j._twin(second, (133, "O", 1))           # andere arm


def test_still_tail_of_a_track_starts_where_the_box_stopped_moving():
    """Een spoor dat op het middeneiland blijft liggen terwijl de auto doorreed: het staartje begint waar het kader
    stilviel, niet aan het eind van het spoor."""
    from verkeerstelling.kruispunt import Junction
    box = lambda x, y: [x - 40.0, y - 30.0, x + 40.0, y + 30.0]
    part = [(f, box(100.0 + 10 * f, 300.0), 0.8, 2) for f in range(30)]
    part += [(f, box(400.0, 300.0), 0.2, 2) for f in range(30, 130)]
    assert 28 <= Junction._still_since(part) <= 30
    assert Junction._still_since(part[:30]) >= 27


def test_box_hopping_onto_an_entering_car_keeps_that_cars_full_ride():
    """Een auto rijdt over O weg; het kader springt op een auto die vlak daarna over O binnenkomt en volgt die tot
    hij over Z wegrijdt. Dat tweede voertuig is een eigen, volledige rit en mag niet verdwijnen."""
    from verkeerstelling.kruispunt import Junction, Ride
    lines = [CountLine("W", (100, 100), (100, 500)), CountLine("O", (900, 100), (900, 500)),
             CountLine("Z", (300, 700), (700, 700))]
    j = Junction(lines)
    j.fps = 25.0
    box = lambda x, y: [x - 40.0, y - 30.0, x + 40.0, y + 30.0]
    hist = [(f, box(60.0 + 15 * f, 300.0), 0.8, 2) for f in range(60)]                     # W op, O af
    n = len(hist)
    hist += [(n + k, box(945.0 - 15 * k, 300.0), 0.8, 2) for k in range(30)]               # springt: over O terug
    x = hist[-1][1][0] + 40.0
    hist += [(n + 30 + k, box(x, 300.0 + 15 * k), 0.8, 2) for k in range(32)]              # en over Z weg
    found = j.movements([Ride(ids=[1], history=hist)], now=1000)
    assert {(m.origin, m.destination) for m in found} == {("W", "O"), ("O", "Z")}
    # De rit na de sprong is gemarkeerd om na te kijken, de eerste niet.
    assert [bool(m.reasons) for m in sorted(found, key=lambda m: m.first[0])] == [False, True]


def test_voorbereiding_meldt_voortgang_en_is_af_te_breken(tmp_path):
    """De voorbereiding per video (klok lezen, proef met twee modellen) kan op een netwerkmap minuten duren:
    ze meldt voortgang, en stoppen in die fase laat het project zoals het was."""
    import cv2
    from verkeerstelling import pipeline
    from verkeerstelling.detector import Detections
    from verkeerstelling.project import Project

    path = str(tmp_path / "prep.avi")
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for f in range(200):
        w.write(np.full((48, 64, 3), 120, np.uint8))
    w.release()

    class Fake:
        def detect(self, frame):
            return Detections(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, int))

    det = {"yolox_s": Fake(), "yolox_m": Fake()}
    p = Project(video=path, lines=[CountLine("A", (0, 24), (64, 24))])
    oud = Event(1, 1, 5, 0.5, "A (heen)", cat.PERSONENAUTO, cat.PERSONENAUTO, 0.9, False)
    p.events = [oud]
    fases = []
    # Stoppen zodra de proef met twee modellen bezig is: er wordt dan niets geteld en niets gewist.
    pipeline.run(p, on_progress=lambda pr: fases.append(pr.phase), should_stop=lambda: "proef" in fases, detectors=det)
    assert "proef" in fases and "tellen" not in fases
    assert p.events == [oud] and not p.processed
    assert not (p.folder / "snapshots").exists()

    fases.clear()
    pipeline.run(p, on_progress=lambda pr: fases.append(pr.phase), detectors=det)
    assert fases[0] in ("klok", "proef") and "proef" in fases and "tellen" in fases and p.processed


def test_voorbereiding_wordt_onthouden_per_videobestand(tmp_path):
    """De uitkomst van de voorbereiding blijft bij het project en geldt alleen voor hetzelfde bestand."""
    from verkeerstelling.pipeline import video_signature
    from verkeerstelling.project import Project

    video = tmp_path / "a.mp4"
    video.write_bytes(b"x" * 100)
    sig = video_signature(str(video))
    p = Project(video=str(video))
    p.voorwerk = {"bestand": sig, "klok": [30.02, "uitleg"], "lastig": [1, 20]}
    p.save()
    assert Project.for_video(str(video)).voorwerk == p.voorwerk
    video.write_bytes(b"x" * 101)
    assert video_signature(str(video)) != sig
    assert video_signature(str(tmp_path / "weg.mp4")) is None


def test_excel_verbergt_lege_soorten_en_koppelt_fotos(tmp_path):
    """Soorten die niet voorkwamen staan verborgen, en de foto's openen ook als het bestand elders wordt opgeslagen."""
    from openpyxl import load_workbook
    from openpyxl.utils import get_column_letter
    from verkeerstelling import export
    from verkeerstelling.project import Project
    p = Project(video=str(tmp_path / "weg 1.mp4"), start="2026-01-05T08:00:00")
    p.events = [Event(1, 1, 5, 0.5, "Lijn A (heen)", "Bestelauto", "Bestelauto", 0.9, False, snapshot="snapshots/a.jpg")]
    export.export_excel(p, tmp_path / "uit.xlsx")
    wb = load_workbook(tmp_path / "uit.xlsx")
    ws = wb["Samenvatting"]
    zichtbaar = [ws.cell(row=7, column=c).value for c in range(1, 21) if not ws.column_dimensions[get_column_letter(c)].hidden]
    assert zichtbaar == ["Stroom", "Totaal", "Bestelauto"]
    doel = wb["Tellingen"]["K2"].hyperlink.target
    assert doel.startswith("file:///") and doel.endswith("weg%201_telling/snapshots/a.jpg")


def test_begintijd_eerst_uit_de_bestandsnaam():
    from datetime import datetime
    from verkeerstelling.project import start_from_filename
    f = start_from_filename
    assert f("RecM0A_20261125_120002_120501_0_531E8300000000_4D82CA2.mp4") == (datetime(2026, 11, 25, 12, 0, 2), True)
    assert f("opname 2026-11-25 12.00.02.mp4") == (datetime(2026, 11, 25, 12, 0, 2), True)
    assert f("1125120024_hb.mp4", 2026) == (datetime(2026, 11, 25, 12, 0, 24), False)      # jaar staat niet in de naam
    assert f("cam_1920x1080_test.mp4") == (None, False)


def test_rijrichting_zeker_bij_een_gewone_passage_vroeg_in_een_lang_spoor():
    """Een voertuig dat van de camera wegrijdt kruist de lijn vroeg en blijft daarna lang in de verte zichtbaar:
    begin en eind van het spoor liggen dan allebei voorbij de lijn, maar de passage zelf is duidelijk."""
    line = CountLine("A", (0, 100), (200, 100))
    path = [(100, 140 - 8 * i) for i in range(8)] + [(100, 70 - 0.2 * i) for i in range(80)]
    events = _drive([line], False, path)
    assert len(events) == 1 and "rijrichting onzeker" not in events[0].reasons
    terug = _drive([line], False, path[::-1])
    assert len(terug) == 1 and "rijrichting onzeker" not in terug[0].reasons
    assert events[0].stream != terug[0].stream


def test_fotokoppeling_in_excel_is_een_volledig_pad(tmp_path):
    import openpyxl
    from verkeerstelling import export
    p = _raw_project(tmp_path)
    for e in p.events:
        e.snapshot = "snapshots/t1.jpg"
    out = export.export_excel(p, tmp_path / "elders" / "t.xlsx") if (tmp_path / "elders").mkdir() is None else None
    wb = openpyxl.load_workbook(out)
    link = wb["Tellingen"].cell(row=2, column=11).hyperlink.target
    assert link.startswith("file:///") and link.endswith("cam1_telling/snapshots/t1.jpg")
    ws = wb["Ruwe data"]
    kol = [c.value for c in ws[1]].index("snapshot") + 1
    assert ws.cell(row=2, column=kol).hyperlink.target == link


def _nep_proces(tmp_path, gedrag: str):
    """Een nagemaakt werkproces: pakt taken uit de rijmap en schrijft voortgang zoals tegelijk.child_rij, zonder modellen."""
    script = tmp_path / "nep.py"
    script.write_text(f'''
import json, sys, time
from pathlib import Path
rij, nummer = Path(sys.argv[1]), sys.argv[2]
gedrag = {gedrag!r}
while True:
    if (rij / "stop").exists():
        sys.exit(0)
    naam = None
    for taak in sorted(rij.glob("*.taak")):
        try:
            with open(taak.with_suffix(".bezig"), "x") as f:
                f.write(nummer)
        except OSError:
            continue
        naam = taak.stem
        break
    if naam is None:
        if (rij / "einde").exists():
            sys.exit(0)
        time.sleep(0.02)
        continue
    video = Path((rij / (naam + ".taak")).read_text(encoding="utf-8")); folder = video.parent / (video.stem + "_telling")
    teller = folder / "pogingen.txt"
    n = int(teller.read_text()) + 1 if teller.exists() else 1
    teller.write_text(str(n))
    (folder / "proces.txt").write_text(nummer)
    if gedrag == "faalt eerst" and video.stem == "b" and n == 1:
        sys.exit(3)
    if gedrag == "faalt altijd" and video.stem == "b":
        print("geen geheugen"); sys.exit(3)
    gestopt = False
    for k in range(1000 if gedrag == "lang" else 3):
        (rij / (naam + ".json")).write_text(json.dumps(dict(frame=k, total=3, fps=1.0, counted=k, phase="tellen", apparaat="nep")))
        if (rij / "stop").exists():
            gestopt = True
            break
        time.sleep(0.05)
    d = json.loads((folder / "telling.json").read_text()); d["processed"] = True; d["gestopt"] = gestopt
    (folder / "telling.json").write_text(json.dumps(d))
    (rij / (naam + ".json")).write_text(json.dumps(dict(klaar=True, gestopt=gestopt, apparaat="nep")))
    (rij / (naam + ".af")).touch()
''', encoding="utf-8")
    return lambda rij, nummer: [sys.executable, str(script), rij, str(nummer)]


def test_twee_videos_tegelijk_in_eigen_processen(tmp_path, monkeypatch):
    """Elk project komt bijgewerkt terug, er lopen er nooit meer dan twee tegelijk en er blijft geen hulpbestand achter."""
    from verkeerstelling import tegelijk
    from verkeerstelling.project import Project

    monkeypatch.setattr(tegelijk, "POLL", 0.02)
    projects = [Project(video=str(tmp_path / f"{n}.mp4")) for n in "abc"]
    running, peak, seen = set(), [0], []

    def start(i, p):
        running.add(i)
        peak[0] = max(peak[0], len(running))

    device = tegelijk.run_many(projects, on_progress=lambda i, pr: seen.append((i, pr.frame)), on_start=start,
                               on_done=lambda i, p: running.discard(i), make_command=_nep_proces(tmp_path, "goed"))
    assert device == "nep" and all(p.processed for p in projects) and peak[0] == 2
    assert {i for i, _ in seen} == {0, 1, 2}
    assert not [f.name for p in projects for f in p.folder.glob("verwerken*")]
    # De werkprocessen blijven leven voor de hele rij: drie video's door hooguit twee processen.
    assert tegelijk.MELDINGEN == []
    assert {(p.folder / "proces.txt").read_text() for p in projects} <= {"1", "2"}


def test_tegelijk_lange_rij_door_twee_werkprocessen(tmp_path, monkeypatch):
    """Twintig video's: twee werkprocessen doen ze allemaal, er staan er nooit meer dan een paar vooruit klaar."""
    from verkeerstelling import tegelijk
    from verkeerstelling.project import Project

    monkeypatch.setattr(tegelijk, "POLL", 0.02)
    projects = [Project(video=str(tmp_path / f"v{n:02d}.mp4")) for n in range(20)]
    vooruit = []

    def start(i, p):
        vooruit.append(sum(q.file.exists() for q in projects) - sum(q.processed for q in projects))

    klaar = []
    tegelijk.run_many(projects, on_start=start, on_done=lambda i, p: klaar.append(i),
                      make_command=_nep_proces(tmp_path, "goed"))
    assert all(p.processed for p in projects) and sorted(klaar) == list(range(20))
    assert tegelijk.MELDINGEN == []
    assert {(p.folder / "proces.txt").read_text() for p in projects} == {"1", "2"}
    assert max(vooruit) <= 5                    # bewaren gebeurt vlak voor de beurt, niet alles vooraf


def test_tegelijk_uit_de_wachtrij_en_klaarzetten(tmp_path, monkeypatch):
    """Een video die onderweg uit de wachtrij is gehaald, wordt niet meer klaargezet; elke andere video krijgt vlak
    voor zijn beurt de kans om zijn telling van schijf te lezen."""
    from verkeerstelling import tegelijk
    from verkeerstelling.project import Project

    monkeypatch.setattr(tegelijk, "POLL", 0.02)
    projects = [Project(video=str(tmp_path / f"v{n:02d}.mp4")) for n in range(12)]
    weg = {projects[n].video for n in (7, 9, 11)}
    klaargezet = []
    tegelijk.run_many(projects, make_command=_nep_proces(tmp_path, "goed"), prepare=lambda p: klaargezet.append(p.video),
                      skip=lambda p: p.video in weg)
    assert [p.processed for p in projects] == [p.video not in weg for p in projects]
    assert klaargezet == [p.video for p in projects if p.video not in weg]
    assert not any(Project(video=v).file.exists() for v in weg)


def test_tegelijk_herkansing_en_foutmelding(tmp_path, monkeypatch):
    """Een video die naast een andere mislukt, krijgt één herkansing alleen; mislukt die ook, dan volgt de melding."""
    from verkeerstelling import tegelijk
    from verkeerstelling.project import Project

    monkeypatch.setattr(tegelijk, "POLL", 0.02)
    projects = [Project(video=str(tmp_path / f"{n}.mp4")) for n in "ab"]
    tegelijk.run_many(projects, make_command=_nep_proces(tmp_path, "faalt eerst"))
    assert all(p.processed for p in projects)
    assert (projects[1].folder / "pogingen.txt").read_text() == "2"

    projects = [Project(video=str(tmp_path / "x" / f"{n}.mp4")) for n in "ab"]
    with pytest.raises(RuntimeError, match="b.mp4: geen geheugen"):
        tegelijk.run_many(projects, make_command=_nep_proces(tmp_path, "faalt altijd"))
    assert projects[0].processed and not projects[1].processed


def test_tegelijk_stoppen(tmp_path, monkeypatch):
    from verkeerstelling import tegelijk
    from verkeerstelling.project import Project

    monkeypatch.setattr(tegelijk, "POLL", 0.02)
    projects = [Project(video=str(tmp_path / f"{n}.mp4")) for n in "abc"]
    seen = []
    t = time.time()
    tegelijk.run_many(projects, on_progress=lambda i, pr: seen.append(i), should_stop=lambda: len(seen) > 4,
                      make_command=_nep_proces(tmp_path, "lang"))
    assert time.time() - t < 20 and not projects[2].processed      # de derde is niet meer gestart
    assert projects[0].processed and projects[0].gestopt           # de lopende video staat als gestopt, niet als af


def _combinatie(gap, klasse_achter=cat.COCO_TRUCK, stap=4, frames=170, verkeer=20, tussen=120):
    """Een bestelbus rijdt van rechts naar links over een staande tellijn, van dichtbij en langzaam, met `gap`
    beeldpunten erachter een tweede kader (aanhanger of volgende auto). Voetpunten kruisen ruim 2 s na elkaar.
    Ervoor rijden `verkeer` gewone auto's met `tussen` beeldpunten ruimte: daaraan ziet de teller of ruimte tussen
    voertuigen op deze plek te zien is."""
    lines = [CountLine("A", (200, 0), (200, 400))]
    tracker, counter, events = Tracker(), Counter(lines), []
    start = verkeer * (200 + tussen)

    def beeld(f):
        boxes, classes = [], []
        for k in range(verkeer):                                   # de auto's vooraf
            x = 520 + k * (200 + tussen) - stap * f
            if -250 < x < 700:
                boxes.append([x, 100, x + 200, 220])
                classes.append(cat.COCO_CAR)
        x = 520 + start - stap * f                                 # de bus en wat erachter komt
        if -400 < x < 700:
            boxes += [[x, 100, x + 200, 220], [x + 200 + gap, 130, x + 320 + gap, 220]]
            classes += [cat.COCO_CAR, klasse_achter]
        return boxes, classes

    for f in range(frames + start // stap):
        boxes, classes = beeld(f)
        tracks, done = tracker.update(f, np.array(boxes, np.float32).reshape(-1, 4), np.full(len(boxes), 0.9),
                                      np.array(classes, int))
        for t in tracks:
            counter.observe(t, f)
        for t in done:
            events.extend(counter.finish(t, 15.0))
    for t in tracker.flush():
        events.extend(counter.finish(t, 15.0))
    return [e for e in events if e.id not in counter.dropped and e.counted][verkeer:]


def test_aanhanger_die_ruim_twee_seconden_later_kruist_telt_niet_apart():
    """Gezien op een camera vlak boven de weg: bestelbus en aanhanger kregen elk een kader en kruisten de lijn 2,1 s
    na elkaar. Dat is één voertuig, in de klasse met aanhanger."""
    ev = _combinatie(gap=-5)
    assert len(ev) == 1 and ev[0].aanhanger and ev[0].category == cat.AUTO_AANHANGER
    assert (ev[0].box[2] - ev[0].box[0]) > 150           # de telling die blijft is het trekkende voertuig


def test_volgende_auto_met_ruimte_ertussen_blijft_een_eigen_telling():
    assert len(_combinatie(gap=60)) == 2                 # zichtbare ruimte: twee voertuigen
    # Twee kaders die strak aansluiten maar allebei een personenauto zijn (langzame rij): niet samenvoegen, wel
    # ter controle aanbieden.
    ev = _combinatie(gap=-5, klasse_achter=cat.COCO_CAR)
    assert len(ev) == 2 and any(e.doubt for e in ev)


def test_aanhangerregel_wacht_tot_de_ruimte_tussen_voertuigen_zichtbaar_blijkt():
    # Nog geen gewoon verkeer gezien: niet samenvoegen, wel ter controle aanbieden.
    ev = _combinatie(gap=-5, verkeer=0)
    assert len(ev) == 2 and any(e.doubt for e in ev)
    # De camera kijkt van ver langs de weg: ook de kaders van gewone auto's sluiten op elkaar aan. Dan zegt
    # aansluiten niets en blijft de regel uit.
    ev = _combinatie(gap=-5, tussen=-5)
    assert len(ev) == 2


def test_samengevoegde_aanhanger_maakt_van_een_bestelauto_auto_met_aanhanger(tmp_path):
    """Op de uitsnede staat alleen het trekkende voertuig; dat er een aanhanger achter hing weet de teller."""
    import cv2
    from verkeerstelling import pipeline
    from verkeerstelling.classifier import Classifier, K
    from verkeerstelling.project import Project
    p = Project(video=str(tmp_path / "v.mp4"))
    (p.folder / "crops").mkdir(parents=True)
    for name, grey in (("bus", 200), ("los", 200), ("vracht", 20)):
        cv2.imwrite(str(p.folder / "crops" / f"{name}.jpg"), np.full((40, 80, 3), grey, np.uint8))

    def ev(i, crop, aanhanger):
        return Event(id=i, track_id=i, frame=1, time_s=0.0, stream="A", category_auto="", category="", confidence=0.0,
                     doubt=False, crop=crop, votes={str(cat.COCO_TRUCK): 1.0}, aanhanger=aanhanger)
    p.events = [ev(1, "crops/bus.jpg", True), ev(2, "crops/los.jpg", False), ev(3, "crops/vracht.jpg", True)]
    clf = Classifier.__new__(Classifier)
    clf.examples, clf.example_cat, clf.head = np.zeros((0, 512), np.float32), np.zeros(0, int), None

    def embed(crops, with_classes=False, groot=True):
        fine = np.full((len(crops), K), 0.01, np.float32)
        for i, c in enumerate(crops):
            fine[i, cat.FINE.index(cat.VRACHT if c.mean() < 100 else cat.BESTEL)] = 0.8
        return np.zeros((len(crops), 512), np.float32), fine
    clf.embed = embed
    pipeline.categorize(p, clf)
    # Een vrachtwagen met aanhanger blijft wat het categoriemodel ervan maakt.
    assert [e.category for e in p.events] == [cat.AUTO_AANHANGER, cat.BESTEL, cat.VRACHT]
    # Het kenmerk gaat mee in het projectbestand.
    p.save()
    assert [e.aanhanger for e in Project.for_video(p.video).events] == [True, False, True]


def _kleine_aanhanger(tmp_path, score, verkeer=20, tussen=120):
    """Een auto met een strak aansluitend tweede kader dat het detectiemodel ook 'auto' noemt (kleine aanhanger of
    volgende auto), door de teller en daarna door de stap met het soortenmodel. `score`: wat dat model van het
    achterste kader vindt."""
    import cv2
    from verkeerstelling import pipeline
    from verkeerstelling.project import Project
    lines = [CountLine("A", (200, 0), (200, 400))]
    tracker, counter, events = Tracker(), Counter(lines), []
    start = verkeer * (200 + tussen)
    for f in range(170 + start // 4):
        boxes = [[520 + k * (200 + tussen) - 4 * f, 100, 720 + k * (200 + tussen) - 4 * f, 220] for k in range(verkeer)]
        x = 520 + start - 4 * f
        boxes += [[x, 100, x + 200, 220], [x + 195, 130, x + 315, 220]]
        boxes = [b for b in boxes if -400 < b[0] < 700]
        tracks, done = tracker.update(f, np.array(boxes, np.float32).reshape(-1, 4), np.full(len(boxes), 0.9),
                                      np.full(len(boxes), cat.COCO_CAR))
        for t in tracks:
            counter.observe(t, f)
        for t in done:
            events.extend(counter.finish(t, 15.0))
    for t in tracker.flush():
        events.extend(counter.finish(t, 15.0))
    p = Project(video=str(tmp_path / "v.mp4"))
    (p.folder / "crops").mkdir(parents=True)
    p.events = [e for e in events if e.id not in counter.dropped and e.counted]
    for e in p.events:
        e.crop = f"crops/{e.id}.jpg"
        e.category = e.category_auto = cat.PERSONENAUTO
        cv2.imwrite(str(p.folder / e.crop), np.full((40, 80, 3), 128, np.uint8))

    class Model:
        n = 0

        def aanhanger(self, crops):
            # Alleen het laatste paar (de auto met zijn aanhanger) krijgt de score; de auto's ervoor zijn auto's.
            Model.n += 1
            return score if Model.n == len(counter.towed_maybe) else 0.05
    return p, counter, pipeline.koppel_aanhangers(p, counter, Model())


def test_kleine_aanhanger_achter_een_auto_vervalt_als_het_soortenmodel_een_aanhanger_ziet(tmp_path):
    """Gezien op de ReoLink: een personenauto met een bagagewagen kreeg twee kaders 'auto' en telde dubbel. De teller
    kan dat aan de kaders niet zien; het soortenmodel ziet op de uitsnede van het achterste een aanhanger."""
    p, counter, samen = _kleine_aanhanger(tmp_path, score=0.9)
    assert len(counter.towed_maybe) == 1 and len(samen) == 1 and len(p.events) == 21
    auto = samen[0][0]
    assert auto in p.events and auto.aanhanger and auto.category == cat.AUTO_AANHANGER
    assert samen[0][1] not in p.events and samen[0][1].frame > auto.frame      # de aanhanger kruiste als tweede
    assert not auto.doubt                                # de reden 'mogelijk dubbel geteld' is opgelost


def test_volgende_auto_blijft_tellen_als_het_soortenmodel_geen_aanhanger_ziet(tmp_path):
    p, counter, samen = _kleine_aanhanger(tmp_path, score=0.2)
    assert len(counter.towed_maybe) == 1 and not samen and len(p.events) == 22
    assert any(e.doubt for e in p.events)                # wel ter controle aangeboden


def test_kleine_aanhanger_niet_waar_ook_gewone_autos_op_elkaar_aansluiten(tmp_path):
    """Camera die van ver langs de weg kijkt: daar zegt aansluiten niets, ook niet met het soortenmodel erbij."""
    p, counter, samen = _kleine_aanhanger(tmp_path, score=0.9, tussen=-5)
    assert len(counter.towed_maybe) > 10 and not samen


def test_aanhangerscore_vraagt_beschrijvingen_en_beeldlaag_samen():
    from verkeerstelling.classifier import AANHANGER_LAAG, Classifier, K
    clf = Classifier.__new__(Classifier)
    clf.has_fine, clf.scale = True, 100.0
    clf.trailer_text = np.eye(2, 512, dtype=np.float32)              # rij 0 = aanhanger, rij 1 = voertuig
    clf.trailer_is = np.array([True, False])
    uit = {}

    def embed(crops, with_classes=False, groot=True):
        fine = np.full((len(crops), K), 0.0, np.float32)
        fine[:, cat.FINE.index(cat.AUTO_AANHANGER)] = uit["laag"]
        emb = np.zeros((len(crops), 512), np.float32)
        emb[:, 0 if uit["tekst"] else 1] = 1.0
        return emb, fine
    clf.embed = embed
    beeld = [np.zeros((10, 10, 3), np.uint8)]
    uit.update(tekst=True, laag=AANHANGER_LAAG)
    assert clf.aanhanger(beeld) > 0.9
    uit.update(tekst=True, laag=0.02)                    # de beeldlaag ziet een gewone auto
    assert clf.aanhanger(beeld) < 0.1
    uit.update(tekst=False, laag=0.9)                    # de beschrijvingen zien een voertuig
    assert clf.aanhanger(beeld) < 0.1
    clf.trailer_text = None                              # zonder beschrijvingen: nooit samenvoegen
    assert clf.aanhanger(beeld) == 0.0


def test_vooruit_klaargezet_beeld_is_gelijk_aan_zelf_uitrekenen():
    """De leesdraad zet het beeld klaar voor het model; dat moeten precies de getallen zijn die detect zelf maakt."""
    from verkeerstelling.detector import letterbox, prepare
    beeld = np.random.default_rng(3).integers(0, 256, (1440, 2560, 3), dtype=np.uint8)
    doek, schaal, blok, licht = prepare(beeld)
    doek2, schaal2 = letterbox(beeld)
    assert schaal == schaal2 and np.array_equal(doek, doek2)
    assert blok.dtype == np.float32 and np.array_equal(blok, doek2.transpose(2, 0, 1)[None].astype(np.float32))
    assert np.array_equal(blok.astype(np.float16), doek2.transpose(2, 0, 1)[None].astype(np.float16))
    assert licht == beeld[::8, ::8].mean()
