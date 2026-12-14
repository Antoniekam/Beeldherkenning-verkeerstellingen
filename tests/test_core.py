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


def test_nachtlicht_rijrichting_uit_evenwijdige_lijnen():
    """Achterlichten van een voertuig dat wegrijdt zijn ook lampen: de richting komt uit de beweging van het licht."""
    from verkeerstelling import nachtlicht as nl
    from verkeerstelling.counting import CountLine
    line = CountLine("A", (100, 150), (300, 150))            # dwars op de weg; 'heen' is omlaag in beeld
    lc = nl.LightCounter([line], 30.0, (300, 400))
    assert lc._side_pts[0]
    cars = [(60, 10, 150), (160, -10, 250)]                  # (beeld waarop de lamp de lijn raakt, snelheid, x)
    for idx in range(240):
        frame = np.zeros((300, 400), np.uint8)
        for t0, v, x in cars:
            y = 150 + (idx - t0) * v
            if 0 <= y < 292:
                frame[y:y + 8, x - 10:x + 10] = 255
        lc.observe(idx, frame)
    P = lc.finish()
    assert [p.way for p in P] == [1, -1]
    assert [nl.direction(None, line, p) for p in P] == [(1, False), (-1, False)]


def test_nachtlicht_lampjes_van_een_vrachtwagen_zijn_een_voertuig():
    """Kleine lichtkernen kort na elkaar zijn één voertuig; twee volwaardige kernen of tegenliggers niet."""
    from verkeerstelling import nachtlicht as nl
    from verkeerstelling.counting import CountLine
    line = CountLine("A", (100, 150), (300, 150))
    P = nl.Passage
    truck = [P(0, 100, 99, 101, 0.6, 0.7, 20), P(0, 115, 114, 116, 0.1, 0.2, 80), P(0, 125, 124, 126, 0.4, 0.5, 60, False, -1)]
    out = nl._one_vehicle(truck, line, 30.0)
    assert len(out) == 1 and out[0].area == 80 and out[0].way == -1
    glow = [P(0, 100, 99, 101, 0.6, 0.7, 20, False, 1), P(0, 113, 110, 116, 0.2, 0.4, 400, False, 1)]
    assert [p.area for p in nl._one_vehicle(glow, line, 30.0)] == [400]      # lichtbundel op nat wegdek voor de auto
    side = [P(0, 100, 95, 105, 0.2, 0.4, 300, False, 1), P(0, 112, 108, 116, 0.6, 0.8, 250, False, 1)]
    assert len(nl._one_vehicle(side, line, 30.0)) == 2                       # twee auto's naast elkaar
    opposite = [P(0, 100, 99, 101, 0.6, 0.7, 20, False, -1), P(0, 105, 102, 108, 0.2, 0.4, 400, False, 1)]
    assert len(nl._one_vehicle(opposite, line, 30.0)) == 2                   # tegenliggers passeren tegelijk
    after = [P(0, 100, 97, 103, 0.2, 0.6, 300), P(0, 108, 108, 108, 0.8, 0.9, 9)]
    assert len(nl._one_vehicle(after, line, 30.0)) == 2                      # kleine kern erna, richting onbekend
    before = [P(0, 100, 99, 101, 0.6, 0.7, 30), P(0, 113, 110, 116, 0.2, 0.4, 800)]
    assert len(nl._one_vehicle(before, line, 30.0)) == 1                     # lichtbundel voor de auto uit
    sideways = CountLine("V", (150, 100), (150, 300))                        # lijn langs de weg: regel geldt niet
    assert len(nl._one_vehicle(truck, sideways, 30.0)) == 3
