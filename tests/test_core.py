import numpy as np

from verkeerstelling import categories as cat
from verkeerstelling.counting import Counter, CountLine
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
        ev = counter.finish(t, 25.0)
        if ev:
            events.append(ev)
    return events


def test_one_vehicle_counted_once_per_line():
    lines = [CountLine("A", (0, 100), (200, 100))]
    ev = _drive(lines, False, [(100, 40 + 8 * i) for i in range(20)])
    assert len(ev) == 1 and ev[0].category == cat.LICHT and not ev[0].doubt


def test_junction_stream_and_doubt_for_motorcycle():
    lines = [CountLine("A", (0, 100), (200, 100)), CountLine("B", (0, 200), (200, 200))]
    ev = _drive(lines, True, [(100, 40 + 8 * i) for i in range(30)], cat.COCO_MOTORCYCLE)
    assert len(ev) == 1 and ev[0].stream == "A → B"
    assert ev[0].category == cat.MOTOR and ev[0].doubt
