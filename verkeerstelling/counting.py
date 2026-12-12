"""Tellijnen, stromen en het bepalen van de categorie per gevolgd voertuig."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, asdict

import numpy as np

from . import categories as cat


@dataclass
class CountLine:
    name: str
    p1: tuple[float, float]
    p2: tuple[float, float]

    def side(self, p) -> float:
        (x1, y1), (x2, y2) = self.p1, self.p2
        return (x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1)

    def crossed(self, a, b) -> int:
        """+1 of -1 als de beweging a->b de lijn kruist (teken = richting), anders 0."""
        sa, sb = self.side(a), self.side(b)
        if sa == sb or (sa > 0) == (sb > 0):
            return 0
        # Ligt het kruispunt ook binnen het getekende lijnstuk?
        ab = CountLine("", tuple(a), tuple(b))
        s1, s2 = ab.side(self.p1), ab.side(self.p2)
        if (s1 > 0) == (s2 > 0) and s1 != 0 and s2 != 0:
            return 0
        return 1 if sb > 0 else -1


@dataclass
class Event:
    """Eén getelde passage. Dit is de eenheid die de gebruiker controleert."""
    id: int
    track_id: int
    frame: int
    time_s: float
    stream: str
    category_auto: str
    category: str
    confidence: float
    doubt: bool
    reasons: list = field(default_factory=list)
    status: str = "auto"          # auto | bevestigd | gecorrigeerd | verwijderd
    box: list = field(default_factory=list)
    snapshot: str = ""
    frame_start: int = 0
    frame_end: int = 0
    crop: str = ""                # scherpste uitsnede, invoer voor het categoriemodel
    votes: dict = field(default_factory=dict)   # klasse van het detectiemodel -> gewicht
    speed: float | None = None    # snelheid in kaderhoogtes per seconde (onderscheidt voetganger/fiets/brommer)

    def to_dict(self):
        return asdict(self)


def anchor(box) -> tuple[float, float]:
    """Onderkant-midden: het punt waar het voertuig op het wegdek staat."""
    return ((box[0] + box[2]) / 2.0, float(box[3]))


def track_speed(track, fps: float) -> float | None:
    """Mediane snelheid van het voetpunt, uitgedrukt in kaderhoogtes per seconde."""
    h = track.history
    v = []
    for (f0, b0, _, _), (f1, b1, _, _) in zip(h, h[1:]):
        dt = (f1 - f0) / fps
        height = (b0[3] - b0[1] + b1[3] - b1[1]) / 2
        if dt > 0 and height > 1:
            a0, a1 = anchor(b0), anchor(b1)
            v.append(float(np.hypot(a1[0] - a0[0], a1[1] - a0[1]) / height / dt))
    return round(float(np.median(v)), 2) if len(v) >= 3 else None


class Counter:
    def __init__(self, lines: list[CountLine], doubt_threshold: float = 0.6, junction: bool = False,
                 class_map=None):
        self.lines = lines
        self.junction = junction  # True: stroom = van lijn naar lijn (kruispunt)
        self.doubt_threshold = doubt_threshold
        self.class_map = class_map or cat.COCO_TO_CATEGORY
        self.crossings: dict[int, list] = defaultdict(list)   # track_id -> [(frame, lijn, richting, box)]
        self._car_areas: list[float] = []
        self._next_event = 1

    def observe(self, track, frame_idx: int):
        """Kijkt of de laatste beweging van een track een tellijn kruist. Geeft nieuwe kruisingen terug."""
        h = track.history
        if len(h) < 2 or h[-1][0] != frame_idx:
            return []
        a, b = anchor(h[-2][1]), anchor(h[-1][1])
        new = []
        for line in self.lines:
            d = line.crossed(a, b)
            if d and not any(c[1] == line.name for c in self.crossings[track.id]):
                c = (frame_idx, line.name, d, h[-1][1].tolist())
                self.crossings[track.id].append(c)
                new.append(c)
        return new

    def _classify(self, track):
        """Categorie op basis van de scherpste (grootste, zekerste) waarnemingen van het voertuig."""
        obs = sorted(track.history, key=lambda o: (o[1][2] - o[1][0]) * (o[1][3] - o[1][1]) * o[2], reverse=True)
        top = obs[: max(5, len(obs) // 3)]
        votes: dict[int, float] = defaultdict(float)
        for _, _, score, cls in top:
            votes[cls] += score
        best = max(votes, key=votes.get)
        share = votes[best] / sum(votes.values())
        mean_score = float(np.mean([o[2] for o in top if o[3] == best]))
        area = float(np.median([(o[1][2] - o[1][0]) * (o[1][3] - o[1][1]) for o in top]))
        return best, share * mean_score, area, share, {str(k): round(v, 2) for k, v in votes.items()}

    def finish(self, track, fps: float) -> Event | None:
        """Maakt een telling van een afgelopen track, als die minstens één tellijn kruiste."""
        crossings = self.crossings.pop(track.id, [])
        if not crossings or track.hits < 3:
            return None
        cls, conf, area, share, votes = self._classify(track)
        category = self.class_map.get(cls, cat.LICHT)
        reasons = []

        if cls == cat.COCO_CAR:
            self._car_areas.append(area)
            self._car_areas = self._car_areas[-200:]
        elif cls == cat.COCO_TRUCK:
            if len(self._car_areas) >= 5:
                ratio = area / float(np.median(self._car_areas))
                category = cat.ZWAAR if ratio >= 3.0 else cat.MIDDELZWAAR
                if 2.0 <= ratio <= 4.5:
                    reasons.append("middelzwaar of zwaar onzeker")
            else:
                reasons.append("middelzwaar of zwaar onzeker")
        elif cls == cat.COCO_MOTORCYCLE:
            reasons.append("motor of brom-/snorfiets")
        if share < 0.7:
            reasons.append("model wisselde van klasse")
        if conf < self.doubt_threshold:
            reasons.append("lage zekerheid")

        first, last = crossings[0], crossings[-1]
        if self.junction and len(crossings) >= 2:
            stream = f"{first[1]} → {last[1]}"
        else:
            stream = f"{first[1]} ({'heen' if first[2] > 0 else 'terug'})"
            if self.junction and len(self.lines) > 1:
                reasons.append("maar één tellijn gekruist")

        ev = Event(
            id=self._next_event, track_id=track.id, frame=first[0], time_s=first[0] / fps,
            stream=stream, category_auto=category, category=category,
            confidence=round(conf, 3), doubt=bool(reasons), reasons=reasons, box=[round(v, 1) for v in first[3]],
            frame_start=track.history[0][0], frame_end=track.history[-1][0], votes=votes,
            speed=track_speed(track, fps),
        )
        self._next_event += 1
        return ev
