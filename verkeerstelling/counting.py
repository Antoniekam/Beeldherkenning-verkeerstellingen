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

    def distance(self, p) -> float:
        """Afstand van een punt tot de (doorgetrokken) lijn, in beeldpunten."""
        (x1, y1), (x2, y2) = self.p1, self.p2
        return abs(self.side(p)) / (float(np.hypot(x2 - x1, y2 - y1)) + 1e-9)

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

    def passed_beside(self, a, b) -> tuple[int, float]:
        """Kruist de beweging a->b de doorgetrokken lijn buiten het getekende stuk? Geeft (richting, afstand
        tot het dichtstbijzijnde lijneinde in beeldpunten), of (0, 0) als de doorgetrokken lijn niet is gekruist."""
        sa, sb = self.side(a), self.side(b)
        if sa == sb or (sa > 0) == (sb > 0):
            return 0, 0.0
        f = sa / (sa - sb)
        x, y = a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])
        (x1, y1), (x2, y2) = self.p1, self.p2
        length = float(np.hypot(x2 - x1, y2 - y1)) + 1e-9
        t = ((x - x1) * (x2 - x1) + (y - y1) * (y2 - y1)) / length ** 2
        over = max(0.0, -t, t - 1.0) * length
        return (1 if sb > 0 else -1), over


# Status van een passage waarbij het voertuig net langs het einde van de tellijn reed. Telt niet mee tot de
# gebruiker hem in het controlescherm bevestigt (of de lijn langer maakt en opnieuw laat tellen).
BESIDE = "langs lijn"
DOUBLE_HINT = "mogelijk dubbel geteld (koplampen in het donker)"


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

    @property
    def counted(self) -> bool:
        """Telt deze passage mee in de uitkomst?"""
        return self.status not in ("verwijderd", BESIDE)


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


class _Part:
    """Een stuk van een spoor, voor het geval één spoor meer dan één passage bevat."""

    def __init__(self, track_id: int, history: list):
        self.id, self.history, self.hits = track_id, history, len(history)


class Counter:
    DARK_OVERLAP = 0.2
    DARK_SHORT = 1.5
    def __init__(self, lines: list[CountLine], doubt_threshold: float = 0.6, junction: bool = False,
                 class_map=None, end_tolerance: float = 0.5):
        self.lines = lines
        self.junction = junction  # True: stroom = van lijn naar lijn (kruispunt)
        self.doubt_threshold = doubt_threshold
        # Hoe ver het voetpunt langs het einde van een tellijn mag gaan, in kaderbreedtes (0 = alleen op de lijn).
        self.end_tolerance = end_tolerance
        self.class_map = class_map or cat.COCO_TO_CATEGORY
        # track_id -> [(frame, lijn, richting, box, index in de geschiedenis van het spoor)]
        self.crossings: dict[int, list] = defaultdict(list)
        self._line_state: dict[int, dict] = {}                # track_id -> {lijn: [grootste afstand, geteld?]}
        self._car_areas: list[float] = []
        self._next_event = 1
        self._recent: list = []            # (telling, {frame: kader}) van de laatst afgesloten voertuigen
        self.dropped: set[int] = set()     # tellingen die een dubbeltelling van hetzelfde voertuig bleken
        self.dark = False                  # donker beeld (nacht): koplampen geven vaak een tweede kader

    def observe(self, track, frame_idx: int):
        """Kijkt of de laatste beweging van een track een tellijn kruist. Geeft nieuwe kruisingen terug.

        Een spoor telt per lijn in principe één keer. Kruist het dezelfde lijn later opnieuw nadat het er
        eerst duidelijk vandaan is geweest, dan is dat een nieuwe passage: het voertuig is gekeerd, of het
        spoor is ongemerkt op een ander voertuig overgesprongen (bijvoorbeeld bij twee auto's die elkaar in
        de verte passeren). Trillen van het kader rond de lijn telt niet opnieuw."""
        h = track.history
        if len(h) < 2 or h[-1][0] != frame_idx:
            return []
        a, b = anchor(h[-2][1]), anchor(h[-1][1])
        state = self._line_state.setdefault(track.id, {})
        new = []
        box = h[-1][1]
        away = max(20.0, 0.6 * float(box[3] - box[1]))
        beside = None                                          # (afstand tot lijneinde, lijn, richting)
        for line in self.lines:
            st = state.setdefault(line.name, [0.0, False])     # [grootste afstand aan deze kant, al geteld]
            st[0] = max(st[0], line.distance(a))
            changed = (line.side(a) > 0) != (line.side(b) > 0)
            d = line.crossed(a, b)
            if d:
                if not st[1] or st[0] >= away:
                    c = (frame_idx, line.name, d, box.tolist(), len(h) - 1, False)
                    self.crossings[track.id].append(c)
                    new.append(c)
                    st[1] = True
            elif changed and self.end_tolerance > 0 and (not st[1] or st[0] >= away):
                # Het voetpunt ging net langs het einde van de lijn. Raakt het voertuig zelf de lijn nog (de
                # lijn is iets te kort getekend), dan telt het mee, met een twijfelvlag.
                d2, over = line.passed_beside(a, b)
                if d2 and over <= self.end_tolerance * float(box[2] - box[0]) and (beside is None or over < beside[0]):
                    beside = (over, line, d2)
            if changed and not (beside is not None and beside[1] is line):
                st[0] = 0.0
        if beside is not None and not new:
            _, line, d2 = beside
            c = (frame_idx, line.name, d2, box.tolist(), len(h) - 1, True)
            self.crossings[track.id].append(c)
            new.append(c)
            state[line.name] = [0.0, True]
        elif beside is not None:
            state[beside[1].name][0] = 0.0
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

    def finish(self, track, fps: float) -> list[Event]:
        """Maakt de tellingen van een afgelopen track: één per passage over een tellijn."""
        crossings = self.crossings.pop(track.id, [])
        self._line_state.pop(track.id, None)
        # Een passage langs het einde van een lijn vervalt als hetzelfde voertuig een andere lijn gewoon kruist:
        # dan hoorde het bij die andere lijn (bijvoorbeeld twee rijbanen naast elkaar, elk met een eigen lijn).
        strict = {c[1] for c in crossings if not c[5]}
        if not self.junction:
            crossings = [c for c in crossings if not c[5] or not (strict - {c[1]})]
        if not crossings or track.hits < 3:
            return []
        events = []
        for part, group in self._passages(track, crossings):
            ev = self._make_event(part, group, fps)
            if ev is not None:
                events.append(ev)
        return events

    def _passages(self, track, crossings):
        """Verdeelt de kruisingen van een spoor in passages, elk met het bijbehorende deel van het spoor.

        Gewone weg: elke kruising is een passage. Kruispunt: een passage is de reeks lijnen die het voertuig
        achter elkaar kruist; kruist het een lijn voor de tweede keer, dan begint een nieuwe passage.
        Het spoor wordt alleen in stukken geknipt als dezelfde lijn opnieuw is gekruist."""
        groups: list[list] = []
        for c in crossings:
            if self.junction and groups and all(g[1] != c[1] for g in groups[-1]):
                groups[-1].append(c)
            else:
                groups.append([c])
        h = track.history
        cuts = [0]
        for prev, nxt in zip(groups, groups[1:]):
            if not any(p[1] == nxt[0][1] for p in prev):
                cuts.append(None)                                  # andere lijn: zelfde voertuig, niet knippen
                continue
            line = next(l for l in self.lines if l.name == nxt[0][1])
            lo, hi = prev[-1][4], nxt[0][4]
            far = max(range(lo, hi + 1), key=lambda k: line.distance(anchor(h[k][1])))
            cuts.append(far)
        out = []
        for k, group in enumerate(groups):
            start = k
            while cuts[start] is None:
                start -= 1
            end = k + 1
            while end < len(groups) and cuts[end] is None:
                end += 1
            lo = cuts[start]
            hi = cuts[end] if end < len(groups) else len(h)
            if lo == 0 and hi == len(h):
                out.append((track, group))
            else:
                part = _Part(track.id, h[lo:hi])
                out.append((part, group))
        return out

    def _make_event(self, track, crossings, fps: float) -> Event | None:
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
        beside = bool(crossings[0][5])
        if beside:
            reasons.append("reed langs het einde van de tellijn, niet meegeteld")

        first, last = crossings[0], crossings[-1]
        if self.junction and len(crossings) >= 2:
            stream = f"{first[1]} → {last[1]}"
        else:
            direction, unsure = self._direction(track, first[1], first[2])
            stream = f"{first[1]} ({'heen' if direction > 0 else 'terug'})"
            if unsure:
                reasons.append("rijrichting onzeker")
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
        if beside:
            ev.status = BESIDE
            return ev
        boxes = {f: b for f, b, _, _ in track.history}
        travel = self._travel(track)
        dup = self._find_duplicate(ev, boxes, fps)
        if dup is not None:
            other, other_boxes, other_travel = dup
            if other.stream == ev.stream:
                keep_new = self._size(boxes) > self._size(other_boxes)   # het grootste spoor is het hele voertuig
            else:
                # Zelfde voertuig, maar de sporen wijzen een andere kant op: het spoor dat de langste weg
                # aflegde is het echte voertuig, het andere een verspringend kader.
                keep_new = travel > other_travel
            if keep_new:
                self.dropped.add(other.id)
                self._recent = [r for r in self._recent if r[0] is not other]
            else:
                return None
        self._recent = (self._recent + [(ev, boxes, travel)])[-80:]
        return ev

    @staticmethod
    def _same_spot(boxes: dict, ob: dict, common: list) -> bool:
        """Nacht: de lichtvlek van de koplampen en de auto zelf worden vaak als twee voertuigen gezien die
        vlak na elkaar op dezelfde plek de lijn kruisen. Twee echte voertuigen rijden niet binnen een halve
        seconde over dezelfde plek terwijl het ene kader voor de helft in het andere ligt."""
        inside, dist = [], []
        for f in common:
            a, b = boxes[f], ob[f]
            iw = min(a[2], b[2]) - max(a[0], b[0])
            ih = min(a[3], b[3]) - max(a[1], b[1])
            small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
            inside.append(iw * ih / (small + 1e-9) if iw > 0 and ih > 0 else 0.0)
            dist.append(abs((a[0] + a[2]) - (b[0] + b[2])) / (a[2] - a[0] + b[2] - b[0] + 1e-9))
        return max(inside) >= 0.5 and float(np.median(inside)) >= Counter.DARK_OVERLAP and float(np.median(dist)) < 0.75

    @staticmethod
    def _travel(track) -> float:
        """Afgelegde weg van het voetpunt tussen begin en eind van het spoor, in beeldpunten."""
        pts = np.array([anchor(o[1]) for o in track.history])
        k = max(1, len(pts) // 3)
        a, b = np.median(pts[:k], axis=0), np.median(pts[-k:], axis=0)
        return float(np.hypot(*(b - a)))

    def _direction(self, track, line_name: str, recorded: int):
        """Rijrichting uit de hele beweging van het voertuig: waar het begon en waar het eindigde ten opzichte
        van de tellijn. Dat is betrouwbaarder dan het ene moment van kruisen, waar een kader kan verspringen
        (bijvoorbeeld bij een deels afgedekte vrachtwagen). Geeft (richting, onzeker) terug."""
        line = next((l for l in self.lines if l.name == line_name), None)
        pts = np.array([anchor(o[1]) for o in track.history])
        if line is None or len(pts) < 4:
            return recorded, False
        k = max(1, len(pts) // 3)
        s0, s1 = line.side(np.median(pts[:k], axis=0)), line.side(np.median(pts[-k:], axis=0))
        if (s0 > 0) != (s1 > 0):
            return (1 if s1 > 0 else -1), False
        if abs(s1) > 1.5 * abs(s0):
            # Het spoor begon pas vlak voorbij de lijn en reed er daarna van weg: het kwam dus van de andere kant.
            return (1 if s1 > 0 else -1), False
        return recorded, True

    @staticmethod
    def _size(boxes: dict) -> float:
        return float(np.median([(b[2] - b[0]) * (b[3] - b[1]) for b in boxes.values()]))

    def _find_duplicate(self, ev: Event, boxes: dict, fps: float):
        """Zoekt een eerder geteld spoor dat hetzelfde voertuig is: het ene kader ligt geregeld in het andere
        en ze staan op dezelfde plek op de weg. Komt voor bij deels afgedekte of zeer lange voertuigen."""
        line = ev.stream.rsplit(" (", 1)[0]
        for other, ob, other_travel in reversed(self._recent):
            if other.stream.rsplit(" (", 1)[0] != line or abs(other.frame - ev.frame) > 2.5 * fps:
                continue
            common = [f for f in boxes if f in ob]
            if len(common) < 3:
                continue
            if self.dark and other.stream == ev.stream and abs(other.frame - ev.frame) <= 0.6 * fps \
                    and self._same_spot(boxes, ob, common):
                if min(max(boxes) - min(boxes), max(ob) - min(ob)) <= self.DARK_SHORT * fps:
                    return other, ob, other_travel
                # Beide sporen zijn lang gevolgd: het kunnen ook twee auto's vlak achter elkaar zijn. Niet
                # weggooien (een gemist voertuig is erger), wel aanbieden ter controle.
                if DOUBLE_HINT not in ev.reasons:
                    ev.reasons.append(DOUBLE_HINT)
                    ev.doubt = True
            hits = 0
            ratios = []
            for f in common:
                a, b = boxes[f], ob[f]
                area_a, area_b = (a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])
                ratios.append(min(area_a, area_b) / (max(area_a, area_b) + 1e-9))
                iw = min(a[2], b[2]) - max(a[0], b[0])
                ih = min(a[3], b[3]) - max(a[1], b[1])
                if iw <= 0 or ih <= 0:
                    continue
                small = a if area_a < area_b else b
                inside = iw * ih / ((small[2] - small[0]) * (small[3] - small[1]) + 1e-9)
                pa, pb = anchor(a), anchor(b)
                near = np.hypot(pa[0] - pb[0], pa[1] - pb[1]) < 0.4 * max(small[2] - small[0], small[3] - small[1])
                hits += inside > 0.7 and near
            # Streng: een auto die naast of voor een vrachtwagen rijdt ligt ook vaak in diens kader. Zo'n auto
            # weggooien is een gemist voertuig, en dat is erger dan een dubbeltelling. Daarom moet het kleine
            # kader het grootste deel van de tijd op dezelfde plek staan, en bij een groot verschil in grootte
            # (auto tegenover vrachtwagen) nog vaker.
            need = 0.6 if float(np.median(ratios)) < 0.3 else 0.4
            if hits >= 3 and hits >= need * len(common):
                return other, ob, other_travel
        return None
