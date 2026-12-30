"""Tellijnen, stromen en het bepalen van de categorie per gevolgd voertuig."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, asdict

import numpy as np

from . import categories as cat
from . import kruispunt, telkeuze, zelfde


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
PART_HINT = "mogelijk dubbel geteld (deel van het voertuig ervoor)"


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
    crops_extra: list = field(default_factory=list)   # uitsnedes van andere momenten; het categoriemodel stemt erover mee
    votes: dict = field(default_factory=dict)   # klasse van het detectiemodel -> gewicht
    speed: float | None = None    # snelheid in kaderhoogtes per seconde (onderscheidt voetganger/fiets/brommer)
    kmh: float | None = None      # gemeten snelheid in km/h (alleen met snelheidsijking, zie snelheid.py)
    kmh_marge: float | None = None  # 95%-foutmarge van die meting in km/h
    dark: bool = False            # was het beeld donker (nacht) toen het voertuig de lijn kruiste?
    model: str = ""               # detectiemodel van dat tijdsblok (wisselt mee met dag en nacht)
    plek: dict = field(default_factory=dict)      # tellijn -> waar op de lijn (0-1) het voertuig hem kruiste
    # Uitkomst van de telkeuze (telkeuze.py); wordt bij elke wijziging van de keuze opnieuw bepaald.
    buiten: str = ""              # reden waarom de passage buiten de telkeuze valt, "" = telt mee
    stroken: dict = field(default_factory=dict)   # tellijn -> strooknummer
    strook_onzeker: bool = False  # reed vlak bij een strookgrens
    oneens: bool = False          # de twee beeldmodellen kozen een andere klasse (voor de leerwachtrij, geen twijfelvlag)
    stroom_auto: str = ""         # stroom die het programma koos, als de gebruiker de rijrichting heeft omgedraaid
    aanhanger: bool = False       # er hing een aanhanger of oplegger achter, die als los kader gezien en samengevoegd is

    def to_dict(self):
        return asdict(self)

    @property
    def counted(self) -> bool:
        """Telt deze passage mee in de uitkomst?"""
        return self.status not in ("verwijderd", BESIDE) and not self.buiten

    @property
    def omkeerbaar(self) -> bool:
        """Is dit een passage over één tellijn (heen of terug)? Alleen daarvan kan de richting worden omgedraaid."""
        return self.stream.endswith((" (heen)", " (terug)"))

    def keer_om(self):
        """Draait de rijrichting om (heen wordt terug). Nog een keer omdraaien herstelt de keuze van het programma."""
        if not self.omkeerbaar:
            return
        naam, weg = self.stream[:-1].rsplit(" (", 1)
        nieuw = f"{naam} ({'terug' if weg == 'heen' else 'heen'})"
        self.stroom_auto = "" if nieuw == self.stroom_auto else (self.stroom_auto or self.stream)
        self.stream = nieuw

    @property
    def open_twijfel(self) -> bool:
        """Moet de gebruiker deze passage nog controleren?"""
        return self.doubt and self.status == "auto" and not self.buiten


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
    DUP_AROUND = 0.8      # kader-in-kader telt alleen binnen zoveel seconden rond de twee kruisingen (None = altijd)
    SAME_SURE = 0.97      # kans vanaf waar twee sporen als één voertuig tellen (bij twijfel: niet samenvoegen)
    OVERLAP_MIN = 0.2     # kaders die elkaar nooit verder dan dit overlappen: 'rijdt er alleen achteraan'
    SAME_MAYBE = 0.5      # kans vanaf waar de telling wel blijft staan, maar ter controle wordt aangeboden
    BREAK_WINDOW = 0.5    # gebroken spoor: beide stukken kruisen de lijn binnen zoveel seconden
    DARK_FAST = 0.5       # donker: twee kaders die binnen zoveel seconden na elkaar de lijn kruisen ...
    DARK_GAP = 0.1        # ... en elkaar raken (ruimte in kadergroottes) zijn koplampgloed plus auto
    DARK_WINDOW = 0.8     # tot zoveel seconden na elkaar geldt dat ook, mits de middens van de kaders ...
    DARK_NEAR = 0.8       # ... dichter dan zoveel kadergroottes bij elkaar liggen
    COUPLED = True        # de regel voor een aanhanger die als los kader achter zijn voertuig aan komt (zelfde.coupled)
    COUPLED_SURE = 0.8    # ... en vraagt binnen MAX_SECONDS ook deze kans van het model (in plaats van SAME_SURE)
    COUPLED_LEARN = 15    # ... geldt pas na zoveel paren gewone auto's in dezelfde stroom
    COUPLED_RARE = 50     # ... waarvan hooguit één op de zoveel aansluit zoals een aanhanger

    def __init__(self, lines: list[CountLine], doubt_threshold: float = 0.6, junction: bool = False,
                 class_map=None, end_tolerance: float = 0.5, pair_model="standaard", pair_log: list | None = None):
        self.lines = lines
        # Model dat zegt of twee sporen één voertuig zijn (aanhanger, oplegger, lading). None = uit.
        self.pair_model = zelfde.load_default() if pair_model == "standaard" else pair_model
        self.pair_log = pair_log           # voor het trainen: (telling, eerdere telling, kenmerken) per kandidaat
        self._first_line: dict[int, str] = {}   # telling -> eerste gekruiste lijn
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
        self.merges: list = []             # (telling die blijft, telling die erin opging), voor controle achteraf
        self.dark = False                  # donker beeld (nacht): koplampen geven vaak een tweede kader
        self._extent: list | None = None   # (x1, y1, x2, y2) van alles wat gezien is: waar het beeld ophoudt
        self._towed = False                # de laatste vondst van _same_vehicle was een gekoppelde aanhanger
        self._gap_seen: dict[str, list] = {}   # stroom -> [paren gewone auto's, waarvan aansluitend als een aanhanger]
        self._gap_pairs: set = set()
        # Paren die aansluiten zoals een aanhanger maar die de teller niet durfde samen te voegen: (voorste telling,
        # achterste telling, seconden ertussen). Twee lichte kaders (een kleine aanhanger is aan het kader niet van een
        # volgende auto te onderscheiden), of een paar waarvoor de teller nog niet wist of ruimte hier te zien is.
        # Na afloop kijkt het soortenmodel naar de uitsnede van het achterste (pipeline.koppel_aanhangers).
        self.towed_maybe: list = []
        # Kruispunt: sporen wachten tot duidelijk is bij welke rit ze horen (zie kruispunt.py).
        self.turns = kruispunt.Junction(lines, end_tolerance) if junction and len(lines) > 1 else None
        self._waiting: list = []
        self._cls: dict[int, int] = {}             # telling -> klasse van het detectiemodel
        self.occupants: list = []                  # (voertuig, weggevallen telling van een inzittende), voor controle
        self.event_tracks: dict[int, list] = {}    # telling -> sporen waaruit de rit bestaat (kruispunt)

    def see(self, frame_idx: int, fps: float, boxes, scores) -> None:
        """Kruispunt: alle kaders van dit beeld (ook zwakke), om vaste kaders te leren (eiland, geparkeerde auto)."""
        if self.turns is not None:
            self.turns.clutter.update(frame_idx, fps, boxes, scores)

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
        e = self._extent
        self._extent = [float(v) for v in box] if e is None else [min(e[0], float(box[0])), min(e[1], float(box[1])),
                                                                  max(e[2], float(box[2])), max(e[3], float(box[3]))]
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
        if self.turns is not None:
            if track.hits >= 3:
                self._waiting.append(track)
            return []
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

    HOLD_SPLIT = True     # ritten die een geknipt spoor delen samen afhandelen
    SETTLE_S = 12.0       # kruispunt: zo lang na het eind van een rit wachten op een vervolgspoor

    SHADOW_WAIT_S = 60.0   # langer wacht een rit niet op een lopend spoor dat op hetzelfde voertuig lag

    def settle(self, frame_idx: int, fps: float, active=(), final: bool = False) -> list[Event]:
        """Kruispunt: maakt de tellingen van ritten die af zijn. `active`: de sporen die nog lopen (een rit kan
        daar nog op aansluiten). Met final=True wordt alles afgerond (einde van de video)."""
        if self.turns is None:
            return []
        live = [] if final else [t for t in active if t.hits >= 3 and len(t.history) >= 2]
        live_ids = {t.id for t in live}
        rides = self.turns.rides(self._waiting + live, fps)
        hold = frame_idx - self.SETTLE_S * fps
        ready = [r for r in rides if final or (r.end < hold and not live_ids.intersection(r.ids))]
        if not final and self.HOLD_SPLIT:
            # Een geknipt spoor zit in twee ritten: die gaan samen, anders verdwijnt het andere stuk uit de wachtrij.
            while True:
                ready_ids = {id(r) for r in ready}
                later = {i for r in rides if id(r) not in ready_ids for i in r.ids}
                keep = [r for r in ready if not later.intersection(r.ids)]
                if len(keep) == len(ready):
                    break
                ready = keep
        if not final and ready:
            # Een rit wacht nog even als een ander, nog lopend spoor op hetzelfde voertuig ligt (tweede kader): pas
            # als dat spoor af is, is te zien dat de korte rit daar een schaduw van was.
            ready_ids = {id(r) for r in ready}
            busy = [r for r in rides if id(r) not in ready_ids]
            limit = frame_idx - self.SHADOW_WAIT_S * fps
            ready = [r for r in ready if r.end < limit
                     or not any(kruispunt.same_vehicle(r.history, b.history) for b in busy if b.start <= r.end)]
        gone = {i for r in ready for i in r.ids}
        self._waiting = [t for t in self._waiting if t.id not in gone]
        events = []
        for m in self.turns.movements(ready, frame_idx, final):
            part = _Part(m.ride.ids[0], m.history)
            extra = list(m.reasons)
            if kruispunt.UNKNOWN in (m.origin, m.destination):
                stream, extra = None, ["maar één tellijn gekruist"]      # geen arm, maar een losse tellijn
            else:
                stream = m.stream
            ev = self._make_event(part, [m.first, m.last], fps, stream, extra)
            if ev is not None:
                self.event_tracks[ev.id] = list(m.ride.ids)
                events.append(ev)
        return events

    @property
    def waiting(self) -> int:
        """Aantal sporen dat nog op afronding wacht (kruispunt)."""
        return len(self._waiting)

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
            if (lo == 0 and hi == len(h)) or hi - lo < 2:
                # Ook als het stuk leeg zou zijn (twee kruisingen op hetzelfde beeld): het hele spoor gebruiken.
                out.append((track, group))
            else:
                part = _Part(track.id, h[lo:hi])
                out.append((part, group))
        return out

    def _make_event(self, track, crossings, fps: float, stream: str | None = None, extra=()) -> Event | None:
        cls, conf, area, share, votes = self._classify(track)
        category = self.class_map.get(cls, cat.PERSONENAUTO)
        reasons = []

        if cls == cat.COCO_CAR:
            self._car_areas.append(area)
            self._car_areas = self._car_areas[-200:]
        elif cls == cat.COCO_TRUCK:
            if len(self._car_areas) >= 5:
                ratio = area / float(np.median(self._car_areas))
                category = cat.OPLEGGER if ratio >= 3.0 else cat.VRACHT
                if 2.0 <= ratio <= 4.5:
                    reasons.append("vrachtwagen of combinatie onzeker")
            else:
                reasons.append("vrachtwagen of combinatie onzeker")
        elif cls == cat.COCO_MOTORCYCLE:
            reasons.append("motor of brom-/snorfiets")
        if share < 0.7:
            reasons.append("model wisselde van klasse")
        if conf < self.doubt_threshold:
            reasons.append("lage zekerheid")
        first, last = crossings[0], crossings[-1]
        reasons.extend(extra)
        if stream is not None:
            pass
        elif self.junction and len(crossings) >= 2 and first[1] != last[1]:
            stream = f"{first[1]} → {last[1]}"
        else:
            direction, unsure = self._direction(track, first[1], first[2], first[4])
            stream = f"{first[1]} ({'heen' if direction > 0 else 'terug'})"
            if unsure:
                reasons.append("rijrichting onzeker")
            if self.junction and len(self.lines) > 1 and "maar één tellijn gekruist" not in reasons:
                reasons.append("maar één tellijn gekruist")
        beside = bool(first[5]) and (kruispunt.ARROW not in stream or bool(last[5]))
        if beside:
            reasons.append("reed langs het einde van de tellijn, niet meegeteld")
        elif first[5] or last[5]:
            reasons.append("reed langs het einde van een tellijn")

        ev = Event(
            id=self._next_event, track_id=track.id, frame=first[0], time_s=first[0] / fps,
            stream=stream, category_auto=category, category=category,
            confidence=round(conf, 3), doubt=bool(reasons), reasons=reasons, box=[round(v, 1) for v in first[3]],
            frame_start=track.history[0][0], frame_end=track.history[-1][0], votes=votes,
            speed=track_speed(track, fps), plek=self._places(track, crossings),
        )
        self._next_event += 1
        if beside:
            ev.status = BESIDE
            return ev
        boxes = {f: b for f, b, _, _ in track.history}
        travel = self._travel(track)
        self._first_line[ev.id] = first[1]
        self._cls[ev.id] = cls
        if self.turns is None and self._occupant(ev, boxes, cls, fps):
            return None
        new_ev, survivor = ev, ev          # survivor: het spoor dat (voorlopig) als het voertuig telt
        while True:
            self._towed = False
            dup = self._find_duplicate(survivor, boxes, fps) or self._same_vehicle(survivor, boxes, fps)
            if dup is None:
                break
            other, other_boxes, other_travel = dup
            towed = self._towed or survivor.aanhanger or other.aanhanger
            if self.turns is not None:
                # Kruispunt: de rit die van lijn tot lijn is gevolgd is het voertuig; een rit waarvan een eind is
                # geschat of die uit losse stukken is gekoppeld, is eerder het losse kader. Daarna: de langste weg.
                def rank(e, t):
                    return (not any(r in e.reasons for r in (kruispunt.GUESS_DEST, kruispunt.GUESS_ORIGIN)),
                            kruispunt.PAIRED not in e.reasons, t)
                keep = rank(survivor, travel) > rank(other, other_travel)
            elif self._towed:
                keep = survivor.frame <= other.frame      # aanhanger: de telling is het trekkende voertuig, dat voorop rijdt
            elif other.stream == survivor.stream:
                keep = self._size(boxes) > self._size(other_boxes)   # het grootste spoor is het hele voertuig
            else:
                # Zelfde voertuig, maar de sporen wijzen een andere kant op: het spoor dat de langste weg
                # aflegde is het echte voertuig, het andere een verspringend kader.
                keep = travel > other_travel
            boxes = boxes if keep else other_boxes
            self._recent = [r for r in self._recent if r[0] is not other and r[0] is not survivor]
            if keep:
                self.dropped.add(other.id)
                self.merges.append((survivor, other))
            else:
                if survivor is not new_ev:
                    self.dropped.add(survivor.id)
                self.merges.append((other, survivor))
                survivor, travel = other, other_travel
            survivor.aanhanger = towed
            if towed:
                survivor.category_auto = survivor.category = cat.MET_AANHANGER.get(survivor.category, survivor.category)
        ev = survivor
        self._recent = (self._recent + [(ev, boxes, travel)])[-80:]
        if len(self._first_line) > 400:
            alive = {r[0].id for r in self._recent}
            self._first_line = {k: v for k, v in self._first_line.items() if k in alive}
        return ev if ev is new_ev else None

    def _places(self, track, crossings) -> dict:
        """Waar op elke gekruiste tellijn het voertuig reed (0 = begin van de lijn, 1 = eind)."""
        lines = {l.name: l for l in self.lines}
        out = {}
        for c in crossings:
            if c[1] not in lines:
                continue
            before = [b for f, b, _, _ in track.history if f < c[0]]
            foot = anchor(c[3])
            out[c[1]] = round(telkeuze.plek_op_lijn(lines[c[1]], anchor(before[-1]), foot) if before
                              else telkeuze.plek_op_lijn(lines[c[1]], foot), 4)
        return out

    OCC_WINDOW = 2.5      # inzittende: de twee tellingen liggen hooguit zoveel seconden uit elkaar
    OCC_INSIDE = 0.6      # ... het kader van de persoon ligt voor minstens dit deel in dat van het voertuig
    OCC_SHARE = 0.5       # ... op minstens dit deel van de beelden waarop beide te zien zijn
    OCC_SMALL = 0.35      # ... en is hooguit zo groot (deel van het voertuigkader)

    def _inside(self, person: dict, vehicle: dict) -> bool:
        """Ligt het kader van de persoon de hele tijd in het kader van het voertuig?"""
        common = [f for f in person if f in vehicle]
        if len(common) < 3:
            return False
        hits = 0
        for f in common:
            a, b = person[f], vehicle[f]
            iw, ih = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
            area_a, area_b = (a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])
            hits += iw > 0 and ih > 0 and iw * ih >= self.OCC_INSIDE * area_a and area_a <= self.OCC_SMALL * area_b
        return hits >= self.OCC_SHARE * len(common)

    RIDER_INSIDE = 0.9    # berijder: zijn kader ligt voor minstens dit deel in dat van de fiets of motor ...
    RIDER_SHARE = 0.9     # ... op minstens dit deel van al zijn beelden
    RIDER_FRAMES = 10     # ... en van minstens zoveel beelden

    def _rider(self, person: dict, bike: dict) -> bool:
        """Is deze 'persoon' de berijder van de fiets of motor (los gezien van het hele voertuig)? Streng: het
        kader ligt vrijwel zijn hele leven vrijwel helemaal in dat van de tweewieler. Een voetganger of een andere
        fietser die ernaast of erachter langs gaat, haalt dat niet."""
        if len(person) < self.RIDER_FRAMES:
            return False
        hits = 0
        for f, a in person.items():
            b = bike.get(f)
            if b is not None:
                iw, ih = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
                hits += iw > 0 and ih > 0 and iw * ih >= self.RIDER_INSIDE * (a[2] - a[0]) * (a[3] - a[1])
        return hits >= self.RIDER_SHARE * len(person)

    def _occupant(self, ev: Event, boxes: dict, cls: int, fps: float) -> bool:
        """Een 'persoon' die de hele tijd binnen het kader van een auto, bus of vrachtwagen meerijdt, is de
        bestuurder achter de voorruit of een stuk van het voertuig tussen de spijlen van een reling. Gezien op
        een weg achter een reling: het model zag daar personen van 50 bij 150 beeldpunten in de auto's en telde
        ze als voetganger. Hetzelfde geldt voor de berijder van een fiets of motor. Die telling vervalt. Geeft True als de nieuwe telling zelf de inzittende is; is de
        nieuwe telling het voertuig, dan vervallen de eerdere tellingen van zijn inzittenden."""
        line = ev.stream.rsplit(" (", 1)[0]
        gone = False
        for rec in list(reversed(self._recent)):
            other, ob = rec[0], rec[1]
            ocls = self._cls.get(other.id)
            if other.stream.rsplit(" (", 1)[0] != line or abs(other.frame - ev.frame) > self.OCC_WINDOW * fps:
                continue
            if cls == cat.COCO_PERSON and (ocls in cat.COCO_VEHICLES and self._inside(boxes, ob)
                                           or ocls in cat.COCO_TWO_WHEELERS and self._rider(boxes, ob)):
                self.occupants.append((other, ev))
                gone = True
                break
            if ocls == cat.COCO_PERSON and (cls in cat.COCO_VEHICLES and self._inside(ob, boxes)
                                            or cls in cat.COCO_TWO_WHEELERS and self._rider(ob, boxes)):
                self.dropped.add(other.id)
                self.occupants.append((ev, other))
                self._recent = [r for r in self._recent if r[0] is not other]
        return gone

    def gap_visible(self, stream: str) -> bool:
        """Is in deze stroom de ruimte tussen twee voertuigen als ruimte tussen hun kaders te zien?

        Kijkt de camera van ver langs de weg, dan verbergt elk voertuig de weg achter zich en sluiten ook de kaders
        van twee losse voertuigen op elkaar aan (gezien op een snelweg: twee vrachtwagens een seconde na elkaar). Dan
        zegt aansluiten niets. De teller meet dat aan het gewone verkeer: van de paren personenauto's die na elkaar
        komen mag er vrijwel geen aansluiten zoals een aanhanger dat doet. Tot er genoeg paren gezien zijn, voegt
        de regel niets samen."""
        pairs, tight = self._gap_seen.get(stream, (0, 0))
        return pairs >= self.COUPLED_LEARN and tight * self.COUPLED_RARE <= pairs

    def _same_vehicle(self, ev: Event, boxes: dict, fps: float):
        """Zoekt een eerder geteld spoor in dezelfde stroom dat een ander stuk van hetzelfde voertuig is.
        Overdag beslist het model uit zelfde.py, of de regel voor een gekoppelde aanhanger (zelfde.coupled); in het
        donker geldt een eenvoudige regel voor koplampgloed."""
        line = next((l for l in self.lines if l.name == self._first_line.get(ev.id)), None)
        if line is None:
            return None
        found, maybe = None, False
        for rec in reversed(self._recent):
            other, ob = rec[0], rec[1]
            if other is ev or other.stream != ev.stream or self._first_line.get(other.id) != line.name:
                continue
            apart = abs(other.frame - ev.frame) / fps
            if apart <= self.BREAK_WINDOW and self._broken(boxes, ob, fps):
                return rec
            if self.dark:
                # Koplampgloed: een kader vlak vóór de auto dat er steeds tegenaan ligt en de lijn een fractie
                # eerder kruist. Twee auto's rijden niet binnen DARK_FAST seconden achter elkaar. Duurt het
                # langer (langzamer verkeer), dan moeten de kaders voor een groot deel over elkaar liggen: twee
                # auto's die 0,8 s na elkaar rijden raken elkaar in beeld ook, maar overlappen niet.
                common = [f for f in boxes if f in ob]
                if apart <= self.DARK_WINDOW and len(common) >= 2:
                    gap, dist = self._gap(boxes, ob, common)
                    if gap <= self.DARK_GAP and (apart <= self.DARK_FAST or dist <= self.DARK_NEAR):
                        return rec
                continue
            if apart > zelfde.COUPLED_SECONDS:
                continue
            if self.pair_model is None and self.pair_log is None:
                continue
            a, b = ((other, ob), (ev, boxes)) if other.frame <= ev.frame else ((ev, boxes), (other, ob))
            feats = zelfde.pair_features(a[1], b[1], a[0].box, b[0].box, a[0].frame, b[0].frame,
                                         a[0].votes, b[0].votes, line.p1, line.p2, fps, zelfde.COUPLED_SECONDS)
            if self.COUPLED and self.pair_model is not None:
                tight = feats is not None and zelfde.coupled(a[1], b[1], a[0].frame, b[0].frame, fps, feats, self._extent)
                light = max(zelfde.heavy_share(ev.votes), zelfde.heavy_share(other.votes)) < 0.5
                # Wat de teller tot nu toe leerde, zonder dit paar zelf.
                visible = self.gap_visible(ev.stream)
                unknown = self._gap_seen.get(ev.stream, (0, 0))[0] < self.COUPLED_LEARN
                key = (min(ev.id, other.id), max(ev.id, other.id))
                if light and key not in self._gap_pairs and sum(f in ob for f in boxes) >= 2 \
                        and self._same_lane(line, ev.box, other.box):
                    # Twee gewone auto's na elkaar in dezelfde strook, tegelijk in beeld: zo leert de teller of ruimte
                    # tussen voertuigen hier te zien is (ook een paar dat elkaar nergens raakt telt: daar is de
                    # ruimte te zien).
                    self._gap_pairs.add(key)
                    seen = self._gap_seen.setdefault(ev.stream, [0, 0])
                    seen[0] += 1
                    seen[1] += tight
            if feats is None:
                continue
            if self.COUPLED and self.pair_model is not None:
                if tight:
                    # Het achterste kader hangt aan het voorste vast. Samenvoegen als het detectiemodel minstens één
                    # van de twee als vrachtwagen of bus zag (een aanhanger heeft geen eigen klasse en wordt
                    # 'vrachtwagen'), en als op deze plek ruimte tussen voertuigen ook echt te zien is. Anders
                    # blijven beide tellingen staan en gaan ze naar de controle.
                    # Binnen MAX_SECONDS heeft het model het laatste woord: daar rijden op een snelweg ook twee
                    # losse voertuigen zo dicht achter elkaar dat hun kaders aansluiten (gezien: een auto schuin voor
                    # een bakwagen). Het model hoeft dan wel iets minder zeker te zijn dan zonder aansluiten.
                    # Zolang de teller nog niet weet of ruimte hier te zien is (de eerste minuten, of een rustige weg),
                    # voegt hij alleen samen als het model het ook vindt; een paar dat verder uit elkaar kruist wacht
                    # op die kennis.
                    if apart >= zelfde.MAX_SECONDS:
                        sure = visible
                    else:
                        sure = (visible or unknown) and self.pair_model.probability(feats) >= self.COUPLED_SURE
                    if not light and sure:
                        if found is None:
                            found, self._towed = rec, True
                        continue
                    voertuigen = all(self._cls.get(e.id) in (cat.COCO_CAR, cat.COCO_BUS, cat.COCO_TRUCK) for e in (ev, other))
                    if voertuigen and not any(x is a[0] and y is b[0] for x, y, _ in self.towed_maybe):
                        self.towed_maybe.append((a[0], b[0], apart))
                    # Ter controle aanbieden, behalve als hier ook gewone auto's zo op elkaar aansluiten.
                    maybe = maybe or visible or unknown
            if apart >= zelfde.MAX_SECONDS:
                continue
            if self.pair_log is not None:
                self.pair_log.append((ev.id, other.id, feats))
            if self.pair_model is None:
                continue
            p = self.pair_model.probability(feats)
            # Twee personenauto's die strak achter elkaar rijden zonder dat hun kaders overlappen zien er in
            # plaats en beweging precies zo uit als trekker en oplegger. Alleen samenvoegen als minstens één
            # van de twee door het detectiemodel als vrachtwagen of bus is gezien; anders ter controle aanbieden.
            follower_only = feats["insmax"] < self.OVERLAP_MIN and max(feats["tra"], feats["trb"]) < 0.5
            if p >= self.SAME_SURE and not follower_only:
                if found is None:
                    found, self._towed = rec, False
            elif p >= self.SAME_MAYBE:
                maybe = True
        if found is None and maybe and PART_HINT not in ev.reasons:
            ev.reasons.append(PART_HINT)
            ev.doubt = True
        return found

    @staticmethod
    def _same_lane(line: CountLine, box_a, box_b) -> bool:
        """Kruisten de twee de lijn op dezelfde plek (dezelfde maat als COUPLED_SIDE in zelfde.coupled)?"""
        u = np.array(line.p2, float) - np.array(line.p1, float)
        u /= float(np.hypot(*u)) + 1e-9
        d = np.array(anchor(box_a)) - np.array(anchor(box_b))
        return abs(float(d @ u)) <= zelfde.COUPLED_SIDE * min(box_a[2] - box_a[0], box_b[2] - box_b[0])

    @staticmethod
    def _broken(boxes: dict, ob: dict, fps: float) -> bool:
        """Gebroken spoor: het ene spoor houdt op en het andere begint direct daarna op dezelfde plek. Kruisen
        beide stukken de lijn (de breuk valt precies op de lijn), dan is dat één voertuig."""
        (first, last) = (boxes, ob) if min(boxes) <= min(ob) else (ob, boxes)
        end, start = max(first), min(last)
        if len(set(first) & set(last)) > 1 or start - end > 0.3 * fps:
            return False
        a, b = first[end], last[start]
        iw, ih = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
        if iw <= 0 or ih <= 0:
            return False
        inter = iw * ih
        return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter) >= 0.3

    @staticmethod
    def _gap(boxes: dict, ob: dict, common: list) -> tuple[float, float]:
        """Mediaan van de ruimte tussen twee kaders (0 = ze raken of overlappen elkaar) en van de afstand
        tussen hun middens, beide in kadergroottes."""
        gaps, dists = [], []
        for f in common:
            a, b = boxes[f], ob[f]
            size = (((a[2] - a[0]) * (a[3] - a[1])) ** 0.5 + ((b[2] - b[0]) * (b[3] - b[1])) ** 0.5) / 2 + 1e-9
            gaps.append(max(max(a[0], b[0]) - min(a[2], b[2]), max(a[1], b[1]) - min(a[3], b[3]), 0.0) / size)
            dists.append(np.hypot((a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2) / size)
        return float(np.median(gaps)), float(np.median(dists))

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

    def _direction(self, track, line_name: str, recorded: int, at: int | None = None):
        """Rijrichting uit de hele beweging van het voertuig: waar het was vóór en na het kruisen van de
        tellijn. Dat is betrouwbaarder dan het ene moment van kruisen, waar een kader kan verspringen
        (bijvoorbeeld bij een deels afgedekte vrachtwagen). `at` is de plek van het kruisen in het spoor.
        Geeft (richting, onzeker) terug."""
        line = next((l for l in self.lines if l.name == line_name), None)
        pts = np.array([anchor(o[1]) for o in track.history])
        if line is None or len(pts) < 4:
            return recorded, False
        if at is not None and 2 <= at <= len(pts) - 2:
            # Het spoor lag vóór het kruisen aan de ene kant en erna aan de andere: een gewone passage. Begin en
            # eind van het spoor zeggen dat niet altijd: een voertuig dat van de camera wegrijdt is na de lijn nog
            # lang in de verte te zien, zodat ook het eerste derde van zijn spoor al voorbij de lijn ligt.
            b0, b1 = line.side(np.median(pts[:at], axis=0)), line.side(np.median(pts[at:], axis=0))
            if (b0 > 0) != (b1 > 0):
                return (1 if b1 > 0 else -1), False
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
            if other is ev or other.stream.rsplit(" (", 1)[0] != line or abs(other.frame - ev.frame) > 2.5 * fps:
                continue
            common = [f for f in boxes if f in ob]
            # Minstens één keer moet het kader-in-kader vallen rond het moment dat de twee de lijn kruisten. Een spoor dat ver weg
            # blijft hangen nadat zijn auto uit beeld is, valt daar later samen met de volgende auto; dat zijn
            # twee voertuigen, geen dubbeltelling.
            lo, hi = -1e18, 1e18
            if self.DUP_AROUND is not None:
                lo = min(other.frame, ev.frame) - self.DUP_AROUND * fps
                hi = max(other.frame, ev.frame) + self.DUP_AROUND * fps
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
            hits = around = 0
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
                hit = inside > 0.7 and near
                hits += hit
                around += hit and lo <= f <= hi
            # Streng: een auto die naast of voor een vrachtwagen rijdt ligt ook vaak in diens kader. Zo'n auto
            # weggooien is een gemist voertuig, en dat is erger dan een dubbeltelling. Daarom moet het kleine
            # kader het grootste deel van de tijd op dezelfde plek staan, en bij een groot verschil in grootte
            # (auto tegenover vrachtwagen) nog vaker.
            need = 0.6 if float(np.median(ratios)) < 0.3 else 0.4
            if hits >= 3 and hits >= need * len(common) and around >= 1:
                return other, ob, other_travel
        return None
