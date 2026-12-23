"""Vangnet overdag: wat over de tellijn beweegt zonder dat het detectiemodel het telde.

Het detectiemodel mist soms een voertuig dat voor een mens goed te zien is: achter een reling, in overbelicht
beeld, of zo dichtbij dat het maar half in beeld past (gemeten op een weg achter een reling: 10 van de 29
gemist). Wat het model ook doet, een voertuig dat de tellijn passeert verandert de beeldpunten onder die lijn.
Dit bestand volgt per tellijn die beeldpunten in de tijd (een 'tijd-plak': rij = plaats op de lijn, kolom =
beeld), haalt de achtergrond eraf en zoekt de vlekken die overblijven. Een vlek waar het model al een telling
bij heeft valt weg. Een vlek zonder telling die net zo breed is als de voertuigen die het model op deze lijn
wel telde, is een gemist voertuig en komt erbij als telling met een twijfelvlag.

Het vangnet leert per opname zelf wat een voertuig op deze lijn is (hoe breed de vlek, op welk deel van de
lijn, welke rijrichting daar hoort) uit de tellingen van het model. Er is dus niets in te stellen. Het is de
tegenhanger voor daglicht van `nachtlicht.py`, dat in het donker de lampen op de tellijn telt.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .counting import CountLine, anchor

SAMPLES = 240        # hooguit zoveel meetpunten per tellijn
THICK = (-2, 0, 2)   # elk meetpunt is het gemiddelde van zoveel beeldpunten dwars op de lijn (ruis, regen)
BLOCK_S = 60.0       # de achtergrond wordt per blok van zoveel seconden bepaald ...
CONTEXT_S = 30.0     # ... met zoveel seconden ervoor erbij
DIFF = 35            # zoveel moet een beeldpunt van de achtergrond afwijken (0-255, grootste van de drie kleuren)
NOISE = 6.0          # ... en minstens zoveel keer de gewone schommeling op die plek van de lijn
CLOSE_S = 0.2        # gaten in de beweging tot zoveel seconden worden gedicht
CLOSE_T = 0.03       # ... en tot dit deel van de lijn
COVER_S = 0.2        # kaders van het model gelden zoveel seconden ruimer ...
COVER_T = 0.06       # ... en dit deel van de lijn ruimer: een kader ligt zelden precies om het voertuig
AROUND_X = 0.3       # naast het kader telt dit deel van de breedte nog mee (schaduw) ...
BELOW = 1.0          # ... en eronder dit deel van de hoogte (weerschijn op nat wegdek, schaduw)
TAIL_S = 2.0         # beweging die op dezelfde plek van de lijn zonder onderbreking aansluit op een kader, hoort tot
                     # zoveel seconden ervoor of erna nog bij dat voertuig (achterkant van een vrachtwagen, neus)
OPEN_S = 0.16        # wat na aftrek van de kaders overblijft moet minstens zo lang duren ...
OPEN_T = 0.05        # ... over minstens dit deel van de lijn (randjes naast een kader tellen niet)
SAME_TIME = 0.5      # twee vlekken die voor minstens dit deel van de kortste tegelijk voorbijkomen ...
SAME_GAP = 0.08      # ... met hooguit dit deel van de lijn ertussen, zijn één voertuig (reling of paal ervoor)
PIECE_S = 0.6        # stukken die binnen zoveel seconden van elkaar voorbijkomen ...
PIECE_T = 0.35       # ... met hooguit dit deel van de lijn ertussen, zijn één voertuig
MATCH_S = 0.4        # een telling tot zoveel seconden voor of na de vlek, op hetzelfde stuk van de lijn, hoort erbij
FOLLOW_S = 1.6       # een vlek die binnen zoveel seconden achter een geteld voertuig op dezelfde strook begint, is zijn
                     # kielzog (weerschijn van remlichten op nat wegdek, opspattend water) en geen tweede voertuig
ON_ROAD = 0.6        # een vlek ligt voor minstens dit deel op het stuk van de lijn waar het model voertuigen telde
                     # (een tellijn steekt vaak uit over berm, water of struiken, waar het altijd een beetje beweegt)
LEARN_MIN = 6        # vanaf zoveel getelde voertuigen op een lijn leert het vangnet hoe breed een voertuig daar is
WIDE = 0.5           # een gemist voertuig is minstens dit deel van de breedte van een smal geteld voertuig (20e percentiel)
WIDE_ABS = 0.12      # te weinig tellingen om van te leren: dan minstens dit deel van de lijn
WIDE_PX = 40         # ... en altijd minstens zoveel beeldpunten langs de lijn
SIDE = 14            # twee lijnen zoveel beeldpunten voor en achter de tellijn laten zien uit welke richting iets komt
LAG_S = 0.8          # ... binnen zoveel seconden verschil
MIN_S = 0.3          # ... en het duurt minstens zo lang
LONG_S = 20.0        # een vlek die langer duurt is geen passage (schaduw, wolk, stilstaand voertuig)
NET_HINT = "alleen beweging over de tellijn gezien, niet door het model herkend"


@dataclass
class Passage:
    line: int           # index van de tellijn
    frame: int          # beeld waarop de voorkant van de vlek de lijn bereikt (plus een korte aanloop)
    f0: int
    f1: int
    t0: float           # plaats op de lijn, 0 = begin, 1 = einde
    t1: float
    area: int
    width: float = 0.0  # breedte van de vlek langs de lijn (deel van de lijn), zoals het vangnet die meet
    way: int = 0        # +1 heen, -1 terug, 0 onbekend
    unsure: bool = False

    @property
    def t(self) -> float:
        return (self.t0 + self.t1) / 2


def motion(S: np.ndarray, fps: float) -> np.ndarray:
    """Waar wijkt de tijd-plak S (K x N x 3) af van de achtergrond van die plek op de lijn? Geeft een masker (K x N)."""
    K, N = S.shape[:2]
    S = S.astype(np.int16)
    D = S - np.median(S, axis=1, keepdims=True).astype(np.int16)
    # De camera stelt de belichting bij als er iets groots of fels in beeld komt: de hele lijn wordt dan tegelijk
    # iets lichter of donkerder. Die gezamenlijke verschuiving (de mediaan over de lijn, per beeld) gaat eraf.
    D = D - np.median(D.mean(axis=2), axis=0)[None, :, None].astype(np.int16)
    A = np.abs(D).max(axis=2)
    # Een plek waar het beeld van zichzelf onrustig is (struiken, water, grof beton met compressieruis) vraagt
    # een hogere drempel: zoveel keer de gewone schommeling van die plek.
    noise = 1.4826 * np.median(A, axis=1, keepdims=True)
    mask = (A > np.maximum(DIFF, NOISE * noise)).astype(np.uint8)
    kernel = np.ones((max(3, int(CLOSE_T * K) | 1), max(3, int(CLOSE_S * fps) | 1)), np.uint8)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel) > 0


def find_blobs(mask: np.ndarray, cover: np.ndarray, fps: float, first=None, last=None) -> list[tuple]:
    """Vlekken beweging waar het detectiemodel geen kader had. `mask`: beweging (K x N), `cover`: waar op dat
    moment een gevolgd kader over de lijn lag; `first` en `last`: het eerste en laatste beeld waarop elk spoor over
    de lijn lag (een spoor dat op de lijn begint of ophoudt, dekt het voertuig maar half). Geeft (eerste kolom, laatste kolom, t0, t1, oppervlak) per vlek."""
    K, N = mask.shape
    grow = np.ones((max(3, int(COVER_T * K) | 1), max(3, int(COVER_S * fps) | 1)), np.uint8)
    m8 = mask.astype(np.uint8)
    own = np.zeros_like(m8)
    for edge, anchor_x in ((first, 2), (last, 0)):      # begin van een spoor: terug in de tijd; einde: vooruit
        if edge is None:
            continue
        cur = cv2.dilate(edge.astype(np.uint8), grow) & m8
        step = np.ones((1, 3), np.uint8)
        step[0, anchor_x] = 0
        for _ in range(int(TAIL_S * fps)):
            cur = (cv2.dilate(cur, step) | cur) & m8
        own |= cur
    rest = (mask & ~(cv2.dilate(cover.astype(np.uint8), grow) > 0) & ~(own > 0)).astype(np.uint8)
    rest = cv2.morphologyEx(rest, cv2.MORPH_OPEN, np.ones((max(3, int(OPEN_T * K) | 1), max(3, int(OPEN_S * fps) | 1)), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(rest, connectivity=8)
    parts = sorted([int(x), int(x + w - 1), int(y), int(y + h), int(area)] for x, y, w, h, area in stats[1:])
    # Een reling of paal voor de lijn knipt één voertuig in stukken die tegelijk voorbijkomen: weer aan elkaar.
    merged: list[list] = []
    for q in parts:
        for m in merged:
            both = min(m[1], q[1]) - max(m[0], q[0]) + 1
            if both >= SAME_TIME * min(m[1] - m[0] + 1, q[1] - q[0] + 1) and q[2] <= m[3] + SAME_GAP * K and m[2] <= q[3] + SAME_GAP * K:
                m[0], m[1], m[2], m[3], m[4] = min(m[0], q[0]), max(m[1], q[1]), min(m[2], q[2]), max(m[3], q[3]), m[4] + q[4]
                break
        else:
            merged.append(list(q))
    return [(m[0], m[1], m[2] / K, m[3] / K, m[4]) for m in merged]


class MotionNet:
    """Verzamelt tijdens het verwerken de beeldpunten onder elke tellijn en zoekt er per blok de vlekken in."""

    def __init__(self, lines: list[CountLine], fps: float, shape: tuple[int, int]):
        self.fps = fps
        h, w = shape[:2]
        self.points, self.side_points = [], []
        for line in lines:
            p1, p2 = np.array(line.p1, float), np.array(line.p2, float)
            length = float(np.hypot(*(p2 - p1))) + 1e-9
            k = int(max(8, min(SAMPLES, length * 0.6)))
            normal = np.array([-(p2 - p1)[1], (p2 - p1)[0]]) / length
            base = p1[None] + np.linspace(0, 1, k)[:, None] * (p2 - p1)[None]
            pts = np.stack([base + o * normal[None] for o in THICK])          # (dik, k, 2)
            xs = np.clip(pts[..., 0].round().astype(int), 0, w - 1)
            ys = np.clip(pts[..., 1].round().astype(int), 0, h - 1)
            self.points.append((ys, xs))
            side = []
            for sign in (1, -1):        # +: de kant waar 'heen' naartoe rijdt
                q = base + sign * SIDE * normal[None]
                side.append((np.clip(q[:, 1].round().astype(int), 0, h - 1), np.clip(q[:, 0].round().astype(int), 0, w - 1)))
            self.side_points.append(side)
        self.cols: list[list[np.ndarray]] = [[] for _ in lines]
        self.spans: list[list[list]] = [[] for _ in lines]     # per lijn, per beeld: [(spoor, eerste meetpunt, laatste)]
        self.sides: list[list[np.ndarray]] = [[] for _ in lines]   # per lijn, per beeld: helderheid op de twee zijlijnen (2 x k)
        self.widths: list[dict[int, int]] = [{} for _ in lines]   # per lijn: spoor -> breedste stuk beweging onder zijn kader
        self.samples = [len(p[0][0]) for p in self.points]
        self.frames: list[int] = []
        self.done = 0                       # tot dit beeld zijn de vlekken al uitgegeven
        self.passages: list[Passage] = []

    def observe(self, idx: int, frame: np.ndarray, tracks=()):
        """Eén beeld, met (nummer, kader) van elk spoor dat het model op dit beeld zag."""
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        mid = len(THICK) // 2
        self.add(idx, [frame[ys, xs].mean(axis=0).astype(np.uint8) for ys, xs in self.points],
                 [spans(xs[mid], ys[mid], tracks) for ys, xs in self.points],
                 [np.stack([frame[ys, xs, 1] for ys, xs in side]) for side in self.side_points])

    def add(self, idx: int, columns: list, spans_: list, sides: list):
        """Eén beeld: per tellijn de kleuren van de meetpunten (k x 3), welke stukken onder een kader liggen en de
        helderheid op de twee zijlijnen (2 x k)."""
        for li, col in enumerate(columns):
            self.cols[li].append(col)
            self.spans[li].append(spans_[li])
            self.sides[li].append(sides[li])
        self.frames.append(idx)
        if len(self.frames) >= (BLOCK_S + CONTEXT_S) * self.fps:
            self._flush(False)

    def _flush(self, final: bool):
        if not self.frames:
            return
        frames = np.array(self.frames)
        keep_from = len(frames) if final else max(0, len(frames) - int(CONTEXT_S * self.fps))
        limit = frames[-1] + 1 if final else frames[keep_from]
        for li, cols in enumerate(self.cols):
            S = np.stack(cols, axis=1)
            K = S.shape[0]
            mask = motion(S, self.fps)
            cover = np.zeros(S.shape[:2], bool)
            edges: dict[int, list] = {}                 # spoor -> [eerste (kolom, r0, r1), laatste]
            for j, sp in enumerate(self.spans[li]):
                for t, r0, r1 in sp:
                    cover[r0:r1 + 1, j] = True
                    edges.setdefault(t, [(j, r0, r1), None])[1] = (j, r0, r1)
                    # Hoe breed is de beweging onder het kader van dit spoor? Daaruit blijkt hoe breed een
                    # voertuig op deze lijn is, in dezelfde maat als waarin de vlekken gemeten worden.
                    if frames[j] >= self.done:
                        self.widths[li][t] = max(self.widths[li].get(t, 0), int(mask[r0:r1 + 1, j].sum()))
            side = np.stack(self.sides[li], axis=2).astype(np.float32)          # 2 x k x beelden
            side = np.abs(side - np.median(side, axis=2, keepdims=True))
            first, last = np.zeros_like(cover), np.zeros_like(cover)
            for (j0, a0, a1), (j1, b0, b1) in edges.values():
                first[a0:a1 + 1, j0] = True
                last[b0:b1 + 1, j1] = True
            for a, b, t0, t1, area in find_blobs(mask, cover, self.fps, first, last):
                f0, f1 = int(frames[a]), int(frames[b])
                # Een vlek die tot in het stuk loopt dat blijft liggen komt in het volgende blok heel terug.
                if f0 < self.done or f0 >= limit or ((f1 >= limit or b == len(frames) - 1) and not final):
                    continue
                r0, r1 = int(t0 * K), max(int(t0 * K) + 1, int(t1 * K))
                width = float(mask[r0:r1, a:b + 1].sum(axis=0).max()) / K
                p = Passage(li, f0, f0, f1, t0, t1, area, width)
                p.way = _arrival(side[:, r0:r1], a, b, self.fps)
                self.passages.append(p)
        self.done = int(limit)
        for cols in self.cols + self.spans + self.sides:
            del cols[:keep_from]
        del self.frames[:keep_from]

    def vehicle_widths(self, li: int) -> dict[int, float]:
        """Per spoor de breedte van de beweging onder zijn kader op tellijn li, als deel van de lijn."""
        return {t: w / self.samples[li] for t, w in self.widths[li].items()}

    def finish(self) -> list[Passage]:
        self._flush(True)
        self.passages.sort(key=lambda p: (p.frame, p.line))
        return self.passages


def _arrival(side: np.ndarray, a: int, b: int, fps: float) -> int:
    """Rijrichting van een vlek: op welke zijlijn komt de beweging het eerst? `side`: afwijking van de achtergrond
    op de twee zijlijnen (2 x meetpunten x beelden), a..b de kolommen van de vlek. +1 heen, -1 terug, 0 onduidelijk."""
    lag = max(2, int(LAG_S * fps))
    lo, hi = max(0, a - lag), min(side.shape[2], b + lag + 1)
    plus, minus = side[0, :, lo:hi].mean(axis=0), side[1, :, lo:hi].mean(axis=0)
    plus, minus = plus - plus.mean(), minus - minus.mean()
    if len(plus) < 6 or plus.std() < 1e-3 or minus.std() < 1e-3:
        return 0
    best, score = 0, -1e18
    for k in range(-lag, lag + 1):          # k > 0: de plus-kant komt k beelden later dan de min-kant
        x, y = (minus[:len(minus) - k], plus[k:]) if k >= 0 else (minus[-k:], plus[:len(plus) + k])
        if len(x) < 4:
            continue
        c = float((x * y).mean())
        if c > score:
            best, score = k, c
    return 1 if best > 0 else -1 if best < 0 else 0


def spans(xs: np.ndarray, ys: np.ndarray, tracks) -> list[tuple[int, int, int]]:
    """Per spoor het stuk van de meetpunten (xs, ys) dat in zijn kader ligt: (spoor, eerste, laatste)."""
    out = []
    for t, b in tracks:
        # Schaduw en weerschijn op nat wegdek vallen net buiten het kader, vooral eronder: dat hoort er ook bij.
        w, h = b[2] - b[0], b[3] - b[1]
        inside = np.flatnonzero((xs >= b[0] - AROUND_X * w) & (xs <= b[2] + AROUND_X * w) & (ys >= b[1]) & (ys <= b[3] + BELOW * h))
        if len(inside):
            out.append((int(t), int(inside[0]), int(inside[-1])))
    return out


def _span(line: CountLine, box) -> tuple[float, float]:
    """Het stuk van de tellijn (0-1) waar het kader overheen ligt."""
    (x1, y1), (x2, y2) = line.p1, line.p2
    d2 = (x2 - x1) ** 2 + (y2 - y1) ** 2 + 1e-9
    ts = [((cx - x1) * (x2 - x1) + (cy - y1) * (y2 - y1)) / d2
          for cx in (box[0], box[2]) for cy in (box[1], box[3])]
    return min(ts), max(ts)


def _line_events(events: list, lines: list[CountLine]) -> dict[int, list]:
    """Tellingen per tellijn: (beeld, t0, t1, t van het voetpunt, richting, telling)."""
    out: dict[int, list] = {i: [] for i in range(len(lines))}
    for e in events:
        if not e.box:
            continue
        for li, line in enumerate(lines):
            if e.stream.startswith(line.name + " ("):
                t0, t1 = _span(line, e.box)
                ta, _ = _span(line, [*anchor(e.box), *anchor(e.box)])
                way = 1 if "heen" in e.stream else -1 if "terug" in e.stream else 0
                out[li].append((e.frame, t0, t1, ta, way, e))
    return out


def _together(passages: list[Passage], fps: float) -> list[Passage]:
    """Stukken van één voertuig weer bij elkaar: vlekken die (bijna) tegelijk en dicht bij elkaar op de lijn
    voorbijkomen. Een onrustige strook op de lijn of een kader dat maar een deel van het voertuig dekte knipt een
    voertuig in stukken; elk stuk apart tellen geeft dubbeltellingen."""
    out: list[Passage] = []
    for p in sorted(passages, key=lambda p: p.f0):
        for c in out:
            if p.f0 <= c.f1 + PIECE_S * fps and c.f0 <= p.f1 + PIECE_S * fps and p.t0 <= c.t1 + PIECE_T and c.t0 <= p.t1 + PIECE_T:
                apart = p.t0 >= c.t1 or c.t0 >= p.t1
                c.width = min(1.0, c.width + p.width) if apart else max(c.width, p.width)
                c.f0, c.f1, c.t0, c.t1, c.area = min(c.f0, p.f0), max(c.f1, p.f1), min(c.t0, p.t0), max(c.t1, p.t1), c.area + p.area
                c.frame = c.f0
                c.way = c.way or p.way
                break
        else:
            out.append(Passage(p.line, p.frame, p.f0, p.f1, p.t0, p.t1, p.area, p.width, p.way, p.unsure))
    return out


def unmatched(passages: list[Passage], events: list, lines: list[CountLine], fps: float, vehicle=None,
              widths: list | None = None):
    """De vlekken die een gemist voertuig zijn: geen telling op die plek en dat moment, en zo breed als een
    voertuig op die lijn. `events`: alle tellingen van het model, ook de niet meegetelde. `vehicle(telling)` zegt
    of een telling een auto, bus of vrachtwagen is (daaruit leert het vangnet de breedte; standaard: alle).
    Geeft (passages, tellingen die vervallen). Die laatste zijn 'personen' die het model zag in een vlek van
    voertuigformaat: een stuk van het gemiste voertuig tussen de spijlen van een reling, geen voetganger."""
    per_line = _line_events(events, lines)
    out, replaced = [], []
    pad = MATCH_S * fps
    for li in range(len(lines)):
        evs = per_line[li]
        (x1, y1), (x2, y2) = lines[li].p1, lines[li].p2
        length = float(np.hypot(x2 - x1, y2 - y1)) + 1e-9
        known = widths[li] if widths else {}
        seen = [known[e[5].track_id] for e in evs if (vehicle is None or vehicle(e[5])) and known.get(e[5].track_id, 0) > 0]
        need = max(WIDE_PX / length, WIDE * float(np.quantile(seen, 0.2)) if len(seen) >= LEARN_MIN else WIDE_ABS)
        road = np.zeros(200, bool)                # het stuk van de lijn waar getelde voertuigen overheen gingen
        solid_evs = [e for e in evs if e[5].counted and (vehicle is None or vehicle(e[5]))]
        for e in solid_evs:
            road[int(np.clip(e[1], 0, 1) * 199):int(np.clip(e[2], 0, 1) * 199) + 1] = True
        for p in _together([p for p in passages if p.line == li], fps):
            if p.width < need or not MIN_S * fps <= p.f1 - p.f0 + 1 <= LONG_S * fps:
                continue
            if len(solid_evs) >= LEARN_MIN and road[int(p.t0 * 199):int(p.t1 * 199) + 1].mean() < ON_ROAD:
                continue
            hits = [e for e in evs if p.f0 - pad <= e[0] <= p.f1 + pad and p.t0 <= e[3] <= p.t1]
            solid = [e for e in hits if vehicle is None or vehicle(e[5])]
            wake = [e for e in evs if p.f0 - FOLLOW_S * fps <= e[0] <= p.f0 + pad
                    and min(e[2], p.t1) - max(e[1], p.t0) >= 0.3 * (p.t1 - p.t0) and e[5].counted and (vehicle is None or vehicle(e[5]))]
            if solid or wake:
                continue
            replaced += [e[5] for e in hits]
            # Rijrichting: de richting van de getelde voertuigen die op dit deel van de lijn reden.
            near = sorted((abs(e[3] - p.t), e[4]) for e in evs if e[4] and p.t0 - 0.05 <= e[3] <= p.t1 + 0.05)[:7]
            score = sum(w for _, w in near)
            lane = 1 if score > 0 else -1 if score < 0 else 0
            # De beweging zelf (welke zijlijn het eerst) gaat voor; zegt die niets, dan de rijstrook.
            p.unsure = p.way == 0 or (lane != 0 and lane != p.way)
            p.way = p.way or lane
            out.append(p)
    out.sort(key=lambda p: (p.frame, p.line))
    return out, replaced


def net_box(line: CountLine, p: Passage, shape) -> list[float]:
    """Een kader rond het stuk van de lijn waar de vlek overheen ging, voor het plaatje in het controlescherm."""
    h, w = shape[:2]
    (x1, y1), (x2, y2) = line.p1, line.p2
    ax, ay = x1 + p.t0 * (x2 - x1), y1 + p.t0 * (y2 - y1)
    bx, by = x1 + p.t1 * (x2 - x1), y1 + p.t1 * (y2 - y1)
    size = max(60.0, float(np.hypot(bx - ax, by - ay)))
    cx, cy = (ax + bx) / 2, (ay + by) / 2
    return [max(0.0, cx - 0.75 * size), max(0.0, cy - 0.9 * size), min(float(w), cx + 0.75 * size), min(float(h), cy + 0.6 * size)]
