"""Afslagbewegingen op een kruispunt of rotonde: van welke arm naar welke arm reed een voertuig?

Op elke arm ligt een tellijn. Een voertuig dat eerst lijn A en later lijn B kruist, telt als beweging 'A → B'.
Op een kruispunt raakt de tracker een voertuig vaker kwijt dan op een rechte weg: het verdwijnt achter een
vrachtwagen, een paal of een wachtrij en krijgt daarna een nieuw spoor. Zonder maatregelen levert dat twee halve
tellingen op, elk met maar één gekruiste lijn. Daarom gebeurt hier het volgende:

1. Sporen die op elkaar aansluiten (het ene houdt op, het andere begint kort daarna op de plek waar het eerste
   voertuig dan zou zijn) worden aan elkaar geknoopt tot één rit.
2. Van elke rit worden de gekruiste lijnen op volgorde gezet: de eerste is de herkomst, de laatste de bestemming.
3. Een rit die maar één lijn kruiste (het voertuig kwam in beeld of verdween midden op het kruispunt) wordt eerst
   gekoppeld aan een losse rit die erbij past (binnengekomen + vertrokken). Lukt dat niet, dan wordt het
   ontbrekende eind geschat uit de rijlijnen van voertuigen die wel volledig zijn gevolgd, en krijgt de telling
   een twijfelvlag.
"""
from __future__ import annotations

from collections import Counter as Tally, defaultdict  # noqa: F401
from types import SimpleNamespace
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

ARROW = " → "
UNKNOWN = "onbekend"
GUESS_DEST = "bestemming geschat (spoor hield op midden op het kruispunt)"
GUESS_ORIGIN = "herkomst geschat (spoor begon midden op het kruispunt)"
PAIRED = "spoor onderbroken, twee stukken aan elkaar gekoppeld"
UTURN = "gekeerd op het kruispunt"


def split_stream(stream: str) -> tuple[str, str] | None:
    """('A', 'B') voor een stroom 'A → B', anders None."""
    if ARROW in stream:
        a, b = stream.split(ARROW, 1)
        return a, b
    return None


def _anchor(box):
    return ((box[0] + box[2]) / 2.0, float(box[3]))


def _centre(box):
    return np.array([(box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0])


def _size(box) -> float:
    return float(np.sqrt(max(1.0, (box[2] - box[0]) * (box[3] - box[1]))))


def crossings_of(history, lines, end_tolerance: float = 0.5):
    """Alle lijnkruisingen van een rit, op volgorde: (beeld, lijn, richting, kader, index, langs het lijneinde).

    Zelfde regels als bij een gewone tellijn: trillen rond de lijn telt niet opnieuw; pas als het voertuig er
    duidelijk vandaan is geweest, is opnieuw kruisen een nieuwe kruising."""
    out = []
    state = {l.name: [0.0, False] for l in lines}
    for k in range(1, len(history)):
        box = history[k][1]
        a, b = _anchor(history[k - 1][1]), _anchor(box)
        away = max(20.0, 0.6 * float(box[3] - box[1]))
        beside = None
        new = False
        for line in lines:
            st = state[line.name]
            st[0] = max(st[0], line.distance(a))
            changed = (line.side(a) > 0) != (line.side(b) > 0)
            d = line.crossed(a, b)
            if d:
                if not st[1] or st[0] >= away:
                    out.append((history[k][0], line.name, d, [float(v) for v in box], k, False))
                    st[1] = True
                    new = True
            elif changed and end_tolerance > 0 and (not st[1] or st[0] >= away):
                d2, over = line.passed_beside(a, b)
                if d2 and over <= end_tolerance * float(box[2] - box[0]) and (beside is None or over < beside[0]):
                    beside = (over, line, d2)
            if changed and not (beside is not None and beside[1] is line):
                st[0] = 0.0
        if beside is not None and not new:
            _, line, d2 = beside
            out.append((history[k][0], line.name, d2, [float(v) for v in box], k, True))
            state[line.name] = [0.0, True]
        elif beside is not None:
            state[beside[1].name][0] = 0.0
    return out


@dataclass
class Ride:
    """Eén of meer aan elkaar geknoopte sporen van (naar we aannemen) hetzelfde voertuig."""
    ids: list
    history: list
    joins: int = 0                 # aantal keer dat een onderbroken spoor is doorgeknoopt
    longest_gap: int = 0           # langste onderbreking, in beelden
    crossings: list = field(default_factory=list)

    @property
    def start(self) -> int:
        return self.history[0][0]

    @property
    def end(self) -> int:
        return self.history[-1][0]


def _motion(history, fps: float, tail: bool):
    """Plek (midden van het kader), snelheid in beeldpunten per beeld en grootte aan het begin of eind van een spoor."""
    edge = history[-1][0] if tail else history[0][0]
    near = [o for o in history if abs(o[0] - edge) <= fps]
    # Verdwijnt een voertuig achter iets (of komt het erachter vandaan), dan krimpt het kader in de laatste
    # beelden: die zeggen niets over plek, grootte of richting. Reken met de beelden waarop het nog heel was.
    med = float(np.median([_size(o[1]) for o in near]))
    whole = [o for o in near if _size(o[1]) >= 0.7 * med]
    h = whole[-6:] if tail else whole[:6]
    c = np.array([_centre(o[1]) for o in h])
    f = np.array([o[0] for o in h], float)
    if len(h) >= 2 and f[-1] > f[0]:
        v = (c[-1] - c[0]) / (f[-1] - f[0])
    else:
        v = np.zeros(2)
    ref = h[-1] if tail else h[0]
    at = _centre(ref[1]) + v * (edge - ref[0])          # doorgerekend naar het echte eind (of begin) van het spoor
    return at, v, float(np.median([_size(o[1]) for o in h]))


def same_vehicle(a_hist, b_hist) -> bool:
    """Lagen deze twee sporen, zolang ze samen liepen, op hetzelfde voertuig (het ene kader in het andere)?"""
    boxes = {o[0]: o[1] for o in a_hist}
    n = inside = 0
    for o in b_hist:
        a = boxes.get(o[0])
        if a is None:
            continue
        b = o[1]
        n += 1
        iw, ih = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
        small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
        inside += iw > 0 and ih > 0 and iw * ih >= 0.5 * small
    return n >= 3 and inside >= 0.7 * n


class Stitcher:
    """Knoopt sporen aan elkaar. `gap_s`: langste onderbreking die nog wordt overbrugd."""

    def __init__(self, gap_s: float = 4.0, max_cost: float = 1.2, max_reach: float = 3.0, overlap_s: float = 1.0):
        self.gap_s, self.max_cost, self.max_reach, self.overlap_s = gap_s, max_cost, max_reach, overlap_s

    def cost(self, a_hist, b_hist, fps: float) -> float | None:
        """Hoe slecht past het begin van spoor b op het eind van spoor a? None = kan niet hetzelfde voertuig zijn.
        De fout is de afstand tussen de verwachte en de gevonden plek, in kadergroottes."""
        gap = b_hist[0][0] - a_hist[-1][0]
        if gap > self.gap_s * fps:
            return None
        if gap < 1:
            # Overdracht met overlap: het nieuwe spoor begon al terwijl het oude nog een paar beelden doorliep.
            # Alleen als het nieuwe spoor begint op de plek waar het oude op dat moment was, en daarna verder loopt.
            if gap < -self.overlap_s * fps or b_hist[-1][0] <= a_hist[-1][0] or b_hist[0][0] <= a_hist[0][0]:
                return None
            ref = next((o for o in reversed(a_hist) if o[0] <= b_hist[0][0]), None)
            if ref is None:
                return None
            a, b = ref[1], b_hist[0][1]
            iw, ih = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
            small = min(_size(a), _size(b)) ** 2
            if iw <= 0 or ih <= 0 or iw * ih < 0.5 * small:
                return None                      # het ene kader moet grotendeels in het andere liggen
            return float(np.hypot(*(_centre(a) - _centre(b)))) / ((_size(a) + _size(b)) / 2)
        ca, va, sa = _motion(a_hist, fps, True)
        cb, vb, sb = _motion(b_hist, fps, False)
        ratio = sa / sb
        slack = 1.0 + gap / fps
        if not (1 / (1.6 * slack) <= ratio <= 1.6 * slack):
            return None
        size = (sa + sb) / 2
        # Twee voertuigen die elkaar tegemoet rijden zijn nooit hetzelfde voertuig.
        na, nb = float(np.hypot(*va)), float(np.hypot(*vb))
        if na > 0.02 * size and nb > 0.02 * size and float(np.dot(va, vb)) / (na * nb) < 0.0:
            return None
        # Verder dan een paar voertuiglengtes vooruit of terug rekenen is gokken: dan is het voertuig zo lang uit
        # beeld geweest dat een ander voertuig net zo goed past.
        reach = self.max_reach * size
        da, db = va * gap, vb * gap
        if float(np.hypot(*da)) > reach and float(np.hypot(*db)) > reach:
            return None
        da = da * min(1.0, reach / (float(np.hypot(*da)) + 1e-9))
        db = db * min(1.0, reach / (float(np.hypot(*db)) + 1e-9))
        fwd = float(np.hypot(*(ca + da - cb)))            # vooruit vanaf het eind van a
        bwd = float(np.hypot(*(cb - db - ca)))            # achteruit vanaf het begin van b
        mid = float(np.hypot(*(ca + da / 2 - (cb - db / 2))))
        still = float(np.hypot(*(ca - cb))) + 0.15 * size * gap / fps      # stilstaand (wachtrij)
        err = min(max(fwd, bwd), mid, still) / size
        limit = self.max_cost * (0.6 + 0.4 * min(gap / fps, 2.5))
        return float(err) if err <= limit else None

    def join(self, tracks, fps: float, left=None) -> list[Ride]:
        """Maakt ritten van afgesloten sporen (elk met .id en .history). `left(spoor)` zegt of het voertuig het
        kruispunt al heeft verlaten: zo'n spoor krijgt geen vervolg (anders wordt een vertrekkend voertuig in
        de verte aan een tegenligger geknoopt)."""
        tracks = sorted(tracks, key=lambda t: t.history[0][0])
        n = len(tracks)
        if n == 0:
            return []
        big = 1e6
        cost = np.full((n, n), big)
        ends = np.array([t.history[-1][0] for t in tracks])
        starts = np.array([t.history[0][0] for t in tracks])
        # Een voetganger wordt geen auto: zulke sporen horen nooit bij dezelfde rit (COCO: 0 = persoon,
        # 2/5/7 = auto/bus/vrachtwagen). Fiets en motor mogen wel: de berijder wordt vaak los als persoon gezien.
        kind = []
        for t in tracks:
            cls = [o[3] for o in t.history if len(o) > 3]
            top = max(set(cls), key=cls.count) if cls else -1
            kind.append(0 if top == 0 else 1 if top in (2, 5, 7) else -1)
        for i in range(n):
            if left is not None and left(tracks[i]):
                continue
            lo = np.searchsorted(starts, ends[i] - self.overlap_s * fps)
            hi = np.searchsorted(starts, ends[i] + self.gap_s * fps, side="right")
            for j in range(lo, hi):
                if j != i and not (kind[i] >= 0 and kind[j] >= 0 and kind[i] != kind[j]):
                    c = self.cost(tracks[i].history, tracks[j].history, fps)
                    if c is not None:
                        cost[i, j] = c
        nxt = {}
        if (cost < big).any():
            rows, cols = linear_sum_assignment(cost)
            nxt = {r: c for r, c in zip(rows, cols) if cost[r, c] < big}
        has_prev = set(nxt.values())
        rides = []
        for i in range(n):
            if i in has_prev:
                continue
            ids, hist, joins, k, longest = [tracks[i].id], list(tracks[i].history), 0, i, 0
            while k in nxt:
                k = nxt[k]
                ids.append(tracks[k].id)
                longest = max(longest, tracks[k].history[0][0] - hist[-1][0])
                hist.extend(o for o in tracks[k].history if o[0] > hist[-1][0])
                joins += 1
            rides.append(Ride(ids, hist, joins, longest))
        return rides


class Clutter:
    """Leert vaste kaders: plekken waar het model steeds hetzelfde kader geeft zonder dat er iets rijdt. Dat is een
    geparkeerde auto (bijna elk beeld, hoge score) of iets dat op een voertuig lijkt (een middeneiland met
    beplanting, een bord: zwakke score, maar seconden achter elkaar op precies dezelfde plek). Een spoor dat op
    zo'n kader ligt, zegt niets over waar het voertuig is."""

    SPAN_S = 45.0         # pas na zo lang telt een plek als vast: een wachtend voertuig staat er korter
    RUN_S = 1.0           # zo lang aaneen gezien telt als 'staat stil' (een passerend voertuig is eerder weg)
    STILL_S = 5.0         # zoveel stilstaande tijd in totaal
    BUCKET_S = 5.0        # of: in zoveel losse tijdvakken van deze lengte teruggekomen (een zwak kader flikkert)
    BUCKETS = 8
    WEAK = 0.25           # gemiddelde score daaronder: geen echt voertuig
    PRESENT = 0.5         # of: in minstens dit deel van de beelden gezien (geparkeerd)
    IOU = 0.7

    def __init__(self):
        self.box = np.zeros((0, 4))
        self.first = np.zeros(0)        # beeld waarin de plek het eerst is gezien
        self.last = np.zeros(0)
        self.first_call = np.zeros(0)
        self.last_call = np.zeros(0)
        self.count = np.zeros(0)
        self.run = np.zeros(0)
        self.still = np.zeros(0)
        self.score = np.zeros(0)
        self.buckets = np.zeros(0)
        self.calls = 0
        self.version = 0
        self._static = np.zeros((0, 4))

    @staticmethod
    def iou(box, boxes):
        iw = np.minimum(box[2], boxes[:, 2]) - np.maximum(box[0], boxes[:, 0])
        ih = np.minimum(box[3], boxes[:, 3]) - np.maximum(box[1], boxes[:, 1])
        inter = np.clip(iw, 0, None) * np.clip(ih, 0, None)
        return inter / ((box[2] - box[0]) * (box[3] - box[1]) + (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
                        - inter + 1e-9)

    def update(self, frame_idx: int, fps: float, boxes, scores) -> None:
        self.calls += 1
        per_s = max(1.0, fps)           # beelden per seconde
        for b, sc in zip(np.asarray(boxes, float).reshape(-1, 4), np.asarray(scores, float).reshape(-1)):
            k = -1
            if len(self.box):
                io = self.iou(b, self.box)
                k = int(np.argmax(io))
                if io[k] < self.IOU:
                    k = -1
            if k < 0:
                self.box = np.vstack([self.box, b])
                for name, v in (("first", frame_idx), ("last", frame_idx), ("first_call", self.calls),
                                ("last_call", self.calls), ("count", 1), ("run", 1), ("still", 0), ("score", sc),
                                ("buckets", 1)):
                    setattr(self, name, np.append(getattr(self, name), v))
                continue
            if self.last_call[k] == self.calls:
                continue                # al een kader op deze plek in dit beeld
            self.run[k] = self.run[k] + 1 if self.calls - self.last_call[k] <= 3 else 1
            step = (frame_idx - self.first[k]) / max(1.0, self.calls - self.first_call[k])     # beelden per aanroep
            if self.run[k] * step >= self.RUN_S * per_s:
                self.still[k] += step
            if frame_idx // (self.BUCKET_S * per_s) != self.last[k] // (self.BUCKET_S * per_s):
                self.buckets[k] += 1
            self.box[k] = 0.9 * self.box[k] + 0.1 * b
            self.score[k] = (self.score[k] * self.count[k] + sc) / (self.count[k] + 1)
            self.count[k] += 1
            self.last[k], self.last_call[k] = frame_idx, self.calls
        if self.calls % 50 == 0:
            self._refresh(frame_idx, per_s)

    def _refresh(self, frame_idx: int, per_s: float) -> None:
        span = self.last - self.first
        present = self.count / np.maximum(1.0, self.last_call - self.first_call + 1)
        weak = (self.score < self.WEAK) & ((self.still >= self.STILL_S * per_s) | (self.buckets >= self.BUCKETS))
        static = (span >= self.SPAN_S * per_s) & (weak | (present >= self.PRESENT))
        new = self.box[static]
        if len(new) != len(self._static) or (len(new) and not np.allclose(new, self._static, atol=8)):
            self._static, self.version = new.copy(), self.version + 1
        # Opruimen: plekken die lang niet meer zijn gezien en nooit vast werden.
        keep = static | (self.last >= frame_idx - 30 * per_s)
        if not keep.all():
            for name in ("first", "last", "first_call", "last_call", "count", "run", "still", "score", "buckets"):
                setattr(self, name, getattr(self, name)[keep])
            self.box = self.box[keep]

    def on(self, boxes) -> np.ndarray:
        """Per kader: ligt het op een vaste plek?"""
        boxes = np.asarray(boxes, float).reshape(-1, 4)
        hit = np.zeros(len(boxes), bool)
        for s in self._static:
            hit |= self.iou(s, boxes) >= 0.6
        return hit


@dataclass
class Movement:
    ride: Ride
    origin: str
    destination: str
    first: tuple                   # kruising waarop de telling wordt vastgelegd (tijdstip, kader)
    last: tuple
    reasons: list = field(default_factory=list)
    history: list = field(default_factory=list)   # het deel van de rit dat bij deze beweging hoort

    @property
    def stream(self) -> str:
        return f"{self.origin}{ARROW}{self.destination}"


class Junction:
    """Bepaalt de bewegingen uit ritten. Onthoudt de rijlijnen van volledig gevolgde voertuigen om bij een
    onvolledige rit het ontbrekende eind te schatten."""

    PAIR_S = 90.0         # een binnenkomst wacht zo lang op een bijpassend vertrek (wachtrij voor het kruispunt)
    LEARN_FIRST = 30      # zoveel volledige ritten afwachten voordat een onbekend eind als 'losse tellijn' telt
    MIN_MOVE = 1.5        # een rit moet minstens zoveel kadergroottes afleggen om te tellen
    PARKED_S = 2.0        # zo lang stil aan het begin van een spoor: stond op een geparkeerd voertuig
    HOP_S = 3.0           # uit en binnen die tijd over dezelfde arm weer in: het kader sprong over
    OVERLAP_S = 2.0       # zoveel mogen twee halve ritten van hetzelfde voertuig elkaar in tijd overlappen
    JUMP_S = 0.6          # zo lang geen waarneming en dan verder weg dan JUMP_SIZES kadergroottes: spoor knippen
    JUMP_SIZES = 2.0
    PARKED_HALF_S = 6.0   # een halve rit die zo lang duurde en vooral stilstond telt niet
    PARKED_HALF_SHARE = 0.7
    HEADWAY_S = 0.4       # korter na elkaar op dezelfde plek over dezelfde lijn kan niet: zelfde voertuig
    PAIR_MOVING_S = 8.0   # voor een voertuig dat reed toen het uit beeld raakte
    LONG_GAP_S = 1.5      # een overbrugde onderbreking langer dan dit wordt ter controle aangeboden
    GUESS_MAX = 1.5       # grootste afstand (in kadergroottes) tot een bekende rijlijn waarbij nog geschat wordt

    def __init__(self, lines, end_tolerance: float = 0.5, stitcher: Stitcher | None = None):
        self.lines = list(lines)
        self.end_tolerance = end_tolerance
        self.stitcher = stitcher or Stitcher()
        self.clutter = Clutter()
        self._clean: dict[int, tuple] = {}
        mids = np.array([[(l.p1[0] + l.p2[0]) / 2, (l.p1[1] + l.p2[1]) / 2] for l in self.lines]) if self.lines else np.zeros((1, 2))
        self.centre = mids.mean(axis=0)
        self._by_name = {l.name: l for l in self.lines}
        self._left: dict[int, tuple] = {}
        self._halves: list = []            # halve ritten van de laatste seconden (tegen dubbele kaders)
        self._open: list = []              # binnenkomsten die nog op een vertrek wachten
        self._deferred: list = []          # vertrekken die wachten tot er rijlijnen bekend zijn
        self._full: list = []              # de laatste volledig gevolgde bewegingen
        self._paths: dict[tuple, list] = defaultdict(list)          # (herkomst, bestemming) -> rijlijnen
        self._count: Tally = Tally()

    # --- richting van een kruising: het kruispunt op of af? ---
    def inward(self, line_name: str, direction: int) -> bool:
        """Rijdt een voertuig met deze kruising het kruispunt op? Het kruispunt ligt aan de kant van de lijn waar
        het midden van alle armen ligt."""
        line = self._by_name[line_name]
        return (line.side(self.centre) > 0) == (direction > 0)

    def _learn(self, m: Movement):
        self._full.append(m)
        if len(self._full) > 150:
            self._full.pop(0)
        pts = np.array([_anchor(o[1]) for o in m.history])
        step = max(1, len(pts) // 40)
        key = (m.origin, m.destination)
        self._count[key] += 1
        self._paths[key].append(pts[::step])
        if len(self._paths[key]) > 25:
            self._paths[key].pop(0)

    def has_left(self, track) -> bool:
        """Was de laatste kruising van dit spoor een vertrek van het kruispunt?"""
        n = (track.history[0][0], len(track.history))      # een geknipt spoor heeft meer stukken met hetzelfde nummer
        hit = self._left.get(track.id)
        if hit is None or hit[0] != n:
            cr = crossings_of(track.history, self.lines, 0.0)
            hit = (n, bool(cr) and not self.inward(cr[-1][1], cr[-1][2]))
            if len(self._left) > 20000:
                self._left.clear()
            self._left[track.id] = hit
        return hit[1]

    def rides(self, tracks, fps: float) -> list[Ride]:
        self.fps = fps
        moving = []
        for t in tracks:
            pieces = [piece for part in self._off_clutter(t) for piece in self._split(part)]
            whole = len(pieces) == 1
            for piece in pieces:
                clean = self._despike(piece)
                whole = whole and len(clean) == len(piece)
                if len(clean) < 2:
                    continue
                h = self._drop_parked(clean)
                pts = np.array([_anchor(o[1]) for o in h])
                size = float(np.median([_size(o[1]) for o in h]))
                if len(h) >= 2 and self._moved(pts) >= self.MIN_MOVE * size:
                    moving.append(t if whole and len(h) == len(t.history) else SimpleNamespace(id=t.id, history=h))
        rides = self.stitcher.join(moving, fps, self.has_left)
        for r in rides:
            if r.joins:                 # een geparkeerd kader kan ook vooraan een aaneengeknoopte rit hangen
                r.history = self._drop_parked(r.history)
        return rides

    SPIKE = 1.5           # zoveel breder of hoger dan de beelden eromheen: kader over twee voertuigen heen
    SPIKE_WINDOW = 10

    def _despike(self, history):
        """Laat waarnemingen weg waarin het kader ineens veel breder of hoger is dan in de beelden eromheen: het
        model trok dan één kader om twee voertuigen. Het midden van zo'n kader verspringt en kan een armlijn
        kruisen die het voertuig niet kruiste."""
        n = len(history)
        if n < 5:
            return history
        box = np.array([o[1] for o in history], float)
        k = self.SPIKE_WINDOW
        spike = np.zeros(n, bool)
        for side in (box[:, 2] - box[:, 0], box[:, 3] - box[:, 1]):
            around = np.lib.stride_tricks.sliding_window_view(np.pad(side, k, constant_values=np.nan), 2 * k + 1)
            spike |= side > self.SPIKE * np.nanmedian(around, axis=1)
        if not spike.any():
            return history
        keep = [o for o, bad in zip(history, spike) if not bad]
        return keep if len(keep) < n else history

    def _off_clutter(self, track):
        """Het spoor zonder de waarnemingen op een vast kader (middeneiland, geparkeerde auto). Lag het er langer
        dan JUMP_S op, dan is niet meer zeker dat het daarna nog hetzelfde voertuig volgt: het spoor wordt daar
        geknipt en het aaneenknopen beslist of de stukken bij elkaar horen."""
        h = track.history
        if not len(self.clutter._static) or len(h) < 2:
            return [h]
        key = (len(h), self.clutter.version)
        hit = self._clean.get(track.id)
        if hit is not None and hit[0] == key:
            return hit[1]
        on = self.clutter.on([o[1] for o in h])
        # Alleen een kader dat op de vaste plek blijft liggen telt: een voertuig dat vóór een geparkeerde auto langs
        # rijdt, ligt er ook even op, maar rijdt door.
        i = 0
        while i < len(h):
            if not on[i]:
                i += 1
                continue
            k = i
            while k + 1 < len(h) and on[k + 1]:
                k += 1
            ca, cb = _centre(h[i][1]), _centre(h[k][1])
            stays = h[k][0] - h[i][0] >= self.JUMP_S * self.fps \
                and float(np.hypot(*(cb - ca))) < 0.3 * _size(h[i][1])
            # Een spoor dat op de vaste plek begon, of er met zwakke score op lag, volgde daar geen voertuig: het
            # eind van zo'n stuk schuift al mee met het voertuig waar het kader op overspringt.
            if not stays and (i == 0 or float(np.mean([o[2] for o in h[i:k + 1]])) < Clutter.WEAK):
                stays = self._stays(h[i:k + 1])
            if not stays:
                on[i:k + 1] = False
            i = k + 1
        parts, cur, since = [], [], None
        for o, bad in zip(h, on):
            if bad:
                since = o[0] if since is None else since
                continue
            if since is not None and cur:
                parts.append(cur)
                cur = []
            since = None
            cur.append(o)
        if cur:
            parts.append(cur)
        parts = parts if on.any() else [h]
        if len(self._clean) > 20000:
            self._clean.clear()
        self._clean[track.id] = (key, parts)
        return parts

    def _stays(self, run) -> bool:
        """Lag het kader ergens in dit stuk minstens JUMP_S stil? Het eind van zo'n stuk schuift al mee met het
        voertuig waar het kader op overspringt, dus begin en eind vergelijken is niet genoeg."""
        need = self.JUMP_S * self.fps
        if run[-1][0] - run[0][0] < need:
            return False
        frames = np.array([o[0] for o in run])
        pts = np.array([_centre(o[1]) for o in run])
        j = 0
        for i in range(len(run)):
            while j < len(run) and frames[j] - frames[i] < need:
                j += 1
            if j >= len(run):
                break
            reach = 0.3 * _size(run[i][1])
            if float(np.max(np.hypot(*(pts[i:j + 1] - pts[i]).T))) < reach:
                return True
        return False

    def _split(self, history):
        """Knipt een spoor waar het kader na een tijd zonder waarneming ver weg weer opduikt. De volger heeft het
        dan op goed geluk aan een andere detectie gehangen (een bord, een geparkeerde auto); de rechte lijn
        ertussen zou een armlijn kruisen die het voertuig nooit kruiste. Of de stukken toch bij elkaar horen,
        beslist daarna het aaneenknopen, met dezelfde regels als voor losse sporen."""
        pieces, start = [], 0
        for i in range(1, len(history)):
            a, b = history[i - 1], history[i]
            if b[0] - a[0] >= self.JUMP_S * self.fps and float(np.hypot(*(_centre(b[1]) - _centre(a[1])))) \
                    > self.JUMP_SIZES * max(_size(a[1]), _size(b[1])):
                pieces.append(history[start:i])
                start = i
        pieces.append(history[start:])
        if len(pieces) == 1:
            return [history]
        # Alleen knippen als het kader ná de sprong op iets stilstaands zit. Een voertuig dat even niet is gezien
        # en verderop gewoon doorrijdt, blijft één spoor.
        out = [pieces[0]]
        for piece in pieces[1:]:
            pts = np.array([_anchor(o[1]) for o in piece])
            still = piece[-1][0] - piece[0][0] >= self.fps and self._moved(pts) < self.MIN_MOVE * float(
                np.median([_size(o[1]) for o in piece]))
            if still:
                out.append(piece)
            else:
                out[-1] = out[-1] + piece
        return out if len(out) > 1 else [history]

    @staticmethod
    def _moved(pts) -> float:
        """Hoe ver het voertuig echt is verplaatst. Een geparkeerde auto 'beweegt' alleen doordat het kader trilt:
        de uitschieters tellen daarom niet mee. Een voertuig dat lang in de rij stond en dan wegreed, heeft wel
        een duidelijk ander begin- dan eindpunt."""
        spread = float(np.hypot(*(np.percentile(pts, 95, axis=0) - np.percentile(pts, 5, axis=0))))
        k = max(1, min(5, len(pts) // 10))      # kort: wie lang in de rij stond, reed pas op het eind weg
        net = float(np.hypot(*(np.median(pts[-k:], axis=0) - np.median(pts[:k], axis=0))))
        return max(spread, net)

    def _drop_parked(self, history):
        """Een kader dat seconden lang op een geparkeerde auto (of een bord) stond en daarna met een passerend
        voertuig meeging: het stilstaande begin hoort niet bij dat voertuig. Alleen als in dat begin geen
        armlijn is gekruist (een voertuig dat ná de lijn staat te wachten houdt zijn binnenkomst)."""
        p0 = np.array(_anchor(history[0][1]))
        reach = 0.75 * _size(history[0][1])
        near = [i for i, o in enumerate(history) if np.hypot(*(np.array(_anchor(o[1])) - p0)) <= reach]
        k = near[-1] + 1                      # het laatste moment dat het kader nog op de beginplek stond
        if k >= len(history) or k < 2 or history[k - 1][0] - history[0][0] < self.PARKED_S * self.fps:
            return history
        if crossings_of(history[:k], self.lines, self.end_tolerance):
            return history
        # Na een gat (het stilstaande kader hield op, verderop begon een rijdend voertuig) hoort ook het laatste
        # stilstaande punt er niet bij: de lijn ertussen zou anders een armlijn kunnen kruisen.
        return history[k:] if history[k][0] - history[k - 1][0] >= self.JUMP_S * self.fps else history[k - 1:]

    def _round_trip(self, part) -> bool:
        """Kwam het spoor tussen binnenkomst en vertrek over dezelfde arm tot voorbij het midden van het kruispunt?
        Een kader dat vlak achter de lijn op een vertrekkend voertuig overspringt, komt daar niet."""
        if len(part) < 3:
            return False
        pts = np.array([_anchor(o[1]) for o in part])
        start = pts[0]
        far = float(np.max(np.hypot(*(pts - start).T)))
        return far >= float(np.hypot(*(self.centre - start)))

    # --- van rit naar beweging(en) ---
    def _groups(self, crossings):
        """Verdeelt de kruisingen in passages: een lijn die opnieuw wordt gekruist begint een nieuwe passage
        (gekeerd, of het spoor is op een ander voertuig overgesprongen)."""
        groups: list[list] = []
        for c in crossings:
            if groups and all(g[1] != c[1] for g in groups[-1]):
                groups[-1].append(c)
            else:
                groups.append([c])
        return groups

    def movements(self, rides: list[Ride], now: int | None = None, final: bool = True) -> list[Movement]:
        """Bewegingen van een stel afgesloten ritten. Volledige ritten eerst (daarvan wordt geleerd), daarna de
        onvolledige: aan elkaar koppelen of schatten."""
        done: list[Movement] = []
        halves: list[tuple] = []          # (rit, kruising, deel van de rit, komt binnen?)
        uturn: set = set()
        hopped: set = set()               # ritten die begonnen met een kadersprong: laten nakijken
        for ride in sorted(rides, key=lambda r: r.start):
            pts = np.array([_anchor(o[1]) for o in ride.history])
            if self._moved(pts) < self.MIN_MOVE * float(
                    np.median([_size(o[1]) for o in ride.history])):
                continue                # geparkeerd of stilstaand: het kader trilt alleen over de lijn
            cr = crossings_of(ride.history, self.lines, self.end_tolerance)
            strict = [c for c in cr if not c[5]]
            # Een kruising langs het einde van een lijn (lijn iets te kort getekend) telt alleen om een rit compleet
            # te maken: als binnenkomst vóór de eerste echte kruising, of als vertrek na de laatste.
            use = list(strict)
            if strict:
                first, last = strict[0], strict[-1]
                if not self.inward(first[1], first[2]):
                    pre = [c for c in cr if c[5] and c[0] < first[0] and c[1] != first[1] and self.inward(c[1], c[2])]
                    use = pre[:1] + use
                if self.inward(last[1], last[2]):
                    post = [c for c in cr if c[5] and c[0] > last[0] and c[1] != last[1] and not self.inward(c[1], c[2])]
                    use = use + post[-1:]
            else:
                use = cr
            groups = self._groups(use)
            # Rijdt een spoor over een arm het kruispunt af en komt het binnen een paar tellen over dezelfde arm
            # weer terug, dan is het kader op een ander voertuig (of een aanhanger) overgesprongen: keren buiten
            # beeld kan niet zo snel. Wat het spoor daarna nog doet, hoort niet meer bij dit voertuig.
            kept = groups[:1]
            for g in groups[1:]:
                a, b = kept[-1][-1], g[0]
                if a[1] == b[1] and not self.inward(a[1], a[2]):
                    if self.inward(b[1], b[2]) and b[0] - a[0] <= self.HOP_S * self.fps:
                        if self.HOP_KEEPS_REST and any(c[1] != b[1] and not self.inward(c[1], c[2]) for c in g[1:]):
                            # Het kader sprong op een voertuig dat net over deze arm binnenkwam en volgde dat tot
                            # het over een andere arm wegreed: dat is een eigen, volledige rit.
                            kept.append(g)
                            hopped.add((id(ride), g[0][0]))
                            continue
                        break
                    if len(g) == 1 and not self.inward(b[1], b[2]):
                        continue        # bleef op de lijn hangen en kruiste hem nog eens naar buiten: zelfde vertrek
                    if len(g) == 1 and self.inward(b[1], b[2]) and not self._round_trip(ride.history[b[4]:]):
                        # Na het vertrek bleef het kader in de straat hangen (geparkeerde auto) en schoof later
                        # over dezelfde lijn terug, zonder daarna een andere arm te bereiken: geen nieuw voertuig.
                        # Reed het daarna tot voorbij het midden van het kruispunt, dan is het kader in de straat
                        # op een binnenkomend voertuig overgesprongen: dat is wel een nieuwe binnenkomst.
                        continue
                kept.append(g)
            # Keren: over een arm het kruispunt op en seconden later over dezelfde arm er weer af, nadat het spoor
            # tot voorbij het midden is gekomen (op een rotonde: rond het eiland). Dat is één voertuig met herkomst
            # en bestemming op dezelfde arm, niet twee halve ritten.
            groups = kept[:1]
            for g in kept[1:]:
                a, b = groups[-1][-1], g[0]
                if a[1] == b[1] and self.inward(a[1], a[2]) and not self.inward(b[1], b[2]) \
                        and b[0] - a[0] >= self.HOP_S * self.fps and self._round_trip(ride.history[a[4]:b[4] + 1]):
                    groups[-1] = groups[-1] + g
                    uturn.add((id(ride), a[0]))
                    continue
                groups.append(g)
            for gi, g in enumerate(groups):
                lo = 0 if gi == 0 else (groups[gi - 1][-1][4] + g[0][4]) // 2
                hi = len(ride.history) if gi == len(groups) - 1 else (g[-1][4] + groups[gi + 1][0][4]) // 2
                part = ride.history[lo:hi] if hi - lo >= 2 else ride.history
                # Herkomst = de eerste lijn waarover het voertuig het kruispunt op reed; bestemming = de laatste
                # lijn waarover het er daarna af reed. Een lijn die het onderweg in de 'verkeerde' richting
                # kruiste (bijvoorbeeld de lijn van een arm waar het langs rijdt) is geen van beide.
                entry = next((c for c in g if self.inward(c[1], c[2])), None)
                after = g[g.index(entry) + 1:] if entry is not None else g
                leave = next((c for c in reversed(after) if not self.inward(c[1], c[2])), None)
                if entry is not None and leave is not None:
                    m = Movement(ride, entry[1], leave[1], entry, leave, history=part)
                    if ride.longest_gap > self.LONG_GAP_S * self.fps:
                        m.reasons.append(PAIRED)
                    if (id(ride), g[0][0]) in hopped and PAIRED not in m.reasons:
                        m.reasons.append(PAIRED)
                    if (id(ride), entry[0]) in uturn:
                        m.reasons.append(UTURN)
                    done.append(m)
                else:
                    halves.append((ride, entry or leave, part))
        for m in done:
            self._learn(m)
        done.extend(self._resolve_halves(halves, now, final))
        done.sort(key=lambda m: m.first[0])
        return done

    def _resolve_halves(self, halves, now, final) -> list[Movement]:
        """Halve ritten: 'binnengekomen en verdwenen' en 'opgedoken en vertrokken'.

        Elk voertuig rijdt één keer het kruispunt op en één keer eraf. Blijft er van een voertuig alleen de
        binnenkomst over en van een later voertuig alleen het vertrek, dan is dat meestal hetzelfde voertuig
        dat onderweg uit beeld was (wachtrij, vrachtwagen ervoor). Daarom wordt elk vertrek gekoppeld aan de
        oudste nog openstaande binnenkomst die erbij past: wie het eerst in de rij stond, rijdt er het eerst uit.
        Zonder die koppeling zou het voertuig twee keer tellen."""
        out: list[Movement] = []
        outs = []
        halves = self._deferred + list(halves)
        self._deferred = []
        # Aan het begin van de video zijn er nog geen rijlijnen om van te schatten: dan wacht de halve rit.
        early = not final and sum(self._count.values()) < self.LEARN_FIRST
        for ride, c, part in halves:
            if self._mostly_parked(part):
                continue            # een kader dat vooral stilstond en maar één lijn 'kruiste': geparkeerd voertuig
            if self._shadow(part, c[1], self.inward(c[1], c[2]), c[0]):
                continue            # een tweede kader op een voertuig dat al volledig is gevolgd
            if c[5]:
                # Alleen langs het einde van een lijn gereden: dat is geen bewijs dat het voertuig over het
                # kruispunt reed (verkeer op een weg ernaast). Niet koppelen aan andere halve ritten.
                arm_in = self.inward(c[1], c[2])
                out.append(Movement(ride, c[1] if arm_in else UNKNOWN, UNKNOWN if arm_in else c[1], c, c, [], part))
                continue
            if self._twin(part, c):
                continue            # tweede kader op een voertuig waarvan al een halve rit over deze lijn loopt
            if self.inward(c[1], c[2]):
                self._open.append((ride, c, part))
            else:
                outs.append((ride, c, part))
        # Een binnenkomst die achteraf een tweede kader op een volledig gevolgd voertuig blijkt, vervalt alsnog.
        self._open = [h for h in self._open if not self._shadow(h[2], h[1][1], True, h[1][0])]
        self._open.sort(key=lambda h: h[2][-1][0])
        for rb, cb, pb in sorted(outs, key=lambda h: h[2][0][0]):
            pick = None
            for k, (ra, ca, pa) in enumerate(self._open):
                gap = pb[0][0] - pa[-1][0]
                if gap <= 0:
                    # Het nieuwe kader begon al voordat het oude ophield (voertuig kwam achter een middeneiland
                    # of paal vandaan): alleen hetzelfde voertuig als beide vlak bij elkaar liggen.
                    near = gap >= -self.OVERLAP_S * self.fps
                    if not near and self.STILL_TAIL and self._stopped(pa):
                        # Het oude kader bleef stilliggen (op het middeneiland, een bord) terwijl het voertuig al
                        # doorreed: dan telt het moment waarop het stilviel, niet het eind van het spoor.
                        near = pb[0][0] >= self._still_since(pa) - self.OVERLAP_S * self.fps
                    if near and ca[1] != cb[1] and (self._close(pa, pb) if not self.OVERLAP_FITS
                                                    else self._fits(pa, pb, ca[1], cb[1])):
                        pick = k
                        break
                    continue
                # Lang wachten kan alleen een voertuig dat stilstond toen het uit beeld raakte (wachtrij). Een
                # rijdend voertuig duikt binnen een paar seconden weer op, of het is een ander voertuig.
                limit = self.PAIR_S if self._stopped(pa) else self.PAIR_MOVING_S
                if gap <= limit * self.fps and ca[1] != cb[1] and self._fits(pa, pb, ca[1], cb[1]):
                    pick = k
                    break
            if pick is None:
                before = [o for o in pb if o[0] <= cb[0]] or pb
                origin = self._guess(cb[1], before, False)
                if origin == UNKNOWN and early:
                    self._deferred.append((rb, cb, pb))
                else:
                    out.append(Movement(rb, origin, cb[1], cb, cb, [GUESS_ORIGIN], pb))
                continue
            ra, ca, pa = self._open.pop(pick)
            ride = Ride(ra.ids + rb.ids, list(pa) + list(pb), ra.joins + rb.joins + 1)
            m = Movement(ride, ca[1], cb[1], ca, cb, [PAIRED], list(pa) + list(pb))
            self._learn(m)
            out.append(m)
        # Binnenkomsten waar te lang geen vertrek bij kwam: de bestemming schatten.
        keep = []
        for ride, c, part in self._open:
            if final or now is None or part[-1][0] < now - self.PAIR_S * self.fps:
                after = [o for o in part if o[0] >= c[0]] or part
                dest = self._guess(c[1], after, True)
                if dest == UNKNOWN and early:
                    keep.append((ride, c, part))
                else:
                    out.append(Movement(ride, c[1], dest, c, c, [GUESS_DEST], part))
            else:
                keep.append((ride, c, part))
        self._open = keep
        return out

    fps = 25.0

    def _mostly_parked(self, part) -> bool:
        """Stond dit halve spoor het grootste deel van de tijd stil? Een rijdend voertuig waarvan één kant niet is
        gezien, is seconden in beeld; een kader op een geparkeerde auto bij een armlijn staat er tientallen
        seconden en schuift alleen af en toe wat op."""
        if part[-1][0] - part[0][0] < self.PARKED_HALF_S * self.fps:
            return False
        step = max(1, int(round(self.fps)))
        frames = np.array([o[0] for o in part])
        pts = np.array([_centre(o[1]) for o in part])
        size = float(np.median([_size(o[1]) for o in part]))
        still = n = 0
        for f in range(int(frames[0]), int(frames[-1]) - step + 1, step):
            i, j = int(np.searchsorted(frames, f)), int(np.searchsorted(frames, f + step))
            j = min(j, len(part) - 1)
            n += 1
            still += float(np.hypot(*(pts[j] - pts[i]))) < 0.3 * size
        return n > 0 and still >= self.PARKED_HALF_SHARE * n

    def _shadow(self, part, arm: str, entering: bool, cross_frame: int) -> bool:
        """Is deze halve rit een tweede kader op een voertuig dat via dezelfde arm reed en wel volledig is gevolgd
        (cabine van een vrachtwagen, voorruit van een bus)? Dan ligt het kader bijna steeds binnen dat van het
        hele voertuig. Het moet een duidelijk kleiner kader zijn dat in het grotere ligt zolang beide sporen lopen."""
        boxes = {o[0]: o[1] for o in part}
        for m in self._full:
            if (m.origin if entering else m.destination) != arm or m.last[0] < part[0][0] - 2 * self.fps \
                    or m.history[0][0] > part[-1][0]:
                continue
            # Twee voertuigen kunnen niet binnen een halve tel op dezelfde plek over dezelfde lijn: dan zijn het twee
            # kaders op één voertuig (het ene loopt een halve autolengte voor op het andere).
            mc = m.first if entering else m.last
            if abs(mc[0] - cross_frame) <= self.HEADWAY_S * self.fps:
                pa = min(part, key=lambda o: abs(o[0] - cross_frame))
                pb = min(m.history, key=lambda o: abs(o[0] - mc[0]))
                if float(np.hypot(*(np.array(_anchor(pa[1])) - np.array(_anchor(pb[1]))))) \
                        <= 0.5 * max(_size(pa[1]), _size(pb[1])):     # zelfde rijstrook, niet de strook ernaast
                    return True
            first = first_in = 0
            inside = n = near = near_in = same = 0
            for o in m.history:
                b = boxes.get(o[0])
                if b is None:
                    continue
                n += 1
                at_line = abs(o[0] - cross_frame) <= self.fps
                near += at_line
                if o[0] <= part[0][0] + 2 and cross_frame - part[0][0] <= 0.4 * self.fps:
                    # Dit kader ontstond óp het gevolgde voertuig, vlak voor de armlijn: het oude kader liet het
                    # voertuig daar los (schoof door naar een geparkeerde auto) en het model begon een nieuw.
                    iw0 = min(o[1][2], b[2]) - max(o[1][0], b[0])
                    ih0 = min(o[1][3], b[3]) - max(o[1][1], b[1])
                    least = min((o[1][2] - o[1][0]) * (o[1][3] - o[1][1]), (b[2] - b[0]) * (b[3] - b[1]))
                    if iw0 > 0 and ih0 > 0 and iw0 * ih0 >= 0.5 * least \
                            and m.history[0][0] - self.fps <= cross_frame <= m.history[-1][0] + self.fps:
                        return True
                a = o[1]
                iw, ih = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
                area_a, area_b = (a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])
                small, large = min(area_a, area_b), max(area_a, area_b)
                if iw > 0 and ih > 0 and iw * ih >= 0.7 * small:
                    same += 1
                if first < 5:
                    first += 1
                    first_in += iw > 0 and ih > 0 and iw * ih >= 0.5 * small and small <= 0.7 * large
                if iw > 0 and ih > 0 and iw * ih >= 0.5 * small and small <= 0.7 * large:
                    inside += 1
                    near_in += at_line
            # Zolang beide sporen liepen lag het ene kader in het andere, en ze kruisten de armlijn samen.
            together = m.history[0][0] - self.fps <= cross_frame <= m.history[-1][0] + self.fps
            if n >= 3 and inside >= 0.7 * n and together:
                return True
            # Of: twee kaders die de hele tijd op elkaar liggen (het model gaf één voertuig twee kaders, bijvoorbeeld
            # één om het voertuig en één om voertuig plus middeneiland) en samen de lijn kruisen.
            if n >= 5 and same >= 0.8 * n and together:
                return True
            # Of: het kader ontstond ín het kader van het gevolgde voertuig en kruiste kort daarvoor of daarna
            # dezelfde lijn (het grote kader liep achter, het kleine zat op het voertuig zelf).
            if first >= 3 and first_in >= 0.6 * first and abs(mc[0] - cross_frame) <= 1.5 * self.fps:
                return True
            # Of: rond het kruisen van de lijn lag het in het grotere kader, en daarna sprong het weg naar iets
            # anders (een geparkeerde auto, een bord): dan was het bij de lijn een tweede kader op dat voertuig.
            if near >= 2 and near_in >= 0.7 * near and together:
                return True
        return False

    HOP_KEEPS_REST = True   # na een sprong over dezelfde arm telt wat het spoor later nog volgt wel mee
    OVERLAP_FITS = True   # overlappende halve ritten koppelen als het vertrek verder op de route ligt
    TWIN_S = 1.0          # binnen deze tijd over dezelfde lijn, kaders op elkaar: twee kaders op één voertuig

    def _twin(self, part, c) -> bool:
        """Kruiste vlak hiervoor of hierna al een andere halve rit dezelfde lijn in dezelfde richting, met het
        kader op dezelfde plek? Dan gaf het model één voertuig twee kaders (of het spoor brak op de lijn)."""
        here = min(part, key=lambda o: abs(o[0] - c[0]))
        self._halves = [h for h in self._halves if h[0] >= c[0] - 20 * self.fps]
        twin = False
        for frame, arm, direction, box, other in self._halves:
            if other is part:
                return False        # dezelfde halve rit, eerder uitgesteld
            if arm != c[1] or direction != c[2] or abs(frame - c[0]) > self.TWIN_S * self.fps:
                continue
            if abs(frame - c[0]) <= self.HEADWAY_S * self.fps and float(np.hypot(*(
                    np.array(_anchor(here[1])) - np.array(_anchor(box))))) <= 0.5 * max(_size(here[1]), _size(box)):
                twin = True
            elif same_vehicle(other, part) or same_vehicle(part, other):
                twin = True
            if twin:
                break
        if not twin:
            self._halves.append((c[0], c[1], c[2], here[1], part))
        return twin

    STILL_TAIL = True     # een stilliggend staartje van een binnenkomst telt niet mee voor de overlap

    @staticmethod
    def _still_since(part) -> int:
        """Het beeld vanaf waar het kader tot het eind van het spoor op dezelfde plek bleef."""
        end, reach = _centre(part[-1][1]), 0.3 * _size(part[-1][1])
        since = part[-1][0]
        for o in reversed(part):
            if float(np.hypot(*(_centre(o[1]) - end))) > reach:
                break
            since = o[0]
        return since

    def _stopped(self, part) -> bool:
        """Stond het voertuig (bijna) stil in de laatste seconde van dit spoor?"""
        tail = [o for o in part if o[0] >= part[-1][0] - self.fps]
        if len(tail) < 2:
            return False
        move = float(np.hypot(*(_centre(tail[-1][1]) - _centre(tail[0][1]))))
        return move < 0.25 * _size(tail[-1][1])

    @staticmethod
    def _close(pa, pb) -> bool:
        """Ligt het begin van b vlak bij het eind van a?"""
        size = (_size(pa[-1][1]) + _size(pb[0][1])) / 2
        return float(np.hypot(*(_centre(pb[0][1]) - _centre(pa[-1][1])))) <= 1.5 * size

    def _fits(self, pa, pb, origin: str, dest: str) -> bool:
        """Kan rit b het vervolg zijn van rit a? Het begin van b moet verder op de route liggen dan het eind van a."""
        a, b = _centre(pa[-1][1]), _centre(pb[0][1])
        size = (_size(pa[-1][1]) + _size(pb[0][1])) / 2
        step = b - a
        if float(np.hypot(*step)) <= 1.5 * size:
            return True
        paths = self._paths.get((origin, dest))
        if paths:
            ahead = 0
            for path in paths[-9:]:
                da, db = np.hypot(*(path - a).T), np.hypot(*(path - b).T)
                if min(da.min(), db.min()) > self.GUESS_MAX * 2 * size:
                    continue
                ahead += 1 if int(np.argmin(db)) >= int(np.argmin(da)) else -1
            if ahead != 0:
                return ahead > 0
        # Geen bekende rijlijn voor deze beweging: b moet liggen in de richting waarin a reed en waarin b verder rijdt.
        for h in (pa, pb):
            move = _centre(h[-1][1]) - _centre(h[0][1])
            n = float(np.hypot(*move))
            if n > size and float(np.dot(step, move)) / (n * float(np.hypot(*step))) < 0.3:
                return False
        return True

    def _guess(self, known: str, part, known_origin: bool) -> str:
        """Schat het ontbrekende eind: welke volledig gevolgde voertuigen via dezelfde arm reden dezelfde lijn?"""
        pts = np.array([_anchor(o[1]) for o in part])
        size = float(np.median([_size(o[1]) for o in part]))
        # Hield het spoor vlak achter een andere armlijn op (of begon het daar), net langs het lijneinde: dat was de arm.
        end = np.array(_anchor((part[-1] if known_origin else part[0])[1]))
        near = None
        for line in self.lines:
            if line.name == known:
                continue
            if (line.side(end) > 0) == (line.side(self.centre) > 0):
                continue                # nog aan de kruispuntkant van die lijn: er niet langs gereden
            dist = self._to_line(line, end)
            if dist <= self.NEAR_ARM * size and (near is None or dist < near[0]):
                near = (dist, line.name)
        if near is not None:
            self.last_score = None
            return near[1]
        best, best_score = UNKNOWN, None
        for (o, d), paths in self._paths.items():
            if (o if known_origin else d) != known or o == d:
                continue
            dists = []
            for path in paths:
                dd = np.hypot(pts[:, None, 0] - path[None, :, 0], pts[:, None, 1] - path[None, :, 1]).min(axis=1)
                dists.append(float(np.mean(dd)) / size)
            dists.sort()
            score = float(np.mean(dists[:3])) - 0.02 * min(self._count[(o, d)], 20)
            if best_score is None or score < best_score:
                best, best_score = (d if known_origin else o), score
        self.last_score = best_score
        if best_score is None or best_score > self.GUESS_MAX:
            # Geen bekende rijlijn lijkt erop: kijk naar welke arm het voertuig op weg was (of van welke het kwam).
            return self._ahead(known, part, known_origin)
        return best

    NEAR_ARM = 1.0        # binnen zoveel kadergroottes van een armlijn opgehouden: dat was de arm

    @staticmethod
    def _to_line(line, p) -> float:
        """Afstand van een punt tot het getekende lijnstuk."""
        a, b = np.array(line.p1, float), np.array(line.p2, float)
        u = float(np.clip(np.dot(p - a, b - a) / (np.dot(b - a, b - a) + 1e-9), 0, 1))
        return float(np.hypot(*(p - (a + u * (b - a)))))

    def _ahead(self, known: str, part, forward: bool) -> str:
        """De arm waar de rijrichting aan het eind (of, terug in de tijd, aan het begin) van het spoor naar wijst."""
        h = part if forward else part[::-1]
        # Rijrichting over het laatste stuk waarin het voertuig echt bewoog (aan het eind kan het stilstaan).
        p1 = np.array(_anchor(h[-1][1]))
        size = _size(h[-1][1])
        tail = [h[-1]]
        move, n = np.zeros(2), 0.0
        for o in reversed(h[:-1]):
            tail.append(o)
            move = p1 - np.array(_anchor(o[1]))
            n = float(np.hypot(*move))
            if n >= size and abs(o[0] - h[-1][0]) >= 0.5 * self.fps:
                break
        tail = tail[::-1]
        best, best_t = UNKNOWN, None
        for line in self.lines:
            if line.name == known or n < 0.3 * size:
                continue
            a, b = np.array(line.p1, float), np.array(line.p2, float)
            a, b = a - 0.2 * (b - a), b + 0.2 * (b - a)            # iets ruimer dan getekend
            d, e = move / n, b - a
            den = d[0] * e[1] - d[1] * e[0]
            if abs(den) < 1e-6:
                continue
            t = ((a[0] - p1[0]) * e[1] - (a[1] - p1[1]) * e[0]) / den
            u = ((a[0] - p1[0]) * d[1] - (a[1] - p1[1]) * d[0]) / den
            if t <= 0 or not 0 <= u <= 1:
                continue
            direction = 1 if line.side(p1 + d * (t + 1)) > 0 else -1
            if self.inward(line.name, direction) == (not forward) and (best_t is None or t < best_t):
                best, best_t = line.name, t
        if best == UNKNOWN:
            # Het spoor eindigde (of begon) vlak bij een armlijn zonder hem te kruisen: die arm was het.
            near = None
            for line in self.lines:
                if line.name == known:
                    continue
                dist = self._to_line(line, p1)
                if dist <= max(80.0, 4.0 * size) and (near is None or dist < near[0]):
                    near = (dist, line.name)
            if near is not None:
                best = near[1]
        return best
