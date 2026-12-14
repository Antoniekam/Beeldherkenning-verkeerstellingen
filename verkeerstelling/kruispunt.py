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

from collections import Counter as Tally, defaultdict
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
    h = history[-6:] if tail else history[:6]
    c = np.array([_centre(o[1]) for o in h])
    f = np.array([o[0] for o in h], float)
    if len(h) >= 2 and f[-1] > f[0]:
        v = (c[-1] - c[0]) / (f[-1] - f[0])
    else:
        v = np.zeros(2)
    ref = h[-1] if tail else h[0]
    return _centre(ref[1]), v, float(np.median([_size(o[1]) for o in h]))


class Stitcher:
    """Knoopt sporen aan elkaar. `gap_s`: langste onderbreking die nog wordt overbrugd."""

    def __init__(self, gap_s: float = 4.0, max_cost: float = 1.2, max_reach: float = 3.0):
        self.gap_s, self.max_cost, self.max_reach = gap_s, max_cost, max_reach

    def cost(self, a_hist, b_hist, fps: float) -> float | None:
        """Hoe slecht past het begin van spoor b op het eind van spoor a? None = kan niet hetzelfde voertuig zijn.
        De fout is de afstand tussen de verwachte en de gevonden plek, in kadergroottes."""
        gap = b_hist[0][0] - a_hist[-1][0]
        if gap < 1 or gap > self.gap_s * fps:
            return None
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
        for i in range(n):
            if left is not None and left(tracks[i]):
                continue
            lo = np.searchsorted(starts, ends[i] + 1)
            hi = np.searchsorted(starts, ends[i] + self.gap_s * fps, side="right")
            for j in range(lo, hi):
                if j != i:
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
                hist.extend(tracks[k].history)
                joins += 1
            rides.append(Ride(ids, hist, joins, longest))
        return rides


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

    PAIR_S = 8.0          # losse 'binnengekomen' en 'vertrokken' ritten koppelen tot zoveel seconden ertussen
    MIN_VOTES = 4
    LONG_GAP_S = 1.5      # een overbrugde onderbreking langer dan dit wordt ter controle aangeboden
    GUESS_MAX = 1.5       # grootste afstand (in kadergroottes) tot een bekende rijlijn waarbij nog geschat wordt

    def __init__(self, lines, end_tolerance: float = 0.5, stitcher: Stitcher | None = None):
        self.lines = list(lines)
        self.end_tolerance = end_tolerance
        self.stitcher = stitcher or Stitcher()
        mids = np.array([[(l.p1[0] + l.p2[0]) / 2, (l.p1[1] + l.p2[1]) / 2] for l in self.lines]) if self.lines else np.zeros((1, 2))
        self.centre = mids.mean(axis=0)
        self._in_votes: dict[str, Tally] = defaultdict(Tally)      # lijn -> richting -> aantal keer 'binnenkomst'
        self._paths: dict[tuple, list] = defaultdict(list)          # (herkomst, bestemming) -> rijlijnen
        self._count: Tally = Tally()

    # --- richting van een kruising: het kruispunt op of af? ---
    def inward(self, line_name: str, direction: int) -> bool:
        """Rijdt een voertuig met deze kruising het kruispunt op? Geleerd van volledig gevolgde voertuigen; zolang
        er daarvan te weinig zijn: de kant waar het midden van alle armen ligt."""
        votes = self._in_votes[line_name]
        if votes[direction] + votes[-direction] >= self.MIN_VOTES and votes[direction] != votes[-direction]:
            return votes[direction] > votes[-direction]
        line = next(l for l in self.lines if l.name == line_name)
        return (line.side(self.centre) > 0) == (direction > 0)

    def _learn(self, m: Movement):
        f, l = m.first, m.last
        self._in_votes[f[1]][f[2]] += 1
        self._in_votes[l[1]][-l[2]] += 1
        pts = np.array([_anchor(o[1]) for o in m.history])
        step = max(1, len(pts) // 40)
        key = (m.origin, m.destination)
        self._count[key] += 1
        self._paths[key].append(pts[::step])
        if len(self._paths[key]) > 25:
            self._paths[key].pop(0)

    def has_left(self, track) -> bool:
        """Was de laatste kruising van dit spoor een vertrek van het kruispunt?"""
        cr = [c for c in crossings_of(track.history, self.lines, 0.0)]
        return bool(cr) and not self.inward(cr[-1][1], cr[-1][2])

    def rides(self, tracks, fps: float) -> list[Ride]:
        self.fps = fps
        return self.stitcher.join(tracks, fps, self.has_left)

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

    def movements(self, rides: list[Ride]) -> list[Movement]:
        """Bewegingen van een stel afgesloten ritten. Volledige ritten eerst (daarvan wordt geleerd), daarna de
        onvolledige: aan elkaar koppelen of schatten."""
        done: list[Movement] = []
        halves: list[tuple] = []          # (rit, kruising, deel van de rit, komt binnen?)
        for ride in sorted(rides, key=lambda r: r.start):
            cr = crossings_of(ride.history, self.lines, self.end_tolerance)
            strict = [c for c in cr if not c[5]]
            # Een kruising langs het einde van een lijn telt alleen mee als de rit geen enkele lijn echt kruiste.
            use = strict or cr
            ride.crossings = use
            groups = self._groups(use)
            for gi, g in enumerate(groups):
                lo = 0 if gi == 0 else (groups[gi - 1][-1][4] + g[0][4]) // 2
                hi = len(ride.history) if gi == len(groups) - 1 else (g[-1][4] + groups[gi + 1][0][4]) // 2
                part = ride.history[lo:hi] if hi - lo >= 2 else ride.history
                if len(g) >= 2:
                    m = Movement(ride, g[0][1], g[-1][1], g[0], g[-1], history=part)
                    if ride.longest_gap > self.LONG_GAP_S * self.fps:
                        m.reasons.append(PAIRED)
                    done.append(m)
                else:
                    halves.append((ride, g[0], part))
        for m in done:
            self._learn(m)
        done.extend(self._resolve_halves(halves))
        done.sort(key=lambda m: m.first[0])
        return done

    def _resolve_halves(self, halves) -> list[Movement]:
        out: list[Movement] = []
        ins, outs = [], []
        for ride, c, part in halves:
            if self.inward(c[1], c[2]):
                after = [o for o in part if o[0] >= c[0]] or part
                ins.append((ride, c, part, self._guess(c[1], after, True)))
            else:
                before = [o for o in part if o[0] <= c[0]] or part
                outs.append((ride, c, part, self._guess(c[1], before, False)))
        # 1. Koppel 'binnengekomen en verdwenen' aan 'opgedoken en vertrokken' als ze dezelfde beweging beschrijven:
        #    de geschatte bestemming van de eerste is de arm waar de tweede vertrok, en omgekeerd.
        used_in, used_out = set(), set()
        if ins and outs:
            big = 1e6
            cost = np.full((len(ins), len(outs)), big)
            for i, (ra, ca, pa, dest) in enumerate(ins):
                for j, (rb, cb, pb, origin) in enumerate(outs):
                    gap = pb[0][0] - pa[-1][0]
                    if not (0 < gap <= self.PAIR_S * self.fps) or ca[1] == cb[1]:
                        continue
                    if dest != cb[1] or origin != ca[1]:
                        continue
                    if self._downstream(pa, pb, ca[1], cb[1]):
                        cost[i, j] = gap
            if (cost < big).any():
                rows, cols = linear_sum_assignment(cost)
                for i, j in zip(rows, cols):
                    if cost[i, j] >= big:
                        continue
                    (ra, ca, pa, _), (rb, cb, pb, _) = ins[i], outs[j]
                    used_in.add(i)
                    used_out.add(j)
                    ride = Ride(ra.ids + rb.ids, list(pa) + list(pb), ra.joins + rb.joins + 1)
                    m = Movement(ride, ca[1], cb[1], ca, cb, [PAIRED], list(pa) + list(pb))
                    self._learn(m)
                    out.append(m)
        # 2. De rest: het ontbrekende eind is geschat (of onbekend).
        for i, (ride, c, part, dest) in enumerate(ins):
            if i not in used_in:
                out.append(Movement(ride, c[1], dest, c, c, [GUESS_DEST], part))
        for j, (ride, c, part, origin) in enumerate(outs):
            if j not in used_out:
                out.append(Movement(ride, origin, c[1], c, c, [GUESS_ORIGIN], part))
        return out

    fps = 25.0

    def _downstream(self, pa, pb, origin: str, dest: str) -> bool:
        """Ligt het begin van rit b verder op de route van `origin` naar `dest` dan het eind van rit a?"""
        paths = self._paths.get((origin, dest))
        if not paths:
            return False
        a, b = np.array(_anchor(pa[-1][1])), np.array(_anchor(pb[0][1]))
        ahead = 0
        for path in paths[-9:]:
            ia = int(np.argmin(np.hypot(*(path - a).T)))
            ib = int(np.argmin(np.hypot(*(path - b).T)))
            ahead += 1 if ib >= ia else -1
        return ahead > 0

    def _guess(self, known: str, part, known_origin: bool) -> str:
        """Schat het ontbrekende eind: welke volledig gevolgde voertuigen via dezelfde arm reden dezelfde lijn?"""
        pts = np.array([_anchor(o[1]) for o in part])
        size = float(np.median([_size(o[1]) for o in part]))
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
        if best_score is not None and best_score > self.GUESS_MAX:
            return UNKNOWN          # geen enkele bekende rijlijn lijkt erop: dit voertuig reed een andere route
        return best
