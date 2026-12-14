"""Koplampen tellen op de tellijn in het donker.

Op nachtbeeld ziet het detectiemodel een voertuig waarvan alleen de lampen zichtbaar zijn vaak niet
(snelweg, camera 26: 24 van de 94 tegenliggers geteld). De lampen zelf zijn wel onmiskenbaar: op het moment
dat ze de tellijn passeren, raken de beeldpunten onder de lijn kort verzadigd. Dit bestand volgt per tellijn
die beeldpunten in de tijd (een 'tijd-plak': rij = plaats op de lijn, kolom = beeld) en zoekt daarin de
heldere, scherp begrensde kernen. Elke kern is een passage. Passages die het detectiemodel ook al telde
vallen weg (zie `unmatched`); de rest wordt als extra telling toegevoegd, met een reden erbij zodat de
gebruiker ze in het controlescherm kan nalopen.

De gloed die voor een auto uit over de weg schuift is ook helder, maar loopt in de tijd geleidelijk op;
de lamp zelf geeft van het ene op het andere beeld een sprong. Daarop worden ze gescheiden (`SHARP`).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .counting import CountLine

THRESHOLD = 200     # helderheid boven de achtergrond van die plek op de lijn (0-255)
SHARP = 100         # grootste sprong in helderheid tussen twee opeenvolgende beelden die een lamp minstens geeft
MIN_SPAN = 5        # een kern beslaat minstens zoveel beeldpunten langs de lijn
MIN_AREA = 6        # ... en minstens zoveel beeldpunt x beeld in totaal
GAP_S = 0.2         # stukken van dezelfde lichtstreep liggen hooguit zoveel seconden uit elkaar
NEAR = 0.25         # ... en hooguit dit deel van de lijnlengte
BAND_S = 0.3        # een liggende band (bord of belijning die oplicht) duurt minstens zo lang ...
BAND_SPAN = 0.05    # ... en is smaller dan dit deel van de lijn
MATCH_S = 1.0       # een telling van het detectiemodel binnen zoveel seconden is hetzelfde voertuig
MATCH_TOL = 0.2     # ... als het kader op de lijn hooguit dit deel van de lijnlengte naast de lichtstreep ligt
SLOW = 1.2          # tijdvenster in seconden = dit gedeeld door de snelheid in kaderhoogtes per seconde ...
SLOW_MAX = 4.0      # ... tot hooguit zoveel keer het gewone venster
ABSORB_S = 0.7      # een tweede lichtkern zo kort voor of na een telling is van hetzelfde voertuig (achterlicht, weerschijn)
WEAK_ABSORB_S = 1.2 # voor zwak licht ruimer: achterlichten gaan ruim voor het kader zelf over de lijn
BIGGER = 1.5        # ... tenzij die kern meer dan zoveel keer groter is dan de kern die al bij de telling hoort
PRE_S = 0.6         # belijning die oplicht in de lichtbundel, zo kort voor de lampen zelf, is geen voertuig ...
PRE_SHARP = 150     # ... als die vlek minder scherp begrensd is dan dit, en kleiner en veel vager dan de lampen erna
OFFSETS = (-80, -40, 40, 80)   # evenwijdige lijnen naast de tellijn (beeldpunten), voor licht dat meebeweegt
THICK = (-4, -2, 0, 2, 4)      # elke lijn voor het meebewegende licht is zo breed: een snelle lamp slaat anders een lijn over
MOVE_THRESHOLD = 90  # zwakkere lampen tellen mee als ze op alle evenwijdige lijnen langskomen ...
MOVE_SHARP = 50      # ... en ook daar scherp begrensd zijn
MOVE_MIN = 2         # ... dan volstaat een kern van zoveel beeldpunten (een lamp van opzij is één beeld lang een dun streepje)
RELATION_MIN = 10    # zoveel samenvallende lichtplekken maken het verband tussen de lijnen duidelijk
RELATION_KEEP = 0.8  # wat van eerdere blokken meetelt
MOVE_NEAR_S = 0.5    # een kern uit het meebewegende licht zo dicht bij een gewone kern is hetzelfde voertuig
CHAIN_S = 0.75       # lichtkernen zonder modeltelling binnen zoveel seconden na elkaar kunnen één voertuig zijn
CHAIN_SMALL = 100    # ... als een van de twee kleiner is dan dit (een volwaardig voertuig geeft een grotere kern)
WAY_WINDOW_S = 1.0   # rijrichting: zoveel seconden rond de passage vergelijken tussen de evenwijdige lijnen
WAY_LAG_S = 0.8      # grootste tijdverschil tussen twee evenwijdige lijnen
WAY_SPAN = 0.12      # deel van de lijn rond de passage dat meedoet
WAY_MIN = 3          # opgeteld verschil (in beelden) waaronder de richting onbekend blijft
SMALL = 0.2         # een kern kleiner dan dit deel van de gebruikelijke kern op die lijn, vlak bij een grotere, is weerschijn
LIGHT_HINT = "alleen lampen gezien (nacht), categorie niet te bepalen"


@dataclass
class Passage:
    line: int           # index van de tellijn
    frame: int          # beeld waarop de lampen de lijn passeren (midden van de kern)
    f0: int
    f1: int
    t0: float           # plaats op de lijn, 0 = begin, 1 = einde
    t1: float
    area: int
    weak: bool = False  # alleen gezien in het meebewegende licht (zwakke lampen)
    way: int = 0        # rijrichting gemeten uit de evenwijdige lijnen: +1 heen, -1 terug, 0 onbekend

    @property
    def t(self) -> float:
        return (self.t0 + self.t1) / 2


def find_cores(S: np.ndarray, fps: float, threshold: float = 0.0, sharp_min: float = 0.0,
               min_span: int = MIN_SPAN, min_area: int = MIN_AREA) -> list[tuple[int, int, float, float, int]]:
    """Heldere kernen in een tijd-plak S (rijen = plaats op de lijn, kolommen = beelden).
    Geeft (eerste kolom, laatste kolom, t0, t1, oppervlak) per kern, op volgorde van tijd."""
    threshold = threshold or THRESHOLD
    sharp_min = sharp_min or SHARP
    S = S.astype(np.float32)
    K, N = S.shape
    if N < 3:
        return []
    D = np.clip(S - np.median(S, axis=1, keepdims=True), 0, None)
    n, lab, stats, _ = cv2.connectedComponentsWithStats((D > threshold).astype(np.uint8), connectivity=8)
    step = np.abs(np.diff(D, axis=1))
    parts = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if w >= BAND_S * fps and h < BAND_SPAN * K:
            continue
        if area < min(3, min_area):
            continue
        sharp = float(step[y:y + h, max(0, x - 1):min(N - 1, x + w)].max()) if N > 1 else 0.0
        parts.append([x, x + w - 1, y, y + h, area, sharp])
    parts.sort()
    merged: list[list] = []
    gap, near = GAP_S * fps, NEAR * K
    for p in parts:
        for m in merged:
            if p[0] <= m[1] + gap and p[2] <= m[3] + near and m[2] <= p[3] + near:
                m[1] = max(m[1], p[1])
                m[2] = min(m[2], p[2])
                m[3] = max(m[3], p[3])
                m[4] += p[4]
                m[5] = max(m[5], p[5])
                break
        else:
            merged.append(list(p))
    cores = [m for m in merged if m[3] - m[2] >= min_span and m[4] >= min_area and m[5] >= sharp_min]
    # De lichtbundel van een auto laat de belijning oplichten vlak voordat de lampen zelf de lijn raken.
    pre = PRE_S * fps
    cores = [a for a in cores if not (a[5] < PRE_SHARP and any(
        0 < b[0] - a[1] <= pre and b[4] > a[4] and b[5] >= 1.5 * a[5] for b in cores))]
    return [(m[0], m[1], m[2] / K, m[3] / K, m[4]) for m in cores]


def _relation(M0: np.ndarray, Md: np.ndarray, maxlag: int, step: int = 4):
    """Hoe ligt het licht op een evenwijdige lijn ten opzichte van de tellijn: kruiscorrelatie van de heldere
    plekken. Rijen: verschuiving langs de lijn (stappen van `step`, midden = 0), kolommen: vertraging -maxlag..maxlag."""
    K = M0.shape[0] // step
    a = M0[:K * step].reshape(K, step, -1).max(1).astype(np.float32)
    b = Md[:K * step].reshape(K, step, -1).max(1).astype(np.float32)
    N = a.shape[1]
    c = np.fft.irfft2(np.conj(np.fft.rfft2(a, s=(2 * K, 2 * N))) * np.fft.rfft2(b, s=(2 * K, 2 * N)), s=(2 * K, 2 * N))
    rs = K // 2
    win = np.concatenate([c[-rs:], c[:rs + 1]], 0)
    win = np.concatenate([win[:, -maxlag:], win[:, :maxlag + 1]], 1)       # rijen: verschuiving -rs..rs, kolommen: -maxlag..maxlag
    return win


def moving_light(S0: np.ndarray, side: dict[int, np.ndarray], fps: float, acc: dict | None = None):
    """Het licht op de tellijn dat ook op de evenwijdige lijnen ernaast langskomt, op het moment en de plaats die
    bij een rijdend voertuig horen. Gloed, weerschijn en verkeer dat alleen voor de lijn langs schuift vallen weg,
    zodat ook zwakke lampen veilig mee kunnen tellen. `acc` onthoudt het verband tussen de lijnen over de blokken
    heen: één blok met weinig verkeer geeft soms een toevallige piek. Geeft (beeld, verband per lijn), of
    (None, {}) zolang het verband niet duidelijk is."""
    acc = {} if acc is None else acc
    S0 = S0.astype(np.float32)
    D0 = np.clip(S0 - np.median(S0, axis=1, keepdims=True), 0, None)
    out, rel = D0.copy(), {}
    K, N = D0.shape
    for d, S in side.items():
        S = S.astype(np.float32)
        Dd = np.clip(S - np.median(S, axis=1, keepdims=True), 0, None)
        maxlag = max(2, int(round(fps * 0.5 * abs(d) / 80)))
        win = _relation(D0 > MOVE_THRESHOLD, Dd > MOVE_THRESHOLD, maxlag)
        acc[d] = win if d not in acc or acc[d].shape != win.shape else acc[d] * RELATION_KEEP + win
        i, j = np.unravel_index(int(np.argmax(acc[d])), acc[d].shape)
        if acc[d][i, j] < RELATION_MIN or acc[d][i, j] < 3 * max(float(np.median(acc[d])), 1.0):
            return None, {}
        lag, sh = int(j - maxlag), int((i - acc[d].shape[0] // 2) * 4)
        rel[d] = (lag, sh)
        m = np.zeros_like(Dd)
        r0, r1, t0, t1 = max(0, -sh), min(K, K - sh), max(0, -lag), min(N, N - lag)
        if r1 > r0 and t1 > t0:
            m[r0:r1, t0:t1] = Dd[r0 + sh:r1 + sh, t0 + lag:t1 + lag]
        tol = int(4 + abs(sh) * 0.25)
        out = np.minimum(out, cv2.dilate(m, np.ones((2 * tol + 1, 3), np.uint8)))
    return out, rel


class LightCounter:
    """Verzamelt per tellijn de beeldpunten onder de lijn en zoekt daarin lichtpassages, blok voor blok."""
    CHUNK_S = 30.0
    EDGE_S = 3.0

    def __init__(self, lines: list[CountLine], fps: float, shape: tuple[int, int]):
        self.fps = fps
        h, w = shape[:2]
        self._pts = []
        self._side_pts: list[dict] = []
        for l in lines:
            p1, p2 = np.array(l.p1, float), np.array(l.p2, float)
            k = int(np.clip(np.hypot(*(p2 - p1)), 20, 1200))
            pts = np.rint(p1[None] + np.linspace(0, 1, k)[:, None] * (p2 - p1)[None]).astype(int)
            self._pts.append((pts[:, 1].clip(0, h - 1), pts[:, 0].clip(0, w - 1)))
            n = np.array([-(p2 - p1)[1], (p2 - p1)[0]]) / max(np.hypot(*(p2 - p1)), 1e-6)
            side = {}
            for d in (0,) + tuple(OFFSETS):
                q = np.rint(pts + n[None] * d).astype(int)
                if ((q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)).mean() >= 0.7:
                    qq = np.stack([np.rint(pts + n[None] * (d + e)).astype(int) for e in THICK])     # (breedte, k, 2)
                    side[d] = (qq[..., 1].clip(0, h - 1), qq[..., 0].clip(0, w - 1))
            self._side_pts.append(side if len(side) == len(OFFSETS) + 1 else {})
        self._side: list[dict] = [{d: [] for d in sp} for sp in self._side_pts]
        self._acc: list[dict] = [{} for _ in lines]
        self._cols: list[list] = [[] for _ in lines]
        self._idx: list[int] = []
        self._skip = 0
        self.passages: list[Passage] = []

    def observe(self, idx: int, frame: np.ndarray):
        if self._idx and idx != self._idx[-1] + 1:
            self._flush(final=True)       # gat in de beelden (het werd tussendoor licht): blok afsluiten
        for (ys, xs), cols in zip(self._pts, self._cols):
            px = frame[ys, xs]
            cols.append(px.max(1) if px.ndim == 2 else px)
        for sp, sc in zip(self._side_pts, self._side):
            for d, (ys, xs) in sp.items():
                px = frame[ys, xs]
                sc[d].append((px.max(2) if px.ndim == 3 else px).max(0))
        self._idx.append(idx)
        if len(self._idx) >= int(self.CHUNK_S * self.fps):
            self._flush(final=False)

    def _flush(self, final: bool):
        n = len(self._idx)
        edge = int(self.EDGE_S * self.fps)
        for li, cols in enumerate(self._cols):
            if n < 3:
                break
            for c0, c1, t0, t1, area, weak in self._cores(li, np.stack(cols, 1)):
                mid = (c0 + c1) // 2
                if mid < self._skip or (not final and mid >= n - edge):
                    continue              # hoort bij het vorige of het volgende blok
                self.passages.append(Passage(li, self._idx[mid], self._idx[c0], self._idx[c1], t0, t1, area, weak,
                                             self._way(li, mid, (t0 + t1) / 2)))
        if final:
            self._cols = [[] for _ in self._cols]
            self._side = [{d: [] for d in sc} for sc in self._side]
            self._idx = []
            self._skip = 0
        else:
            self._cols = [c[-2 * edge:] for c in self._cols]
            self._side = [{d: c[-2 * edge:] for d, c in sc.items()} for sc in self._side]
            self._idx = self._idx[-2 * edge:]
            self._skip = edge

    def _way(self, li: int, mid: int, t: float) -> int:
        """Rijrichting van een lichtpassage: welke van de evenwijdige lijnen ziet het licht het eerst? Achterlichten
        van een voertuig dat van de camera wegrijdt zijn net zo goed lampen als koplampen; alleen de volgorde
        waarin het licht de lijnen passeert zegt welke kant het op gaat."""
        side = self._side[li]
        if not side:
            return 0
        lags = []
        w, reach = int(WAY_WINDOW_S * self.fps), int(WAY_LAG_S * self.fps)
        i0, i1 = max(0, mid - w), min(len(self._idx), mid + w)
        for d in sorted(x for x in side if x > 0):
            if -d not in side or i1 - i0 < 2 * reach + 3:
                continue
            a, b = (np.stack(side[x][i0:i1], 1).astype(np.float32) for x in (-d, d))
            k = a.shape[0]
            r0, r1 = int(max(0, (t - WAY_SPAN) * k)), int(min(k, (t + WAY_SPAN) * k) + 1)
            pa, pb = a[r0:r1].max(0), b[r0:r1].max(0)
            pa, pb = pa - np.median(pa), pb - np.median(pb)
            best = max((float((pa[max(0, -l):len(pa) - max(0, l)] * pb[max(0, l):len(pb) - max(0, -l)]).sum()), l)
                       for l in range(-reach, reach + 1))
            lags.append(best[1])      # > 0: de lijn aan de kant 'heen' ziet het licht later
        # Een verschil op de rand van het zoekgebied of twee paren die elkaar tegenspreken: geen uitspraak.
        if not lags or any(abs(l) >= reach for l in lags) or (min(lags) < 0 < max(lags)):
            return 0
        total = sum(lags)
        return 0 if abs(total) < WAY_MIN else (1 if total > 0 else -1)

    def _cores(self, li: int, S: np.ndarray):
        """Gewone kernen op de tellijn, aangevuld met zwakkere kernen uit het meebewegende licht."""
        base = [c + (False,) for c in find_cores(S, self.fps)]
        if not self._side[li]:
            return base
        side = {d: np.stack(c, 1) for d, c in self._side[li].items()}
        D, _ = moving_light(side.pop(0), side, self.fps, self._acc[li])
        if D is None:
            return base
        near = MOVE_NEAR_S * self.fps
        extra = [c + (True,) for c in find_cores(D, self.fps, MOVE_THRESHOLD, MOVE_SHARP, MOVE_MIN, MOVE_MIN)
                 if not any(max(0, c[0] - b[1], b[0] - c[1]) <= near and c[2] <= b[3] + MATCH_TOL and b[2] <= c[3] + MATCH_TOL
                            for b in base)]
        return sorted(base + extra)

    def finish(self) -> list[Passage]:
        self._flush(final=True)
        self.passages.sort(key=lambda p: p.frame)
        return self.passages


def _span(line: CountLine, box) -> tuple[float, float]:
    """Het stuk van de lijn (t van, t tot) waar het kader tegenover ligt."""
    p1, p2 = np.array(line.p1, float), np.array(line.p2, float)
    d = p2 - p1
    ts = [float(np.dot(np.array(c, float) - p1, d) / np.dot(d, d))
          for c in ((box[0], box[1]), (box[2], box[1]), (box[0], box[3]), (box[2], box[3]))]
    return min(ts), max(ts)


def unmatched(passages: list[Passage], events: list, lines: list[CountLine], fps: float) -> list[Passage]:
    """De lichtpassages die het detectiemodel niet al telde. Elke telling dekt hooguit één passage af:
    in het donker springt een spoor soms over op het volgende voertuig, en dat moet dan toch meetellen."""
    out = []
    for li, line in enumerate(lines):
        own = [p for p in passages if p.line == li]
        # (beeld, stuk van de lijn, tijdvenster): een langzaam voertuig doet er langer over tussen het moment
        # dat zijn lampen de lijn raken en het moment dat het zelf geteld wordt (ongeveer één kaderhoogte).
        evs = [(e.frame, _span(line, e.box), float(np.clip(SLOW / e.speed if e.speed else 1.0, 1.0, SLOW_MAX)))
               for e in events if e.stream.startswith(line.name + " (") and len(e.box) == 4]
        cand = []
        for i, p in enumerate(own):
            for j, (f, (a, b), slow) in enumerate(evs):
                d = max(0, p.f0 - f, f - p.f1)
                if d <= MATCH_S * slow * fps and a <= p.t1 + MATCH_TOL and p.t0 <= b + MATCH_TOL:
                    cand.append((d, i, j))
        cand.sort()
        used_p, used_e = set(), {}
        for _, i, j in cand:
            if i not in used_p and j not in used_e:
                used_p.add(i)
                used_e[j] = own[i]
        typical = float(np.median([p.area for p in own])) if own else 0.0
        kept = []
        for i, p in enumerate(own):
            if i in used_p:
                continue
            # Tweede kern van een voertuig dat al geteld is: achterlicht of weerschijn vlak voor of na de telling.
            # Een kern die veel groter is dan de kern die al bij die telling hoort, is een ander voertuig.
            if any(max(0, p.f0 - f, f - p.f1) <= (WEAK_ABSORB_S if p.weak else ABSORB_S) * slow * fps
                   and a <= p.t1 + MATCH_TOL and p.t0 <= b + MATCH_TOL
                   and (p.weak or j not in used_e or p.area <= BIGGER * used_e[j].area)
                   for j, (f, (a, b), slow) in enumerate(evs)):
                continue
            if p.area < SMALL * typical and any(
                    q is not p and q.area > p.area and abs(q.frame - p.frame) <= MATCH_S * fps
                    and q.t0 <= p.t1 + MATCH_TOL and p.t0 <= q.t1 + MATCH_TOL for q in own):
                continue
            kept.append(p)
        out += _one_vehicle(kept, line, fps)
    return sorted(out, key=lambda p: p.frame)


def _one_vehicle(passages: list[Passage], line: CountLine, fps: float) -> list[Passage]:
    """Lichtpassages kort na elkaar die van één voertuig zijn: een vrachtwagen met zijlichten, een zwaailicht,
    een knipperlicht of de lichtbundel op nat wegdek vlak voor de auto. Alleen op een lijn dwars op de weg, en
    nooit als gemeten is dat de twee een andere kant op rijden (tegenliggers passeren elkaar wel tegelijk).
    Twee volwaardige kernen blijven twee voertuigen: op een weg met meer stroken rijden ze naast elkaar. Een
    kleine kern hoort bij een grote als van beide dezelfde rijrichting gemeten is; kleine kernen onderling
    (de losse lampjes van een vrachtwagen) horen bij elkaar zolang de richting niet tegenstrijdig is. Een kleine
    kern vlak vóór een grote is de lichtbundel op het wegdek; een kleine kern erna kan een ander voertuig zijn."""
    p1, p2 = np.array(line.p1, float), np.array(line.p2, float)
    if abs((p2 - p1)[0]) < 0.7 * np.hypot(*(p2 - p1)):
        return passages
    groups: list[list[Passage]] = []
    for p in sorted(passages, key=lambda q: q.frame):
        g = groups[-1] if groups else None
        if g and p.f0 - max(q.f1 for q in g) <= CHAIN_S * fps and all(
                q.way * p.way >= 0 and min(q.area, p.area) < CHAIN_SMALL
                and (q.way == p.way != 0 or max(q.area, p.area) < CHAIN_SMALL or q.area < CHAIN_SMALL) for q in g):
            g.append(p)
        else:
            groups.append([p])
    out = []
    for g in groups:
        best = max(g, key=lambda q: q.area)
        best.way = best.way or next((q.way for q in g if q.way), 0)
        out.append(best)
    return out


def light_box(line: CountLine, p: Passage, shape, pad: float = 40.0) -> list[float]:
    """Kader rond het stuk van de lijn waar de lampen passeerden (voor de momentopname)."""
    p1, p2 = np.array(line.p1, float), np.array(line.p2, float)
    a, b = p1 + p.t0 * (p2 - p1), p1 + p.t1 * (p2 - p1)
    h, w = shape[:2]
    return [float(max(0, min(a[0], b[0]) - pad)), float(max(0, min(a[1], b[1]) - 2 * pad)),
            float(min(w - 1, max(a[0], b[0]) + pad)), float(min(h - 1, max(a[1], b[1]) + pad))]


def direction(cap, line: CountLine, p: Passage) -> tuple[int, bool]:
    """Rijrichting van een lichtpassage: (+1 heen of -1 terug, onzeker?).
    Koplampen zie je alleen van voren, dus het voertuig komt naar de camera toe: omlaag in beeld. Loopt de
    tellijn ongeveer dwars op die beweging, dan is dat de richting. Bij een lijn waar het verkeer van opzij
    langs komt, wordt gekeken hoe het heldere licht rond de lijn zich tussen vlak voor en vlak na de passage
    verplaatst."""
    p1, p2 = np.array(line.p1, float), np.array(line.p2, float)
    length = float(np.hypot(*(p2 - p1))) + 1e-9
    normal = np.array([-(p2 - p1)[1], (p2 - p1)[0]]) / length      # wijst naar de kant 'heen'
    prior = 1 if normal[1] > 0 else -1
    if abs(normal[1]) >= 0.7:
        return (p.way, False) if p.way else (prior, False)
    c = p1 + p.t * (p2 - p1)
    r = int(0.5 * length * (p.t1 - p.t0) + 80)
    x0, y0 = int(max(0, c[0] - r)), int(max(0, c[1] - r))
    centres = []
    for i in (p.f0 - 3, p.f1 + 3):
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(i)))
        ok, frame = cap.read()
        if not ok:
            return prior, True
        g = frame[y0:int(c[1] + r), x0:int(c[0] + r)].max(2)
        ys, xs = np.nonzero(g > THRESHOLD)
        if len(xs) < 5:
            return prior, True
        centres.append(np.array([xs.mean(), ys.mean()]))
    move = float(np.dot(centres[1] - centres[0], normal))
    if abs(move) < 5:
        return prior, True
    return (1 if move > 0 else -1), False
