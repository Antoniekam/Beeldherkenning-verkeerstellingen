"""Telvlak rond de tellijn: voertuigen die precies op de lijn achter een ander voertuig verdwijnen.

De teller telt een voertuig als zijn spoor de lijn kruist. Rijdt een auto op dat moment achter een bestelbus of
vrachtwagen langs, dan breekt het spoor: het ene stuk houdt vóór de lijn op, een nieuw stuk begint erachter, en geen
van beide kruist de lijn. Andere telsoftware ondervangt dat door niet naar een lijn maar naar een vlak eromheen te
kijken. Hier gebeurt dat na afloop: ongetelde stukken spoor vlak vóór en vlak ná de lijn worden verbonden als

- het tweede stuk ligt waar het eerste op dat moment zou zijn (plaats, richting en grootte), en
- een ander voertuig er in de tussentijd voor langs reed, of het tweede stuk vrijwel exact in het verlengde ligt, en
- geen van beide stukken een los kader op een al geteld voertuig is.

Elke telling hieruit krijgt een twijfelvlag. Meting en grenzen: docs/telvlak.md."""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass

import numpy as np

HIDDEN_HINT = "verborgen achter een ander voertuig op de tellijn"

MIN_HITS = 3          # elk stuk is minstens zo vaak gezien
NEAR = 4.0            # het eerste stuk houdt hooguit zoveel kaderhoogtes vóór de lijn op
GAP_S = 1.5           # langste onderbreking ...
GAP_LONG_S = 2.2      # ... of zo lang, als het voertuig al die tijd helemaal schuilging
HIDDEN_LONG = 0.95
HIDDEN = 0.5          # het afdekkende voertuig ligt gemiddeld en op dit deel van de beelden over het verwachte kader
FRONT = 0.1           # ... en staat dichter bij de camera: onderkant zoveel kaderhoogtes lager
MAX_OFF = 2.5         # afwijking tussen verwachte en gevonden plaats, in kaderhoogtes
EXACT_OFF = 0.25      # hieronder ligt het tweede stuk 'vrijwel exact in het verlengde'
EXACT_COS = 0.95
SIZE = (0.5, 2.0)     # verhouding van de kaderhoogtes
MIN_COS = 0.7         # de rijrichting vóór en na de lijn komt overeen
LYING = 0.5           # los kader: ligt meer dan dit deel van zijn leven op een geteld voertuig
SAME_IOU = 0.35       # of steeds als beide te zien zijn, terwijl de kaders ook even zoveel op elkaar lijken (IoU)


@dataclass
class Verborgen:
    """Een passage die uit twee losse stukken spoor is samengesteld."""
    line: int
    first: int            # spoornummers
    second: int
    f0: int               # laatste beeld vóór, eerste beeld ná de onderbreking
    f1: int
    frame: int            # geschat beeld waarop de lijn gekruist werd
    way: int              # 1 = heen, -1 = terug
    place: float          # plek op de lijn (0-1)
    box: tuple
    off: float


def _foot(b):
    return np.array([(b[0] + b[2]) / 2, b[3]], float)


def _overlap(a, b) -> tuple[float, float]:
    """(deel van het kleinste kader dat bedekt is, IoU)"""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0, 0.0
    i, sa, sb = w * h, (a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])
    return i / max(1.0, min(sa, sb)), i / max(1.0, sa + sb - i)


class Telvlak:
    """Verzamelt de sporen van een daglichtopname en zoekt na afloop de verborgen passages."""

    def __init__(self, lines, fps: float):
        self.lines, self.fps = lines, fps
        self.tracks: dict[int, dict] = {}       # spoor -> {beeld: kader}

    def add(self, track) -> None:
        if track.hits >= MIN_HITS:
            self.tracks[track.id] = {o[0]: np.asarray(o[1], np.float32) for o in track.history}

    def near(self, track) -> bool:
        """Houdt dit spoor vlak bij een tellijn op, of begint het daar? Dan kan het een los stuk zijn."""
        ends = (track.history[0][1], track.history[-1][1])
        return any(self._spot(l, b)[0] <= NEAR * max(8, b[3] - b[1]) * 1.5 for l in self.lines for b in ends)

    @staticmethod
    def _spot(line, box):
        """(afstand tot de lijn, plek langs de lijn, kant van de lijn)"""
        p, q = np.array(line.p1, float), np.array(line.p2, float)
        n = float(np.hypot(*(q - p))) or 1.0
        s = line.side(tuple(_foot(box))) / n
        return abs(s), float((_foot(box) - p) @ (q - p)) / n ** 2, s

    def _hidden(self, a: int, b: int, fa: int, fb: int) -> tuple[float, float, float]:
        """Hoe ver het verwachte kader tijdens de onderbreking door een ander spoor bedekt was:
        (gemiddeld deel, deel van de beelden met minstens de helft, hoeveel lager dat andere spoor stond)"""
        A, B = self.tracks[a][fa].astype(float), self.tracks[b][fb].astype(float)
        cover, front = [], []
        others = [t for i, t in self.tracks.items() if i not in (a, b) and len(t) >= 5 and next(iter(t)) < fb and next(reversed(t)) > fa]
        frames = [f for f in range(fa + 1, fb) if any(f in t for t in others)]
        for f in frames:
            q = A + (B - A) * (f - fa) / (fb - fa)
            best, lower = 0.0, 0.0
            for t in others:
                o = t.get(f)
                if o is None:
                    continue
                w, h = min(q[2], o[2]) - max(q[0], o[0]), min(q[3], o[3]) - max(q[1], o[1])
                c = max(0.0, w) * max(0.0, h) / max(1.0, (q[2] - q[0]) * (q[3] - q[1]))
                if c > best:
                    best, lower = c, (o[3] - q[3]) / max(1.0, q[3] - q[1])
            cover.append(best)
            front.append(lower)
        if not cover:
            return 0.0, 0.0, 0.0
        return float(np.mean(cover)), float(np.mean(np.array(cover) >= 0.5)), float(np.median(front))

    def _counted_already(self, i: int, counted, f: int, window: float = 4.0) -> bool:
        """Is dit stuk een los kader op, of een ander spoor van, een voertuig dat al in deze stroom telt?"""
        own = self.tracks[i]
        for other, frame in counted:
            if other == i or abs(frame - f) > window * self.fps or other not in self.tracks:
                continue
            pairs = [_overlap(b, self.tracks[other][x]) for x, b in own.items() if x in self.tracks[other]]
            on = sum(c > 0.6 for c, _ in pairs)
            if on > LYING * len(own) or pairs and on > LYING * len(pairs) and max(iou for _, iou in pairs) >= SAME_IOU:
                return True
        return False

    def find(self, events) -> list[Verborgen]:
        """De verborgen passages, gegeven alle tellingen. Elk stuk wordt hooguit één keer gebruikt."""
        if not self.tracks:
            return []
        end = max(next(reversed(t)) for t in self.tracks.values())
        options = []
        for n, line in enumerate(self.lines):
            here = [e for e in events if e.stream.rsplit(" (", 1)[0] == line.name]
            got = {e.track_id for e in here}
            first, second = [], []
            for i, t in self.tracks.items():
                if i in got:
                    continue
                f0, f1 = next(iter(t)), next(reversed(t))
                d, p, s = self._spot(line, t[f1])
                if d <= NEAR * max(8, t[f1][3] - t[f1][1]) and -0.2 < p < 1.2 and f1 <= end - 5:
                    first.append((i, f1, s))
                _, p, s = self._spot(line, t[f0])
                if -0.2 < p < 1.2:
                    second.append((i, f0, s))
            second.sort(key=lambda r: r[1])
            starts = [r[1] for r in second]
            for a, fa, sa in first:
                lo, hi = bisect_right(starts, fa), bisect_right(starts, fa + GAP_LONG_S * self.fps)
                for b, fb, sb in second[lo:hi]:
                    if a == b or sa * sb > 0:
                        continue
                    way = 1 if sb > sa else -1
                    counted = [(e.track_id, e.frame) for e in here if e.counted and ("heen" in e.stream) == (way > 0)]
                    p = self._pair(n, a, b, fa, fb, sa, sb, way, counted)
                    if p is not None:
                        options.append(p)
        out, used = [], set()
        for p in sorted(options, key=lambda p: p.off):
            if (p.line, p.first) not in used and (p.line, p.second) not in used:
                used |= {(p.line, p.first), (p.line, p.second)}
                out.append(p)
        return sorted(out, key=lambda p: p.frame)

    def _pair(self, n, a, b, fa, fb, sa, sb, way, counted) -> Verborgen | None:
        A, B = self.tracks[a], self.tracks[b]
        ba, bb = A[fa].astype(float), B[fb].astype(float)
        h = max(8.0, ba[3] - ba[1])
        if not SIZE[0] < (bb[3] - bb[1]) / h < SIZE[1]:
            return None
        ka, kb = list(A)[-12:][0], list(B)[:12][-1]
        va = (_foot(ba) - _foot(A[ka])) / max(1, fa - ka)
        vb = (_foot(B[kb]) - _foot(bb)) / max(1, kb - fb)
        cos = float(va @ vb / (np.hypot(*va) * np.hypot(*vb) + 1e-9))
        off = float(np.hypot(*(_foot(ba) + (va + vb) / 2 * (fb - fa) - _foot(bb)))) / h
        if cos < MIN_COS or off > MAX_OFF:
            return None
        # De plek waar de verbinding de lijn kruist: binnen het getekende stuk van de lijn.
        k = abs(sa) / (abs(sa) + abs(sb) + 1e-9)
        box = ba + (bb - ba) * k
        place = self._spot(self.lines[n], box)[1]
        if not 0 <= place <= 1:
            return None
        gap = (fb - fa) / self.fps
        exact = off <= EXACT_OFF and cos >= EXACT_COS and gap <= GAP_S
        if not exact:
            mean, share, front = self._hidden(a, b, fa, fb)
            if min(mean, share) < (HIDDEN if gap <= GAP_S else HIDDEN_LONG) or front < FRONT:
                return None
        if self._counted_already(a, counted, fa) or self._counted_already(b, counted, fb):
            return None
        return Verborgen(n, a, b, fa, fb, int(round(fa + (fb - fa) * k)), way, place, tuple(float(v) for v in box), off)
