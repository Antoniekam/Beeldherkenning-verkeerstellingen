"""Controlevideo: de opname met tellijnen, kaders, voertuigsoort, richting en oplopende tellers erin.

Bedoeld om één op één na te gaan of er niets gemist of dubbel geteld is. De regel voor de kijker is eenvoudig: elk
voertuig dat de tellijn voorbij is, hoort precies één gekleurd kader met één nummer te hebben.

- wit kader: gezien, nog niet geteld;
- gekleurd kader met nummer, soort en richting: geteld (de kleur hoort bij de stroom);
- rood kader: over de tellijn gezien, maar niet geteld;
- grijs kader: geteld maar telt niet mee (weggehaald, langs de lijn of buiten "Wat telt mee?");
- geen kader: niet gezien (of stilstaand).

Rechts naast het beeld staan de tellers per stroom, richting en soort en de laatste tellingen. De kaders volgen het
voertuig met de bewaarde sporen (sporen.py). Bij een telling uit een oudere versie zijn die er niet; dan staat er alleen
rond het moment van tellen een kader."""
from __future__ import annotations

import copy
import queue
import subprocess
import threading
from bisect import bisect_right
from collections import deque
from dataclasses import dataclass, field
from datetime import timedelta
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .categories import FINE
from .counting import BESIDE, DOUBLE_HINT, PART_HINT, anchor
from .project import Project
from .sporen import Sporen

BREED, HOOG = 1280, 960                    # groter beeld wordt verkleind: scheelt tijd en schijfruimte
SMAL = 960                                 # kleiner beeld wordt vergroot, anders zijn de teksten niet te lezen
PANEEL = 380                               # breedte van de kolom met tellers
PANEEL_HOOG = 620                          # lager wordt het beeld niet: de tellers moeten erin passen
TOON_S = 0.6                               # zonder spoor: zo lang voor en na het tellen blijft het kader staan
FLITS_S = 0.4                              # zo lang licht een telling op
ETIKET_S = 2.0                             # zo lang na het tellen staan soort en richting bij het nummer
KWIJT = 2.0                                # 'vlak voor de lijn': hooguit zoveel kaderhoogtes ervandaan
ZELFDE = 0.3                               # twee kaders 'vallen samen' als ze elkaar minstens zo ver overlappen (0 tot 1)
ZELFDE_BEELDEN = 8                         # overdracht: het ene spoor gaat binnen zoveel beelden verder als het andere
ZELFDE_DEEL = 0.3                          # tweede kader: valt minstens dit deel van de gezamenlijke tijd samen ...
ZELFDE_LEVEN = 0.5                         # ... en is minstens dit deel van zijn leven samen met het getelde kader in beeld
ZELFDE_OVER = 0.8                          # overname: het getelde spoor houdt op, en dit kader lag er zo vaak op
MEE = 0.45                                 # rijdt mee: valt minstens dit deel van zijn leven samen met getelde kaders
GATEN = 0.4                                # ... en is in minstens dit deel van de beelden niet gezien
NA_S = 1.0                                 # een rood kader blijft zo lang staan nadat het voertuig uit het zicht raakte
WIT, ROOD, GRIJS = (255, 255, 255), (255, 45, 45), (150, 150, 150)
# Kleur per stroom (rgb). Geen rood, wit of grijs: die hebben een eigen betekenis.
KLEUREN = [(64, 200, 255), (255, 204, 0), (80, 220, 100), (255, 130, 220), (255, 150, 50), (170, 140, 255),
           (0, 220, 200), (200, 230, 60), (90, 140, 255), (230, 170, 120)]
_ASCII = str.maketrans({"→": "->", "é": "e", "ë": "e", "ï": "i", "ö": "o", "ü": "u", "‘": "'", "’": "'"})
_LETTERS = Path(__file__).resolve().parent / "gui" / "middelen"


# ------------------------------------------------------------------------------------- teller in het voorbeeldbeeld
def _tekst(beeld, tekst: str, x: int, y: int, schaal: float = 0.6, kleur=(255, 255, 255), dik: int = 1):
    tekst = tekst.translate(_ASCII)
    (w, h), _ = cv2.getTextSize(tekst, cv2.FONT_HERSHEY_SIMPLEX, schaal, dik)
    cv2.rectangle(beeld, (x - 4, y - h - 6), (x + w + 4, y + 5), (0, 0, 0), -1)
    cv2.putText(beeld, tekst, (x, y), cv2.FONT_HERSHEY_SIMPLEX, schaal, kleur, dik, cv2.LINE_AA)
    return h + 13


def teken_teller(beeld, tellers: dict, totaal: int, kop: str = ""):
    """Linksboven de stand per stroom en het totaal (voorbeeldbeeld tijdens het verwerken)."""
    y = 28
    if kop:
        y += _tekst(beeld, kop, 12, y, 0.55, (200, 200, 200))
    y += _tekst(beeld, f"Geteld: {totaal}", 12, y, 0.8, (255, 255, 255), 2)
    for naam, n in list(tellers.items())[:10]:
        y += _tekst(beeld, f"{naam}: {n}", 12, y, 0.55)


# ------------------------------------------------------------------------------------------- wat er te tekenen valt
@dataclass
class Baan:
    """Eén kader dat over de beelden meeloopt."""
    beelden: np.ndarray
    kaders: np.ndarray
    tellingen: list = field(default_factory=list)    # de tellingen van dit voertuig, op volgorde
    los: bool = False                                # tweede kader op een voertuig dat al een kader heeft
    rood_vanaf: int | None = None                    # vanaf dit beeld: over de tellijn, maar niet geteld
    eind: int = 0                                    # laatste beeld waarop het kader te zien is

    @property
    def start(self) -> int:
        return int(self.beelden[0])

    def kader(self, f: int):
        """Het kader op beeld f; tussen twee waarnemingen in schuift het gelijkmatig mee."""
        i = bisect_right(self.beelden, f) - 1
        if i < 0:
            return self.kaders[0]
        if i + 1 >= len(self.beelden) or self.beelden[i] == f:
            return self.kaders[i]
        a, b = int(self.beelden[i]), int(self.beelden[i + 1])
        return self.kaders[i] + (self.kaders[i + 1].astype(np.float32) - self.kaders[i]) * ((f - a) / (b - a))


def _bewoog(kaders) -> bool:
    """Stilstaande dingen (geparkeerde auto, bord, paaltje) krijgen geen kader; ze kruisen geen tellijn.
    Gemeten van het begin naar het eind van het spoor (middelste van het eerste en van het laatste vijfde deel), niet
    als uiterste uitslag: het kader van iets dat stilstaat trilt en springt soms even naar een voertuig dat erlangs
    rijdt, maar komt weer op dezelfde plek uit."""
    k = kaders.astype(np.float32)
    x, y = (k[:, 0] + k[:, 2]) / 2, k[:, 3]
    n = max(1, len(k) // 5)
    weg = abs(float(np.median(x[-n:]) - np.median(x[:n]))) + abs(float(np.median(y[-n:]) - np.median(y[:n])))
    return weg > 0.4 * max(1.0, float(np.median(k[:, 3] - k[:, 1])))


def _zelfde_plek(a, b) -> float:
    """Hoeveel twee kaders samenvallen (overlap gedeeld door wat ze samen beslaan), 0 tot 1."""
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return float(w * h / max(1.0, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h))


def _is_geteld(b: "Baan", buren) -> "Baan | None":
    """Het getelde voertuig waar dit ongetelde kader eigenlijk bij hoort, of None.
    Het volgen raakt een voertuig soms even kwijt en gaat verder onder een nieuw spoor, of zet kort een tweede kader
    op hetzelfde voertuig. Dat oude of tweede kader houdt vlak voor de lijn op, maar het voertuig zelf is geteld.
    Drie gevallen tellen:
    - overdracht: het ene spoor houdt op en het andere gaat binnen `ZELFDE_BEELDEN` beelden verder op dezelfde plek;
    - tweede kader: het is minstens `ZELFDE_LEVEN` van zijn leven samen met het getelde kader in beeld en valt er
      minstens `ZELFDE_DEEL` van die tijd mee samen;
    - overname: het getelde spoor houdt op terwijl dit kader er minstens `ZELFDE_OVER` van de tijd op lag.
    Een eigen voertuig dat even achter of naast een geteld voertuig rijdt valt hier niet onder: dat valt er maar kort
    mee samen, en blijft dus rood. Gekozen op twee stukken (snelweg en rotonde) met de proef "haal een telling weg:
    het voertuig moet rood worden"."""
    for g in buren:
        _, i, j = np.intersect1d(b.beelden, g.beelden, assume_unique=True, return_indices=True)
        if len(i) <= 2:
            # (vrijwel) geen beeld gemeen: het ene spoor houdt op en het andere gaat direct verder op dezelfde plek
            for eind, begin in ((b, g), (g, b)):
                gat = int(begin.beelden[0]) - int(eind.beelden[-1])
                if -2 < gat <= ZELFDE_BEELDEN and _zelfde_plek(eind.kaders[-1], begin.kaders[0]) >= ZELFDE:
                    return g
        if len(i) == 0:
            continue
        # Het getelde spoor houdt op terwijl dit kader er steeds op lag: dit kader is hetzelfde voertuig en rijdt door.
        lang = len(i) >= ZELFDE_LEVEN * len(b.beelden)
        if not lang and not (g.start <= b.start and g.beelden[-1] < b.beelden[-1] and len(i) >= 10):
            continue
        samen = sum(_zelfde_plek(b.kaders[m], g.kaders[n]) >= ZELFDE for m, n in zip(i, j))
        if samen >= (ZELFDE_DEEL if lang else ZELFDE_OVER) * len(i):
            return g
    return None


def _rijdt_mee(b: "Baan", buren) -> "Baan | None":
    """Het getelde voertuig waar dit ongetelde kader het langst op ligt, als het minstens `MEE` van zijn leven op
    getelde voertuigen ligt; anders None. In druk verkeer springt een tweede kader soms van het ene getelde voertuig op
    het andere; op geen van die twee ligt het lang genoeg voor `_is_geteld`. Een voertuig dat echt gemist is rijdt een
    groot deel van de tijd vrij, of komt achter een ander vandaan en valt er dan niet mee samen."""
    if len(b.beelden) > (1 - GATEN) * (int(b.beelden[-1]) - b.start + 1):
        return None
    op: dict[int, int] = {}
    for f, k in zip(b.beelden.tolist(), b.kaders):
        i = max((i for i, g in enumerate(buren) if g.start <= f <= g.beelden[-1]),
                key=lambda i: _zelfde_plek(k, buren[i].kader(f)), default=None)
        if i is not None and _zelfde_plek(k, buren[i].kader(f)) >= ZELFDE:
            op[i] = op.get(i, 0) + 1
    if sum(op.values()) < MEE * len(b.beelden):
        return None
    return buren[max(op, key=op.get)]


def _ligt_op(beelden, kaders, ander: Baan) -> bool:
    """Ligt dit kader vrijwel zijn hele leven vrijwel helemaal in dat van een geteld voertuig? Dan is het daar een los
    stuk van (aanhanger, lading). Bewust streng: een auto die naast een vrachtwagen rijdt mag niet wegvallen."""
    _, i, j = np.intersect1d(beelden, ander.beelden, assume_unique=True, return_indices=True)
    if len(i) < 0.8 * len(beelden):
        return False
    a, b = kaders[i].astype(np.float32), ander.kaders[j].astype(np.float32)
    w = np.minimum(a[:, 2], b[:, 2]) - np.maximum(a[:, 0], b[:, 0])
    h = np.minimum(a[:, 3], b[:, 3]) - np.maximum(a[:, 1], b[:, 1])
    deel = np.clip(w, 0, None) * np.clip(h, 0, None) / np.maximum(1.0, (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]))
    return int((deel > 0.8).sum()) >= 0.8 * len(beelden)


def _naar_de_lijn(kaders, lijn) -> bool:
    """Reed dit spoor naar de tellijn toe en houdt het er vlak voor op? (Omgekeerde kaders: begint het er vlak achter?)"""
    eind, eerder = kaders[-1].astype(float), kaders[-min(12, len(kaders))].astype(float)
    p, q = np.array(lijn.p1, float), np.array(lijn.p2, float)
    voet, was = np.array(anchor(eind)), np.array(anchor(eerder))
    plek = float((voet - p) @ (q - p)) / max(1.0, float((q - p) @ (q - p)))
    h = max(8.0, eind[3] - eind[1])
    dichterbij = lijn.distance(tuple(was)) - lijn.distance(tuple(voet))
    return 0 <= plek <= 1 and lijn.distance(tuple(voet)) <= KWIJT * h and dichterbij > 0.1 * h


def _op_de_lijn(beelden, kaders, klasse: int, lijnen, laatste: int) -> int | None:
    """Beeld waarop een ongeteld spoor de tellijn kruiste, of waarop het er vlak voor verdween of vlak achter begon:
    dan kan het voertuig op de lijn achter een ander zijn gemist. `laatste`: het laatste beeld van de video.
    Dat geldt voor elke klasse: van een motor achter een bestelbus ziet het model soms alleen de bestuurder."""
    punten = [anchor(k) for k in kaders.astype(float)]
    for lijn in lijnen:
        for a, b, f in zip(punten, punten[1:], beelden[1:]):
            if lijn.crossed(a, b):
                return int(f)
    if len(beelden) >= 3:
        for lijn in lijnen:
            if beelden[-1] < laatste - 5 and _naar_de_lijn(kaders, lijn):
                return int(beelden[-1])
            if beelden[0] > 5 and _naar_de_lijn(kaders[::-1], lijn):
                return int(beelden[0])
    return None


def banen(project: Project, sporen: Sporen | None, fps: float) -> list[Baan]:
    """Alle kaders van de video, op volgorde van het beeld waarop ze beginnen."""
    per_spoor: dict[int, list] = {}
    for e in sorted(project.events, key=lambda e: e.frame):
        per_spoor.setdefault(e.track_id, []).append(e)
    uit, over, getekend = [], [], set()
    if sporen is not None:
        for i, klasse, beelden, kaders in zip(sporen.ids, sporen.klassen, sporen.beelden, sporen.kaders):
            if i in per_spoor:
                uit.append(Baan(beelden, kaders, per_spoor[i]))
                getekend.add(i)
            elif sporen.eigenaar(i) in per_spoor:
                uit.append(Baan(beelden, kaders, per_spoor[sporen.eigenaar(i)], los=True))
            elif _bewoog(kaders):
                over.append((klasse, Baan(beelden, kaders)))
    marge = int(TOON_S * fps)
    for i, tellingen in per_spoor.items():
        # Zonder spoor (oudere telling, of alleen beweging of lampen gezien): een stilstaand kader rond het tellen.
        for e in tellingen if i not in getekend else ():
            if len(e.box) == 4:
                uit.append(Baan(np.array([max(0, e.frame - marge), e.frame + marge]), np.array([e.box, e.box], float), [e]))
    geteld = sorted((b for b in uit if b.tellingen), key=lambda b: b.start)
    starts = [b.start for b in geteld]
    langste = max((int(b.beelden[-1]) - b.start for b in geteld), default=0)
    for klasse, b in over:
        eind = int(b.beelden[-1])
        buren = [g for g in geteld[bisect_right(starts, b.start - langste - 1):bisect_right(starts, eind)]
                 if g.beelden[-1] >= b.start]
        op = next((g for g in buren if _ligt_op(b.beelden, b.kaders, g)), None)
        if op is not None:
            b.tellingen, b.los = op.tellingen, True
        else:
            f = _op_de_lijn(b.beelden, b.kaders, klasse, project.lines, sporen.tot or 10 ** 9)
            zelfde = _is_geteld(b, buren) if f is not None else None
            if zelfde is None and f in (b.start, eind):        # begint of eindigt bij de lijn, kruist hem niet zelf
                zelfde = _rijdt_mee(b, buren)
            if zelfde is not None:
                b.tellingen, b.los = zelfde.tellingen, True
            # Al geteld op beweging of lampen: dat kader staat op dezelfde plek op de lijn.
            elif f is not None and not any(g.tellingen[0].track_id < 0 and g.start <= f <= g.beelden[-1]
                                           and _overlapt(b.kader(f), g.kaders[0]) for g in buren):
                b.rood_vanaf = f
        uit.append(b)
    for b in uit:
        b.eind = int(b.beelden[-1]) + (int(NA_S * fps) if b.rood_vanaf is not None else 0)
    return sorted(uit, key=lambda b: b.start)


def _overlapt(a, b) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def _telt_niet(e) -> str:
    return "" if e.counted else "langs de lijn" if e.status == BESIDE else "weggehaald" if e.status == "verwijderd" else e.buiten


# ------------------------------------------------------------------------------------------------------- tekenen
@lru_cache(maxsize=16)
def _letter(maat: int, vet: bool = False):
    from PIL import ImageFont
    return ImageFont.truetype(str(_LETTERS / ("Inter-SemiBold.ttf" if vet else "Inter-Medium.ttf")), maat)


@lru_cache(maxsize=4000)
def _label(tekst: str, kleur: tuple) -> np.ndarray:
    """Een etiket als klein plaatje (bgr): donkere letters op de kleur van het kader."""
    from PIL import Image, ImageDraw
    f = _letter(16, True)
    b = int(f.getlength(tekst)) + 12
    im = Image.new("RGB", (b, 24), kleur)
    ImageDraw.Draw(im).text((6, 12), tekst, font=f, fill=WIT if kleur == ROOD else (15, 15, 15), anchor="lm")
    return np.asarray(im)[:, :, ::-1].copy()


def _plak(beeld, plaatje, x: int, y: int):
    h, w = plaatje.shape[:2]
    bh, bw = beeld.shape[:2]
    x, y = min(max(0, x), bw - w), min(max(0, y), bh - h)
    if x >= 0 and y >= 0:
        beeld[y:y + h, x:x + w] = plaatje


ACHTER = (24, 24, 27)                      # kleur van de kolom met tellers


@lru_cache(maxsize=6000)
def _woord(tekst: str, maat: int, vet: bool, kleur: tuple) -> np.ndarray:
    """Een stukje tekst voor de kolom als plaatje (bgr). Letters tekenen is traag, dus elk stukje gebeurt één keer."""
    from PIL import Image, ImageDraw
    f = _letter(maat, vet)
    im = Image.new("RGB", (int(f.getlength(tekst)) + 2, maat + 8), ACHTER)
    ImageDraw.Draw(im).text((0, maat // 2 + 4), tekst, font=f, fill=kleur, anchor="lm")
    return np.asarray(im)[:, :, ::-1].copy()


class _Doek:
    """Kolom waarop tekst en blokjes komen; y is steeds het midden van de regel."""

    def __init__(self, hoog: int):
        self.beeld = np.empty((hoog, PANEEL, 3), np.uint8)
        self.beeld[:] = ACHTER[::-1]

    def text(self, xy, tekst: str, maat: int, vet: bool = False, fill=WIT, anchor: str = "lm"):
        p = _woord(tekst, maat, vet, fill)
        _plak(self.beeld, p, xy[0] - (p.shape[1] if anchor == "rm" else 0), xy[1] - p.shape[0] // 2)

    def blok(self, vak, kleur, rand: int = -1):
        x1, y1, x2, y2 = vak
        cv2.rectangle(self.beeld, (x1, y1), (x2, y2), kleur[::-1], rand)


@lru_cache(maxsize=4000)
def _kort(tekst: str, maat: int, breed: float) -> str:
    f = _letter(maat)
    if f.getlength(tekst) <= breed:
        return tekst
    while tekst and f.getlength(tekst + "…") > breed:
        tekst = tekst[:-1]
    return tekst.rstrip() + "…"


class Paneel:
    """De kolom rechts: tijd, totaal, tellers per stroom en per soort, en de laatste tellingen."""
    KOLOMMEN = 4          # meer stromen dan dit passen niet als kolom; dan staat er per soort alleen het totaal

    def __init__(self, project: Project, hoog: int, kleuren: dict, met_sporen: bool):
        self.hoog, self.kleuren, self.met_sporen = hoog, kleuren, met_sporen
        mee = [e for e in project.events if e.counted]
        self.stromen = [s for s in kleuren if any(e.stream == s for e in mee)]
        aanwezig = {e.category for e in mee}
        self.soorten = [c for c in FINE if c in aanwezig] + sorted(aanwezig - set(FINE))
        self.per: dict[tuple, int] = {}
        self.totaal = self.rood = 0
        self.laatste: deque = deque(maxlen=12)
        self._sleutel, self._beeld = None, None

    def tel(self, e, tijd: str):
        self.totaal += 1
        self.per[e.stream, e.category] = self.per.get((e.stream, e.category), 0) + 1
        self.laatste.appendleft((e, tijd))

    def beeld(self, klok: str) -> np.ndarray:
        sleutel = (klok, self.totaal, self.rood)
        if sleutel != self._sleutel:           # alleen opnieuw tekenen als er iets verandert
            self._sleutel, self._beeld = sleutel, self._teken(klok)
        return self._beeld

    def _teken(self, klok: str) -> np.ndarray:
        d = _Doek(self.hoog)
        L, R, zacht = 16, PANEEL - 16, (165, 165, 172)
        klein, gewoon, vet = (13,), (15,), (15, True)
        d.text((L, 20), klok, *klein, fill=zacht, anchor="lm")
        d.text((L, 52), f"{self.totaal} geteld", *(28, True), fill=WIT, anchor="lm")
        if self.rood:
            d.text((R, 52), f"{self.rood} niet geteld", *vet, fill=ROOD, anchor="rm")
        y = 88
        uitleg_y = self.hoog - 88
        for s in self.stromen:
            if y > uitleg_y - 20:
                break
            n = sum(v for (st, _), v in self.per.items() if st == s)
            d.blok((L, y - 6, L + 12, y + 6), self.kleuren[s])
            d.text((L + 20, y), _kort(s, gewoon[0], R - L - 70), *gewoon, fill=WIT, anchor="lm")
            d.text((R, y), str(n), *vet, fill=WIT, anchor="rm")
            y += 21
        # Tabel: soort tegen stroom. De laatste kolom is het totaal.
        y += 14
        kolom = self.stromen if 1 < len(self.stromen) <= self.KOLOMMEN else []
        xs = [R - 46 * (len(kolom) - i) for i in range(len(kolom))]
        for x, s in zip(xs, kolom):
            d.blok((x - 12, y - 6, x, y + 6), self.kleuren[s])
        d.text((R, y), "Totaal", *klein, fill=zacht, anchor="rm")
        d.text((L, y), "Soort", *klein, fill=zacht, anchor="lm")
        y += 20
        for c in self.soorten:
            if y > uitleg_y - 20:
                break
            tot = sum(v for (_, k), v in self.per.items() if k == c)
            d.text((L, y), _kort(c, gewoon[0], (xs[0] - 40 if xs else R - 50) - L), *gewoon, fill=WIT if tot else zacht, anchor="lm")
            for x, s in zip(xs, kolom):
                n = self.per.get((s, c), 0)
                d.text((x, y), str(n), *gewoon, fill=WIT if n else (95, 95, 102), anchor="rm")
            d.text((R, y), str(tot), *vet, fill=WIT if tot else (95, 95, 102), anchor="rm")
            y += 20
        # Laatste tellingen: wat er in beeld oplicht, nog even terug te lezen.
        y += 14
        if y + 44 < uitleg_y:
            d.text((L, y), "Laatst geteld", *klein, fill=zacht, anchor="lm")
            y += 20
            for e, tijd in self.laatste:
                if y > uitleg_y - 14:
                    break
                d.blok((L, y - 5, L + 10, y + 5), self.kleuren[e.stream])
                dubbel = any(r in (DOUBLE_HINT, PART_HINT) for r in e.reasons) and e.open_twijfel
                d.text((L + 18, y), _kort(f"{e.id}  {e.category}" + ("  dubbel?" if dubbel else ""), klein[0], R - L - 90),
                       *klein, fill=(255, 190, 60) if dubbel else WIT, anchor="lm")
                d.text((R, y), tijd, *klein, fill=zacht, anchor="rm")
                y += 18
        d.blok((L, uitleg_y, R, uitleg_y), (60, 60, 66))
        regels = ([(self.kleuren[self.stromen[0]] if self.stromen else KLEUREN[0], "geteld, met nummer"),
                   (WIT, "gezien, nog niet geteld"), (ROOD, "over de tellijn, niet geteld")] if self.met_sporen
                  else [(None, "Kaders alleen rond het tellen."), (None, "Verwerk de video opnieuw om"),
                        (None, "ook ongetelde voertuigen te zien.")])
        for i, (kleur, tekst) in enumerate(regels):
            yy = uitleg_y + 18 + 20 * i
            if kleur:
                d.blok((L, yy - 6, L + 14, yy + 6), kleur, 2)
            d.text((L + (24 if kleur else 0), yy), tekst, *klein, fill=zacht, anchor="lm")
        if self.met_sporen:
            d.text((L, uitleg_y + 76), "Geen kader = niet gezien, of het staat stil", *klein, fill=zacht, anchor="lm")
        return d.beeld


# ------------------------------------------------------------------------------------------------------ wegschrijven
# Videokaart eerst (NVIDIA, Intel, AMD), anders de processor.
CODERS = (("h264_nvenc", ["-preset", "p4", "-rc", "vbr", "-cq", "27", "-b:v", "0"]),
          ("h264_qsv", ["-global_quality", "26"]),
          ("h264_amf", ["-quality", "speed", "-rc", "cqp", "-qp_i", "25", "-qp_p", "27"]),
          ("libx264", ["-preset", "veryfast", "-crf", "26"]))
_VENSTERLOOS = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _ffmpeg() -> str | None:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:                      # niet meegeleverd: OpenCV schrijft de video dan zelf
        return None


@lru_cache(maxsize=1)
def codeerder() -> tuple[str, list] | None:
    """De snelste h264-codeerder die op deze computer echt werkt (elke wordt kort geprobeerd)."""
    exe = _ffmpeg()
    for naam, opties in CODERS if exe else ():
        proef = [exe, "-v", "error", "-f", "lavfi", "-i", "color=gray:s=640x480:r=25:d=0.4", "-pix_fmt", "yuv420p", "-c:v", naam,
                 *opties, "-f", "null", "-"]
        try:
            if subprocess.run(proef, stdin=subprocess.DEVNULL, capture_output=True, timeout=30, creationflags=_VENSTERLOOS).returncode == 0:
                return naam, opties
        except (OSError, subprocess.TimeoutExpired):
            continue
    return None


class Schrijver:
    """Codeert de beelden in een eigen draad, zodat tekenen en coderen tegelijk lopen."""

    def __init__(self, pad: Path, fps: float, maat: tuple[int, int]):
        self.pad, self.fout, self.proc, self.cv = pad, "", None, None
        coder = codeerder()
        if coder:
            naam, opties = coder
            self.log = deque(maxlen=20)
            self.proc = subprocess.Popen(
                [_ffmpeg(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{maat[0]}x{maat[1]}", "-r", f"{fps:.6f}",
                 "-i", "-", "-c:v", naam, *opties, "-g", str(max(1, round(fps))), "-pix_fmt", "yuv420p", "-color_range", "tv",
                 "-colorspace", "smpte170m", "-color_primaries", "smpte170m", "-color_trc", "smpte170m",
                 "-movflags", "+faststart", "-f", "mp4", str(pad)],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, creationflags=_VENSTERLOOS)
            self.lezer = threading.Thread(target=lambda: self.log.extend(self.proc.stderr), daemon=True)
            self.lezer.start()
        else:
            self.cv = cv2.VideoWriter(str(pad), cv2.VideoWriter_fourcc(*"mp4v"), fps, maat)
            if not self.cv.isOpened():
                raise RuntimeError(f"Kan de controlevideo niet schrijven: {pad}")
        self.rij: queue.Queue = queue.Queue(maxsize=8)
        self.draad = threading.Thread(target=self._werk, daemon=True)
        self.draad.start()

    def _werk(self):
        while (beeld := self.rij.get()) is not None:
            if self.fout:
                continue                   # leegtrekken, zodat het tekenen niet blijft wachten
            try:
                if self.cv is not None:
                    self.cv.write(beeld)
                else:
                    self.proc.stdin.write(cv2.cvtColor(beeld, cv2.COLOR_BGR2YUV_I420))
            except Exception as exc:       # meestal: schijf vol of het bestand is niet te schrijven
                self.fout = str(exc) or type(exc).__name__

    def schrijf(self, beeld):
        if self.fout:
            raise RuntimeError(self._reden())
        self.rij.put(beeld)

    def _reden(self) -> str:
        if self.proc is not None:
            self.lezer.join(2)
            regels = [r.decode("utf-8", "replace").strip() for r in self.log]
            if regels:
                return f"Kan de controlevideo niet schrijven: {regels[0]}"
        return f"Kan de controlevideo niet schrijven: {self.fout}"

    def sluit(self, afbreken: bool = False):
        self.rij.put(None)
        self.draad.join()
        if self.cv is not None:
            self.cv.release()
            return
        if afbreken:
            self.proc.kill()
        try:
            self.proc.stdin.close()
        except OSError as exc:
            self.fout = self.fout or str(exc)
        code = self.proc.wait()
        self.lezer.join(2)
        self.proc.stderr.close()
        if not afbreken and (code or self.fout):
            self.fout = self.fout or f"code {code}"
            raise RuntimeError(self._reden())


# --------------------------------------------------------------------------------------------------- de hele video
@dataclass
class Uitkomst:
    pad: Path
    niet_geteld: list[float]      # tijden (s in de video) waarop een voertuig over de tellijn ging zonder telling
    met_sporen: bool              # False: telling uit een oudere versie, ongetelde voertuigen zijn dan niet bekend


def standaardpad(project: Project) -> Path:
    return project.folder.parent / f"{Path(project.video).stem} controlevideo.mp4"


def _maat(w: int, h: int) -> tuple[int, int]:
    s = min(BREED / w, HOOG / h, max(1.0, SMAL / w, PANEEL_HOOG / h))
    return int(w * s) // 2 * 2, int(h * s) // 2 * 2


def maak(project: Project, pad: str | Path, on_progress=None, should_stop=None) -> Uitkomst | None:
    """Schrijft de controlevideo (mp4) van alles wat verwerkt is. Geeft None na afbreken."""
    from .pipeline import FrameReader      # pipeline gebruikt deze module ook

    project = copy.deepcopy(project)       # intussen kan iemand tellingen nakijken
    pad = Path(pad)
    if pad.exists() and Path(project.video).exists() and pad.samefile(project.video):
        raise RuntimeError("Kies een andere naam: dit is de opname zelf.")
    cap = cv2.VideoCapture(project.video)
    if not cap.isOpened():
        raise RuntimeError(f"Kan de video niet openen: {project.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    totaal = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if project.proef_s:
        totaal = min(totaal, int(project.proef_s * fps))
    sporen = Sporen.load(project.folder)
    if sporen is not None and sporen.tot:
        totaal = min(totaal, sporen.tot)   # halverwege gestopt: de rest is niet geteld en hoort er niet in
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    maat = _maat(max(1, w), max(1, h))
    s = maat[0] / max(1, w)
    hoog = max(maat[1], PANEEL_HOOG)
    kleuren = {n: KLEUREN[i % len(KLEUREN)] for i, n in enumerate(sorted({e.stream for e in project.events}))}
    paneel = Paneel(project, hoog, kleuren, sporen is not None)
    alle = banen(project, sporen, fps)
    rood = sorted(b.rood_vanaf for b in alle if b.rood_vanaf is not None and b.rood_vanaf < totaal)
    events = sorted((e for e in project.events if e.counted), key=lambda e: e.frame)
    lijnen = [((int(l.p1[0] * s), int(l.p1[1] * s)), (int(l.p2[0] * s), int(l.p2[1] * s)), l.name) for l in project.lines]
    flits, begin = max(1, int(FLITS_S * fps)), project.start_dt()
    enkel = len(project.lines) == 1

    def klok(f: int, dag: bool = True) -> str:
        if begin:                                    # het begin kan op een deel van een seconde vallen (klok in beeld)
            return (begin + timedelta(seconds=f / project.time_fps)).strftime("%d-%m-%Y  %H:%M:%S" if dag else "%H:%M:%S")
        return str(timedelta(seconds=int(f / project.time_fps)))

    def etiket(e) -> str:
        weg = _telt_niet(e)
        richting = e.stream[:-1].rsplit(" (", 1)[1] if e.omkeerbaar and enkel else e.stream
        return f"{e.id}  {e.category}{'?' if e.open_twijfel else ''}  {richting}" + (f"  telt niet mee: {weg}" if weg else "")

    def teken(beeld, b: Baan, f: int):
        x1, y1, x2, y2 = (int(round(v * s)) for v in b.kader(f))
        nu = None
        for e in b.tellingen:
            if e.frame <= f:
                nu = e
        if nu is not None:
            kleur = kleuren[nu.stream] if nu.counted else GRIJS
            dik = 1 if b.los else 5 if f - nu.frame < flits else 2
        elif b.los:
            return
        elif b.rood_vanaf is not None and f >= b.rood_vanaf:
            kleur, dik = ROOD, 3
        else:
            kleur, dik = WIT, 2
        if kleur == WIT:                   # donkere rand: anders valt wit weg tegen een witte vrachtwagen
            cv2.rectangle(beeld, (x1, y1), (x2, y2), (0, 0, 0), 4)
        cv2.rectangle(beeld, (x1, y1), (x2, y2), kleur[::-1], dik)
        if b.los:
            return
        if nu is not None:
            # Het hele etiket kort na het tellen; daarna alleen het nummer, anders dekken etiketten ander verkeer af.
            vol = f - nu.frame < ETIKET_S * fps or not nu.counted
            _plak(beeld, _label(etiket(nu) if vol else str(nu.id), kleur), x1 - 1, y1 - 25)
        elif kleur == ROOD:
            _plak(beeld, _label("NIET GETELD", ROOD), x1 - 1, y1 - 25)

    pad.parent.mkdir(parents=True, exist_ok=True)
    deel = pad.with_name(pad.stem + " (bezig).mp4")          # pas met de echte naam als hij af is
    lezer = FrameReader(cap, ahead=8, prepare=(lambda b: cv2.resize(b, maat, interpolation=cv2.INTER_AREA if s < 0.5 else cv2.INTER_LINEAR))
                        if s != 1 else None)
    schrijver, gelukt = None, False
    try:
        schrijver = Schrijver(deel, fps, (maat[0] + PANEEL, hoog))
        k = volgende = r = 0
        actief: list[Baan] = []
        opgelicht: dict[int, tuple] = {}
        f = 0
        while f < totaal:
            if should_stop and should_stop():
                break
            ok, bron, klaar = lezer.read_ready()
            if not ok:
                break
            doek = np.empty((hoog, maat[0] + PANEEL, 3), np.uint8)
            if hoog > maat[1]:
                doek[maat[1]:, :maat[0]] = 24
            doek[:maat[1], :maat[0]] = bron[:maat[1], :maat[0]] if klaar is None else klaar
            beeld = doek[:maat[1], :maat[0]]
            while k < len(events) and events[k].frame <= f:        # de teller loopt op het moment van tellen op
                e = events[k]
                paneel.tel(e, klok(e.frame, dag=False))
                for i, l in enumerate(project.lines):
                    if e.stream.startswith((f"{l.name} (", f"{l.name} →")):
                        opgelicht[i] = (f + flits, kleuren[e.stream])
                k += 1
            while r < len(rood) and rood[r] <= f:
                r += 1
            paneel.rood = r
            for i, (p1, p2, naam) in enumerate(lijnen):
                tot, kleur = opgelicht.get(i, (0, WIT))
                aan = f < tot
                cv2.line(beeld, p1, p2, (0, 0, 0), 6 if aan else 4, cv2.LINE_AA)
                cv2.line(beeld, p1, p2, (kleur if aan else WIT)[::-1], 5 if aan else 2, cv2.LINE_AA)
                if not enkel:
                    _plak(beeld, _label(naam, WIT), p1[0] + 6, p1[1] + 6)
            while volgende < len(alle) and alle[volgende].start <= f:
                actief.append(alle[volgende])
                volgende += 1
            actief = [b for b in actief if b.eind >= f]
            for b in sorted(actief, key=lambda b: bool(b.tellingen) or b.rood_vanaf is not None):    # geteld bovenop
                teken(beeld, b, f)
            doek[:, maat[0]:] = paneel.beeld(klok(f))
            schrijver.schrijf(doek)
            if on_progress and f % 50 == 0:
                on_progress(f, totaal)
            f += 1
        else:
            gelukt = True
        gelukt = gelukt or not (should_stop and should_stop())     # het bestand hield eerder op dan het beloofde
    finally:
        lezer.release()
        if schrijver is not None:
            try:
                schrijver.sluit(afbreken=not gelukt)
            finally:
                if not gelukt or schrijver.fout:
                    deel.unlink(missing_ok=True)
    if not gelukt:
        return None
    try:
        deel.replace(pad)
    except OSError:                        # de vorige controlevideo staat nog open in een speler
        deel.unlink(missing_ok=True)
        raise RuntimeError(f"Kan {pad.name} niet vervangen. Staat de video nog open in een speler?") from None
    return Uitkomst(pad, [x / fps for x in rood], sporen is not None)
