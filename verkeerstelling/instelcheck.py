"""Controle van de instelling vóór het verwerken, zodat fouten niet pas na uren rekenen opvallen.

Twee soorten controle:
- `geometrie`: alleen de getekende lijnen en instellingen (direct, zonder beeldherkenning).
- `proefbeelden`: herkent voertuigen op een handvol beelden uit de video en kijkt waar verkeer langs een
  lijneinde rijdt. Zo'n voertuig wordt bij het verwerken niet geteld (zie Counter: 'langs lijn').
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from .counting import CountLine, anchor

EDGE = 0.015          # lijneinde binnen 1,5% van de beeldrand = aan de rand
NEAR_EDGE = 0.07      # tellijn (geen kruispunt) binnen 7% van boven- of onderrand: rijrichting vaak onzeker
DEFAULT_NAME = re.compile(r"^(Lijn|Arm) [A-Z0-9]+$")


@dataclass
class Punt:
    """Eén aandachtspunt. `ernst` 2 = waarschijnlijk tellingen gemist, 1 = advies."""
    ernst: int
    tekst: str
    kort: str = ""        # wat er in één oogopslag te zien moet zijn; `tekst` is de volledige uitleg


@dataclass
class Proef:
    """Uitkomst van de controle met proefbeelden."""
    beelden: int = 0
    voertuigen: int = 0
    langs: dict = field(default_factory=dict)      # lijnnaam -> lijst (x, y) voetpunten langs een lijneinde
    over: dict = field(default_factory=dict)       # lijnnaam -> aantal voertuigen vlak bij het getekende stuk
    lijnen: tuple = ()                             # de lijnen waarmee gecontroleerd is


def _at_edge(p, w, h) -> bool:
    return p[0] <= EDGE * w or p[0] >= (1 - EDGE) * w or p[1] <= EDGE * h or p[1] >= (1 - EDGE) * h


def geometrie(lines: list[CountLine], w: int, h: int, junction: bool = False, ijklijnen: int = 0,
              geijkt: bool = False) -> list[Punt]:
    """Aandachtspunten die zonder beeldherkenning te zien zijn."""
    out: list[Punt] = []
    if not lines:
        return [Punt(2, "Teken eerst een tellijn: sleep met de muis dwars over de weg.", "Teken eerst een tellijn")]
    for l in lines:
        ends = [p for p in (l.p1, l.p2) if _at_edge(p, w, h)]
        if ends and not junction:
            out.append(Punt(1, f"{l.name} eindigt aan de beeldrand. Daar is een voertuig maar half te zien. "
                               "Laat de lijn liever net naast de weg eindigen, iets van de rand af.",
                            f"{l.name} loopt tot aan de beeldrand"))
        if not junction:
            ym = (l.p1[1] + l.p2[1]) / 2
            if ym > (1 - NEAR_EDGE) * h or ym < NEAR_EDGE * h:
                out.append(Punt(1, f"{l.name} ligt vlak bij de rand van het beeld. Voertuigen rijden daar snel uit "
                                   "beeld, waardoor de rijrichting vaker onzeker is. Leg de lijn meer naar het midden.",
                                f"{l.name} ligt te dicht bij de rand"))
    if junction:
        if len(lines) < 3:
            out.append(Punt(2, "Kruispunt of rotonde: teken op élke arm een lijn (meestal 3 of 4). Elke plek waar "
                               "verkeer het beeld in of uit rijdt heeft een armlijn nodig.",
                            "Teken op elke arm een lijn"))
        names = [l.name for l in lines if DEFAULT_NAME.match(l.name)]
        if names:
            out.append(Punt(1, "Geef de armen een herkenbare naam (straatnaam of Noord/Oost/…): "
                               + ", ".join(names) + ". Die namen komen in de herkomst-bestemmingstabel.",
                            "Geef de armen een naam"))
    if ijklijnen == 1 and not geijkt:
        out.append(Punt(1, "Snelheid: er is één ijklijn getekend. Teken er nog één langs een tweede onderbroken "
                        "streep, of langs een kantstreep (kies dan 'Doorgetrokken lijn'). Zonder tweede lijn wordt "
                        "geen snelheid gemeten.",
                        "Teken nog één ijklijn voor de snelheid"))
    return out


def proefbeelden(frames: list[np.ndarray], detector, lines: list[CountLine], reach: float = 3.0) -> Proef:
    """Herkent voertuigen op de proefbeelden en telt per lijn de voertuigen die over het verlengde van de lijn
    rijden, net voorbij een lijneinde (binnen `reach` kaderbreedtes). Stilstaande voertuigen (op dezelfde plek
    in meerdere beelden, zoals geparkeerde auto's) tellen niet mee."""
    res = Proef(beelden=len(frames))
    dets = []
    for f in frames:
        d = detector.detect(f)
        dets.append([b for b in d.boxes if (b[2] - b[0]) > 8 and (b[3] - b[1]) > 8])
    res.voertuigen = sum(len(b) for b in dets)

    def iou(a, b):
        ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
        return ix * iy / u if u > 0 else 0.0

    H = frames[0].shape[0] if frames else 0
    for i, boxes in enumerate(dets):
        for b in boxes:
            if b[3] >= H - 3:                 # onderkant buiten beeld: voetpunt onbekend
                continue
            still = sum(1 for j, other in enumerate(dets) if j != i and any(iou(b, o) > 0.7 for o in other))
            if still >= 2:
                continue
            p = anchor(b)
            bw, bh = float(b[2] - b[0]), float(b[3] - b[1])
            over, langs = [], []
            for l in lines:
                v = np.subtract(l.p2, l.p1).astype(float)
                L = float(np.hypot(*v)) or 1.0
                if l.distance(p) > 0.5 * bh:
                    continue
                t = float(np.dot(np.subtract(p, l.p1), v)) / L        # positie langs de lijn, in beeldpunten
                past = -t if t < 0 else t - L                         # hoe ver voorbij het dichtstbijzijnde einde
                if past <= 0:
                    over.append(l.name)
                elif past <= reach * bw:
                    langs.append(l.name)
            for name in over:
                res.over[name] = res.over.get(name, 0) + 1
            if not over:                      # wie over een andere lijn rijdt, wordt daar geteld
                for name in langs:
                    res.langs.setdefault(name, []).append((float(p[0]), float(p[1])))
    return res


def proef_punten(proef: Proef) -> list[Punt]:
    out = []
    for name, pts in proef.langs.items():
        n = len(pts)
        name = name.replace(" ", "\u00a0")               # "Lijn A" niet over twee regels verdelen
        out.append(Punt(2, f"Bij de oranje {'stip' if n == 1 else 'stippen'} rijdt verkeer net naast {name}. Dat wordt niet "
                           "geteld. Trek de lijn verder door, of laat hem zo als dat niet hoeft.",
                        f"Er rijdt verkeer langs {name}"))
    return out


def sample_frames(video: str, n: int = 16, max_side: int = 0):
    """`n` beelden verspreid over de video (niet het allereerste en laatste stuk)."""
    import cv2
    cap = cv2.VideoCapture(video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for k in range(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int((k + 0.5) * total / n))
        ok, f = cap.read()
        if ok:
            frames.append(f)
    cap.release()
    return frames
