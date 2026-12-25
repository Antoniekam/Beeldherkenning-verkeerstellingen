"""Kiezen wat er meetelt: één strook, bepaalde routes, bepaalde voertuigen, of een stuk van het beeld niet.

Het programma telt altijd alles. Deze keuze is een filter op de uitkomst: een passage die erbuiten valt blijft
bewaard met de reden erbij (`Event.buiten`) en telt weer mee zodra de keuze verandert. De video hoeft daarvoor
niet opnieuw verwerkt te worden. Bewust geen masker over het beeld en geen filter in het detectiemodel: daarvan
breken sporen, en een gebroken spoor geeft gemiste en dubbele voertuigen (zie docs/telkeuze.md).

Alles gaat uit van het punt waar het voertuig op het wegdek staat op het moment dat het de tellijn passeert. Het
midden van het kader zou een hoge vrachtwagen in de strook ernaast zetten."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

VLAK = "uitgesloten vlak"
STROOK = "andere strook"
ROUTE = "andere route"
KLASSE = "ander voertuig"

RAND = 0.12        # binnen dit deel van een strookbreedte vanaf een grens is de strook onzeker


@dataclass
class Stroken:
    """Verdeling van één tellijn in stroken. Grenzen als plek op de lijn: 0 = begin (p1), 1 = eind (p2)."""
    grenzen: list[float] = field(default_factory=list)     # n - 1 grenzen, oplopend
    uit: list[int] = field(default_factory=list)           # strooknummers (vanaf 1) die niet meetellen

    @property
    def aantal(self) -> int:
        return len(self.grenzen) + 1

    def nummer(self, t: float) -> tuple[int, bool]:
        """(strooknummer vanaf 1, onzeker?) voor een plek op de lijn. Elk voertuig krijgt precies één strook."""
        g = sorted(self.grenzen)
        n = sum(t >= x for x in g)
        randen = [0.0] + g + [1.0]
        breedte = randen[n + 1] - randen[n]
        # Alleen een grens tussen twee stroken maakt onzeker, het einde van de lijn niet.
        dichtbij = min([abs(t - x) for x in g], default=1.0)
        return n + 1, dichtbij < RAND * breedte


@dataclass
class Telkeuze:
    vlakken: list[list] = field(default_factory=list)      # veelhoeken [[x, y], ...] waarin niet geteld wordt
    stroken: dict[str, Stroken] = field(default_factory=dict)
    # Wat NIET telt, zodat een route of klasse die later opduikt vanzelf meetelt en niets ongemerkt verdwijnt.
    routes_uit: list[str] = field(default_factory=list)
    klassen_uit: list[str] = field(default_factory=list)

    @property
    def actief(self) -> bool:
        """Kan er door deze keuze iets buiten de telling vallen?"""
        return bool(self.vlakken or self.routes_uit or self.klassen_uit or any(s.uit for s in self.stroken.values()))

    def to_dict(self) -> dict:
        return {"vlakken": [[list(p) for p in v] for v in self.vlakken],
                "stroken": {k: {"grenzen": list(s.grenzen), "uit": list(s.uit)} for k, s in self.stroken.items()},
                "routes_uit": list(self.routes_uit), "klassen_uit": list(self.klassen_uit)}

    @classmethod
    def from_dict(cls, d: dict | None) -> "Telkeuze":
        d = d or {}
        return cls([[tuple(p) for p in v] for v in d.get("vlakken", [])],
                   {k: Stroken(list(s.get("grenzen", [])), list(s.get("uit", []))) for k, s in d.get("stroken", {}).items()},
                   list(d.get("routes_uit", [])), list(d.get("klassen_uit", [])))

    def hernoem_lijn(self, oud: str, nieuw: str) -> None:
        if oud in self.stroken:
            self.stroken[nieuw] = self.stroken.pop(oud)

    def keer_lijn_om(self, naam: str) -> None:
        """De tellijn is omgedraaid (begin en eind verwisseld): dezelfde stroken, andersom genummerd."""
        s = self.stroken.get(naam)
        if s:
            self.stroken[naam] = Stroken([round(1 - g, 3) for g in reversed(s.grenzen)], [s.aantal + 1 - n for n in s.uit])

    def omschrijving(self) -> list[str]:
        """De keuze in gewone zinnen, voor het scherm en het Excel-bestand."""
        out = []
        for naam, s in self.stroken.items():
            if s.uit:
                mee = [str(n) for n in range(1, s.aantal + 1) if n not in s.uit]
                out.append(f"Tellijn {naam}: " + (f"alleen strook {', '.join(mee)} van {s.aantal}" if mee else "geen enkele strook"))
        if self.routes_uit:
            out.append("Niet geteld, route: " + ", ".join(self.routes_uit))
        if self.klassen_uit:
            out.append("Niet geteld, voertuig: " + ", ".join(self.klassen_uit))
        if self.vlakken:
            out.append(f"{len(self.vlakken)} {'vlak' if len(self.vlakken) == 1 else 'vlakken'} in beeld uitgesloten")
        return out


def in_vlak(p, vlak) -> bool:
    """Ligt het punt in de veelhoek? (straalmethode, werkt ook voor holle vormen)"""
    x, y = p
    binnen = False
    for (x1, y1), (x2, y2) in zip(vlak, list(vlak[1:]) + [vlak[0]]):
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            binnen = not binnen
    return binnen


def raakt_lijn(vlak, lijn) -> bool:
    """Ligt er een stuk van de tellijn in het vlak? Zo niet, dan heeft het vlak geen invloed op die lijn."""
    a, b = np.array(lijn.p1, float), np.array(lijn.p2, float)
    return any(in_vlak(a + t * (b - a), vlak) for t in np.linspace(0, 1, 201))


def plek_op_lijn(lijn, a, b=None) -> float:
    """Waar op de lijn (0 = p1, 1 = p2) kruist de beweging a -> b? Zonder b, of als de beweging evenwijdig
    loopt: het punt van de lijn dat het dichtst bij a ligt."""
    p, q = np.array(lijn.p1, float), np.array(lijn.p2, float)
    a = np.array(a, float)
    if b is not None:
        sa, sb = lijn.side(a), lijn.side(b)
        if (sa > 0) != (sb > 0):
            a = a + sa / (sa - sb) * (np.array(b, float) - a)
    d = q - p
    return float(np.clip((a - p) @ d / (d @ d + 1e-9), 0.0, 1.0))


def _plekken(ev, lijnen: dict) -> dict[str, float]:
    """Plek per gekruiste tellijn. Tellingen uit oudere versies hebben die niet bewaard; dan uit het kader."""
    if ev.plek:
        return {k: t for k, t in ev.plek.items() if k in lijnen}
    naam = next((n for n in sorted(lijnen, key=len, reverse=True)
                 if ev.stream.startswith((f"{n} (", f"{n} →"))), None)
    if naam is None or len(ev.box) < 4:
        return {}
    return {naam: plek_op_lijn(lijnen[naam], ((ev.box[0] + ev.box[2]) / 2, ev.box[3]))}


def beoordeel(ev, keuze: Telkeuze, lijnen: dict) -> tuple[str, dict, bool]:
    """(reden waarom de passage niet meetelt of "", {lijn: strook}, strook onzeker?)"""
    plekken = _plekken(ev, lijnen)
    stroken, onzeker, buiten = {}, False, ""
    for naam, t in plekken.items():
        s = keuze.stroken.get(naam)
        if s and s.grenzen:
            stroken[naam], twijfel = s.nummer(t)
            # Onzeker is alleen van belang als de strook ernaast een andere uitkomst zou geven, of als er per
            # strook wordt gerapporteerd; dat laatste doet het Excel-bestand altijd.
            onzeker |= twijfel
            if stroken[naam] in s.uit:
                buiten = buiten or STROOK
        p, q = np.array(lijnen[naam].p1, float), np.array(lijnen[naam].p2, float)
        if any(in_vlak(p + t * (q - p), v) for v in keuze.vlakken if len(v) >= 3):
            buiten = VLAK
    if not buiten and ev.stream in keuze.routes_uit:
        buiten = ROUTE
    if not buiten and ev.category in keuze.klassen_uit:
        buiten = KLASSE
    return buiten, stroken, onzeker


def toepassen(project) -> None:
    """Legt de telkeuze van het project over alle passages. Mag onbeperkt opnieuw: het resultaat hangt alleen
    af van de passages en de keuze, niet van een eerdere keuze."""
    lijnen = {l.name: l for l in project.lines}
    for e in project.events:
        e.buiten, e.stroken, e.strook_onzeker = beoordeel(e, project.telkeuze, lijnen)


def stel_stroken_voor(plekken, aantal: int | None = None) -> list[float]:
    """Stelt strookgrenzen voor uit de plekken waar voertuigen de lijn kruisten: rijstroken geven bulten, de
    grens ligt in het dal ertussen. Zonder `aantal` bepaalt de verdeling zelf hoeveel stroken er zijn.
    Geeft een lege lijst als er te weinig voertuigen zijn of geen duidelijk dal."""
    t = np.asarray(sorted(plekken), float)
    if len(t) < 20 or aantal == 1:
        return []
    x = np.linspace(0, 1, 401)
    b = max(0.012, 0.6 * float(np.std(t)) * len(t) ** -0.2 / 2)
    dicht = np.exp(-0.5 * ((x[:, None] - t[None]) / b) ** 2).sum(1)
    toppen = [i for i in range(400) if dicht[i] >= dicht[i - 1 if i else 0] and dicht[i] > dicht[i + 1]]
    dalen = [min(range(a, c + 1), key=lambda i: dicht[i]) for a, c in zip(toppen, toppen[1:])]

    def zwakste():
        """Index van het minst duidelijke dal en hoe diep het is (1 = volledig leeg, 0 = geen dal)."""
        diepte = [1 - dicht[d] / min(dicht[toppen[i]], dicht[toppen[i + 1]]) for i, d in enumerate(dalen)]
        randen = [0] + dalen + [400]
        deel = [((t >= x[a]) & (t < x[c])).sum() for a, c in zip(randen, randen[1:])]
        # Een bult met heel weinig voertuigen is geen strook maar een uitschieter.
        score = [d if min(deel[i], deel[i + 1]) >= max(4, 0.02 * len(t)) else 0.0 for i, d in enumerate(diepte)]
        i = int(np.argmin(score))
        return i, score[i]

    while dalen:
        i, diepte = zwakste()
        if (len(dalen) + 1 <= aantal) if aantal else diepte >= 0.5:
            break
        weg = i if dicht[toppen[i]] < dicht[toppen[i + 1]] else i + 1      # de laagste van de twee bulten vervalt
        toppen.pop(weg)
        dalen = [min(range(a, c + 1), key=lambda k: dicht[k]) for a, c in zip(toppen, toppen[1:])]
    if aantal and len(dalen) + 1 != aantal:
        return []
    return [round(float(x[d]), 3) for d in dalen]
