"""Snelheid per voertuig in km/h.

Drie onderdelen, elk apart te controleren:

1. Tijd. De camera zet een klok in beeld. Hoeveel beelden er per klokseconde zijn, kan afwijken van wat het
   videobestand opgeeft (gemeten: een opname die als 25 beelden/s is opgeslagen maar met 30 beelden/s is
   opgenomen; zonder controle is elke snelheid daar 17% te laag). `klok_fps` meet dat.
2. Afstand. Het wegdek wordt omgerekend naar meters met een homografie (vlak-op-vlak-afbeelding) die wordt
   bepaald uit wegmarkering met een vaste maat: onderbroken lijnen (autosnelweg: streep 3 m, tussenruimte 9 m)
   en de afstand tussen twee evenwijdige lijnen. Zijn er meer streepjes dan nodig, dan blijft er een restfout
   over die laat zien of de maat klopt (`Ijking.controle`).
3. Het voertuig. Het onderkant-midden van het kader staat op het wegdek. Over het stuk weg waar geijkt is,
   wordt de afgelegde weg tegen de tijd uitgezet; de helling (Theil-Sen, ongevoelig voor uitschieters) is de
   snelheid, en de spreiding daaromheen geeft de foutmarge van die ene meting.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

KMH = 3.6

# Standaardmaten voor onderbroken wegmarkering in Nederland (streep, tussenruimte), in meters.
# De naam past in de smalle keuzelijst; `patroon_uitleg` geeft de maat voluit voor de regel eronder.
PATRONEN = {
    "Autosnelweg of stroomweg": (3.0, 9.0),
    "Blokken bij in- of uitvoegen": (1.0, 3.0),
    "Buiten de bebouwde kom": (3.0, 3.0),
    "Waarschuwingsstreep": (9.0, 3.0),
    "Binnen de bebouwde kom": (1.0, 1.0),
}


def patroon_uitleg(patroon) -> str:
    """Eén regel onder de keuzelijst: wat er bij dit soort streep hoort. `patroon` is de waarde van de keuze."""
    if patroon is None:
        return "Je vult straks zelf in hoe lang een streep is en hoeveel ruimte ertussen zit."
    if patroon == "eigen":
        return "Voor een lijn waarvan je de lengte weet, bijvoorbeeld van een luchtfoto."
    streep, gat = patroon
    if not streep:
        return "Geeft alleen de afstand dwars op de weg. Teken ook een onderbroken streep of een eigen afstand."
    extra = " Voor een kruispunt of bocht." if (streep, gat) == (9.0, 3.0) else ""
    return f"Streep {streep:g} m, tussenruimte {gat:g} m.{extra}"


# ----------------------------------------------------------------------------------------------- 1. tijd
def klok_fps(video: str, seconds: float = 40.0, windows: int = 3, should_stop=None,
             on_step=None) -> tuple[float | None, str]:
    """Meet het echte aantal beelden per seconde aan de hand van de klok die de camera in beeld zet.

    Zoekt bovenin een zwart vak met witte tekst (DataCount en vergelijkbaar) en noteert bij welke beelden de
    tekst daarin verandert: dat is elke klokseconde. Meet op `windows` plekken in de video. Geeft (beelden per
    seconde, uitleg) terug, of (None, reden) als er geen bruikbare klok is gevonden.

    Dit leest ruim duizend beelden en duurt op een netwerk- of cloudmap soms lang: `on_step(gedaan, totaal)`
    meldt de voortgang en met `should_stop` kan het worden afgebroken (uitkomst dan None)."""
    import cv2
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        return None, "video niet te openen"
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    span = int(seconds * fps)
    starts = [0] if total <= span * windows else [int(k * (total - span) / max(1, windows - 1)) for k in range(windows)]
    rates, ticks_all = [], 0
    for n, s in enumerate(starts):
        if on_step:
            on_step(n * span, len(starts) * span)
        cap.set(cv2.CAP_PROP_POS_FRAMES, s)
        ok, fr = cap.read()
        if not ok:
            continue
        box = _klokvak(fr)
        if box is None:
            continue
        r0, r1, c0, c1 = box
        cut = lambda im: cv2.cvtColor(im[r0:r1, c0:c1], cv2.COLOR_BGR2GRAY) > 128
        prev, ticks = cut(fr), []
        for i in range(1, span):
            if i % 25 == 0:
                if should_stop and should_stop():
                    cap.release()
                    return None, "afgebroken"
                if on_step:
                    on_step(n * span + i, len(starts) * span)
            ok, fr = cap.read()
            if not ok:
                break
            b = cut(fr)
            if (b != prev).sum() > 0.004 * b.size:
                ticks.append(i)
            prev = b
        t = []
        for x in ticks:                       # één klokwissel kan over twee beelden uitgesmeerd zijn
            if not t or x - t[-1] > max(2, 0.4 * fps):
                t.append(x)
        if len(t) < 8:
            continue
        t = np.array(t, float)
        d = np.diff(t)
        step = np.median(d)
        k = np.concatenate([[0], np.cumsum(np.maximum(1, np.round(d / step)))])   # gemiste wissel = 2 seconden
        slope, icpt = np.polyfit(k, t, 1)
        resid = t - (slope * k + icpt)
        good = np.abs(resid) < 0.35 * slope
        if good.sum() >= 8:
            slope = np.polyfit(k[good], t[good], 1)[0]
            rates.append(slope)
            ticks_all += int(good.sum())
    cap.release()
    if not rates:
        return None, "geen klok in beeld gevonden"
    rate = float(np.median(rates))
    spread = float(np.ptp(rates)) if len(rates) > 1 else 0.0
    if spread > 0.01 * rate:
        return None, f"klok loopt onregelmatig ({min(rates):.2f} tot {max(rates):.2f} beelden per seconde)".replace(".", ",")
    return rate, f"{rate:.2f} beelden per klokseconde ({ticks_all} klokseconden gemeten, bestand zegt {fps:g})".replace(".", ",")


def _klokvak(frame):
    """Rechthoek (r0, r1, c0, c1) van het tijd-en-datumdeel van het zwarte klokvak bovenin, of None."""
    H = frame.shape[0]
    g = frame[: int(H * .09)].mean(2)
    blk = g < 25
    rows = np.where(blk.mean(1) > 0.08)[0]
    if len(rows) < 6:
        return None
    r0, r1 = rows.min(), rows.max() + 1
    cols = np.where(blk[r0:r1].mean(0) > 0.3)[0]
    if len(cols) < 40:
        return None
    c0, c1 = cols.min(), cols.max() + 1
    inner = g[r0:r1, c0:c1]
    if (inner > 150).mean() < 0.03:           # geen witte tekst: geen klokvak
        return None
    return r0, r1, int(c1 - 0.45 * (c1 - c0)), c1


# ----------------------------------------------------------------------------------------------- 2. afstand
@dataclass
class IjkLijn:
    """Een lijn in wegmarkering, langs de weg getekend (begin dichtbij of veraf, maakt niet uit).

    `lateraal`: afstand dwars op de weg tot de eerste ijklijn, in meters (eerste lijn 0).
    `streep`, `gat`: maat van de onderbroken markering in meters; streep 0 = doorgetrokken lijn.
    gat < 0 = eigen afstand: de lijn loopt van p1 naar p2 langs de weg en is `streep` meter lang (zelf gemeten,
    bijvoorbeeld op een luchtfoto of tussen twee lantaarnpalen).
    `punten`: gevonden streepbegin- en eindpunten [(index, 'b'|'e', x, y)], wordt door `zoek_strepen` gevuld."""
    p1: tuple
    p2: tuple
    lateraal: float = 0.0
    streep: float = 3.0
    gat: float = 9.0
    punten: list = field(default_factory=list)

    @property
    def eigen(self) -> bool:
        return self.gat < 0 and self.streep > 0


def zoek_strepen(gray: np.ndarray, lijn: IjkLijn, band: float | None = None) -> list:
    """Vindt de streepjes van een onderbroken lijn langs de getekende lijn. Geeft [(index, 'b'|'e', x, y)] met
    index = het hoeveelste streepje vanaf p1 (een overgeslagen streepje telt mee in de nummering), 'b' = het
    uiteinde aan de kant van p1. Leeg als er geen drie streepjes zijn gevonden.

    Werkwijze: 'top-hat' (helderder dan de directe omgeving; schaduw en tegenlicht vallen weg), drempel,
    losse vlekjes binnen een strook rond de getekende lijn, langwerpig in de richting van de lijn. Door de
    middens gaat een tweedegraads kromme (lensvervorming), vlekjes ver van die kromme vallen af."""
    import cv2
    H, W = gray.shape[:2]
    p1, p2 = np.array(lijn.p1, float), np.array(lijn.p2, float)
    L = float(np.linalg.norm(p2 - p1))
    d = (p2 - p1) / L
    nrm = np.array([-d[1], d[0]])
    band = band or max(10.0, W / 90)
    k = int(max(9, W / 80)) | 1
    th = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    # strook rond de lijn
    mask = np.zeros_like(gray)
    poly = np.array([p1 + nrm * band, p2 + nrm * band, p2 - nrm * band, p1 - nrm * band], np.int32)
    cv2.fillPoly(mask, [poly], 255)
    vals = th[mask > 0]
    if vals.size == 0:
        return []
    thr = max(12.0, float(np.percentile(vals, 99.5)) * 0.35)
    bw = ((th > thr) & (mask > 0)).astype(np.uint8)
    num, lab, st, cen = cv2.connectedComponentsWithStats(bw, connectivity=8)
    blobs = []
    for c in range(1, num):
        if st[c, 4] < 4:
            continue
        x0, y0, w, h = st[c, :4]
        ys, xs = np.where(lab[y0:y0 + h, x0:x0 + w] == c)
        wt = th[ys + y0, xs + x0].astype(float)
        P = np.c_[xs + x0, ys + y0].astype(float)
        t = (P - p1) @ d
        o = (P - p1) @ nrm
        if t.max() < 0 or t.min() > L:
            continue
        length, width = np.ptp(t) + 1, np.ptp(o) + 1
        if x0 <= 1 or y0 <= 1 or x0 + w >= W - 1 or y0 + h >= H - 1 or t.min() < 1 or t.max() > L - 1:
            continue                                    # afgesneden door de beeldrand of het lijneinde
        if length < 1.5 * width and st[c, 4] > 12:     # geen streep in de richting van de lijn (pijl, vlak)
            continue
        blobs.append([float(t.min()) - 0.5, float(t.max()) + 0.5, float((o * wt).sum() / wt.sum()), int(st[c, 4])])
    if len(blobs) < 3:
        return []
    blobs.sort()
    # Stukken van dezelfde streep (onderbroken door slijtage of schaduw) samenvoegen.
    merged = [blobs[0]]
    for b in blobs[1:]:
        m = merged[-1]
        if b[0] - m[1] < 0.35 * max(b[1] - b[0], m[1] - m[0]) and abs(b[2] - m[2]) < band / 2:
            m[1] = max(m[1], b[1]); m[2] = (m[2] + b[2]) / 2; m[3] += b[3]
        else:
            merged.append(b)
    # kromme door de middens, robuust (twee rondes)
    B = np.array(merged)
    tm = (B[:, 0] + B[:, 1]) / 2
    keep = np.ones(len(B), bool)
    for _ in range(2):
        deg = 2 if keep.sum() >= 5 else 1
        cf = np.polyfit(tm[keep], B[keep, 2], deg)
        res = np.abs(B[:, 2] - np.polyval(cf, tm))
        keep = res < max(2.5, 3 * np.median(res[keep]))
    B = B[keep]
    if len(B) < 3:
        return []
    idx = _nummer(B[:, 0], B[:, 1] - B[:, 0], lijn.streep / (lijn.streep + lijn.gat))
    if idx is None:
        return []
    out = []
    for i, (a, b, *_rest) in zip(idx, B):
        if i is None:
            continue
        pa = p1 + d * a + nrm * np.polyval(cf, a)
        pb = p1 + d * b + nrm * np.polyval(cf, b)
        out += [(int(i), "b", float(pa[0]), float(pa[1])), (int(i), "e", float(pb[0]), float(pb[1]))]
    return out if len(out) >= 6 else []


def _nummer(t: np.ndarray, lens: np.ndarray | None = None, ratio: float | None = None):
    """Volgnummer van elk streepje uit de plek van het begin langs de lijn (oplopend gesorteerd).

    Gelijke stappen op de weg worden in beeld een 1D-projectieve reeks t(i) = (a i + b) / (c i + 1). Elk drietal
    stukjes, met 0 tot 2 overgeslagen streepjes ertussen, levert een kandidaat-reeks; de reeks waar de meeste
    stukjes op passen wint (bij gelijkspel: de minste overgeslagen, dan de kleinste afwijking). Stukjes die er
    niet op passen (vlek, afgedekte streep, pijl) krijgen None. Met `lens` (lengte van elk stukje in beeld) en
    `ratio` (streep / periode op de weg) moet elk stukje ook ongeveer zo lang zijn als die verhouding maal de
    afstand tot het volgende streepje: stukjes van een afgedekte streep en vlekjes vallen zo af."""
    n = len(t)
    if n < 3:
        return None
    scale = np.median(np.diff(t)) + 1e-9

    def fit(ii, tt):
        A = np.c_[ii, np.ones(len(ii)), -ii * tt]
        return np.linalg.lstsq(A, tt, rcond=None)[0]

    best = None
    for a in range(n):
        for b in range(a + 1, n):
            for c in range(b + 1, n):
                for g1 in (1, 2, 3):
                    for g2 in (1, 2, 3):
                        cf = fit(np.array([0.0, g1, g1 + g2]), t[[a, b, c]])
                        den = cf[0] - cf[2] * t
                        if np.any(np.abs(den) < 1e-12):
                            continue
                        ir = np.round((t - cf[1]) / den)
                        pred = (cf[0] * ir + cf[1]) / (cf[2] * ir + 1)
                        step = np.abs((cf[0] * (ir + 1) + cf[1]) / (cf[2] * (ir + 1) + 1) - pred)
                        ok = np.abs(pred - t) < 0.12 * np.maximum(step, 0.1 * scale)
                        if lens is not None and ratio:
                            q = lens / np.maximum(step, 1e-9) / ratio
                            ok &= (q > 0.55) & (q < 1.8)
                        if ok.sum() < 3 or len(set(ir[ok])) < ok.sum():
                            continue
                        span = ir[ok].max() - ir[ok].min() + 1
                        key = (int(ok.sum()), -(span - ok.sum()), -float(np.abs(pred - t)[ok].mean()))
                        if best is None or key > best[0]:
                            best = (key, ir, ok)
    if best is None:
        return None
    _, ir, ok = best
    lo = ir[ok].min()
    return [int(i - lo) if k else None for i, k in zip(ir, ok)]


def tussenstrepen(gray: np.ndarray, lijn: IjkLijn) -> list:
    """Voor een lijn met een eigen afstand die van het begin van een streepje naar het begin van een streepje
    verderop is getrokken: het begin van de streepjes daartussen, als [(x, y)]. Die liggen op gelijke afstanden
    langs de weg en leggen zo vast hoe de weg in de verte krimpt, nauwkeuriger dan de kantlijnen dat kunnen.
    Leeg als de uiteinden niet op het begin van een streepje liggen of het patroon onduidelijk is."""
    import cv2
    H, W = gray.shape[:2]
    p1, p2 = np.array(lijn.p1, float), np.array(lijn.p2, float)
    L = float(np.linalg.norm(p2 - p1))
    if L < 40:
        return []
    d = (p2 - p1) / L
    nrm = np.array([-d[1], d[0]])
    k = int(max(9, W / 80)) | 1
    th = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    band = int(max(5, W / 160))
    marge = int(max(8, L * 0.04))
    ts = np.arange(-marge, int(L) + marge + 1)
    prof = np.zeros(len(ts))
    for j, t in enumerate(ts):
        q = p1 + d * t
        pts = np.round(q[None, :] + nrm[None, :] * np.arange(-band, band + 1)[:, None]).astype(int)
        ok = (pts[:, 0] >= 0) & (pts[:, 0] < W) & (pts[:, 1] >= 0) & (pts[:, 1] < H)
        if ok.any():
            prof[j] = th[pts[ok, 1], pts[ok, 0]].max()
    prof = np.convolve(prof, np.ones(3) / 3, mode="same")
    hoog = float(np.percentile(prof, 90))
    if hoog < 20:
        return []
    aan = prof > 0.5 * hoog
    # stukjes 'aan': korte gaten dichten, korte vlekjes weg
    stukken, start = [], None
    for j, a in enumerate(np.append(aan, False)):
        if a and start is None:
            start = j
        elif not a and start is not None:
            if stukken and start - stukken[-1][1] < 4:
                stukken[-1][1] = j
            else:
                stukken.append([start, j])
            start = None
    stukken = [(a, b) for a, b in stukken if b - a >= 5]
    begins = [ts[a] for a, _ in stukken]
    if len(begins) < 3 or min(abs(b) for b in begins) > marge or min(abs(b - L) for b in begins) > marge:
        return []
    binnen = [b for b in begins if marge < b < L - marge]
    if not binnen or len(binnen) > 12:
        return []
    return [tuple(p1 + d * b) for b in binnen]


def zoek_lijn(gray: np.ndarray, lijn: IjkLijn, band: float | None = None) -> list:
    """Punten op een doorgetrokken lijn: per stukje langs de getekende lijn het helderste punt dwars erop
    (top-hat), daarna een tweedegraads kromme erdoor. Geeft [(x, y)], leeg als er geen lijn te zien is."""
    import cv2
    H, W = gray.shape[:2]
    p1, p2 = np.array(lijn.p1, float), np.array(lijn.p2, float)
    L = float(np.linalg.norm(p2 - p1))
    d = (p2 - p1) / L
    nrm = np.array([-d[1], d[0]])
    band = band or max(10.0, W / 90)
    k = int(max(9, W / 80)) | 1
    th = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(np.float32)
    ts = np.linspace(0, L, 40)[1:-1]
    offs = np.arange(-band, band + 0.5, 0.5)
    xs = p1[0] + d[0] * ts[:, None] + nrm[0] * offs[None, :]
    ys = p1[1] + d[1] * ts[:, None] + nrm[1] * offs[None, :]
    g = cv2.remap(th, xs.astype(np.float32), ys.astype(np.float32), cv2.INTER_LINEAR)
    inside = (xs.min(1) >= 0) & (ys.min(1) >= 0) & (xs.max(1) <= W - 1) & (ys.max(1) <= H - 1)
    peak = g.max(1)
    ok = inside & (peak > max(12.0, 0.4 * np.percentile(peak[inside], 80) if inside.any() else 1e9))
    if ok.sum() < 6:
        return []
    o = np.array([(offs * np.clip(row - 0.5 * row.max(), 0, None)).sum() / (np.clip(row - 0.5 * row.max(), 0, None).sum() + 1e-9)
                  for row in g])
    keep = ok.copy()
    for _ in range(2):
        cf = np.polyfit(ts[keep], o[keep], 2)
        res = np.abs(o - np.polyval(cf, ts))
        keep = ok & (res < max(1.5, 3 * np.median(res[keep])))
    pts = p1 + d * ts[keep, None] + nrm * np.polyval(cf, ts[keep])[:, None]
    return [(float(x), float(y)) for x, y in pts]


@dataclass
class Ijking:
    """Omrekening van beeldpunten op het wegdek naar meters: x dwars op de weg, y langs de weg."""
    H: list                      # 3x3, beeld -> wereld
    y_min: float                 # stuk weg (langs) waar geijkt is
    y_max: float
    x_min: float
    x_max: float
    rest_px: float = 0.0         # gemiddelde restfout van de ijkpunten in beeldpunten
    controle: str = ""           # uitleg van de zelfcontrole (lengte van de streepjes, periode per lijn)
    rel_fout: float = 0.01       # geschatte relatieve fout van de schaal (1 = 100%), als standaardafwijking
    wijze: str = "twee lijnen"   # "twee lijnen" (twee onderbroken lijnen), "drie lijnen" (één gemeten lijn en twee
                                 # evenwijdige lijnen ernaast) of "horizon" (één gemeten lijn, camera recht aangenomen)
    lijnen: list = field(default_factory=list)   # de getekende ijklijnen, om te tonen en te bewaren
    camera: list | None = None   # plaats van de camera (x, y, hoogte) in meters, None = niet te bepalen

    def naar_wereld(self, pts) -> np.ndarray:
        pts = np.asarray(pts, float).reshape(-1, 2)
        h = np.c_[pts, np.ones(len(pts))] @ np.asarray(self.H).T
        return h[:, :2] / h[:, 2:3]

    def naar_beeld(self, pts) -> np.ndarray:
        Hi = np.linalg.inv(np.asarray(self.H))
        pts = np.asarray(pts, float).reshape(-1, 2)
        h = np.c_[pts, np.ones(len(pts))] @ Hi.T
        return h[:, :2] / h[:, 2:3]

    def to_dict(self):
        return {k: getattr(self, k) for k in ("H", "y_min", "y_max", "x_min", "x_max", "rest_px", "controle", "rel_fout",
                                              "camera", "wijze")} | {
            "lijnen": [{"p1": list(l.p1), "p2": list(l.p2), "lateraal": l.lateraal, "streep": l.streep, "gat": l.gat,
                        "punten": l.punten} for l in self.lijnen]}

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        lijnen = [IjkLijn(tuple(l["p1"]), tuple(l["p2"]), l["lateraal"], l["streep"], l["gat"],
                          [tuple(p) for p in l.get("punten", [])]) for l in d.pop("lijnen", [])]
        return cls(**d, lijnen=lijnen)


VERF_SPREIDING = 0.007  # standaardafwijking van de geschilderde periode per lijn (luchtfotometing)
MAX_REST = 0.003       # gemiddelde restfout (deel van de beeldbreedte) waarboven een ijking wordt afgekeurd
MAX_REL_FOUT = 0.03    # idem voor de geschatte schaalfout (3%)
# Extra schaalfout (standaardafwijking) per manier van ijken; "twee lijnen" is de gemeten basis.
FOUT_WIJZE = {"twee lijnen": 0.0, "drie lijnen": 0.02, "horizon": 0.04}
FOUT_EIGEN = 0.02      # een zelf opgegeven afstand: aanklikken en opmeten


def ijk(lijnen: list[IjkLijn], gray: np.ndarray | None = None) -> Ijking:
    """Bepaalt de homografie uit twee of meer ijklijnen.

    Het nauwkeurigst zijn twee onderbroken lijnen. Op een gewone weg met alleen een middenstreep kan het ook met
    één gemeten lijn (onderbroken, of een zelf opgegeven afstand langs de weg) en evenwijdige lijnen ernaast:
    - twee of meer andere lijnen op verschillende dwarsafstand (bijvoorbeeld beide kantstrepen): de verhouding
      van de dwarsafstanden legt de laatste vrijheid vast (hoe de schaal dwars over de weg verloopt);
    - één andere lijn: dan neemt het programma aan dat de camera recht hangt (horizon horizontaal in beeld).
      Hangt hij scheef, dan wijkt de snelheid af naarmate een voertuig verder naast de gemeten lijn rijdt;
      de marge is daarom ruimer.

    Elke onderbroken lijn levert het midden van elk streepje (bekende afstand langs de weg, bekende
    dwarspositie); een doorgetrokken lijn levert alleen zijn dwarspositie (extra controle). De dwarsafstand
    tussen de lijnen bepaalt alleen de schaal dwars op de weg en doet voor de snelheid niet ter zake. Waar langs de weg de streepjes van
    twee lijnen ten opzichte van elkaar liggen, doet voor de snelheid niet ter zake (een scheve verschuiving
    van het assenstelsel verandert de afstand langs een rijstrook niet), dus elke lijn begint bij y = 0."""
    from scipy.optimize import least_squares
    if gray is not None:
        for l in lijnen:
            if l.streep > 0 and not l.eigen and not l.punten:
                l.punten = zoek_strepen(gray, l)
    eigen = [l for l in lijnen if l.eigen]
    # minstens vier streepjes (nummering controleerbaar); met een eigen afstand of kantlijnen erbij volstaan er drie
    dashed = [l for l in lijnen if l.streep > 0 and not l.eigen and len(l.punten) >= 8]
    if not dashed and not eigen:
        dashed = [l for l in lijnen if l.streep > 0 and not l.eigen and len(l.punten) >= 6][:1]
    gemeten = dashed + eigen
    if not gemeten:
        raise ValueError("Er is geen onderbroken lijn met minstens drie gevonden streepjes. Teken de ijklijn precies "
                         "over de streepjes, of kies 'Eigen afstand' en vul in hoe lang de lijn in het echt is.")
    laterals = sorted({round(l.lateraal, 2) for l in lijnen})
    if len(laterals) < 2:
        raise ValueError("Teken minstens twee evenwijdige lijnen met een verschillende dwarsafstand.")
    # Met één gemeten lijn ligt de schaal langs de weg alleen op die lijn zelf vast: er blijft een projectieve
    # vervorming over die die lijn ongemoeid laat en de andere rijstroken uitrekt of inkrimpt. Drie evenwijdige
    # lijnen op bekende dwarsafstand leggen die vast; anders de aanname dat de horizon horizontaal in beeld ligt.
    wijze = "twee lijnen" if len(gemeten) >= 2 else "drie lijnen" if len(laterals) >= 3 else "horizon"
    obs_img, obs_w = [], []
    for l in eigen:
        obs_img += [tuple(l.p1), tuple(l.p2)]
        obs_w += [(l.lateraal, 0.0), (l.lateraal, l.streep)]
        if gray is not None and not l.punten:
            l.punten = [(i + 1, "t", x, y) for i, (x, y) in enumerate(tussenstrepen(gray, l))]
        tussen = [(x, y) for _, k, x, y in l.punten if k == "t"]
        for i, q in enumerate(tussen):
            obs_img.append(q)
            obs_w.append((l.lateraal, l.streep * (i + 1) / (len(tussen) + 1)))
    for l in dashed:
        per = l.streep + l.gat
        # Het midden van elk streepje: begin en eind schuiven door onscherpte allebei iets naar buiten, het
        # midden niet.
        pts = {(i, k): (x, y) for i, k, x, y in l.punten}
        for (i, k), (x, y) in pts.items():
            if k == "b" and (i, "e") in pts:
                ex, ey = pts[(i, "e")]
                obs_img.append(((x + ex) / 2, (y + ey) / 2))
                obs_w.append((l.lateraal, i * per + l.streep / 2))
    obs_img, obs_w = np.array(obs_img), np.array(obs_w)
    solid = []
    for l in lijnen:
        if l not in gemeten:
            if gray is not None and not l.punten:
                l.punten = [(-1, "l", x, y) for x, y in zoek_lijn(gray, l)]
            pts = [(x, y) for _, k, x, y in l.punten if k == "l"]
            if not pts:                             # niets gevonden: de getekende lijn zelf
                a, b = np.array(l.p1, float), np.array(l.p2, float)
                pts = [tuple(a + f * (b - a)) for f in np.linspace(0, 1, 12)]
            for x, y in pts:
                solid.append((x, y, l.lateraal))
    solid = np.array(solid) if solid else np.zeros((0, 3))

    # Beginschatting: vier punten (eerste en laatste streepbegin van twee lijnen, of één lijn plus de
    # loodrechte voetpunten op een doorgetrokken lijn).
    import cv2
    def corners():
        l1 = gemeten[0]
        if l1.eigen:
            src = [tuple(l1.p1), tuple(l1.p2)]
            dst = [(l1.lateraal, 0.0), (l1.lateraal, l1.streep)]
        else:
            pts = [p for p in l1.punten if p[1] == "b"]
            a, b = pts[0], pts[-1]
            per = l1.streep + l1.gat
            src = [(a[2], a[3]), (b[2], b[3])]
            dst = [(l1.lateraal, a[0] * per), (l1.lateraal, b[0] * per)]
        other = next(l for l in lijnen if l is not l1 and abs(l.lateraal - l1.lateraal) > 0.01)
        q1, q2 = np.array(other.p1, float), np.array(other.p2, float)
        for (x, y), (_, wy) in zip(src[::-1], dst[::-1]):
            v = q2 - q1
            f = np.dot(np.array([x, y]) - q1, v) / np.dot(v, v)
            src.append(tuple(q1 + f * v))
            dst.append((other.lateraal, wy))
        return cv2.getPerspectiveTransform(np.float32(src), np.float32(dst)).astype(float)

    H0 = corners()
    y_lo, y_hi = float(obs_w[:, 1].min()), float(obs_w[:, 1].max())
    breed = float(gray.shape[1]) if gray is not None else float(max(1280.0, np.abs(obs_img).max()))
    anker = None
    if len(gemeten) == 1:
        # Eén gemeten lijn: waar 'even ver langs de weg' op de andere lijnen ligt, is vrij (een scheve verschuiving
        # die voor de snelheid niets uitmaakt). Vastleggen op het voetpunt in beeld, zoals de beginschatting.
        l1 = gemeten[0]
        other = next(l for l in lijnen if l is not l1 and abs(l.lateraal - l1.lateraal) > 0.01)
        q1, q2 = np.array(other.p1, float), np.array(other.p2, float)
        v = q2 - q1
        f = np.dot(obs_img[0] - q1, v) / np.dot(v, v)
        anker = (q1 + f * v, float(obs_w[0, 1]))

    def project(Hw, w):                         # wereld -> beeld
        h = np.c_[w, np.ones(len(w))] @ Hw.T
        return h[:, :2] / h[:, 2:3]

    def unpack(v):
        return np.append(v[:8], 1.0).reshape(3, 3)

    Hw0 = np.linalg.inv(H0)
    Hw0 /= Hw0[2, 2]

    def resid(v):
        Hw = unpack(v)
        r = [(project(Hw, obs_w) - obs_img).ravel()]
        if solid.size:
            # Doorgetrokken lijn: de wereldlijn x = dwarsafstand terug in beeld; fout = afstand in beeldpunten van
            # de getekende punten tot die lijn.
            for lat in np.unique(solid[:, 2]):
                q = solid[solid[:, 2] == lat, :2]
                e = project(Hw, np.array([[lat, y_lo], [lat, y_hi]]))
                d = e[1] - e[0]
                n = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)
                r.append((q - e[0]) @ n)
        if anker is not None:
            Hi = np.linalg.inv(Hw)
            a = Hi @ np.array([anker[0][0], anker[0][1], 1.0])
            r.append([(a[1] / a[2] - anker[1]) * 20.0])            # meters -> ongeveer beeldpunten
            if wijze == "horizon":
                hor = Hi[2]                                         # de horizon in beeld: hor . (u, v, 1) = 0
                r.append([hor[0] / (abs(hor[1]) + 1e-12) * breed])  # helling 0: horizontaal
        return np.concatenate(r)

    sol = least_squares(resid, Hw0.ravel()[:8], loss="soft_l1", f_scale=1.5)
    Hw = unpack(sol.x)
    rp = project(Hw, obs_w) - obs_img
    rest = float(np.sqrt((rp ** 2).sum(1).mean()))
    Hm = np.linalg.inv(Hw)
    Hm /= Hm[2, 2]

    # Zelfcontrole: lengte van de streepjes en (bij twee onderbroken lijnen) de periode van de tweede lijn,
    # beide vrij gemeten met de uitkomst.
    cal = Ijking(H=Hm.tolist(), y_min=float(obs_w[:, 1].min()), y_max=float(obs_w[:, 1].max()),
                 x_min=float(min(l.lateraal for l in lijnen)), x_max=float(max(l.lateraal for l in lijnen)),
                 rest_px=round(rest, 2), lijnen=lijnen, wijze=wijze)
    checks, rels = [], []
    for l in dashed:
        pts = {(i, k): (x, y) for i, k, x, y in l.punten}
        lens, pers = [], []
        for (i, k), p in pts.items():
            if k == "b" and (i, "e") in pts:
                w = cal.naar_wereld([p, pts[(i, "e")]])
                lens.append(abs(w[1, 1] - w[0, 1]))
        bs = sorted((i, ((p[0] + pts[(i, "e")][0]) / 2, (p[1] + pts[(i, "e")][1]) / 2))
                    for (i, k), p in pts.items() if k == "b" and (i, "e") in pts)
        if len(bs) >= 2:
            w = cal.naar_wereld([bs[0][1], bs[-1][1]])
            pers.append(abs(w[1, 1] - w[0, 1]) / (bs[-1][0] - bs[0][0]))
        if lens:
            checks.append(f"streep {np.median(lens):.2f} m (maat {l.streep:g})".replace(".", ","))
        if pers:
            checks.append(f"periode {pers[0]:.2f} m (maat {l.streep + l.gat:g})".replace(".", ","))
            rels.append(abs(pers[0] / (l.streep + l.gat) - 1))
    # Schaalfout: restfout in beeldpunten omgerekend naar meters over de geijkte lengte, en de afwijking per lijn.
    span_px = np.linalg.norm(np.ptp(obs_img, 0)) + 1e-9
    # Daarbovenop: de geschilderde maat zelf. Op luchtfoto's (PDOK, 8 cm) van 112 onderbroken lijnen op 18
    # autosnelwegen was de periode gemiddeld 12,01 m met een spreiding van ongeveer 0,7% per lijn.
    rel = float(np.hypot(VERF_SPREIDING / np.sqrt(max(1, len(dashed))),
                         max(rest / span_px * 2, max(rels) if rels else 0.0)))
    # Eén gemeten lijn: ruimere marge (nagemeten tegen de ijking met twee onderbroken lijnen, zie
    # tools/meten/snelheid/README.md). Een eigen afstand is zo goed als hij is opgemeten of aangeklikt.
    rel = float(np.sqrt(rel ** 2 + FOUT_WIJZE[wijze] ** 2 + (FOUT_EIGEN ** 2 if eigen and not dashed else 0.0)))
    cal.rel_fout = round(float(rel), 4)
    if eigen:
        checks.append(f"eigen afstand {eigen[0].streep:g} m")
    if wijze != "twee lijnen":
        checks.append("één gemeten lijn met kantlijnen" if wijze == "drie lijnen"
                      else "één gemeten lijn, camera recht aangenomen")
    cal.controle = "; ".join(checks)
    if gray is not None:
        cam = camera_plaats(Hm, gray.shape)
        if cam is not None:
            cal.camera = [round(float(v), 2) for v in cam]
            cal.controle += f"; camera ca. {cam[2]:.1f} m boven de weg".replace(".", ",")
    grens = float(np.sqrt(MAX_REL_FOUT ** 2 + FOUT_WIJZE[wijze] ** 2 + (FOUT_EIGEN ** 2 if eigen and not dashed else 0.0)))
    if rest > MAX_REST * (gray.shape[1] if gray is not None else 1280) or rel > grens:
        raise ValueError(f"De ijking klopt niet goed genoeg ({cal.controle}; restfout {rest:.1f} beeldpunten). Teken "
                         "de lijnen opnieuw, precies over de streepjes, of kies twee andere onderbroken lijnen.")
    return cal


def camera_plaats(H_img_to_world, shape):
    """Plaats van de camera (x, y, hoogte in meters) uit de homografie, aangenomen: vierkante beeldpunten en het
    optisch midden in het midden van het beeld. Omdat de onderlinge ligging van de streepjes op twee lijnen
    onbekend is, kan het assenstelsel scheef staan (y' = y + k x); k en de brandpuntsafstand volgen uit de eis dat
    de camera gewone, haakse assen heeft. Geeft None als er geen aannemelijke oplossing is."""
    from scipy.optimize import brentq
    h_img, w_img = shape[:2]
    Hw = np.linalg.inv(np.asarray(H_img_to_world, float))
    Hw /= Hw[2, 2]
    M0 = np.linalg.inv(np.array([[1, 0, w_img / 2], [0, 1, h_img / 2], [0, 0, 1.0]])) @ Hw

    def parts(k):
        m1, m2 = M0[:, 0] - k * M0[:, 1], M0[:, 1]
        return (m1[0] * m2[0] + m1[1] * m2[1], m1[2] * m2[2],
                m1[0] ** 2 + m1[1] ** 2 - m2[0] ** 2 - m2[1] ** 2, m1[2] ** 2 - m2[2] ** 2)

    def mismatch(k):
        a1, b1, a2, b2 = parts(k)
        f1, f2 = -a1 / (b1 + 1e-30), -a2 / (b2 + 1e-30)
        return (f1 - f2) / (abs(f1) + abs(f2) + 1e-30)

    ks = np.linspace(-4, 4, 8001)
    mm = np.array([mismatch(k) for k in ks])
    best = None
    for i in np.where(np.sign(mm[:-1]) != np.sign(mm[1:]))[0]:
        try:
            k = brentq(mismatch, ks[i], ks[i + 1])
        except ValueError:
            continue
        a1, b1, _, _ = parts(k)
        f2 = -a1 / b1
        if not (0.04 * w_img ** 2 < f2 < 400 * w_img ** 2):
            continue
        f = np.sqrt(f2)
        Ki = np.diag([1 / f, 1 / f, 1.0])
        m1, m2, m3 = M0[:, 0] - k * M0[:, 1], M0[:, 1], M0[:, 2]
        n1, n2 = np.linalg.norm(Ki @ m1), np.linalg.norm(Ki @ m2)
        if abs(n1 / n2 - 1) > 0.02:
            continue
        r1, r2, t = Ki @ m1 / n1, Ki @ m2 / n1, Ki @ m3 / n1
        R = np.c_[r1, r2, np.cross(r1, r2)]
        C = -R.T @ t
        # terug naar het oorspronkelijke (scheve) assenstelsel: y = y' - k x
        x, yp, z = C
        cand = (x, yp - k * x, abs(z))
        if 1.0 < cand[2] < 60 and (best is None or abs(np.log(f / w_img)) < best[0]):
            best = (abs(np.log(f / w_img)), cand)
    return best[1] if best else None


def ijk_vier_punten(beeld: list, lengte: float, breedte: float) -> Ijking:
    """Handmatige ijking zonder onderbroken markering: vier hoeken van een rechthoek op het wegdek, in de
    volgorde lijn 1 begin, lijn 1 eind (lengte verder), lijn 2 eind, lijn 2 begin."""
    import cv2
    dst = np.float32([(0, 0), (0, lengte), (breedte, lengte), (breedte, 0)])
    H = cv2.getPerspectiveTransform(np.float32(beeld), dst).astype(float)
    return Ijking(H=H.tolist(), y_min=0.0, y_max=float(lengte), x_min=0.0, x_max=float(breedte), rest_px=0.0,
                  controle="vier punten, geen zelfcontrole mogelijk", rel_fout=0.03)


# ----------------------------------------------------------------------------------------------- 3. voertuig
@dataclass
class Meting:
    kmh: float
    marge: float                 # 95%-foutmarge in km/h (meetspreiding en ijking samen)
    punten: int                  # aantal waarnemingen gebruikt
    meters: float                # afgelegde weg binnen het meetvak


MIN_PUNTEN = 5
MIN_METERS = 4.0
# Alleen meten binnen het geijkte stuk weg: daarbuiten (verder weg) liep de afwijking op de A1 op van -1,4% naar
# -3,1% (referentiemeting, zie tools/meten/snelheid). Dwars: tot een rijbaanbreedte naast de buitenste ijklijn;
# een andere rijbaan of weg verderop ligt vaak niet in hetzelfde vlak.
BUITEN_DWARS = 12.0
# IJking met één gemeten lijn en de aanname dat de camera recht hangt: alleen de rijstrook aan weerszijden van die
# lijn. Verderop loopt de fout op (A1, camera 10: 2,5% op 3,5 m, 10% op 14 m naast de lijn).
BUITEN_DWARS_HORIZON = 4.5


def meet(history: list, ijking: Ijking, fps: float, frame_lo: int | None = None, frame_hi: int | None = None,
         rand: float = 0.0) -> Meting | None:
    """Snelheid van één voertuig uit zijn spoor: [(beeld, kader, score, klasse), ...].

    Alleen waarnemingen binnen het geijkte stuk weg (met `rand` maal de lengte erbij aan weerszijden) tellen.
    Kaders die de rand van het beeld raken vallen af: daar is het onderkant-midden niet het voertuig."""
    from scipy.stats import theilslopes
    span = ijking.y_max - ijking.y_min
    lo, hi = ijking.y_min - rand * span, ijking.y_max + rand * span
    xlo, xhi = ijking.x_min - BUITEN_DWARS, ijking.x_max + BUITEN_DWARS
    if ijking.wijze == "horizon":
        x0 = next((l.lateraal for l in ijking.lijnen if l.streep > 0), 0.0)
        xlo, xhi = x0 - BUITEN_DWARS_HORIZON, x0 + BUITEN_DWARS_HORIZON
    fr, pts = [], []
    for f, b, *_ in history:
        if (frame_lo is not None and f < frame_lo) or (frame_hi is not None and f > frame_hi):
            continue
        fr.append(f)
        pts.append(((b[0] + b[2]) / 2.0, float(b[3])))
    if len(pts) < MIN_PUNTEN:
        return None
    w = ijking.naar_wereld(pts)
    fr = np.array(fr, float)
    inside = (w[:, 1] >= lo) & (w[:, 1] <= hi) & (w[:, 0] >= xlo) & (w[:, 0] <= xhi)
    if inside.sum() < MIN_PUNTEN:
        return None
    t = fr[inside] / fps
    y = w[inside, 1]
    if np.ptp(y) < MIN_METERS or np.ptp(t) <= 0:
        return None
    slope, icpt, s_lo, s_hi = theilslopes(y, t, 0.95)
    v = abs(slope)
    stat = (s_hi - s_lo) / 2
    marge = np.hypot(stat, v * ijking.rel_fout * 1.96)
    return Meting(kmh=round(v * KMH, 1), marge=round(float(marge * KMH), 1), punten=int(inside.sum()),
                  meters=round(float(np.ptp(y)), 1))
