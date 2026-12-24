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
PATRONEN = {
    "Autosnelweg / stroomweg: streep 3 m, tussenruimte 9 m": (3.0, 9.0),
    "Waarschuwingslijn buiten de bebouwde kom (o.a. 80 km-weg): streep 9 m, tussenruimte 3 m": (9.0, 3.0),
    "Blokmarkering (in- en uitvoeging): blok 1 m, tussenruimte 3 m": (1.0, 3.0),
    "Weg buiten bebouwde kom (asstreep): streep 3 m, tussenruimte 3 m": (3.0, 3.0),
    "Binnen bebouwde kom: streep 1 m, tussenruimte 1 m": (1.0, 1.0),
}


# ----------------------------------------------------------------------------------------------- 1. tijd
def klok_fps(video: str, seconds: float = 40.0, windows: int = 3) -> tuple[float | None, str]:
    """Meet het echte aantal beelden per seconde aan de hand van de klok die de camera in beeld zet.

    Zoekt bovenin een zwart vak met witte tekst (DataCount en vergelijkbaar) en noteert bij welke beelden de
    tekst daarin verandert: dat is elke klokseconde. Meet op `windows` plekken in de video. Geeft (beelden per
    seconde, uitleg) terug, of (None, reden) als er geen bruikbare klok is gevonden."""
    import cv2
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        return None, "video niet te openen"
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    span = int(seconds * fps)
    starts = [0] if total <= span * windows else [int(k * (total - span) / max(1, windows - 1)) for k in range(windows)]
    rates, ticks_all = [], 0
    for s in starts:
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
    `punten`: gevonden streepbegin- en eindpunten [(index, 'b'|'e', x, y)], wordt door `zoek_strepen` gevuld."""
    p1: tuple
    p2: tuple
    lateraal: float = 0.0
    streep: float = 3.0
    gat: float = 9.0
    punten: list = field(default_factory=list)


def _tophat(gray, k):
    """Hoeveel helderder dan de directe omgeving, als deel van die omgeving (x 100). Zo vallen strepen in de schaduw
    even sterk op als strepen in de zon."""
    import cv2
    g = gray.astype(np.float32)
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    bg = np.maximum(g - th, 40.0)
    return np.clip(th / bg * 100.0, 0, 255).astype(np.uint8)


def _verklein(gray, lijn):
    """Beelden breder dan 1920 eerst verkleinen: het zoeken is afgesteld op 720p/1080p, en op hoge resolutie valt
    versleten verf uiteen in spikkels."""
    import cv2
    W = gray.shape[1]
    if W <= 1920:
        return gray, lijn, 1.0
    f = 1280.0 / W
    g = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    return g, IjkLijn(tuple(np.array(lijn.p1, float) * f), tuple(np.array(lijn.p2, float) * f), lijn.lateraal,
                      lijn.streep, lijn.gat), f


def zoek_strepen(gray: np.ndarray, lijn: IjkLijn, band: float | None = None) -> list:
    g, l2, f = _verklein(gray, lijn)
    if f != 1.0:
        return [(i, k, x / f, y / f) for i, k, x, y in _zoek_strepen(g, l2, band)]
    return _zoek_strepen(gray, lijn, band)


def _zoek_strepen(gray: np.ndarray, lijn: IjkLijn, band: float | None = None) -> list:
    """Vindt de streepjes van een onderbroken lijn langs de getekende lijn. Geeft [(index, 'b'|'e', x, y)] met
    index = het hoeveelste streepje vanaf p1 (een overgeslagen streepje telt mee in de nummering), 'b' = het
    uiteinde aan de kant van p1. Leeg als er geen drie streepjes zijn gevonden.

    Werkwijze: 'top-hat' (helderder dan de directe omgeving; schaduw en tegenlicht vallen weg), drempel,
    losse vlekjes binnen een strook rond de getekende lijn, langwerpig in de richting van de lijn. Door de
    middens gaat een tweedegraads kromme (lensvervorming), vlekjes ver van die kromme vallen af.
    Lukt dat niet goed (groothoeklens: de lijn loopt in beeld krom weg van de getekende lijn; strepen in de
    schaduw), dan nog een keer in een ruimere strook, met helderheid ten opzichte van de omgeving, en de kromme
    die de meeste genummerde streepjes oplevert."""
    H, W = gray.shape[:2]
    band = band or max(10.0, W / 90)
    k = int(max(9, W / 80)) | 1
    import cv2
    th = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    best = _strepen(th, lijn, band, band)
    if len(best) >= MIN_PUNTEN_STREEP:
        return best
    kromme = _snap(th, lijn, band)
    for t_ in (th, _tophat(gray, k)):          # op de markering geschoven; daarna ook voor strepen in de schaduw
        alt = _strepen(t_, lijn, band, band, kromme)
        if len(alt) > len(best):
            best = alt
    return best


def _kromme_off(t, L, kromme):
    o1, o2, bend = kromme
    u = t / L
    return o1 + (o2 - o1) * u + bend * 4 * u * (1 - u)


def _snap(th, lijn, band):
    """Een met de hand getekende lijn ligt zelden precies op de markering, en bij een groothoeklens loopt de
    markering in beeld krom. Zoek de verschuiving aan beide uiteinden en de bocht in het midden waarbij de
    lijn zo helder mogelijk is (gemiddelde top-hat langs de lijn). Geeft (o1, o2, bocht) in beeldpunten."""
    import cv2
    p1, p2 = np.array(lijn.p1, float), np.array(lijn.p2, float)
    L = float(np.linalg.norm(p2 - p1))
    d = (p2 - p1) / L
    nrm = np.array([-d[1], d[0]])
    ts = np.linspace(0, L, max(20, int(L / 2)))
    sm = cv2.GaussianBlur(th.astype(np.float32), (0, 0), 1.0)
    rng = 1.0 * band
    best = (-1.0, (0.0, 0.0, 0.0))
    o_grid = np.arange(-rng, rng + 0.01, band / 4)
    for bend in np.arange(-band, band + 0.01, band / 4):
        for o1 in o_grid:
            o2 = o_grid
            u = ts / L
            off = o1 + (o2[:, None] - o1) * u[None, :] + bend * 4 * u * (1 - u)
            xs = p1[0] + d[0] * ts[None, :] + nrm[0] * off
            ys = p1[1] + d[1] * ts[None, :] + nrm[1] * off
            v = cv2.remap(sm, xs.astype(np.float32), ys.astype(np.float32), cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            sc = v.mean(1)
            j = int(np.argmax(sc))
            if sc[j] > best[0]:
                best = (float(sc[j]), (float(o1), float(o2[j]), float(bend)))
    return best[1]


def _strepen(th, lijn, band, smal, kromme=(0.0, 0.0, 0.0)):
    import cv2
    H, W = th.shape[:2]
    p1, p2 = np.array(lijn.p1, float), np.array(lijn.p2, float)
    L = float(np.linalg.norm(p2 - p1))
    d = (p2 - p1) / L
    nrm = np.array([-d[1], d[0]])
    mask = np.zeros_like(th)
    tt = np.linspace(0, L, 40)
    mid = p1 + d * tt[:, None] + nrm * _kromme_off(tt, L, kromme)[:, None]
    poly = np.vstack([mid + nrm * band, (mid - nrm * band)[::-1]]).astype(np.int32)
    cv2.fillPoly(mask, [poly], 255)
    vals = th[mask > 0]
    if vals.size == 0:
        return []
    thr = max(12.0, float(np.percentile(vals, 99.5)) * 0.35)
    bw = ((th > thr) & (mask > 0)).astype(np.uint8)
    num, lab, st, cen = cv2.connectedComponentsWithStats(bw, connectivity=8)
    blobs, cut = [], []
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
            if t.max() >= 0 and t.min() <= L:
                cut.append((float(t.min()), float(t.max()), float(np.mean(o))))
            continue                                    # afgesneden door de beeldrand of het lijneinde
        if length < 1.5 * width and st[c, 4] > 12:     # geen streep in de richting van de lijn (pijl, vlak)
            continue
        blobs.append([float(t.min()) - 0.5, float(t.max()) + 0.5, float((o * wt).sum() / wt.sum()), int(st[c, 4]), 0])
    # Afgesneden stukken doen mee bij het samenvoegen: een streep waar zo'n stuk bij hoort, valt af (begin of eind
    # onbekend).
    blobs += [[c[0] - 0.5, c[1] + 0.5, c[2], 0, 1] for c in cut]
    if sum(1 for b in blobs if not b[4]) < 3:
        return []
    if band <= smal:
        return _strepen_uit(blobs, lijn, p1, d, nrm, smal)
    # Ruime strook: krommen door drie vlekjes; de kromme met de meeste genummerde streepjes wint. Losse
    # spikkels (ruis, glans op de vangrail) eerst weg.
    amax = max(b[3] for b in blobs)
    cutb = [b for b in blobs if b[4]]
    blobs = [b for b in blobs if b[3] >= max(8, 0.04 * amax) and not b[4]]
    if len(blobs) < 3:
        return []
    bc = np.array([[(b[0] + b[1]) / 2, b[2]] for b in blobs])
    n = len(bc)
    sets = set()
    from itertools import combinations
    trip = list(combinations(range(n), 3))
    if len(trip) > 400:
        rng = np.random.default_rng(0)
        trip = [trip[i] for i in rng.choice(len(trip), 400, replace=False)]
    for tri in trip:
        tt, oo = bc[list(tri), 0], bc[list(tri), 1]
        if np.ptp(tt) < 1:
            continue
        cf = np.polyfit(tt, oo, 2)
        ok = np.abs(bc[:, 1] - np.polyval(cf, bc[:, 0])) < smal / 2
        if ok.sum() >= 3:
            sets.add(tuple(np.where(ok)[0]))
    best, bkey = [], None
    for s_ in sets:
        r = _strepen_uit([blobs[i] for i in s_] + cutb, lijn, p1, d, nrm, smal)
        if not r:
            continue
        # zoveel mogelijk streepjes, bij gelijkspel de langste (in beeld)
        key = (len(r), sum(np.hypot(r[i][2] - r[i + 1][2], r[i][3] - r[i + 1][3]) for i in range(0, len(r), 2)))
        if bkey is None or key > bkey:
            best, bkey = r, key
    return best


def _strepen_uit(blobs, lijn, p1, d, nrm, band):
    blobs = sorted(blobs)
    # samenvoegen als het gaatje veel korter is dan een echt gat (bij 9-3 is het gat maar een derde van de streep)
    samen = 0.35 * min(1.0, lijn.gat / max(lijn.streep, 1e-9) / 3)
    # Stukken van dezelfde streep (onderbroken door slijtage of schaduw) samenvoegen.
    merged = [list(blobs[0])]
    for b in blobs[1:]:
        m = merged[-1]
        if b[0] - m[1] < samen * max(b[1] - b[0], m[1] - m[0]) and abs(b[2] - m[2]) < band / 2:
            m[1] = max(m[1], b[1]); m[2] = (m[2] + b[2]) / 2 if not (m[4] or b[4]) else (b[2] if m[4] else m[2])
            m[3] += b[3]; m[4] = max(m[4], b[4])
        else:
            merged.append(list(b))
    merged = [m for m in merged if not m[4]]
    if not merged:
        return []
    # kromme door de middens, robuust (twee rondes)
    B = np.array(merged)
    if len(B) < 3:
        return []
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
    got = [i for i in idx if i is not None]
    if len(got) < 0.5 * (max(got) - min(got) + 1):
        return []                               # meer gaten dan streepjes: spikkels, geen streepjes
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
                            # het dichtstbijzijnde streepje mag in beeld langer lijken (groothoeklens)
                            near = step >= 0.9 * step.max()
                            ok &= (q > 0.55) & ((q < 1.8) | (near & (q < 2.8)))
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


def zoek_lijn(gray: np.ndarray, lijn: IjkLijn, band: float | None = None) -> list:
    g, l2, f = _verklein(gray, lijn)
    if f != 1.0:
        return [(x / f, y / f) for x, y in _zoek_lijn(g, l2, band)]
    return _zoek_lijn(gray, lijn, band)


def _zoek_lijn(gray: np.ndarray, lijn: IjkLijn, band: float | None = None) -> list:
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
    th = _tophat(gray, k).astype(np.float32)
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


def _recht(pts, lam, beeld):
    """Beeldpunten zonder lensvervorming (delingsmodel): p' = c + (p - c) / (1 + lam r^2), r = afstand tot het
    midden gedeeld door de halve diagonaal. lam < 0: tonvormig (groothoek)."""
    pts = np.asarray(pts, float).reshape(-1, 2)
    if not lam or not beeld:
        return pts
    c = np.array(beeld, float) / 2
    D = float(np.hypot(*c))
    u = pts - c
    return c + u / (1 + lam * ((u / D) ** 2).sum(1, keepdims=True))


def _krom(pts, lam, beeld):
    """Omgekeerde van _recht: van een punt zonder vervorming naar de plek in het beeld."""
    pts = np.asarray(pts, float).reshape(-1, 2)
    if not lam or not beeld:
        return pts
    c = np.array(beeld, float) / 2
    D = float(np.hypot(*c))
    u = (pts - c) / D
    ru = np.hypot(u[:, 0], u[:, 1])
    disc = np.clip(1 - 4 * lam * ru ** 2, 0, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        rd = np.where(ru > 1e-12, (1 - np.sqrt(disc)) / (2 * lam * ru), 0.0)
        f = np.where(ru > 1e-12, rd / ru, 1.0)
    return c + u * f[:, None] * D


@dataclass
class Ijking:
    """Omrekening van beeldpunten op het wegdek naar meters: x dwars op de weg, y langs de weg."""
    H: list                      # 3x3, beeld (zonder lensvervorming) -> wereld
    y_min: float                 # stuk weg (langs) waar geijkt is
    y_max: float
    x_min: float
    x_max: float
    rest_px: float = 0.0         # gemiddelde restfout van de ijkpunten in beeldpunten
    controle: str = ""           # uitleg van de zelfcontrole (lengte van de streepjes, periode per lijn)
    rel_fout: float = 0.01       # geschatte relatieve fout van de schaal (1 = 100%), als standaardafwijking
    lijnen: list = field(default_factory=list)   # de getekende ijklijnen, om te tonen en te bewaren
    camera: list | None = None   # plaats van de camera (x, y, hoogte) in meters, None = niet te bepalen
    vervorming: float = 0.0      # lensvervorming (delingsmodel, zie _recht); 0 = geen
    beeld: list | None = None    # breedte en hoogte van het beeld waar de vervorming bij hoort

    def naar_wereld(self, pts) -> np.ndarray:
        pts = _recht(pts, self.vervorming, self.beeld)
        h = np.c_[pts, np.ones(len(pts))] @ np.asarray(self.H).T
        return h[:, :2] / h[:, 2:3]

    def naar_beeld(self, pts) -> np.ndarray:
        Hi = np.linalg.inv(np.asarray(self.H))
        pts = np.asarray(pts, float).reshape(-1, 2)
        h = np.c_[pts, np.ones(len(pts))] @ Hi.T
        return _krom(h[:, :2] / h[:, 2:3], self.vervorming, self.beeld)

    def to_dict(self):
        return {k: getattr(self, k) for k in ("H", "y_min", "y_max", "x_min", "x_max", "rest_px", "controle", "rel_fout",
                                              "camera", "vervorming", "beeld")} | {
            "lijnen": [{"p1": list(l.p1), "p2": list(l.p2), "lateraal": l.lateraal, "streep": l.streep, "gat": l.gat,
                        "punten": l.punten} for l in self.lijnen]}

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        lijnen = [IjkLijn(tuple(l["p1"]), tuple(l["p2"]), l["lateraal"], l["streep"], l["gat"],
                          [tuple(p) for p in l.get("punten", [])]) for l in d.pop("lijnen", [])]
        return cls(**d, lijnen=lijnen)


VERF_SPREIDING = 0.007  # standaardafwijking van de geschilderde periode per lijn (luchtfotometing)
DWARS_SPREIDING = 0.03  # onzekerheid van een opgegeven dwarsafstand (alleen van belang bij één onderbroken lijn)
MAX_REST = 0.003       # gemiddelde restfout (deel van de beeldbreedte) waarboven een ijking wordt afgekeurd
MAX_REL_FOUT = 0.03    # idem voor de geschatte schaalfout (3%)
MIN_PUNTEN_STREEP = 8  # vier streepjes (begin en eind)
CAMERA_WINST = 0.8     # cameramodel met lensvervorming alleen als de restfout daarmee onder 80% van de vrije fit komt


def _paar(d):
    """Gemiddelde per paar opeenvolgende rijen (begin en eind van een streepje)."""
    return d.reshape(-1, 2, 2).mean(1)


def _fit(dashed, solid, obs_img, obs_w, H0, beeld, met_vervorming, lateraal=None):
    """Kleinste-kwadratenfit van de homografie (wereld -> beeld zonder vervorming) en eventueel de vervorming.
    Bij twee of meer onderbroken lijnen is de dwarsafstand van een doorgetrokken lijn vrij (die lijn telt dan
    alleen als rechte, evenwijdige lijn: controle op de lensvervorming)."""
    from scipy.optimize import least_squares
    lat_of = lateraal or {}
    ow = obs_w.copy()
    if lat_of:
        ow[:, 0] = [lat_of.get(x, x) for x in obs_w[:, 0]]
    y_lo, y_hi = float(obs_w[:, 1].min()), float(obs_w[:, 1].max())
    sol_lat = np.array([lat_of.get(l, l) for l in solid[:, 2]]) if solid.size else np.zeros(0)
    uniq = np.unique(sol_lat)
    vrij = len(dashed) >= 2 and len(uniq) > 0
    nv = 9 if met_vervorming else 8

    def project(Hw, w):
        h = np.c_[w, np.ones(len(w))] @ Hw.T
        return h[:, :2] / h[:, 2:3]

    def unpack(v):
        return np.append(v[:8], 1.0).reshape(3, 3)

    def lats(v):
        return v[nv:nv + len(uniq)] if vrij else uniq

    def resid(v):
        Hw = unpack(v)
        lam = v[8] if met_vervorming else 0.0
        r = [_paar(project(Hw, ow) - _recht(obs_img, lam, beeld)).ravel()]
        if solid.size:
            q_all = _recht(solid[:, :2], lam, beeld)
            for lat, lv in zip(uniq, lats(v)):
                q = q_all[sol_lat == lat]
                e = project(Hw, np.array([[lv, y_lo], [lv, y_hi]]))
                d = e[1] - e[0]
                n = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)
                r.append((q - e[0]) @ n)
        if met_vervorming:
            r.append([lam * 2.0])               # zachte voorkeur voor geen vervorming
        return np.concatenate(r)

    Hw0 = np.linalg.inv(H0)
    Hw0 /= Hw0[2, 2]
    x0 = Hw0.ravel()[:8]
    if met_vervorming:
        x0 = np.append(x0, 0.0)
    if vrij:
        x0 = np.append(x0, uniq)
    sol = least_squares(resid, x0, loss="soft_l1", f_scale=1.5)
    if met_vervorming:                          # tweede ronde vanaf de eerste uitkomst (vervorming beter vast)
        sol = least_squares(resid, sol.x, loss="soft_l1", f_scale=1.5)
    Hw = unpack(sol.x)
    lam = float(sol.x[8]) if met_vervorming else 0.0
    rp = _paar(project(Hw, ow) - _recht(obs_img, lam, beeld))
    d2 = list((rp ** 2).sum(1))
    if solid.size:
        q_all = _recht(solid[:, :2], lam, beeld)
        for lat, lv in zip(uniq, lats(sol.x)):
            q = q_all[sol_lat == lat]
            e = project(Hw, np.array([[lv, y_lo], [lv, y_hi]]))
            dd = e[1] - e[0]
            n = np.array([-dd[1], dd[0]]) / (np.linalg.norm(dd) + 1e-9)
            d2 += list(((q - e[0]) @ n) ** 2)
    rest = float(np.sqrt(np.mean(d2)))
    Hm = np.linalg.inv(Hw)
    Hm /= Hm[2, 2]
    return Hm, lam, rest


def _rot(yaw, pitch, roll):
    """Wereld (x dwars, y langs, z omhoog) -> camera (x rechts, y omlaag, z kijkrichting)."""
    cy, sy, cp, sp, cr, sr = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
    # kijkrichting zonder draaiing: langs +y, horizontaal
    base = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1.0]])           # draaien om de verticaal
    Rx = np.array([[1.0, 0, 0], [0, cp, -sp], [0, sp, cp]])           # naar beneden kijken
    Rr = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1.0]])           # scheef hangen
    return Rr @ Rx @ base @ Rz


def _cam_H(p, beeld):
    """Homografie wegdek -> beeld (zonder vervorming) uit camera: f, x, hoogte, yaw, pitch, roll, y."""
    f, cx, h, yaw, pitch, roll, cy = p[:7]
    R = _rot(yaw, pitch, roll)
    C = np.array([cx, cy, h])
    K = np.array([[f, 0, beeld[0] / 2], [0, f, beeld[1] / 2], [0, 0, 1.0]])
    return K @ np.c_[R[:, 0], R[:, 1], -R @ C]


def _fit_camera(dashed, solid, obs_img, obs_w, obs_line, beeld, lateraal=None):
    """Fit met een cameramodel: brandpuntsafstand, plaats en stand van de camera, lensvervorming, en per
    onderbroken lijn (behalve de eerste) een verschuiving langs de weg. Veel steviger dan een vrije homografie
    bij weinig of korte lijnen en een groothoeklens; het optisch midden ligt in het midden van het beeld."""
    from scipy.optimize import least_squares
    lat_of = lateraal or {}
    ow = obs_w.copy()
    if lat_of:
        ow[:, 0] = [lat_of.get(x, x) for x in obs_w[:, 0]]
    sol_lat = np.array([lat_of.get(l, l) for l in solid[:, 2]]) if solid.size else np.zeros(0)
    uniq = np.unique(sol_lat)
    vrij = len(dashed) >= 2
    nl = len(dashed)
    y_lo, y_hi = float(obs_w[:, 1].min()), float(obs_w[:, 1].max())
    Wd = float(np.hypot(*beeld))

    dl0 = np.array([l.lateraal for l in dashed], float)

    def split(v):
        """camera, vervorming, verschuiving langs per lijn, dwarsplaats per onderbroken lijn, per doorgetrokken lijn"""
        p, lam = v[:7], v[7]
        off = np.r_[0.0, v[8:8 + nl - 1]]
        if vrij:                                 # twee of meer onderbroken lijnen: dwarsafstanden vrij
            dl = np.r_[dl0[0], v[8 + nl - 1:8 + 2 * (nl - 1)]]
            lats = v[8 + 2 * (nl - 1):]
        else:                                    # één onderbroken lijn: alleen de verhouding telt (schaal s)
            sc = v[8 + nl - 1]
            dl = dl0.copy()
            lats = dl0[0] + (uniq - dl0[0]) * sc
        return p, lam, off, dl, lats

    def world(off, dl):
        w = ow.copy()
        w[:, 0] = dl[obs_line] + (ow[:, 0] - dl0[obs_line])
        w[:, 1] += off[obs_line]
        return w

    def project(Hw, w):
        hh = np.c_[w, np.ones(len(w))] @ Hw.T
        return hh[:, :2] / hh[:, 2:3]

    def resid(v):
        p, lam, off, dl, lats = split(v)
        Hw = _cam_H(p, beeld)
        w = world(off, dl)
        r = [_paar(project(Hw, w) - _recht(obs_img, lam, beeld)).ravel()]
        if solid.size:
            q_all = _recht(solid[:, :2], lam, beeld)
            for lat, lv in zip(uniq, lats):
                q = q_all[sol_lat == lat]
                e = project(Hw, np.array([[lv, y_lo], [lv, y_hi]]))
                d = e[1] - e[0]
                n = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)
                r.append((q - e[0]) @ n)
        r.append([lam * 2.0])
        return np.concatenate(r)

    # Beginstanden: het verdwijnpunt van de lijnen geeft bij elke brandpuntsafstand de kijkrichting.
    x_mid = float(np.mean(ow[:, 0]))
    nx = 8 + (nl - 1) + ((nl - 1) + len(uniq) if vrij else 1)
    lo = np.full(nx, -np.inf); hi = np.full(nx, np.inf)
    lo[:8] = [0.15 * beeld[0], -np.inf, 1.0, -1.5, 0.0, -0.35, -np.inf, -0.7]
    hi[:8] = [6.0 * beeld[0], np.inf, 60.0, 1.5, 1.45, 0.35, np.inf, 0.3]
    if not vrij:
        lo[8 + nl - 1], hi[8 + nl - 1] = 0.4, 2.5
    lines_img = [obs_img[obs_line == k] for k in range(nl)] + [solid[sol_lat == l, :2] for l in uniq]
    A, bb = [], []
    for q in lines_img:
        if len(q) < 2:
            continue
        c0 = q.mean(0)
        _, _, vt = np.linalg.svd(q - c0)
        n = np.array([-vt[0, 1], vt[0, 0]])
        A.append(n); bb.append(n @ c0)
    vp = np.linalg.lstsq(np.array(A), np.array(bb), rcond=None)[0] if len(A) >= 2 else np.array(beeld, float) / 2
    best = None
    for f in (0.35, 0.6, 1.0, 1.7):
        F = f * beeld[0]
        ray = np.array([(vp[0] - beeld[0] / 2) / F, (vp[1] - beeld[1] / 2) / F, 1.0])
        ray /= np.linalg.norm(ray)
        yaw = float(np.arcsin(np.clip(-ray[0], -1, 1)))
        pitch = float(np.clip(np.arctan2(-ray[1], ray[2]), 0.01, 1.4))
        for h in (5.0, 10.0):
            for side in (-1, 1):
                for cy in (-60.0, -20.0):
                    x0 = [F, x_mid + side * 5.0, h, yaw, pitch, 0.0, cy, 0.0]
                    x0 += [0.0] * (nl - 1)
                    x0 += (list(dl0[1:]) + list(uniq)) if vrij else [1.0]
                    x0 = np.clip(x0, lo + 1e-9, hi - 1e-9)
                    try:
                        s1 = least_squares(resid, x0, loss="soft_l1", f_scale=1.5, max_nfev=150, bounds=(lo, hi))
                    except Exception:
                        continue
                    if best is None or s1.cost < best.cost:
                        best = s1
    if best is None:
        raise ValueError("cameramodel past niet")
    sol = least_squares(resid, best.x, loss="soft_l1", f_scale=1.5, bounds=(lo, hi))
    p, lam, off, dl, lats = split(sol.x)
    Hw = _cam_H(p, beeld)
    w = world(off, dl)
    d2 = list((_paar(project(Hw, w) - _recht(obs_img, lam, beeld)) ** 2).sum(1))
    if solid.size:
        q_all = _recht(solid[:, :2], lam, beeld)
        for lat, lv in zip(uniq, lats):
            q = q_all[sol_lat == lat]
            e = project(Hw, np.array([[lv, y_lo], [lv, y_hi]]))
            dd = e[1] - e[0]
            n = np.array([-dd[1], dd[0]]) / (np.linalg.norm(dd) + 1e-9)
            d2 += list(((q - e[0]) @ n) ** 2)
    rest = float(np.sqrt(np.mean(d2)))
    # Terug naar het assenstelsel van de eerste lijn (y = 0 bij zijn eerste streepje): geen verschuiving nodig.
    Hm = np.linalg.inv(Hw)
    Hm /= Hm[2, 2]
    return Hm, float(lam), rest, p


def ijk(lijnen: list[IjkLijn], gray: np.ndarray | None = None) -> Ijking:
    """Bepaalt de omrekening beeld -> wegdek uit ijklijnen langs de weg.

    Nodig: twee onderbroken lijnen, of één onderbroken lijn met aan weerszijden een doorgetrokken lijn.
    - Elke onderbroken lijn levert het midden van elk streepje (bekende afstand langs de weg). Waar de streepjes
      van twee lijnen ten opzichte van elkaar liggen, doet er niet toe (een scheve verschuiving van het
      assenstelsel verandert de afstand langs een rijstrook niet), dus elke lijn begint bij y = 0.
    - Bij twee onderbroken lijnen doet de dwarsafstand er niet toe (die schaalt alleen dwars op de weg).
    - Bij één onderbroken lijn bepaalt de verhouding van de dwarsafstanden van de doorgetrokken lijnen de schaal
      langs de andere rijstrook: een middenstreep precies tussen twee kantstrepen = gelijke afstanden. Een
      onzekerheid van 3% in die verhouding zit in de marge.
    - Lensvervorming (groothoek, 'visoog') wordt meegeschat als de lijnen in beeld duidelijk krom lopen."""
    if gray is not None:
        for l in lijnen:
            if l.streep > 0 and not l.punten:
                l.punten = zoek_strepen(gray, l)
    dashed = [l for l in lijnen if l.streep > 0 and len(l.punten) >= MIN_PUNTEN_STREEP]
    solid_lines = []
    for l in lijnen:
        if l.streep <= 0 or (l not in dashed):
            if gray is not None and not l.punten:
                l.punten = [(-1, "l", x, y) for x, y in zoek_lijn(gray, l)]
            solid_lines.append(l)
    sol_lats = {round(l.lateraal, 3) for l in solid_lines} - {round(l.lateraal, 3) for l in dashed}
    if not dashed or (len(dashed) == 1 and len(sol_lats) < 2):
        raise ValueError("Nodig: twee onderbroken lijnen met elk minstens vier gevonden streepjes, of één onderbroken lijn "
                         "met aan weerszijden een doorgetrokken lijn (kantstreep). De tweede onderbroken lijn mag op de "
                         "andere rijbaan liggen.")
    if len({round(l.lateraal, 2) for l in lijnen}) < 2:
        raise ValueError("Teken minstens twee evenwijdige lijnen met een verschillende dwarsafstand.")
    obs_img, obs_w, obs_line = [], [], []
    for li, l in enumerate(dashed):
        per = l.streep + l.gat
        # Begin en eind van elk streepje als paar: het model vergelijkt het beeldmidden van de afgebeelde begin- en
        # eindpunten met het gemeten beeldmidden. Onscherpte schuift begin en eind allebei iets naar buiten en valt
        # zo weg, en anders dan bij 'midden op de weg' klopt dit ook in perspectief (lange streep, schuin beeld).
        pts = {(i, k): (x, y) for i, k, x, y in l.punten}
        for (i, k), (x, y) in pts.items():
            if k == "b" and (i, "e") in pts:
                ex, ey = pts[(i, "e")]
                for (px, py), wy in (((x, y), i * per), ((ex, ey), i * per + l.streep)):
                    obs_img.append((px, py)); obs_w.append((l.lateraal, wy)); obs_line.append(li)
    obs_img, obs_w = np.array(obs_img, float), np.array(obs_w, float)
    obs_line = np.array(obs_line, int)
    solid = []
    for l in solid_lines:
        pts = [(x, y) for _, k, x, y in l.punten if k == "l"]
        if not pts:                             # niets gevonden: de getekende lijn zelf
            a, b = np.array(l.p1, float), np.array(l.p2, float)
            pts = [tuple(a + f * (b - a)) for f in np.linspace(0, 1, 12)]
        for x, y in pts:
            solid.append((x, y, l.lateraal))
    solid = np.array(solid) if solid else np.zeros((0, 3))
    if solid.size:
        # Alleen het stuk van de doorgetrokken lijnen naast de streepjes (plus een kwart): daarbuiten wordt niet
        # gemeten, en bij een groothoeklens trekt een lang stuk dichtbij de fit scheef.
        c0 = obs_img.mean(0)
        _, _, vt = np.linalg.svd(obs_img - c0)
        ax = vt[0]
        t_o = (obs_img - c0) @ ax
        m = 0.25 * np.ptp(t_o)
        t_s = (solid[:, :2] - c0) @ ax
        near = (t_s >= t_o.min() - m) & (t_s <= t_o.max() + m)
        per_line = {lat: near[solid[:, 2] == lat].sum() for lat in np.unique(solid[:, 2])}
        if min(per_line.values()) >= 4:
            solid = solid[near]

    # Beginschatting: vier punten (eerste en laatste streepbegin van de eerste lijn en de loodrechte voetpunten op
    # een andere lijn).
    import cv2
    l1 = dashed[0]
    bpts = [p for p in l1.punten if p[1] == "b"]
    a, b = bpts[0], bpts[-1]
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
    H0 = cv2.getPerspectiveTransform(np.float32(src), np.float32(dst)).astype(float)

    beeld = [int(gray.shape[1]), int(gray.shape[0])] if gray is not None else None
    Hm, lam, rest = _fit(dashed, solid, obs_img, obs_w, H0, beeld, False)
    model = "vrij"
    if beeld is not None:
        # Cameramodel met lensvervorming: alleen als het duidelijk beter past (groothoeklens, weinig lijnen).
        try:
            Hc, lc, rc, _p = _fit_camera(dashed, solid, obs_img, obs_w, obs_line, beeld)
        except Exception:
            rc = np.inf
        if rc < CAMERA_WINST * rest and abs(lc) < 0.9:
            Hm, lam, rest, model = Hc, lc, rc, "camera"

    cal = Ijking(H=Hm.tolist(), y_min=float(obs_w[:, 1].min()), y_max=float(obs_w[:, 1].max()),
                 x_min=float(min(l.lateraal for l in lijnen)), x_max=float(max(l.lateraal for l in lijnen)),
                 rest_px=round(rest, 2), lijnen=lijnen, vervorming=round(lam, 5), beeld=beeld)
    # Zelfcontrole: lengte van de streepjes en de periode per lijn, vrij gemeten met de uitkomst.
    checks, rels = [], []
    for l in dashed:
        pts = {(i, k): (x, y) for i, k, x, y in l.punten}
        lens, pers = [], []
        for (i, k), p in pts.items():
            if k == "b" and (i, "e") in pts:
                w = cal.naar_wereld([p, pts[(i, "e")]])
                lens.append(abs(w[1, 1] - w[0, 1]))
        for kk in ("b", "e"):                   # begin tot begin en eind tot eind (onscherpte valt weg)
            bs = sorted((i, p) for (i, k), p in pts.items() if k == kk)
            if len(bs) >= 2 and bs[-1][0] > bs[0][0]:
                w = cal.naar_wereld([bs[0][1], bs[-1][1]])
                pers.append(abs(w[1, 1] - w[0, 1]) / (bs[-1][0] - bs[0][0]))
        if pers:
            pers = [float(np.mean(pers))]
        if lens:
            checks.append(f"streep {np.median(lens):.2f} m (maat {l.streep:g})".replace(".", ","))
        if pers:
            checks.append(f"periode {pers[0]:.2f} m (maat {l.streep + l.gat:g})".replace(".", ","))
            rels.append(abs(pers[0] / (l.streep + l.gat) - 1))
    if model == "camera":
        checks.append(f"cameramodel met lensvervorming ({lam:+.3f})")
    span_px = np.linalg.norm(np.ptp(obs_img, 0)) + 1e-9
    rel_ijk = max(rest / span_px * 2, max(rels) if rels else 0.0)
    if len(dashed) == 1:
        # Eén onderbroken lijn: de schaal langs de andere rijstroken hangt af van de verhouding van de opgegeven
        # dwarsafstanden. Gevoeligheid: elke doorgetrokken lijn 3% verder van de onderbroken lijn, opnieuw ijken,
        # en kijken hoeveel de afstand langs de weg midden tussen de lijnen verandert.
        x0 = l1.lateraal
        worst = 0.0
        for lat in sorted(sol_lats):
            alt = {lat: x0 + (lat - x0) * (1 + DWARS_SPREIDING)}
            if model == "camera":
                Ha, la, _, _ = _fit_camera(dashed, solid, obs_img, obs_w, obs_line, beeld, alt)
            else:
                Ha, la, _ = _fit(dashed, solid, obs_img, obs_w, H0, beeld, False, alt)
            ca = Ijking(H=Ha.tolist(), y_min=0, y_max=1, x_min=0, x_max=1, vervorming=la, beeld=beeld)
            for xm in (x0 + (lat - x0) * 0.35, x0 + (lat - x0) * 0.65):
                img = cal.naar_beeld([(xm, cal.y_min), (xm, cal.y_max)])
                wa = ca.naar_wereld(img)
                worst = max(worst, abs(abs(wa[1, 1] - wa[0, 1]) / (cal.y_max - cal.y_min) - 1))
        rel_ijk = float(np.hypot(rel_ijk, worst))
        checks.append(f"één onderbroken lijn: 3% fout in de dwarsafstanden geeft {worst * 100:.1f}% in de snelheid")
    # Daarbovenop: de geschilderde maat zelf. Op luchtfoto's (PDOK, 8 cm) van 112 onderbroken lijnen op 18
    # autosnelwegen was de periode gemiddeld 12,01 m met een spreiding van ongeveer 0,7% per lijn.
    rel = float(np.hypot(VERF_SPREIDING / np.sqrt(len(dashed)), rel_ijk))
    cal.rel_fout = round(float(rel), 4)
    cal.controle = "; ".join(checks)
    if gray is not None:
        # Bij het cameramodel ruilen brandpuntsafstand en afstand tot de weg vaak tegen elkaar uit (zelfde wegvlak,
        # andere hoogte): de hoogte is dan geen goede controle en wordt niet genoemd.
        cam = None if model == "camera" else camera_plaats(Hm, gray.shape)
        if cam is not None:
            cal.camera = [round(float(v), 2) for v in cam]
            cal.controle += f"; camera ca. {cam[2]:.1f} m boven de weg".replace(".", ",")
    if rest > MAX_REST * (gray.shape[1] if gray is not None else 1280) or rel > MAX_REL_FOUT:
        raise ValueError(f"De ijking klopt niet goed genoeg ({cal.controle}; restfout {rest:.1f} beeldpunten). Teken "
                         "de lijnen opnieuw, precies over de streepjes, of kies andere lijnen.")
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


def meet(history: list, ijking: Ijking, fps: float, frame_lo: int | None = None, frame_hi: int | None = None,
         rand: float = 0.0) -> Meting | None:
    """Snelheid van één voertuig uit zijn spoor: [(beeld, kader, score, klasse), ...].

    Alleen waarnemingen binnen het geijkte stuk weg (met `rand` maal de lengte erbij aan weerszijden) tellen.
    Kaders die de rand van het beeld raken vallen af: daar is het onderkant-midden niet het voertuig."""
    from scipy.stats import theilslopes
    span = ijking.y_max - ijking.y_min
    lo, hi = ijking.y_min - rand * span, ijking.y_max + rand * span
    xlo, xhi = ijking.x_min - BUITEN_DWARS, ijking.x_max + BUITEN_DWARS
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
