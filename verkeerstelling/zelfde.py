"""Zijn twee sporen die vlak na elkaar dezelfde tellijn kruisen één voertuig?

Het detectiemodel knipt lange voertuigen soms in stukken: trekker en oplegger, auto en aanhanger, de cabine
naast de hele vrachtwagen, of een extra kader om twee auto's samen. Elk stuk krijgt een eigen spoor en zou
apart geteld worden. Dit model kijkt naar plaats en beweging van twee sporen ten opzichte van elkaar en geeft
de kans dat het om hetzelfde voertuig gaat. Het is getraind op handtellingen (tools/meten/telling) en is zo
afgesteld dat het bij twijfel niets samenvoegt: een gemist voertuig is erger dan een dubbeltelling.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

FEATURES = ["dfs", "lat", "touch", "relsd", "reld", "insmed", "insmin", "insmax", "ioumed", "ar", "arab", "cov",
            "tra", "trb", "gap_s", "com_s", "pl_mid", "pl_cor", "plmin_cor", "plmin_mid"]
MODEL_FILE = Path(__file__).with_name("zelfde_voertuig.json")
HEAVY = (5, 7)          # bus en vrachtwagen in de klassen van het detectiemodel
MAX_SECONDS = 2.0       # langer na elkaar dan dit beslist het model niet meer (daarop is het getraind)

# Gekoppeld: aanhanger, caravan of oplegger die als los kader achter zijn trekkende voertuig aan komt. Van dichtbij
# of bij langzaam verkeer zit er meer dan MAX_SECONDS tussen de twee kruisingen (gezien: bestelbus met aanhanger op
# een camera vlak boven de weg, 2,1 s), en het model kent zulk beeld niet. Daarvoor geldt een eigen, strenge regel.
COUPLED_SECONDS = 6.0   # zo lang na elkaar mogen trekkend voertuig en aanhanger de lijn kruisen
COUPLED_LEAD = 0.2      # het venster begint zoveel seconden voor de eerste kruising en eindigt bij de tweede
COUPLED_GAP = 0.08      # ruimte tussen de kaders: hooguit dit deel van de kaderbreedte ...
COUPLED_OVER = 0.4      # ... en ze schuiven hooguit zoveel over elkaar
COUPLED_LEVEL = 0.35     # de kaders liggen naast elkaar: in de hoogte overlappen ze minstens zoveel
COUPLED_MEDIAN = 0.0    # ... en doorgaans raken ze elkaar (twee vrachtwagens vlak achter elkaar: net niet)
COUPLED_SHARE = 0.85    # op minstens dit deel van de beelden in het venster
COUPLED_SEEN = 0.6      # en op minstens dit deel van het venster zijn beide te zien
COUPLED_ALONG = 0.8     # het voorste ligt recht voor het achterste: cosinus van de hoek met de rijrichting
COUPLED_PATH = 0.35     # het achterste volgt het spoor van het voorste (afstand in kadergroottes)
COUPLED_SIDE = 0.6      # en kruist de lijn op dezelfde plek (in kaderbreedtes)


def heavy_share(votes: dict) -> float:
    """Welk deel van de stemmen van het detectiemodel was vrachtwagen of bus?"""
    return sum(v for c, v in votes.items() if int(c) in HEAVY) / max(1e-9, sum(votes.values()))


def _area(b) -> float:
    return (b[2] - b[0]) * (b[3] - b[1])


def _perp(points, line) -> np.ndarray:
    """Afstand van punten tot een gebroken lijn; punten die er ver voor of achter liggen tellen niet mee."""
    points, line = np.asarray(points, float), np.asarray(line, float)
    if len(points) == 0 or len(line) < 2:
        return np.zeros(0)
    a, d = line[:-1], line[1:] - line[:-1]
    length = (d * d).sum(1)
    keep = length >= 1
    a, d, length = a[keep], d[keep], length[keep]
    if len(a) == 0:
        return np.zeros(0)
    rel = points[:, None, :] - a[None, :, :]                       # (punten, stukken, 2)
    u = (rel * d[None]).sum(2) / length[None]
    dist = np.abs(d[None, :, 0] * rel[:, :, 1] - d[None, :, 1] * rel[:, :, 0]) / np.sqrt(length)[None]
    dist = np.where((u >= -0.5) & (u <= 1.5), dist, np.inf)
    out = dist.min(1)
    return out[np.isfinite(out)]


def _path(hist: dict, corner: bool, sx: float) -> np.ndarray:
    boxes = np.array([hist[f] for f in sorted(hist)], float)
    x = (boxes[:, 0] if sx < 0 else boxes[:, 2]) if corner else (boxes[:, 0] + boxes[:, 2]) / 2
    return np.column_stack([x, boxes[:, 3]])


def pair_features(ha: dict, hb: dict, box_a, box_b, frame_a: int, frame_b: int, votes_a: dict, votes_b: dict,
                  line_p1, line_p2, fps: float, max_seconds: float = MAX_SECONDS) -> dict | None:
    """Kenmerken van een paar sporen; a kruist de lijn als eerste. ha/hb: {beeld: kader}.
    Geeft None als het paar zo ver uit elkaar ligt dat het geen kandidaat is."""
    dfs = (frame_b - frame_a) / fps
    common = sorted(set(ha) & set(hb))
    if not (0 <= dfs < max_seconds) or len(common) < 2:
        return None
    u = np.array(line_p2, float) - np.array(line_p1, float)
    u /= np.hypot(*u) + 1e-9
    pa = np.array([(box_a[0] + box_a[2]) / 2, box_a[3]])
    pb = np.array([(box_b[0] + box_b[2]) / 2, box_b[3]])
    lat = float(abs((pa - pb) @ u) / (min(box_a[2] - box_a[0], box_b[2] - box_b[0]) + 1e-9))
    if lat > 1.5:
        return None
    ins, iou, touch, rel, ratio, small = [], [], [], [], [], []
    for f in common:
        a, b = ha[f], hb[f]
        area_a, area_b = _area(a), _area(b)
        iw = min(a[2], b[2]) - max(a[0], b[0])
        ih = min(a[3], b[3]) - max(a[1], b[1])
        inter = max(iw, 0) * max(ih, 0)
        ins.append(inter / (min(area_a, area_b) + 1e-9))
        iou.append(inter / (area_a + area_b - inter + 1e-9))
        margin = 0.1 * min(a[2] - a[0], b[2] - b[0], a[3] - a[1], b[3] - b[1])
        touch.append(iw > -margin and ih > -margin)
        s = (area_a + area_b) ** 0.5 / 2 + 1e-9
        rel.append((((a[0] + a[2]) - (b[0] + b[2])) / 2 / s, ((a[1] + a[3]) - (b[1] + b[3])) / 2 / s))
        ratio.append(min(area_a, area_b) / (max(area_a, area_b) + 1e-9))
        small.append(min(a[2] - a[0], b[2] - b[0], a[3] - a[1], b[3] - b[1]))
    if not any(touch) and max(ins) <= 0.2:
        return None
    rel = np.array(rel)
    frames_a, frames_b = sorted(ha), sorted(hb)
    step = min([q - p for p, q in zip(frames_a[:-1], frames_a[1:])] + [q - p for p, q in zip(frames_b[:-1], frames_b[1:])] + [10**6])
    step = 1 if step >= 10**6 else step
    if frames_b[0] > frames_a[-1]:
        gap = frames_b[0] - frames_a[-1]
    elif frames_a[0] > frames_b[-1]:
        gap = frames_a[0] - frames_b[-1]
    else:
        gap = 0

    feats = dict(
        dfs=dfs, lat=lat, touch=float(np.mean(touch)), relsd=float(np.hypot(*rel.std(0))),
        reld=float(np.hypot(*(rel[-1] - rel[0]))), insmed=float(np.median(ins)), insmin=float(min(ins)),
        insmax=float(max(ins)), ioumed=float(np.median(iou)), ar=float(np.median(ratio)),
        arab=float(_area(box_b) / (_area(box_a) + 1e-9)), cov=len(common) / min(len(ha), len(hb)),
        tra=heavy_share(votes_a), trb=heavy_share(votes_b), gap_s=gap / fps, com_s=len(common) * step / fps,
    )
    # Rijden de twee sporen dezelfde baan? Voetpunt (midden onder) en voorste onderhoek van het kader.
    first, last = np.array(ha[frames_a[0]], float), np.array(ha[frames_a[-1]], float)
    vx, vy = ((last[0] + last[2]) - (first[0] + first[2])) / 2, last[3] - first[3]
    sx = 0.0 if abs(vx) < 0.3 * abs(vy) else float(np.sign(vx))
    scale = float(np.median(small)) + 1e-6
    for name, corner in (("mid", False), ("cor", True)):
        corner = corner and sx != 0
        path_a, path_b = _path(ha, corner, sx), _path(hb, corner, sx)
        d = np.concatenate([_perp(path_b, path_a), _perp(path_a, path_b)])
        feats["pl_" + name] = float(np.median(d) / scale) if len(d) else 9.0
        feats["plmin_" + name] = float(np.min(d) / scale) if len(d) else 9.0
    return feats


def coupled(lead: dict, follow: dict, frame_lead: int, frame_follow: int, fps: float, feats: dict,
            extent=None) -> bool:
    """Hangt het achterste spoor aan het voorste vast (aanhanger, caravan, oplegger)?

    lead/follow: {beeld: kader}; lead kruist de lijn als eerste. `feats`: de kenmerken van het paar. `extent`:
    (x1, y1, x2, y2) van het beeld, om te zien of een kader door de beeldrand is afgesneden.

    Van het moment dat het voorste de lijn kruist tot het achterste dat doet, liggen de twee kaders steeds naast
    elkaar en strak tegen elkaar aan: er zit hooguit een dissel tussen. Twee losse voertuigen houden afstand, en
    die is van opzij of van dichtbij als ruimte tussen de kaders te zien. Kaders die boven elkaar liggen (de weg
    loopt van de camera af) tellen niet: daar verbergt het voorste voertuig de ruimte achter zich.
    Wie beslist moet er ook bij nemen wat voor voertuigen het zijn; zie Counter._same_vehicle."""
    if frame_follow <= frame_lead or feats["pl_mid"] > COUPLED_PATH or feats["lat"] > COUPLED_SIDE:
        return False
    lo = frame_lead - COUPLED_LEAD * fps
    frames = sorted(f for f in lead if f in follow and lo <= f <= frame_follow)
    seen = sorted(f for f in lead if lo <= f <= frame_follow)
    step = min([q - p for p, q in zip(seen[:-1], seen[1:])] + [10 ** 6])
    if len(frames) < 4 or step >= 10 ** 6 or len(frames) < COUPLED_SEEN * ((frame_follow - lo) / step + 1):
        return False
    good = 0
    gaps, ahead = [], []
    for f in frames:
        a, b = lead[f], follow[f]
        wa, wb = a[2] - a[0], b[2] - b[0]
        cut = extent is not None and (a[0] <= extent[0] + 0.01 * (extent[2] - extent[0])
                                      or a[2] >= extent[2] - 0.01 * (extent[2] - extent[0]))
        width = wb if cut else min(wa, wb)         # het voorste rijdt het beeld uit: zijn kader krimpt
        gap = max(a[0], b[0]) - min(a[2], b[2])
        level = (min(a[3], b[3]) - max(a[1], b[1])) / (min(a[3] - a[1], b[3] - b[1]) + 1e-9)
        good += -COUPLED_OVER * width <= gap <= COUPLED_GAP * width and level >= COUPLED_LEVEL
        gaps.append(gap / (width + 1e-9))
        ahead.append(((a[0] + a[2]) - (b[0] + b[2]), (a[1] + a[3]) - (b[1] + b[3])))
    first, last = lead[frames[0]], lead[frames[-1]]
    # Het voorste ligt ook in beeld recht vóór het achterste, in de richting waarin ze rijden. Twee voertuigen naast
    # elkaar in twee stroken (gezien op een snelweg: een auto naast een bakwagen) liggen dwars op de rijrichting.
    moved = np.array([(last[0] + last[2]) - (first[0] + first[2]), (last[1] + last[3]) - (first[1] + first[3])], float)
    ahead = np.array(ahead, float)
    along = (ahead @ moved) / (np.hypot(ahead[:, 0], ahead[:, 1]) * float(np.hypot(*moved)) + 1e-9)
    return (good >= COUPLED_SHARE * len(frames) and float(np.median(gaps)) <= COUPLED_MEDIAN
            and float(np.median(along)) >= COUPLED_ALONG)


class SameVehicleModel:
    """Beslisbomen (gradient boosting), opgeslagen als JSON en uitgerekend met numpy."""

    def __init__(self, path: str | Path | None = None):
        data = json.loads(Path(path or MODEL_FILE).read_text(encoding="utf-8"))
        assert data["features"] == FEATURES, "model past niet bij deze versie van de kenmerken"
        self.offset, self.rate = float(data["offset"]), float(data["rate"])
        self.trees = [tuple(np.array(t[k]) for k in ("feature", "threshold", "left", "right", "value")) for t in data["trees"]]

    def probability(self, feats: dict) -> float:
        x = np.nan_to_num(np.array([float(feats[k]) for k in FEATURES]), posinf=99.0, neginf=-99.0)
        raw = self.offset
        for feature, threshold, left, right, value in self.trees:
            node = 0
            while left[node] != -1:
                node = left[node] if x[feature[node]] <= threshold[node] else right[node]
            raw += self.rate * value[node]
        return float(1.0 / (1.0 + np.exp(-raw)))


def load_default() -> SameVehicleModel | None:
    try:
        return SameVehicleModel()
    except (OSError, ValueError, KeyError, AssertionError):
        return None
