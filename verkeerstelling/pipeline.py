"""Verwerkt een video: detecteren, volgen, tellen en per telling een snapshot bewaren."""
from __future__ import annotations

import bisect
import os
import queue
import threading
import time
import types
from dataclasses import dataclass

import cv2
import numpy as np

from . import controlevideo, nachtlicht, snelheid, telkeuze, telvlak, vangnet
from .sporen import BESTAND as SPOREN, Sporen
from .categories import (BAKFIETS, BESTEL, BROMFIETS, FIETS, FINE, LICHT, LZV, MOTOR, OPLEGGER, PERSONENAUTO, TREKKER,
                         VOETGANGER, VRACHT, VRACHT_AANHANGER)
from .counting import DOUBLE_HINT, PART_HINT, Counter, Event
from .categories import COCO_CAR, COCO_VEHICLES, MET_AANHANGER
from .detector import Detector, letterbox, line_windows, prepare
from .project import Project
from .tracker import Tracker


@dataclass
class Progress:
    frame: int
    total: int
    fps: float            # verwerkte videoframes per seconde
    counted: int
    preview: np.ndarray | None = None
    phase: str = "tellen"  # "klok" en "proef": voorbereiding per video, "tellen", "categorie", "controlevideo"
    model: str = ""       # het detectiemodel dat op dit moment rekent (wisselt mee met dag en nacht)
    dark: bool = False    # is het beeld op dit moment donker?


LINE_BGR = [(77, 77, 255), (102, 204, 51), (255, 153, 51), (0, 170, 255), (255, 102, 204), (204, 204, 0)]


ZWAAR_SOORTEN = (VRACHT, TREKKER, OPLEGGER, VRACHT_AANHANGER, LZV)

class FrameReader:
    """Leest de video in een eigen draad vooruit, zodat het uitpakken van beelden en het rekenen van het model
    tegelijk lopen. De beelden komen in dezelfde volgorde en ongewijzigd terug; de uitkomst blijft dus gelijk.

    Met `prepare` zet deze draad elk beeld ook alvast klaar voor het model (verkleinen); `read_ready` geeft dat
    mee. Zet `preparing` uit zolang het niet nodig is (in het donker wordt het beeld eerst bewerkt)."""

    def __init__(self, cap, ahead: int = 6, prepare=None):
        self.cap = cap
        self.prepare = prepare
        self.preparing = prepare is not None
        self.frames: queue.Queue = queue.Queue(maxsize=ahead)
        self.stop = False
        self.thread = threading.Thread(target=self._work, daemon=True)
        self.thread.start()

    def _work(self):
        while not self.stop:
            ok, frame = self.cap.read()
            ready = self.prepare(frame) if ok and self.preparing and frame.ndim == 3 else None
            item = (ok, frame, ready)
            while not self.stop:
                try:
                    self.frames.put(item, timeout=0.2)
                    break
                except queue.Full:
                    pass
            if not ok:
                return

    def read(self):
        return self.frames.get()[:2]

    def read_ready(self):
        """Als `read`, met als derde het klaargezette beeld (of None)."""
        return self.frames.get()

    def grab(self) -> bool:
        return self.frames.get()[0]

    def release(self):
        self.stop = True
        self.thread.join()
        self.cap.release()


class Analyser:
    """Laat het model in een eigen draad vooruit rekenen, zodat het volgen en tellen van het ene beeld en het
    rekenen aan het volgende tegelijk lopen. Deze draad doet precies het voorste deel van de verwerking, in
    dezelfde volgorde als voorheen: beelden overslaan volgens de stap, elke 50 analyses dag of nacht bepalen
    en het model kiezen, en het model laten rekenen. De uitkomst komt per beeld in volgorde terug:

        ("beeld", idx, frame, det, dark, model, stride, checked)   een geanalyseerd beeld
        ("donker", idx, frame)                                     een overgeslagen beeld in het donker
        ("einde", idx)                                             klaar; idx = aantal gelezen beelden
        ("fout", exc)                                              er ging iets mis in deze draad"""

    def __init__(self, reader: FrameReader, total: int, stride: int, fps: float, settings, lines, fixed,
                 detector_for, day_model: str, ahead: int = 4):
        self.reader, self.total, self.stride, self.fps = reader, total, stride, fps
        self.s, self.lines, self.fixed, self.detector_for, self.day_model = settings, lines, fixed, detector_for, day_model
        self.items: queue.Queue = queue.Queue(maxsize=ahead)
        self.stop = False
        self.thread = threading.Thread(target=self._guard, daemon=True)
        self.thread.start()

    def _put(self, item) -> bool:
        while not self.stop:
            try:
                self.items.put(item, timeout=0.2)
                return True
            except queue.Full:
                pass
        return False

    def _guard(self):
        try:
            self._work()
        except BaseException as exc:      # doorgeven aan de hoofddraad, die anders eeuwig wacht
            self._put(("fout", exc))

    def _work(self):
        s, reader = self.s, self.reader
        stride, dark, model, detector, windows = self.stride, False, s.model, self.fixed, None
        idx = 0
        while idx < self.total and not self.stop:
            if idx % stride:
                if dark and not s.junction:
                    # In het donker kijkt de lichtteller naar elk beeld: lampen passeren de lijn in één of twee beelden.
                    ok, frame = reader.read()
                    if not ok or not self._put(("donker", idx, frame)):
                        break
                elif not reader.grab():
                    break
                idx += 1
                continue
            ok, frame, ready = reader.read_ready()
            if not ok:
                break
            checked = (idx // stride) % 50 == 0 or detector is None
            if checked:
                # Donker beeld (nacht): de teller let dan op dubbele kaders door koplampen, en het model wisselt mee.
                dark = is_dark(frame, dark)
                reader.preparing = reader.prepare is not None and not dark
                model = night_model(s.model) if dark else self.day_model
                detector = self.fixed or self.detector_for(model)
                if not s.frame_stride:
                    # Automatisch: overdag elk beeld, in het donker ongeveer 10 analyses per seconde (zie auto_stride).
                    stride = auto_stride(self.fps, dark)
            if windows is None:
                # Het model ziet het hele beeld verkleind; een voertuig achter een reling of ver weg blijft dan te
                # klein. Overdag kijkt het daarom ook op volle scherpte naar een venster rond elke tellijn.
                windows = line_windows(self.lines, frame.shape) if s.line_zoom and not s.junction else []
            det = self._detect(detector, frame, windows if not dark else (), ready)
            if not self._put(("beeld", idx, frame, det, dark, model, stride, checked)):
                break
            idx += 1
        self._put(("einde", idx))

    @staticmethod
    def _detect(detector, frame, windows, ready):
        if not isinstance(detector, Detector) or type(detector.detect) is not types.MethodType:
            # Een eigen detector (meetgereedschap, test) die mogelijk alleen het beeld aanneemt.
            return detector.detect(frame, windows) if windows else detector.detect(frame)
        return detector.detect(frame, windows, ready=ready)

    def get(self):
        return self.items.get()

    def release(self):
        self.stop = True
        self.thread.join()


def auto_stride(fps: float, night: bool = False) -> int:
    """Hoeveel beelden per analyse. Gemeten op handtellingen van acht camera's: bij elk derde beeld raakt de
    tracker overdag op sommige camera's snelle of verre voertuigen kwijt (tot 7% gemist in één stroom), bij elk
    beeld niet. Daarom overdag elk beeld tot 30 beelden per seconde; alleen sneller materiaal (50/60) om en om.
    In het donker werkt ongeveer 10 analyses per seconde juist beter: bij elk beeld krijgt elke flikkering van
    koplampgloed een eigen spoor en loopt het aantal dubbeltellingen op (handtelling nacht: 4 tegen 20)."""
    return max(1, round(fps / (10.0 if night else 30.0)))


def save_snapshot(frame, box, path, pad: float = 0.6, size: int = 480):
    """Uitsnede rond het voertuig, met kader, zodat de telling later te controleren is."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    side = max(bw, bh) * (1 + pad)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    ax, ay = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    bx, by = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
    crop = frame[ay:by, ax:bx].copy()
    cv2.rectangle(crop, (int(x1 - ax), int(y1 - ay)), (int(x2 - ax), int(y2 - ay)), (0, 220, 255), 2)
    scale = size / max(crop.shape[:2])
    if scale < 1:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), crop, [cv2.IMWRITE_JPEG_QUALITY, 88])


def best_crop(frame, box, pad: float = 0.08):
    h, w = frame.shape[:2]
    bw, bh = box[2] - box[0], box[3] - box[1]
    x1, y1 = int(max(0, box[0] - pad * bw)), int(max(0, box[1] - pad * bh))
    x2, y2 = int(min(w, box[2] + pad * bw)), int(min(h, box[3] + pad * bh))
    return frame[y1:y2, x1:x2].copy()


EXTRA_CROPS = 4        # naast de scherpste uitsnede: zoveel uitsnedes van andere momenten stemmen mee over de klasse
EXTRA_MIN_Q = 0.25     # een extra uitsnede telt alleen mee als hij minstens zo scherp is (deel van de scherpste)


def save_extra(folder, main: str, own: list) -> list:
    """Bewaart de uitsnedes van andere seconden van hetzelfde voertuig (own: scherpste eerst)."""
    names = []
    for k, (q, _, img) in enumerate(own[1:1 + EXTRA_CROPS], 1):
        if q < EXTRA_MIN_Q * own[0][0]:
            break
        name = f"{main[:-4]}_x{k}.jpg"
        cv2.imwrite(str(folder / name), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        names.append(name)
    return names


def categorize(project: Project, classifier, on_progress=None):
    """Bepaalt met het categoriemodel de categorie en de zekerheid van elke telling."""
    from . import training
    emb_ex, labels = training.load_examples()
    classifier.set_examples(emb_ex, labels)
    events = [e for e in project.events if e.crop and (project.folder / e.crop).exists()]
    embs, fines = [], []
    for i in range(0, len(events), 16):
        crops = [cv2.imread(str(project.folder / e.crop)) for e in events[i:i + 16]]
        e_, f_ = classifier.embed(crops, with_classes=True)
        embs.append(e_)
        fines.append(f_)
        on = getattr(classifier, "oneens", ())
        for j, e in enumerate(events[i:i + 16]):
            e.oneens = bool(on[j]) if j < len(on) else False
        if on_progress:
            on_progress(Progress(i, len(events), 0.0, len(project.events), phase="categorie"))
    if not events:
        return
    emb = np.concatenate(embs)
    exclude = (FIETS, BAKFIETS, BROMFIETS, VOETGANGER) if project.settings.motorway else ()
    fine = np.concatenate(fines) if all(f is not None for f in fines) else None
    if fine is not None:
        # Stemmen: de kansen van de beeldlaag middelen over de uitsnedes van hetzelfde voertuig. Eén onscherp of
        # ongelukkig moment geeft dan niet de doorslag (gemeten, zie docs/klassen.md).
        # Het grote model kijkt alleen naar de extra uitsnedes als het op een videokaart draait; op de processor
        # zou dat per voertuig seconden kosten. De scherpste uitsnede krijgt het altijd.
        groot = getattr(classifier, "groot_snel", False)
        for i in range(0, len(events), 4):
            # De extra uitsnedes van enkele voertuigen samen in één keer door het model: scheelt tijd op een videokaart.
            extras = [[x for x in (cv2.imread(str(project.folder / n)) for n in e.crops_extra) if x is not None]
                      for e in events[i:i + 4]]
            flat = [x for ex in extras for x in ex]
            if not flat:
                continue
            _, fx = classifier.embed(flat, with_classes=True, groot=groot)
            at = 0
            for j, ex in enumerate(extras):
                if ex:
                    fine[i + j] = (fine[i + j] + fx[at:at + len(ex)].sum(0)) / (1 + len(ex))
                    at += len(ex)
    names, probs = classifier.classify(emb, [e.votes for e in events], [e.speed for e in events], exclude, fine=fine)
    thr = project.settings.doubt_threshold
    for e, name, p in zip(events, names, probs):
        order = np.argsort(-p)
        if e.aanhanger:
            name = MET_AANHANGER.get(name, name)
        e.category_auto = e.category = name
        e.confidence = round(float(p[order[0]]), 3)
        e.reasons = [r for r in e.reasons if r in ("maar één tellijn gekruist", DOUBLE_HINT, PART_HINT, vangnet.NET_HINT,
                                                   WAY_HINT, telvlak.HIDDEN_HINT) or r.startswith("reed langs")]
        if e.confidence < thr:
            e.reasons.append(f"lage zekerheid, mogelijk ook {FINE[order[1]]}")
        elif name in (MOTOR, BROMFIETS) and p[FINE.index(BROMFIETS if name == MOTOR else MOTOR)] > 0.1:
            e.reasons.append("motor of brom-/snorfiets")
        elif name in ZWAAR_SOORTEN and (name != OPLEGGER or sum(p[FINE.index(c)] for c in ZWAAR_SOORTEN if c != name) > 0.15):
            # Gemeten: ongelede vrachtwagen, aanhangercombinatie en trekker met oplegger worden uit één uitsnede
            # nog te vaak verwisseld. De telling klopt, de soort moet iemand bevestigen.
            e.reasons.append("soort vrachtwagen onzeker")
        elif e.dark and name not in (PERSONENAUTO, BESTEL):
            # In het donker lijkt een schittering van koplampen soms op een zeldzame klasse (gezien: werkvoertuig).
            e.reasons.append("donker beeld, soort onzeker")
        e.doubt = bool(e.reasons)
    np.save(project.folder / "embeddings.npy", emb)
    (project.folder / "embeddings.txt").write_text("\n".join(e.crop for e in events), encoding="utf-8")


def koppel_aanhangers(project: Project, counter: Counter, classifier, sporen=None) -> list:
    """Een kleine aanhanger achter een personenauto of bestelauto telt niet apart.

    Het detectiemodel geeft zo'n aanhanger soms een eigen kader in de klasse 'auto'. Aan de kaders alleen is hij niet
    van een volgende auto te onderscheiden: de teller houdt zulke paren daarom apart (Counter.towed_maybe) en hier
    kijkt het soortenmodel naar de uitsnedes van het achterste kader. Ziet het daar een aanhanger en geen voertuig,
    dan vervalt die telling en krijgt het voorste voertuig de klasse met aanhanger. Bij twijfel blijven beide
    tellingen staan, met de reden "mogelijk dubbel geteld". Geeft de samengevoegde paren (voorste, achterste, score)."""
    if classifier is None or not hasattr(classifier, "aanhanger"):
        return []
    aanwezig = {id(e) for e in project.events}
    beoordeeld = []
    for lead, follow, apart in counter.towed_maybe:
        if id(lead) not in aanwezig or id(follow) not in aanwezig or lead.dark or follow.dark:
            continue
        crops = [c for c in (cv2.imread(str(project.folder / n)) for n in [follow.crop, *follow.crops_extra] if n)
                 if c is not None]
        if not crops:
            continue
        score = classifier.aanhanger(crops)
        beoordeeld.append((lead, follow, apart, score))
        if AANHANGER_LOG is not None:
            AANHANGER_LOG.append((lead, follow, apart, score))
    uit = []
    for lead, follow, apart, score in beoordeeld:
        if score < AANHANGER_ZEKER or id(lead) not in aanwezig or id(follow) not in aanwezig:
            continue
        # Kijkt de camera van ver langs de weg, dan sluiten ook de kaders van gewone auto's zo op elkaar aan en zegt
        # aansluiten niets (Counter.gap_visible). Dat meet de teller aan paren lichte kaders; de paren waarvan het
        # achterste een aanhanger blijkt zijn geen gewone auto's en tellen daarbij niet mee.
        pairs, tight = counter._gap_seen.get(lead.stream, (0, 0))
        zelf = sum(1 for l, _, _, sc in beoordeeld if l.stream == lead.stream and sc >= AANHANGER_ZEKER)
        if max(0, tight - zelf) * counter.COUPLED_RARE > max(0, pairs - zelf):
            continue
        aanwezig.discard(id(follow))
        lead.aanhanger = True
        lead.category_auto = lead.category = MET_AANHANGER.get(lead.category, lead.category)
        for e in (lead, follow):
            if PART_HINT in e.reasons:
                e.reasons.remove(PART_HINT)
                e.doubt = bool(e.reasons)
        if sporen is not None:
            sporen.koppel(follow.track_id, lead.track_id)
        uit.append((lead, follow, score))
    weg = {id(f) for _, f, _ in uit}
    project.events = [e for e in project.events if id(e) not in weg]
    return uit


AANHANGER_ZEKER = 0.5   # vanaf deze score van het soortenmodel is het achterste kader een aanhanger (Classifier.aanhanger)
AANHANGER_LOG = None    # meetgereedschap zet hier een lijst neer: elk beoordeeld paar (voorste, achterste, seconden, score)

DARK_LEVEL = 45     # mediaan van de helderheid (0-255); overdag ligt die boven de 90, 's nachts onder de 20
LIGHT_LEVEL = 55    # eenmaal donker blijft het blok donker tot de helderheid hierboven komt (schemering: niet klapperen)


# Op nachtbeeld mist het snelle model tegemoetkomende auto's waarvan alleen de koplampen zichtbaar zijn
# (handtelling nacht: YOLOX-S 96%, YOLOX-M 100%). Daarom wordt daar automatisch minstens YOLOX-M gebruikt.
NIGHT_MODEL = "yolox_m"
TOO_LIGHT_FOR_NIGHT = {"yolox_s"}
NIGHT_SHARE = 0.2       # vanaf dit aandeel donkere steekproefbeelden geldt de opname als nachtopname


def dark_share(video: str, samples: int = 12) -> float:
    """Aandeel van gelijkmatig over de video verspreide beelden dat donker (nacht) is."""
    cap = cv2.VideoCapture(video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    dark = seen = 0
    for k in range(samples):
        if total > samples:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int((k + 0.5) * total / samples))
        ok, frame = cap.read()
        if not ok:
            continue
        seen += 1
        dark += float(np.median(frame[::8, ::8])) < DARK_LEVEL
    cap.release()
    return dark / seen if seen else 0.0


HARD_MODEL = "yolox_m"   # lastig beeld overdag: dit model in plaats van het snelle
HARD_SAMPLES = 60        # zoveel beelden, verspreid over de opname, bekijken beide modellen vooraf
HARD_SEEN = 0.5          # een voertuig dat het zwaardere model minstens zo zeker ziet ...
HARD_FAST = 0.3          # ... en het snelle model niet eens zo zeker, mist het snelle model
HARD_MIN = 20            # pas vanaf zoveel voertuigen bij de tellijnen zegt de vergelijking iets
HARD_SHARE = 0.15        # mist het snelle model minstens dit deel, dan is het beeld lastig
HARD_REACH = 0.5         # 'bij de tellijn': het voetpunt ligt hooguit dit deel van de lijnlengte van de lijn af


def _near_line(box, lines) -> bool:
    cx, cy = (box[0] + box[2]) / 2, box[3]
    for l in lines:
        (x1, y1), (x2, y2) = l.p1, l.p2
        dx, dy = x2 - x1, y2 - y1
        length = float(np.hypot(dx, dy)) + 1e-9
        t = min(1.0, max(0.0, ((cx - x1) * dx + (cy - y1) * dy) / length ** 2))
        if np.hypot(cx - x1 - t * dx, cy - y1 - t * dy) <= HARD_REACH * max(length, 200.0):
            return True
    return False


def missed_by_fast(fast, heavy, lines) -> tuple[int, int]:
    """Twee detecties van hetzelfde beeld: (voertuigen bij de tellijnen die alleen het zware model ziet, alle
    voertuigen die het zware model daar ziet)."""
    keep = fast.scores >= HARD_FAST
    fb = fast.boxes[keep]
    miss = tot = 0
    for b, sc, c in zip(heavy.boxes, heavy.scores, heavy.classes):
        if sc < HARD_SEEN or int(c) not in COCO_VEHICLES or not _near_line(b, lines):
            continue
        tot += 1
        if len(fb):
            ix = np.clip(np.minimum(b[2], fb[:, 2]) - np.maximum(b[0], fb[:, 0]), 0, None)
            iy = np.clip(np.minimum(b[3], fb[:, 3]) - np.maximum(b[1], fb[:, 1]), 0, None)
            union = (b[2] - b[0]) * (b[3] - b[1]) + (fb[:, 2] - fb[:, 0]) * (fb[:, 3] - fb[:, 1]) - ix * iy
            if float((ix * iy / (union + 1e-9)).max()) >= 0.3:
                continue
        miss += 1
    return miss, tot


def hard_share(video: str, lines, fast: Detector, heavy: Detector, samples: int = HARD_SAMPLES,
               should_stop=None, on_step=None) -> tuple[int, int]:
    """Is dit lastig beeld voor het snelle model? Het model krijgt het hele beeld verkleind te zien; een voertuig
    achter een reling of vangrail, in overbelicht beeld of ver weg blijft dan te vaag (gemeten: 80% en 83% geteld
    waar het zwaardere model 98% haalt). Op gewoon beeld telt het snelle model juist beter (minder dubbel). Daarom
    kijken beide modellen vooraf naar een aantal beelden uit de opname: (gemist door het snelle model, gezien door
    het zware) bij de tellijnen, overdag."""
    cap = cv2.VideoCapture(video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    miss = tot = 0
    for k in range(samples if total > samples else 0):
        # Elke sprong leest een ander stuk van het bestand; op een netwerk- of cloudmap kan dat lang duren.
        if should_stop and should_stop():
            break
        if on_step:
            on_step(k, samples)
        cap.set(cv2.CAP_PROP_POS_FRAMES, int((k + 0.5) * total / samples))
        ok, frame = cap.read()
        if not ok or is_dark(frame):
            continue
        m, t = missed_by_fast(fast.detect(frame), heavy.detect(frame), lines)
        miss, tot = miss + m, tot + t
    cap.release()
    return miss, tot


def is_hard(miss: int, tot: int) -> bool:
    return tot >= HARD_MIN and miss >= HARD_SHARE * tot


def _moved(track) -> bool:
    """Heeft dit spoor zich verplaatst? Stilstaande dingen (borden, geparkeerde auto's) krijgen in het
    voorbeeldbeeld geen kader; ze worden ook niet geteld, omdat ze geen tellijn kruisen."""
    if not track.history:
        return False
    a, b = track.history[0][1], track.box
    h = max(1.0, float(b[3] - b[1]))
    return abs((a[0] + a[2]) / 2 - (b[0] + b[2]) / 2) + abs(a[3] - b[3]) > 0.4 * h


def video_signature(video: str) -> list | None:
    """Kenmerk van het videobestand (grootte en wijzigingstijd): verandert het bestand, dan verandert dit mee."""
    try:
        st = os.stat(video)
    except OSError:
        return None
    return [st.st_size, st.st_mtime_ns]


def night_model(model: str) -> str:
    """Het model voor donkere stukken: minstens YOLOX-M; een zwaarder gekozen model blijft staan."""
    return NIGHT_MODEL if model in TOO_LIGHT_FOR_NIGHT else model


def is_dark(frame, was_dark: bool = False) -> bool:
    """Is dit beeld donker (nacht)? In de schemering blijft de vorige uitkomst staan tot het duidelijk anders is."""
    return float(np.median(frame[::8, ::8])) < (LIGHT_LEVEL if was_dark else DARK_LEVEL)


def model_for(project: Project) -> str:
    """Het model voor de proefbeelden vooraf: bij (deels) nachtbeeld minstens YOLOX-M, anders de instelling.
    Tijdens het verwerken zelf wordt per tijdsblok gekozen (zie run): overdag de instelling, in het donker
    het nachtmodel, ook als maar een klein deel van de opname donker is."""
    model = project.settings.model
    if dark_share(project.video) >= NIGHT_SHARE:
        return night_model(model)
    return model


WAY_HINT = "rijrichting onzeker"


def hidden_events(project: Project, vlak, loose: dict, counter: Counter, fps: float) -> list[tuple[Event, int]]:
    """Tellingen voor voertuigen die precies op de tellijn achter een ander voertuig schuilgingen (zie telvlak.py),
    elk met het spoor van vóór de lijn (de telling zelf draagt het spoor van erna).
    `loose`: spoor -> (kwaliteit, uitsnede, extra uitsnedes, klasse, zekerheid, stemmen) van de ongetelde sporen."""
    found = vlak.find(project.events)
    if not found:
        return []
    cap = cv2.VideoCapture(project.video)
    events = []
    for n, p in enumerate(found, 1):
        line = project.lines[p.line]
        a, b = vlak.tracks[p.first], vlak.tracks[p.second]
        box = [round(float(v), 1) for v in b[p.f1]]       # het eerste beeld waarop het voertuig weer te zien is
        cap.set(cv2.CAP_PROP_POS_FRAMES, p.f1)
        ok, frame = cap.read()
        if not ok:
            continue
        name = f"snapshots/verborgen{n:06d}_{p.f1}.jpg"
        save_snapshot(frame, box, project.folder / name)
        parts = sorted((loose[i] for i in (p.first, p.second) if i in loose), key=lambda r: -r[0])
        _, crop, crops_extra, cls, conf, _ = parts[0] if parts else (0, "", [], COCO_CAR, 0.5, {})
        votes: dict = {}
        for r in parts:
            for k, v in r[5].items():
                votes[k] = round(votes.get(k, 0) + v, 2)
        ev = Event(
            id=0, track_id=p.second, frame=p.frame, time_s=p.frame / fps,
            stream=f"{line.name} ({'heen' if p.way > 0 else 'terug'})", category_auto=counter.class_map.get(cls, PERSONENAUTO),
            category=counter.class_map.get(cls, PERSONENAUTO), confidence=round(conf, 3), doubt=True,
            reasons=[telvlak.HIDDEN_HINT], box=[round(v, 1) for v in p.box], snapshot=name, crop=crop, crops_extra=crops_extra,
            frame_start=next(iter(a)), frame_end=next(reversed(b)), votes=votes, plek={line.name: round(p.place, 4)})
        if project.ijking is not None:
            history = [(f, t[f], 1.0, cls) for t in (a, b) for f in t]
            m = snelheid.meet(history, project.ijking, project.time_fps, ev.frame_start, ev.frame_end)
            if m is not None:
                ev.kmh, ev.kmh_marge = m.kmh, m.marge
        events.append((ev, p.first))
    cap.release()
    return events


def net_events(project: Project, net, fps: float) -> tuple[list[Event], list[Event]]:
    """Tellingen voor voertuigen die overdag over de tellijn bewogen zonder dat het model ze herkende (zie
    vangnet.py). Geeft (nieuwe tellingen, tellingen die vervallen omdat ze een stuk van zo'n voertuig waren)."""
    def vehicle(e):
        return bool(e.votes) and int(max(e.votes, key=e.votes.get)) in COCO_VEHICLES

    net.finish()
    widths = [net.vehicle_widths(i) for i in range(len(project.lines))]
    found, replaced = vangnet.unmatched(net.passages, project.events, project.lines, fps, vehicle, widths)
    if not found:
        return [], []
    cap = cv2.VideoCapture(project.video)
    events = []
    for n, p in enumerate(found, 1):
        line = project.lines[p.line]
        mid = (p.f0 + p.f1) // 2
        cap.set(cv2.CAP_PROP_POS_FRAMES, mid)
        ok, frame = cap.read()
        if not ok:
            continue
        box = vangnet.net_box(line, p, frame.shape)
        name = f"snapshots/net{n:06d}_{mid}.jpg"
        save_snapshot(frame, box, project.folder / name)
        crop = f"crops/net{n:06d}_0.jpg"
        cv2.imwrite(str(project.folder / crop), best_crop(frame, np.array(box)), [cv2.IMWRITE_JPEG_QUALITY, 92])
        reasons = [vangnet.NET_HINT] + ([WAY_HINT] if p.unsure else [])
        events.append(Event(
            id=0, track_id=-100000 - n, frame=mid, time_s=mid / fps,
            stream=f"{line.name} ({'terug' if p.way < 0 else 'heen'})", category_auto=LICHT, category=LICHT,
            confidence=0.5, doubt=True, reasons=reasons, box=[round(v, 1) for v in box], snapshot=name, crop=crop,
            frame_start=p.f0, frame_end=p.f1))
    cap.release()
    return events, replaced


def light_events(project: Project, light, fps: float) -> list[Event]:
    """Tellingen voor voertuigen waarvan in het donker alleen de lampen de tellijn passeerden (zie nachtlicht.py)."""
    counted = [e for e in project.events if e.counted]
    extra = nachtlicht.unmatched(light.finish(), counted, project.lines, fps)
    if not extra:
        return []
    cap = cv2.VideoCapture(project.video)
    events = []
    for n, p in enumerate(extra, 1):
        line = project.lines[p.line]
        way, unsure = nachtlicht.direction(cap, line, p)
        cap.set(cv2.CAP_PROP_POS_FRAMES, p.frame)
        ok, frame = cap.read()
        if not ok:
            continue
        box = nachtlicht.light_box(line, p, frame.shape)
        name = f"snapshots/licht{n:06d}_{p.frame}.jpg"
        save_snapshot(frame, box, project.folder / name)
        reasons = [nachtlicht.LIGHT_HINT] + ([WAY_HINT] if unsure else [])
        events.append(Event(
            id=0, track_id=-n, frame=p.frame, time_s=p.frame / fps,
            stream=f"{line.name} ({'heen' if way > 0 else 'terug'})", category_auto=LICHT, category=LICHT,
            confidence=0.5, doubt=True, reasons=reasons, box=[round(v, 1) for v in box], snapshot=name,
            frame_start=p.f0, frame_end=p.f1))
    cap.release()
    return events


def run(project: Project, on_progress=None, should_stop=None, detector: Detector | None = None,
        max_frames: int | None = None, classifier=None, detectors: dict | None = None):
    """Verwerkt de video van het project en vult project.events. Geeft de gemiddelde snelheid (fps) terug.

    Dag en nacht in één opname: elke 50 analyses wordt de helderheid gemeten. Daarmee wisselen per tijdsblok
    het detectiemodel (in het donker minstens YOLOX-M), het aantal analyses per seconde, de nachtregels van de
    teller en de lampenteller. `detectors` is een voorraad geladen modellen (naam -> Detector) die tussen
    video's gedeeld kan worden; met `detector` ligt het model vast en wordt er niet gewisseld."""
    readers: list = []
    try:
        return _run(project, on_progress, should_stop, detector, max_frames, classifier, detectors, readers)
    finally:
        for r in readers:       # ook na een fout of afbreken: leesdraad stoppen en de video loslaten
            r.release()


def _run(project: Project, on_progress=None, should_stop=None, detector: Detector | None = None,
        max_frames: int | None = None, classifier=None, detectors: dict | None = None, _readers: list | None = None):
    s = project.settings
    cap = cv2.VideoCapture(project.video)
    if not cap.isOpened():
        raise RuntimeError(f"Kan de video niet openen: {project.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_frames:
        total = min(total, max_frames)
    stride = s.frame_stride or auto_stride(fps)
    project.fps = fps
    # Tijd: hoeveel beelden per echte seconde volgens de klok in beeld. Wijkt dat meer dan 0,5% af van het
    # bestand, dan rekenen tijdstippen en snelheden met de klok.
    stopped = should_stop or (lambda: False)

    def step(phase):
        # De voorbereiding (klok lezen, proef met beide modellen) duurt seconden tot minuten: voortgang melden.
        return (lambda a, b: on_progress(Progress(a, b, 0.0, 0, phase=phase))) if on_progress else None

    # De uitkomst van de voorbereiding hangt alleen af van het bestand en de instellingen; bij opnieuw verwerken
    # van dezelfde video wordt hij hergebruikt. Pas na een hele voorbereiding komt hij in het project.
    sig = video_signature(project.video)
    memo = dict(project.voorwerk) if sig and project.voorwerk.get("bestand") == sig else {"bestand": sig}
    if "klok" not in memo:
        klok = snelheid.klok_fps(project.video, should_stop=stopped, on_step=step("klok"))
        if stopped():
            cap.release()
            return 0.0              # afgebroken tijdens de voorbereiding: het project blijft zoals het was
        memo["klok"] = list(klok)
    clock, why = memo["klok"]
    project.tijd_fps = clock if clock and abs(clock / fps - 1) > 0.005 else None
    project.tijd_uitleg = why if clock else f"bestand: {fps:g} beelden per seconde ({why})"
    tfps = project.time_fps

    fixed = detector
    detectors = {} if detectors is None else detectors
    model = s.model

    def detector_for(name: str) -> Detector:
        if name not in detectors:
            # Kruispunt: ook heel zwakke kaders, om vaste kaders (middeneiland) te leren; het volgen gebruikt ze niet.
            detectors[name] = Detector(name, conf=min(s.confidence, 0.05 if s.junction else 0.1))
        return detectors[name]

    day_model = s.model
    if fixed is None and s.model in TOO_LIGHT_FOR_NIGHT and s.model != HARD_MODEL and project.lines:
        # Het snelle model mist in lastig beeld te veel; of dit zulk beeld is, meten beide modellen vooraf.
        key = [s.model, HARD_MODEL, HARD_SAMPLES, HARD_SEEN, HARD_FAST, HARD_REACH, min(s.confidence, 0.05 if s.junction else 0.1),
               [[float(v) for v in (*l.p1, *l.p2)] for l in project.lines]]
        if memo.get("lastig_bij") != key:
            lastig = hard_share(project.video, project.lines, detector_for(s.model), detector_for(HARD_MODEL),
                                should_stop=stopped, on_step=step("proef"))
            if stopped():
                cap.release()
                return 0.0
            memo["lastig"] = list(lastig)
            memo["lastig_bij"] = key
        project.lastig = tuple(memo["lastig"])
        if is_hard(*project.lastig):
            day_model = HARD_MODEL
    project.voorwerk = memo
    blocks: list[tuple[int, bool, str]] = []     # (eerste beeld, donker?, model) van elk tijdsblok
    tracker = Tracker(high_thr=max(s.confidence, 0.3), max_missed=max(8, int(1.5 * fps / stride)))
    counter = Counter(project.lines, s.doubt_threshold, s.junction)
    snap_dir = project.folder / "snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)
    crop_dir = project.folder / "crops"
    crop_dir.mkdir(parents=True, exist_ok=True)
    for old in list(snap_dir.glob("*.jpg")) + list(crop_dir.glob("*.jpg")):
        old.unlink()
    (project.folder / SPOREN).unlink(missing_ok=True)
    sporen = Sporen()                 # waar elk voertuig was, voor de controlevideo
    best: dict[int, dict] = {}        # track_id -> {seconde: (kwaliteit, frame, uitsnede)}, scherpste per seconde
    project.events = []
    pending: dict[tuple, str] = {}    # (track_id, frame van kruisen) -> snapshotbestand
    bucket = max(1, int(round(fps)))

    turns = counter.turns is not None       # kruispunt: tellingen komen pas als de hele rit bekend is
    vlak = telvlak.Telvlak(project.lines, fps)    # voertuigen die op de tellijn achter een ander schuilgaan
    loose: dict[int, tuple] = {}            # ongetelde sporen bij de lijn, met hun uitsnede
    kept: dict[int, tuple] = {}             # kruispunt: spoor -> (kwaliteit, beeld, bestand) van de scherpste uitsnede

    def attach(ev, n, crops):
        # De scherpste uitsnede uit het deel van het spoor dat bij deze passage hoort.
        own = sorted((c for c in crops if ev.frame_start <= c[1] <= ev.frame_end), key=lambda c: -c[0])
        if own:
            ev.crop = f"crops/t{ev.track_id:06d}_{n}.jpg"
            cv2.imwrite(str(project.folder / ev.crop), own[0][2], [cv2.IMWRITE_JPEG_QUALITY, 92])
            ev.crops_extra = save_extra(project.folder, ev.crop, own)
        project.events.append(ev)

    def close(track):
        crops = best.pop(track.id, {})
        sporen.add(track)
        if turns:
            # Het spoor wacht bij de teller; bewaar alleen de scherpste uitsnede, op schijf.
            counter.finish(track, fps)
            if crops and track.hits >= 3:
                own = sorted(crops.values(), key=lambda c: -c[0])
                q, f, img = own[0]
                name = f"crops/t{track.id:06d}_0.jpg"
                cv2.imwrite(str(project.folder / name), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                kept[track.id] = (q, f, name, save_extra(project.folder, name, own))
            return
        finished_events = counter.finish(track, fps)
        if not counter.dark:
            # Ongetelde stukken spoor bij de lijn kunnen samen één verborgen voertuig zijn; getelde sporen dekken af.
            vlak.add(track)
            if crops and not finished_events and track.hits >= telvlak.MIN_HITS and vlak.near(track):
                own = sorted(crops.values(), key=lambda c: -c[0])
                name = f"crops/v{track.id:06d}_0.jpg"
                cv2.imwrite(str(project.folder / name), own[0][2], [cv2.IMWRITE_JPEG_QUALITY, 92])
                cls, conf, _, _, votes = counter._classify(track)
                loose[track.id] = (own[0][0], name, save_extra(project.folder, name, own), cls, conf, votes)
        for n, ev in enumerate(finished_events):
            ev.snapshot = pending.pop((track.id, ev.frame), "")
            if project.ijking is not None:
                m = snelheid.meet(track.history, project.ijking, tfps, ev.frame_start, ev.frame_end)
                if m is not None:
                    ev.kmh, ev.kmh_marge = m.kmh, m.marge
            attach(ev, n, list(crops.values()))
        for key in [k for k in pending if k[0] == track.id]:
            pending.pop(key)

    def settle(frame_idx, final=False):
        """Kruispunt: haalt de tellingen op van ritten die af zijn en hangt er snapshot en uitsnede aan."""
        for ev in counter.settle(frame_idx, fps, tracker.tracks, final):
            ids = counter.event_tracks.get(ev.id, [ev.track_id])
            for i in ids:
                sporen.koppel(i, ev.track_id)
            snaps = [(abs(k[1] - ev.frame), pending[k]) for k in pending if k[0] in ids]
            ev.snapshot = min(snaps)[1] if snaps else ""
            own = [kept[i] for i in ids if i in kept]
            if own:
                _, _, ev.crop, ev.crops_extra = max(own, key=lambda c: c[0])
            project.events.append(ev)
        if final:
            used = {e.snapshot for e in project.events} | {e.crop for e in project.events}
            used |= {x for e in project.events for x in e.crops_extra}
            for f in list(snap_dir.glob("*.jpg")) + list(crop_dir.glob("*.jpg")):
                if f"{f.parent.name}/{f.name}" not in used:
                    f.unlink()

    light = None                      # lichtteller voor nachtbeeld, wordt aangemaakt zodra het donker is
    net = None                        # vangnet voor daglicht (beweging over de tellijn die het model niet herkende)
    cap = FrameReader(cap, prepare=prepare)
    ahead = Analyser(cap, total, stride, fps, s, project.lines, fixed, detector_for, day_model)
    if _readers is not None:
        _readers += [ahead, cap]      # eerst de rekendraad stoppen, dan de leesdraad
    t0 = time.time()
    idx = 0
    afgebroken = False
    while True:
        if should_stop and should_stop():
            afgebroken = True
            break
        item = ahead.get()
        if item[0] == "fout":
            raise item[1]
        if item[0] == "einde":
            idx = item[1]
            break
        if item[0] == "donker":
            if light is not None:
                light.observe(item[1], item[2])
            idx = item[1] + 1
            continue
        _, idx, frame, det, dark, model, stride, checked = item
        if checked:
            counter.dark = dark
            if not blocks or blocks[-1][1:] != (counter.dark, model):
                blocks.append((idx, counter.dark, model))
            if not s.frame_stride:
                tracker.max_missed = max(8, int(1.5 * fps / stride))
        if counter.dark and not s.junction:
            if light is None:
                light = nachtlicht.LightCounter(project.lines, fps, frame.shape)
            light.observe(idx, frame)
        tracks, finished = tracker.update(idx, det.boxes, det.scores, det.classes)
        if not counter.dark and not s.junction:
            if net is None:
                net = vangnet.MotionNet(project.lines, fps, frame.shape)
            net.observe(idx, frame, [(t.id, t.box) for t in tracks if t.missed == 0 and t.hits >= 3])
        counter.see(idx, fps, det.boxes, det.scores)
        fh, fw = frame.shape[:2]
        for t in tracks:
            if t.missed == 0 and t.history[-1][0] == idx:
                # Onthoud de scherpste (grootste, zekerste, volledig in beeld) uitsnede van dit voertuig.
                _, b, sc, _ = t.history[-1]
                inside = b[0] > 4 and b[1] > 4 and b[2] < fw - 4 and b[3] < fh - 4
                q = (b[2] - b[0]) * (b[3] - b[1]) * sc * (1.0 if inside else 0.3)
                per_second = best.setdefault(t.id, {})
                sec = idx // bucket
                if sec not in per_second or q > per_second[sec][0] * 1.15:
                    per_second[sec] = (q, idx, best_crop(frame, b))
                    if len(per_second) > 12:      # lang stilstaand voertuig: bewaar alleen de scherpste
                        for old in sorted(per_second, key=lambda k: per_second[k][0])[:-12]:
                            del per_second[old]
            for (cross_frame, _, _, box, _, _) in counter.observe(t, idx):
                name = f"snapshots/t{t.id:06d}_{cross_frame}.jpg"
                save_snapshot(frame, box, project.folder / name)
                pending[(t.id, cross_frame)] = name
        for t in finished:
            close(t)
        if turns and (idx // stride) % 150 == 149:
            settle(idx)
        if on_progress and (idx // stride) % 10 == 0:
            preview = None
            if (idx // stride) % 30 == 0:
                preview = frame.copy()
                for t in tracks:
                    if t.missed == 0 and t.confirmed and _moved(t):
                        x1, y1, x2, y2 = t.box.astype(int)
                        cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 220, 255), 2)
                for i, l in enumerate(project.lines):
                    p1, p2 = (int(l.p1[0]), int(l.p1[1])), (int(l.p2[0]), int(l.p2[1]))
                    cv2.line(preview, p1, p2, LINE_BGR[i % len(LINE_BGR)], max(3, frame.shape[1] // 400), cv2.LINE_AA)
                # De stand per stroom in beeld, zodat je tijdens het verwerken kunt meekijken en meetellen.
                stand: dict = {}
                for e in project.events:
                    if e.counted:
                        stand[e.stream] = stand.get(e.stream, 0) + 1
                kv = preview.shape[1] / 1280
                if kv > 1.3:               # op groot beeld is de tekst anders niet te lezen
                    klein = cv2.resize(preview, None, fx=1 / kv, fy=1 / kv, interpolation=cv2.INTER_AREA)
                    preview = klein
                controlevideo.teken_teller(preview, dict(sorted(stand.items())), sum(stand.values()))
            on_progress(Progress(idx, total, idx / max(1e-6, time.time() - t0), sum(e.counted for e in project.events),
                                 preview, model="" if fixed else model, dark=counter.dark))
        idx += 1
    ahead.release()
    cap.release()
    for t in tracker.flush():
        close(t)
    if turns:
        settle(idx, final=True)
    project.events = [e for e in project.events if e.id not in counter.dropped]
    for kept_ev, gone_ev in counter.merges + counter.occupants:
        sporen.koppel(gone_ev.track_id, kept_ev.track_id)
    project.aanhangers = koppel_aanhangers(project, counter, classifier, sporen)
    if not turns:
        hidden = hidden_events(project, vlak, loose, counter, fps)
        project.events += [ev for ev, _ in hidden]
        for ev, first in hidden:
            sporen.koppel(first, ev.track_id)
        used = {x for e in project.events for x in [e.crop, *e.crops_extra]}
        for _, crop, extra, *_ in loose.values():
            for f in (crop, *extra):
                if f not in used:
                    (project.folder / f).unlink(missing_ok=True)
    if light is not None:
        project.events += light_events(project, light, fps)
    if net is not None:
        extra, replaced = net_events(project, net, fps)
        gone = {id(e) for e in replaced}
        project.events = [e for e in project.events if id(e) not in gone] + extra
        for e in replaced:                # een stuk van een voertuig dat nu in zijn geheel telt
            if extra:
                sporen.koppel(e.track_id, min(extra, key=lambda x: abs(x.frame - e.frame)).track_id)
    project.events.sort(key=lambda e: e.frame)
    starts = [b[0] for b in blocks]
    for i, e in enumerate(project.events, 1):
        e.id = i
        if blocks:
            # Dag of nacht en het model van het tijdsblok waarin het voertuig de lijn kruiste.
            _, e.dark, e.model = blocks[max(0, bisect.bisect_right(starts, e.frame) - 1)]
            if fixed:
                e.model = ""
        if project.tijd_fps:
            e.time_s = e.frame / project.tijd_fps
    if classifier is not None:
        categorize(project, classifier, on_progress)
    sporen.tot = idx
    try:
        sporen.save(project.folder)
    except OSError:
        pass                          # alleen voor de controlevideo; de telling mag er niet op stuklopen
    telkeuze.toepassen(project)       # pas hier: strook, route en klasse staan nu vast
    project.processed = True
    # Onderweg gestopt: wat geteld is blijft na te kijken, maar de video geldt niet als af. Hij staat in de lijst
    # als gestopt en gaat bij "Verwerk alle" opnieuw mee.
    project.gestopt = afgebroken
    if afgebroken:
        project.proef_s = max(1.0, idx / max(fps, 1e-6))
    project.save()
    speed = idx / max(1e-6, time.time() - t0)
    if on_progress:
        on_progress(Progress(idx, total, speed, sum(e.counted for e in project.events)))
    return speed
