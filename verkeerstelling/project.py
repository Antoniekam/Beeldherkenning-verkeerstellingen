"""Opslag van een telling: instellingen, tellijnen en alle getelde passages in één map."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from . import klok, telkeuze
from .categories import modern
from .counting import CountLine, Event
from .snelheid import Ijking


_VOL = re.compile(r"(?<!\d)(20\d{2})[-_.]?(\d{2})[-_.]?(\d{2})[-_ T.]?(\d{2})[-_.:h]?(\d{2})(?:[-_.:m]?(\d{2}))?(?!\d)")
_KORT = re.compile(r"(?<!\d)(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})(?!\d)")


def start_from_filename(name: str, year: int | None = None) -> tuple[datetime | None, bool]:
    """Datum en tijd uit de bestandsnaam. Geeft (tijdstip, staat het jaar in de naam?) terug.

    Met jaar: 'RecM0A_20261125_120002_120501_...' (ReoLink), '2026-11-25 12-00-02', '20261125_1200'.
    Zonder jaar: '27-1109175557-148' of '0201083038_hb' (MMDDuummss); het jaar is dan geschat."""
    stem = Path(name).stem
    for m in _VOL.finditer(stem):
        y, mo, d, h, mi = map(int, m.groups()[:5])
        try:
            return datetime(y, mo, d, h, mi, int(m.group(6) or 0)), True
        except ValueError:
            continue
    m = _KORT.search(stem)
    if not m:
        return None, False
    mo, d, h, mi, s = map(int, m.groups())
    now = datetime.now()
    try:
        dt = datetime(year or now.year, mo, d, h, mi, s)
    except ValueError:
        return None, False
    if year is None and dt > now:          # het jaar staat niet in de naam: een datum in de toekomst is vorig jaar
        try:
            dt = dt.replace(year=dt.year - 1)
        except ValueError:                 # 29 februari
            pass
    return dt, False


def parse_start_from_filename(name: str, year: int | None = None) -> datetime | None:
    return start_from_filename(name, year)[0]


def find_start(video: str) -> tuple[datetime | None, str]:
    """Begintijd van een opname en waar die vandaan komt. Eerst de bestandsnaam: die geeft het begin van de
    opname zelf en is er ook als de klok in beeld niet te lezen is. Staat het jaar niet in de naam, dan komt
    dat uit de klok in beeld als die dezelfde dag aangeeft. Zonder datum in de naam geldt de klok in beeld."""
    dt, with_year = start_from_filename(video)
    if dt is not None and with_year:
        return dt, "bestandsnaam+jaar"
    clock = klok.begintijd(video) if Path(video).exists() else None
    if dt is None:
        return clock, "klok" if clock else ""
    if clock is not None and (clock.month, clock.day) == (dt.month, dt.day):
        try:
            return dt.replace(year=clock.year), "bestandsnaam+jaar"
        except ValueError:
            pass
    return dt, "bestandsnaam"


def camera_uit_naam(name: str) -> str:
    """Cameranummer uit een bestandsnaam als '27-1109175557-148' (camera 27); anders leeg."""
    m = re.match(r"^(\d{1,4})-\d{6,}", Path(name).stem)
    return m.group(1) if m else ""


@dataclass
class Settings:
    model: str = "yolox_s"
    confidence: float = 0.25
    doubt_threshold: float = 0.7
    frame_stride: int = 0          # 0 = automatisch (overdag elk beeld, nacht ca. 10 analyses/s)
    interval_min: int = 15
    junction: bool = False         # kruispunt: stroom = van lijn naar lijn
    motorway: bool = False         # autosnelweg: er rijden geen fietsers, brommers of voetgangers
    line_zoom: bool = False        # overdag ook een venster rond elke tellijn bekijken; helpt het snelle model in lastig
                                   # beeld (gemeten 80% -> 96%), maar het zwaardere model doet het beter (98%) en sneller
    controlevideo: bool = False    # na het verwerken meteen een controlevideo naast de video zetten


@dataclass
class Project:
    video: str
    lines: list[CountLine] = field(default_factory=list)
    settings: Settings = field(default_factory=Settings)
    start: str = ""                # ISO-tijdstip van het begin van de opname
    start_bron: str = ""           # bron van de begintijd: "bestandsnaam+jaar", "bestandsnaam" (jaar geschat), "klok", "hand" of ""
    fps: float = 25.0
    events: list[Event] = field(default_factory=list)
    processed: bool = False
    telkeuze: telkeuze.Telkeuze = field(default_factory=telkeuze.Telkeuze)   # wat telt mee (strook, route, soort, vlak)
    ijking: Ijking | None = None   # snelheidsijking op wegmarkering; None = geen snelheid meten
    tijd_fps: float | None = None  # echte beelden per seconde volgens de cameraklok (None = niet gemeten)
    tijd_uitleg: str = ""
    lastig: tuple | None = None    # vooraf gemeten: (voertuigen die het snelle model mist, die het zwaardere model ziet)
    voorwerk: dict = field(default_factory=dict)   # onthouden uitkomsten van de voorbereiding (zie pipeline.run)
    locatie: str = ""              # naam van het kruispunt of wegvak; komt als kolom in de export
    camera: str = ""               # naam of nummer van de camera op die locatie
    proef_s: float = 0.0           # > 0: alleen de eerste zoveel seconden zijn verwerkt (proefrun, of gestopt)
    gestopt: bool = False          # het verwerken is onderweg afgebroken; de video moet nog helemaal
    # Alleen in het geheugen: dit project komt uit de lijst van een projectbestand en de telling bij de video is
    # nog niet gelezen (zie projecten.uit_regel). `stand` is dan (geteld, nog te controleren) zoals de lijst het onthield.
    lui: bool = field(default=False, compare=False)
    stand: tuple = field(default=(0, 0), compare=False)

    @property
    def time_fps(self) -> float:
        """Beelden per echte seconde: de cameraklok als die gemeten is, anders wat het bestand opgeeft."""
        return self.tijd_fps or self.fps

    @property
    def folder(self) -> Path:
        v = Path(self.video)
        return v.parent / f"{v.stem}_telling"

    @property
    def file(self) -> Path:
        return self.folder / "telling.json"

    def aantallen(self) -> tuple[int, int]:
        """(geteld, nog te controleren). Van een nog niet gelezen telling: wat de lijst ervan onthield."""
        if self.lui:
            return self.stand
        return sum(1 for e in self.events if e.counted), sum(1 for e in self.events if e.open_twijfel)

    def laad(self) -> None:
        """Leest de telling bij de video alsnog, als dit project alleen uit de lijst bekend was. Staat er geen
        telling bij de video, dan blijft wat de lijst wist."""
        if not self.lui:
            return
        if self.file.exists():
            try:
                vers = Project.for_video(self.video)
            except (OSError, ValueError, TypeError, KeyError):
                vers = None                # beschadigd tellingbestand: de video blijft in de lijst, opnieuw in te stellen
            if vers is not None:
                vers.camera, vers.locatie = vers.camera or self.camera, vers.locatie or self.locatie
                self.__dict__.update(vers.__dict__)
                return
            self.processed = self.gestopt = False
        elif self.processed:
            self.processed = self.gestopt = False      # de telling is weggehaald of de map is verplaatst
        self.lui = False

    def start_dt(self) -> datetime | None:
        return datetime.fromisoformat(self.start) if self.start else None

    def clock(self, ev: Event) -> str:
        s = self.start_dt()
        if s:
            return (s + timedelta(seconds=ev.time_s)).strftime("%d-%m-%Y %H:%M:%S")
        return str(timedelta(seconds=int(ev.time_s)))

    def save(self):
        self.folder.mkdir(parents=True, exist_ok=True)
        data = {
            "video": self.video, "start": self.start, "start_bron": self.start_bron, "fps": self.fps, "processed": self.processed,
            "settings": self.settings.__dict__,
            "lines": [{"name": l.name, "p1": list(l.p1), "p2": list(l.p2)} for l in self.lines],
            "events": [e.to_dict() for e in self.events],
            "telkeuze": self.telkeuze.to_dict(),
            "ijking": self.ijking.to_dict() if self.ijking else None,
            "tijd_fps": self.tijd_fps, "tijd_uitleg": self.tijd_uitleg, "lastig": list(self.lastig) if self.lastig else None,
            "voorwerk": self.voorwerk, "locatie": self.locatie, "camera": self.camera, "proef_s": self.proef_s,
            "gestopt": self.gestopt,
        }
        text = json.dumps(data, ensure_ascii=False, indent=1)
        tmp = self.file.with_suffix(".tmp")
        # Op een cloud- of netwerkmap (Google Drive) houdt het synchronisatieprogramma het bestand soms even
        # vast en mislukt het vervangen. Een paar keer opnieuw proberen, daarna rechtstreeks schrijven.
        for poging in range(4):
            try:
                tmp.write_text(text, encoding="utf-8")
                tmp.replace(self.file)
                return
            except OSError:
                time.sleep(0.15 * (poging + 1))
        self.file.write_text(text, encoding="utf-8")

    @classmethod
    def for_video(cls, video: str) -> "Project":
        """Opent de bestaande telling bij een video, of begint een nieuwe."""
        p = cls(video=str(video))
        if p.file.exists():
            d = json.loads(p.file.read_text(encoding="utf-8"))
            p.start, p.fps, p.processed = d.get("start", ""), d.get("fps", 25.0), d.get("processed", False)
            p.start_bron = d.get("start_bron", "")
            if p.start_bron in ("", "klok"):
                # Telling uit een eerdere versie (klok ging voor, of niets gevonden): de bestandsnaam gaat nu voor.
                # Een met de hand ingevulde begintijd blijft staan.
                dt, with_year = start_from_filename(video)
                if dt is not None and (with_year or not p.start):
                    p.start, p.start_bron = dt.isoformat(), "bestandsnaam+jaar" if with_year else "bestandsnaam"
                elif dt is not None and p.start:
                    try:
                        p.start = dt.replace(year=datetime.fromisoformat(p.start).year).isoformat()
                        p.start_bron = "bestandsnaam+jaar"
                    except ValueError:
                        pass
            p.settings = Settings(**d.get("settings", {}))
            p.lines = [CountLine(l["name"], tuple(l["p1"]), tuple(l["p2"])) for l in d.get("lines", [])]
            p.events = [Event(**e) for e in d.get("events", [])]
            p.telkeuze = telkeuze.Telkeuze.from_dict(d.get("telkeuze"))
            p.ijking = Ijking.from_dict(d["ijking"]) if d.get("ijking") else None
            p.tijd_fps, p.tijd_uitleg = d.get("tijd_fps"), d.get("tijd_uitleg", "")
            p.lastig = tuple(d["lastig"]) if d.get("lastig") else None
            p.voorwerk = d.get("voorwerk") or {}
            p.locatie, p.camera, p.proef_s = d.get("locatie", ""), d.get("camera", ""), d.get("proef_s", 0.0)
            p.gestopt = d.get("gestopt", False)
            for e in p.events:
                # Telling uit versie 1.x: de oude categorienaam omzetten naar de huidige klasse.
                e.category, e.category_auto = modern(e.category), modern(e.category_auto)
        else:
            dt, p.start_bron = find_start(video)
            p.start = dt.isoformat() if dt else ""
        return p
