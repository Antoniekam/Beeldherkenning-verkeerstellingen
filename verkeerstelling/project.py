"""Opslag van een telling: instellingen, tellijnen en alle getelde passages in één map."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from . import klok, telkeuze
from .categories import modern
from .counting import CountLine, Event
from .snelheid import Ijking


def parse_start_from_filename(name: str, year: int | None = None) -> datetime | None:
    """Haalt datum en tijd uit bestandsnamen als '27-1109175557-148' of '0201083038_hb' (MMDDuummss)."""
    m = re.search(r"(?<!\d)(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})(?!\d)", Path(name).stem)
    if not m:
        return None
    mo, d, h, mi, s = map(int, m.groups())
    now = datetime.now()
    try:
        dt = datetime(year or now.year, mo, d, h, mi, s)
    except ValueError:
        return None
    if year is None and dt > now:          # het jaar staat niet in de naam: een datum in de toekomst is vorig jaar
        try:
            dt = dt.replace(year=dt.year - 1)
        except ValueError:                 # 29 februari
            pass
    return dt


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


@dataclass
class Project:
    video: str
    lines: list[CountLine] = field(default_factory=list)
    settings: Settings = field(default_factory=Settings)
    start: str = ""                # ISO-tijdstip van het begin van de opname
    start_bron: str = ""           # waar de begintijd vandaan komt: "klok" (gelezen in beeld), "bestandsnaam" of ""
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
    proef_s: float = 0.0           # > 0: alleen de eerste zoveel seconden zijn verwerkt (proefrun)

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
        }
        tmp = self.file.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(self.file)

    @classmethod
    def for_video(cls, video: str) -> "Project":
        """Opent de bestaande telling bij een video, of begint een nieuwe."""
        p = cls(video=str(video))
        if p.file.exists():
            d = json.loads(p.file.read_text(encoding="utf-8"))
            p.start, p.fps, p.processed = d.get("start", ""), d.get("fps", 25.0), d.get("processed", False)
            p.start_bron = d.get("start_bron", "")
            p.settings = Settings(**d.get("settings", {}))
            p.lines = [CountLine(l["name"], tuple(l["p1"]), tuple(l["p2"])) for l in d.get("lines", [])]
            p.events = [Event(**e) for e in d.get("events", [])]
            p.telkeuze = telkeuze.Telkeuze.from_dict(d.get("telkeuze"))
            p.ijking = Ijking.from_dict(d["ijking"]) if d.get("ijking") else None
            p.tijd_fps, p.tijd_uitleg = d.get("tijd_fps"), d.get("tijd_uitleg", "")
            p.lastig = tuple(d["lastig"]) if d.get("lastig") else None
            p.voorwerk = d.get("voorwerk") or {}
            p.locatie, p.camera, p.proef_s = d.get("locatie", ""), d.get("camera", ""), d.get("proef_s", 0.0)
            for e in p.events:
                # Telling uit versie 1.x: de oude categorienaam omzetten naar de huidige klasse.
                e.category, e.category_auto = modern(e.category), modern(e.category_auto)
        else:
            # Eerst de klok in beeld lezen (met jaartal); lukt dat niet, dan de bestandsnaam (jaar geschat).
            dt = klok.begintijd(video) if Path(video).exists() else None
            p.start_bron = "klok" if dt else ""
            if dt is None:
                dt = parse_start_from_filename(video)
                p.start_bron = "bestandsnaam" if dt else ""
            p.start = dt.isoformat() if dt else ""
        return p
