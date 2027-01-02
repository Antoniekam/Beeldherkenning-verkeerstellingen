"""Projecten: elk project heeft een eigen rij video's.

Een project is één bestand op de eigen schijf (%LOCALAPPDATA%\\Verkeerstelling\\projecten). Daarin staat per video
alles wat de lijst nodig heeft om te tonen: begintijd, camera, tellijnen en de stand van de telling. Het
programma hoeft bij het starten dus geen enkel bestand bij de video's zelf te lezen; die staan vaak op een
netwerk- of Drive-map, en honderden tellingen daar ophalen hield het starten minuten op."""
from __future__ import annotations

import json
import uuid
from pathlib import Path

from .counting import CountLine
from .detector import models_dir
from .project import Project

STANDAARD = "Mijn video's"


def map_() -> Path:
    m = models_dir().parent / "projecten"
    m.mkdir(parents=True, exist_ok=True)
    return m


def _lees(pad: Path):
    try:
        return json.loads(pad.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _schrijf(pad: Path, data) -> None:
    tmp = pad.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        tmp.replace(pad)
    except OSError:
        pass                               # de lijst is een gemak; de tellingen zelf staan bij de video's


def _index() -> dict:
    data = _lees(map_() / "index.json")
    if not isinstance(data, dict) or not isinstance(data.get("projecten"), list):
        data = {"actief": "", "projecten": []}
    return data


def _bewaar_index(data: dict) -> None:
    _schrijf(map_() / "index.json", data)


def overzicht() -> list[dict]:
    """Alle projecten: [{"id", "naam", "aantal"}], in de volgorde waarin ze zijn gemaakt. Is er nog geen project,
    dan wordt de videolijst van versie 1.9.5 en ouder het eerste project."""
    data = _index()
    if not data["projecten"]:
        oud = _lees(models_dir().parent / "videolijst.json")
        if isinstance(oud, list):          # lijst van versie 1.9.2 en ouder: alleen de paden
            oud = {"videos": [{"pad": q} for q in oud if isinstance(q, str)]}
        id_ = nieuw(STANDAARD)
        if isinstance(oud, dict) and oud.get("videos"):
            bewaar(id_, oud.get("videos", []), oud.get("volgt") or {})
        data = _index()
    return data["projecten"]


def actief() -> str:
    """Het project dat het laatst open stond."""
    alle = overzicht()
    gekozen = _index().get("actief")
    return gekozen if any(p["id"] == gekozen for p in alle) else alle[0]["id"]


def zet_actief(id_: str) -> None:
    data = _index()
    data["actief"] = id_
    _bewaar_index(data)


def naam(id_: str) -> str:
    return next((p["naam"] for p in _index()["projecten"] if p["id"] == id_), "")


def vrije_naam(wens: str, behalve: str = "") -> str:
    """De gevraagde naam, of dezelfde met een volgnummer als een ander project al zo heet."""
    wens = wens.strip() or "Nieuw project"
    bezet = {p["naam"].casefold() for p in _index()["projecten"] if p["id"] != behalve}
    kandidaat, n = wens, 2
    while kandidaat.casefold() in bezet:
        kandidaat, n = f"{wens} {n}", n + 1
    return kandidaat


def nieuw(naam_: str) -> str:
    id_ = uuid.uuid4().hex[:10]
    naam_ = vrije_naam(naam_)
    data = _index()
    data["projecten"].append({"id": id_, "naam": naam_, "aantal": 0})
    data["actief"] = data["actief"] or id_
    _bewaar_index(data)
    _schrijf(map_() / f"{id_}.json", {"videos": [], "volgt": {}})
    return id_


def hernoem(id_: str, naam_: str) -> None:
    if not naam_.strip():
        return
    naam_ = vrije_naam(naam_, behalve=id_)
    data = _index()
    for p in data["projecten"]:
        if p["id"] == id_:
            p["naam"] = naam_
    _bewaar_index(data)


def verwijder(id_: str) -> None:
    """Haalt het project weg. De video's en de tellingen bij de video's blijven staan."""
    data = _index()
    data["projecten"] = [p for p in data["projecten"] if p["id"] != id_]
    if data.get("actief") == id_:
        data["actief"] = data["projecten"][0]["id"] if data["projecten"] else ""
    _bewaar_index(data)
    try:
        (map_() / f"{id_}.json").unlink()
    except OSError:
        pass


def lees(id_: str) -> tuple[list[dict], dict]:
    """De video's van een project (zoals bewaard) en wie de lijnen van wie volgt."""
    data = _lees(map_() / f"{id_}.json")
    if not isinstance(data, dict):
        return [], {}
    return [e for e in data.get("videos", []) if isinstance(e, dict) and e.get("pad")], data.get("volgt") or {}


def bewaar(id_: str, videos: list[dict], volgt: dict) -> None:
    _schrijf(map_() / f"{id_}.json", {"videos": videos, "volgt": volgt})
    data = _index()
    for p in data["projecten"]:
        if p["id"] == id_ and p.get("aantal") != len(videos):
            p["aantal"] = len(videos)
            _bewaar_index(data)


def voeg_toe(id_: str, videos: list[dict], volgt: dict) -> int:
    """Zet video's achteraan in een ander project (verplaatsen). Geeft terug hoeveel er nieuw waren."""
    al, al_volgt = lees(id_)
    bekend = {e["pad"] for e in al}
    erbij = [e for e in videos if e["pad"] not in bekend]
    paden = bekend | {e["pad"] for e in erbij}
    al_volgt.update({k: v for k, v in volgt.items() if k in paden and v in paden and k not in al_volgt})
    bewaar(id_, al + erbij, al_volgt)
    return len(erbij)


# ---------------------------------------------------------------- Eén video in de lijst
def regel(p: Project, onbekend: bool = False, zonder_start: bool = False) -> dict:
    """Wat de lijst van een video onthoudt. `onbekend`: de telling bij de video is nog nooit gelezen, dus de stand
    blijft weg. `zonder_start`: de begintijd is nog niet opgezocht."""
    e = {"pad": p.video, "fps": p.fps, "camera": p.camera, "locatie": p.locatie}
    if zonder_start:
        e["zonder_start"] = True
    else:
        e["start"], e["start_bron"] = p.start, p.start_bron
    if not onbekend:
        geteld, todo = p.aantallen()
        e.update(lijnen=[{"name": l.name, "p1": list(l.p1), "p2": list(l.p2)} for l in p.lines],
                 verwerkt=p.processed, gestopt=p.gestopt, proef_s=p.proef_s, geteld=geteld, todo=todo)
    return e


def uit_regel(e: dict) -> Project:
    """Een project zoals de lijst het onthield, zonder de telling bij de video te lezen. Dat gebeurt pas als de
    video wordt geopend of verwerkt (Project.laad)."""
    p = Project(video=e["pad"])
    p.lui = True
    p.fps = e.get("fps") or p.fps
    p.camera, p.locatie = e.get("camera", ""), e.get("locatie", "")
    p.start, p.start_bron = e.get("start", ""), e.get("start_bron", "")
    try:
        p.lines = [CountLine(l["name"], tuple(l["p1"]), tuple(l["p2"])) for l in e.get("lijnen", [])]
    except (KeyError, TypeError):
        p.lines = []
    p.processed, p.gestopt, p.proef_s = bool(e.get("verwerkt")), bool(e.get("gestopt")), e.get("proef_s") or 0.0
    p.stand = (int(e.get("geteld") or 0), int(e.get("todo") or 0))
    return p
