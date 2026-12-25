"""De trainingsbibliotheek: één map met alle uitsnedes, labels, de vaste meetset en de modelversies.

Het model zelf bewaart geen beelden, alleen gewichten. Wat er ooit geleerd is en waarvan, staat daarom hier.

De map kan op een gedeelde schijf staan (Google Drive) en door meerdere pc's tegelijk gebruikt worden. Daarom
schrijft elke pc alleen in zijn eigen submap en wordt een bestand nooit herschreven, alleen aangevuld. Twee pc's
kunnen elkaars werk zo niet overschrijven, ook niet als de schijf pas later bijwerkt. Bij het openen voegt het
programma alles samen:

    uitsnedes/<bron>/<stuk>/<naam>.jpg   de beelden zelf
    pcs/<pc>/uitsnedes.csv               de uitsnedes die deze pc heeft toegevoegd
    pcs/<pc>/labels.csv                  elk label dat op deze pc is gegeven of gewijzigd (oud, nieuw, wie, wanneer)
    pcs/<pc>/cameras.csv                 de camera's die deze pc als eerste zag, met hun rol
    pcs/<pc>/wissels.csv                 welke modelversie op deze pc voor iedereen in gebruik is genomen
    modellen/<versie>/kaart.json         per modelversie: waarmee getraind, de blinde meting, het advies

    uitsnedes.csv, labels.csv, historie.csv, cameras.csv, modellen/wissels.csv
                                         de stand van voor het delen (tot en met versie 1.7). Die blijft staan en
                                         wordt meegelezen, maar niet meer gewijzigd.

Samenvoegen. Een uitsnede heeft als id de inhoud van het beeld, dus hetzelfde beeld van twee pc's is één uitsnede.
Voor een label geldt het laatst gegeven. Gaven twee pc's dezelfde uitsnede een ander label zonder dat de tweede
het eerste had gezien, dan staat de uitsnede bij "verschillend gelabeld" tot iemand hem heeft nagekeken; beide
labels blijven in de historie. Een camera die door één pc blind is genoemd, is blind.

Rollen. Een uitsnede met rol "training" mag gebruikt worden om te trainen. "blind" (een hele camera die nooit in de
training komt) en "controle" (vaste fragmenten van trainingscamera's op een ander moment) dienen alleen om te meten.
Zo blijft elke modelversie eerlijk vergelijkbaar met de vorige.

De bestanden zijn gewone CSV (puntkomma, UTF-8) en dus ook in Excel te lezen. Wijzigen gaat via het programma.
"""
from __future__ import annotations

import csv
import getpass
import hashlib
import io
import json
import os
import platform
import shutil
import uuid
from datetime import datetime, timedelta
from pathlib import Path

from . import categories as cat

ONBEPAALD = "niet te bepalen"      # uit dit beeld is de klasse niet vast te stellen; telt nergens mee
GEEN = "geen voertuig"             # geen voertuig of een dubbele; telt niet mee voor de klassen
KEUZES = cat.FINE + [ONBEPAALD, GEEN]
TRAINING, BLIND, CONTROLE = "training", "blind", "controle"
MEETROLLEN = (BLIND, CONTROLE)
TWIJFEL, STEEKPROEF, NAGEKEKEN = "twijfel", "steekproef", "nagekeken"
STEEKPROEF_DEEL = 0.03             # zoveel van de voertuigen die het model zeker noemt gaan toch langs een mens
MAX_PER_TELLING = 400              # hooguit zoveel uitsnedes per verwerkte video naar de wachtrij
ACTIEF_DAGEN = 7                   # een pc die zo kort geleden labelde, deelt de wachtrij mee
RESERVE_DAGEN = 14                 # zoveel dagstanden van de lijsten blijven in de reservekopie

_ITEM = ["id", "bestand", "bron", "camera", "stuk", "rol", "coco", "snelweg", "toegevoegd", "reden",
         "model_klasse", "model_zekerheid", "model_versie"]
_LABEL = ["id", "klasse", "door", "wanneer", "opmerking"]
_HIST = ["wanneer", "id", "oud", "nieuw", "door", "opmerking"]
_CAM = ["camera", "rol", "sinds"]
_WISSEL = ["wanneer", "versie", "door", "reden"]

LEESMIJ = """TRAININGSBIBLIOTHEEK VERKEERSTELLING

Deze map is het geheugen van het voertuigklassenmodel. Het model zelf bewaart geen beelden; alles waarvan
het geleerd heeft staat hier, zodat altijd na te gaan is waarmee een modelversie is getraind.

De map mag op een gedeelde schijf staan en door meerdere pc's tegelijk gebruikt worden. Elke pc schrijft
alleen in zijn eigen map onder pcs\\, het programma voegt alles samen.

  uitsnedes\\        de beelden, per bron en per videostuk
  pcs\\<pc>\\         per pc: de uitsnedes die hij toevoegde, de labels die erop gegeven zijn (met wie en
                    wanneer), nieuwe camera's en gekozen modelversies
  modellen\\         per modelversie een kaart (kaart.txt) met de meting en het advies
  *.csv hier        de stand van voor het delen; wordt meegelezen en niet meer gewijzigd

Labels wijzig je in het programma Verkeerstelling, tabblad "4. Leren". Verplaats, hernoem of verwijder hier
geen bestanden. De hele map kopieren of verplaatsen mag wel; kies de nieuwe plek daarna op elke pc in het
tabblad "4. Leren". Elke pc houdt zelf een reservekopie bij van de lijsten en de beelden.
"""


def nu() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def _nu_s() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def gebruiker() -> str:
    try:
        return getpass.getuser()
    except Exception:
        return "onbekend"


def _appmap() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Verkeerstelling"
    base.mkdir(parents=True, exist_ok=True)
    return base


def _instelling() -> Path:
    return _appmap() / "bibliotheek.txt"


def _veilig(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-_.()" else "_" for c in s)


def pc_naam() -> str:
    """De naam van deze pc zoals Windows hem kent."""
    return _veilig(os.environ.get("COMPUTERNAME") or platform.node() or "pc").strip("._") or "pc"


def pc_map() -> str:
    """De submap van deze pc in de bibliotheek: de naam plus een eigen kenmerk, zodat twee pc's met dezelfde
    naam toch elk hun eigen bestanden hebben."""
    f = _appmap() / "pc-kenmerk.txt"
    kenmerk = f.read_text(encoding="utf-8").strip() if f.exists() else ""
    if len(kenmerk) != 4 or not kenmerk.isalnum():
        kenmerk = uuid.uuid4().hex[:4]
        f.write_text(kenmerk, encoding="utf-8")
    return f"{pc_naam()}-{kenmerk}"


def _toon_pc(mapnaam: str) -> str:
    return mapnaam.rsplit("-", 1)[0] if "-" in mapnaam else mapnaam


def standaard_map() -> Path:
    """De map van de bibliotheek: de gekozen plek, anders een map in de gebruikersgegevens van het programma."""
    f = _instelling()
    if f.exists() and f.read_text(encoding="utf-8").strip():
        return Path(f.read_text(encoding="utf-8").strip())
    return f.parent / "Trainingsbibliotheek"


def kies_map(root) -> None:
    _instelling().write_text(str(root), encoding="utf-8")


def werkmap(root) -> Path:
    """Map op deze pc voor tussenuitkomsten van het trainen bij deze bibliotheek. Bewust niet in de bibliotheek
    zelf: het zijn gigabytes die alleen deze pc nodig heeft."""
    d = _appmap() / "leerkring" / "cache" / hashlib.sha1(str(Path(root)).lower().encode()).hexdigest()[:8]
    d.mkdir(parents=True, exist_ok=True)
    return d


def blinde_camera(camera: str) -> bool:
    """Eén op de vier camera's is blind, bepaald door de naam. Dezelfde regel als bij de eerdere metingen."""
    return int(hashlib.md5(camera.encode()).hexdigest(), 16) % 4 == 0


def camera_van(video: str) -> str:
    """Naam van de camera bij een video: de map (het project) plus het cameranummer of de naam zonder tijdstip."""
    import re
    p = Path(video)
    m = re.match(r"^(\d{1,4})-\d{6,}", p.stem)
    naam = m.group(1) if m else re.sub(r"[-_ ]?\d{6,}.*$", "", p.stem) or p.stem
    return f"{p.parent.name}/{naam}" if p.parent.name else naam


def _lees(path: Path, kolommen: list) -> list:
    if not path.exists():
        return []
    try:
        with open(path, newline="", encoding="utf-8-sig") as f:
            rijen = [{k: (r.get(k) or "") for k in kolommen} for r in csv.DictReader(f, delimiter=";")]
    except (OSError, UnicodeDecodeError, csv.Error):
        return []                                # half bijgewerkt door de gedeelde schijf: de volgende keer weer
    return [r for r in rijen if r[kolommen[0]] and r[kolommen[0]].lstrip("\ufeff") != kolommen[0]]


def _lees_pc(d: Path, naam: str, kolommen: list) -> list:
    """Leest een lijst van één pc. Ook een kopie die de gedeelde schijf bij een botsing ernaast zette
    (zoals 'labels (1).csv') telt mee, zodat er niets verloren gaat."""
    rijen, gezien = [], set()
    for f in sorted(d.glob(f"{naam}*.csv")):
        for r in _lees(f, kolommen):
            sleutel = tuple(r.values())
            if sleutel not in gezien:
                gezien.add(sleutel)
                rijen.append(r)
    return rijen


def _vul_aan(path: Path, kolommen: list, rijen: list) -> None:
    """Zet regels achter aan een lijst, in één keer geschreven. Er wordt nooit iets herschreven."""
    if not rijen:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    w = csv.DictWriter(buf, kolommen, delimiter=";", extrasaction="ignore", lineterminator="\r\n")
    if not path.exists() or not path.stat().st_size:
        buf.write("\ufeff")
        w.writeheader()
    w.writerows(rijen)
    with open(path, "a", newline="", encoding="utf-8") as f:
        f.write(buf.getvalue())


def _wissels(root: Path) -> list:
    """Alle wissels van modelversie, van alle pc's, oudste eerst."""
    rijen = [dict(r, pc="") for r in _lees(root / "modellen" / "wissels.csv", _WISSEL)]
    for d in sorted((root / "pcs").glob("*")) if (root / "pcs").exists() else []:
        rijen += [dict(r, pc=_toon_pc(d.name)) for r in _lees_pc(d, "wissels", _WISSEL)]
    return sorted(rijen, key=lambda r: r["wanneer"])


def gekozen_model(root=None) -> dict | None:
    """De modelversie die voor iedereen met deze bibliotheek is gekozen: {'versie', 'door', 'pc', 'wanneer'}.
    versie '' is het meegeleverde model. None als de bibliotheek er niet is of er nooit iets gekozen is."""
    root = Path(root) if root else standaard_map()
    try:
        w = _wissels(root)
        if w:
            return dict(w[-1], versie="" if w[-1]["versie"] == "meegeleverd" else w[-1]["versie"])
        f = root / "modellen" / "actief.txt"
        if f.exists():
            return {"versie": f.read_text(encoding="utf-8").strip(), "door": "", "pc": "", "wanneer": "", "reden": ""}
    except OSError:
        pass
    return None


def model_op_deze_pc() -> str:
    """De eigen modelversie die deze pc nu gebruikt ('' = het meegeleverde model)."""
    from .detector import models_dir
    f = models_dir() / "eigen" / "versie.txt"
    return f.read_text(encoding="utf-8").strip() if f.exists() and (f.parent / "clip_vision.onnx").exists() else ""


def model_loopt_achter(root=None) -> dict | None:
    """Is er op een andere pc een ander model gekozen dan deze pc gebruikt? Geeft dan die keuze."""
    g = gekozen_model(root)
    return g if g is not None and g["versie"] != model_op_deze_pc() else None


def inhoud(root) -> dict:
    """Wat er in een map staat, zonder iets aan te maken: aantal uitsnedes, de pc's, en of er andere dingen staan."""
    root = Path(root)
    if not root.is_dir():
        return {"uitsnedes": 0, "pcs": [], "anders": False, "bestaat": False}
    ids = {r["id"] for r in _lees(root / "uitsnedes.csv", _ITEM)}
    pcs = sorted((root / "pcs").glob("*")) if (root / "pcs").is_dir() else []
    for d in pcs:
        ids |= {r["id"] for r in _lees_pc(d, "uitsnedes", _ITEM)}
    is_bib = bool(ids or pcs or (root / "LEESMIJ.txt").exists() and (root / "uitsnedes").is_dir())
    return {"uitsnedes": len(ids), "pcs": sorted({_toon_pc(d.name) for d in pcs}), "bestaat": True,
            "anders": not is_bib and any(root.iterdir())}


class Bibliotheek:
    def __init__(self, root=None, pc: str | None = None):
        """pc: de submap waarin deze pc schrijft; alleen opgeven om een andere pc na te bootsen (tests)."""
        self.root = Path(root) if root else standaard_map()
        self.pc_map = pc or pc_map()
        self.pc = _toon_pc(self.pc_map)
        (self.root / "uitsnedes").mkdir(parents=True, exist_ok=True)
        (self.root / "modellen").mkdir(exist_ok=True)
        if not (self.root / "LEESMIJ.txt").exists():
            (self.root / "LEESMIJ.txt").write_text(LEESMIJ, encoding="utf-8")
        self._nieuw = {"uitsnedes": [], "labels": [], "cameras": [], "wissels": []}
        self.lees()

    # ------------------------------------------------------------------ samenvoegen
    def _pc_mappen(self) -> list:
        d = self.root / "pcs"
        return sorted(p for p in d.glob("*") if p.is_dir()) if d.exists() else []

    def lees(self) -> None:
        """Leest de stand van voor het delen en de lijsten van alle pc's en voegt ze samen."""
        self.items = {r["id"]: r for r in _lees(self.root / "uitsnedes.csv", _ITEM)}
        self.cameras = {r["camera"]: r for r in _lees(self.root / "cameras.csv", _CAM)}
        self.herkomst = {}                       # id -> pc die de uitsnede toevoegde ('' = van voor het delen)
        self.verschil = {}                       # id -> (eerste label, tweede label) van twee pc's die elkaar niet zagen
        self.pcs = {}                            # pc -> wat hij deed, voor het overzicht
        mappen = self._pc_mappen()

        def pc(naam):
            return self.pcs.setdefault(naam, {"pc": naam, "labels": 0, "uitsnedes": 0, "laatst": "", "laatst_label": "",
                                              "wie": set()})

        nieuw, cams, gebeurd = [], [], []
        for d in mappen:
            naam = _toon_pc(d.name)
            pc(naam)
            nieuw += [(r["toegevoegd"], naam, r) for r in _lees_pc(d, "uitsnedes", _ITEM)]
            cams += [(r["sinds"], naam, r) for r in _lees_pc(d, "cameras", _CAM)]
            gebeurd += [(r["wanneer"], naam, n, r) for n, r in enumerate(_lees_pc(d, "labels", _HIST))]
        for sinds, naam, r in sorted(cams, key=lambda c: c[:2]):
            if r["camera"] not in self.cameras:
                self.cameras[r["camera"]] = r
            elif r["rol"] == BLIND and self.cameras[r["camera"]]["rol"] != BLIND:
                self.cameras[r["camera"]] = dict(self.cameras[r["camera"]], rol=BLIND)      # blind gaat altijd voor
        for wanneer, naam, r in sorted(nieuw, key=lambda c: c[:2]):
            if r["id"] not in self.items:
                self.items[r["id"]] = r
                self.herkomst[r["id"]] = naam
                p = pc(naam)
                p["uitsnedes"] += 1
                p["laatst"] = max(p["laatst"], wanneer)
            elif r["rol"] == CONTROLE and self.items[r["id"]]["rol"] == TRAINING:
                self.items[r["id"]]["rol"] = CONTROLE
        for it in self.items.values():           # een uitsnede van een blinde camera komt nooit in de training
            if it["rol"] == TRAINING and self.cameras.get(it["camera"], {}).get("rol") == BLIND:
                it["rol"] = BLIND
        self.labels = {r["id"]: dict(r, pc="") for r in _lees(self.root / "labels.csv", _LABEL)}
        for wanneer, naam, _, r in sorted(gebeurd, key=lambda g: g[:3]):
            vorig = self.labels.get(r["id"])
            if vorig and vorig["pc"] not in ("", naam) and vorig["klasse"] != r["oud"] and vorig["klasse"] != r["nieuw"]:
                self.verschil[r["id"]] = (vorig, dict(id=r["id"], klasse=r["nieuw"], door=r["door"], wanneer=wanneer, pc=naam))
            else:
                self.verschil.pop(r["id"], None)
            self.labels[r["id"]] = {"id": r["id"], "klasse": r["nieuw"], "door": r["door"], "wanneer": wanneer,
                                    "opmerking": r["opmerking"], "pc": naam}
            p = pc(naam)
            p["labels"] += 1
            p["laatst"], p["laatst_label"] = max(p["laatst"], wanneer), max(p["laatst_label"], wanneer)
            p["wie"].add(r["door"])
        self.verschil = {i: v for i, v in self.verschil.items() if i in self.items}
        self._wissels = _wissels(self.root)

    # ------------------------------------------------------------------ opslaan
    def bewaar(self) -> None:
        """Schrijft wat er sinds de vorige keer bij kwam achter aan de lijsten van deze pc."""
        d = self.root / "pcs" / self.pc_map
        for naam, kolommen in (("uitsnedes", _ITEM), ("labels", _HIST), ("cameras", _CAM), ("wissels", _WISSEL)):
            _vul_aan(d / f"{naam}.csv", kolommen, self._nieuw[naam])
            self._nieuw[naam] = []

    def pad(self, item_id: str) -> Path:
        return self.root / self.items[item_id]["bestand"]

    def historie(self) -> list:
        """Elke wijziging van een label, van voor het delen en van alle pc's, oudste eerst."""
        rijen = [dict(r, pc="") for r in _lees(self.root / "historie.csv", _HIST)]
        for d in self._pc_mappen():
            rijen += [dict(r, pc=_toon_pc(d.name)) for r in _lees_pc(d, "labels", _HIST)]
        rijen += [dict(r, pc=self.pc) for r in self._nieuw["labels"]]
        return sorted(rijen, key=lambda r: r["wanneer"])

    def schrijf_labels(self, path) -> None:
        """De samengevoegde stand van alle labels als één bestand (voor bij een modelversie, of voor Excel)."""
        tmp = Path(path).with_suffix(".tmp")
        with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, _LABEL + ["pc"], delimiter=";", extrasaction="ignore")
            w.writeheader()
            w.writerows(self.labels.values())
        tmp.replace(path)

    def overzicht(self) -> list:
        """Per pc wat hij deed: labels, toegevoegde uitsnedes, wie erop werkte en wanneer voor het laatst.
        Deze pc staat bovenaan."""
        rijen = [dict(p, wie=sorted(p["wie"]), deze=p["pc"] == self.pc) for p in self.pcs.values()]
        if not any(r["deze"] for r in rijen):
            rijen.append({"pc": self.pc, "labels": 0, "uitsnedes": 0, "laatst": "", "laatst_label": "", "wie": [], "deze": True})
        return sorted(rijen, key=lambda r: (not r["deze"], r["pc"].lower()))

    # ------------------------------------------------------------------ rollen
    def rol_van_camera(self, camera: str, rol: str | None = None) -> str:
        """De rol van een camera. De eerste keer wordt hij vastgelegd (blind volgens de vaste regel, of de
        opgegeven rol); daarna verandert hij niet meer, ook niet als er een andere rol wordt opgegeven."""
        if camera not in self.cameras:
            rol = rol or (BLIND if blinde_camera(camera) else TRAINING)
            self.cameras[camera] = {"camera": camera, "rol": rol, "sinds": _nu_s()}
            self._nieuw["cameras"].append(self.cameras[camera])
        return self.cameras[camera]["rol"]

    # ------------------------------------------------------------------ uitsnedes
    def voeg_toe(self, bron_bestand, bron: str, camera: str, stuk: str, naam: str | None = None, rol: str | None = None,
                 coco: dict | None = None, snelweg: bool = False, reden: str = "", model: tuple | None = None) -> str:
        """Neemt een uitsnede op (kopie van het bestand) en geeft zijn id. Het id volgt uit de inhoud van het
        beeld, dus hetzelfde beeld komt er nooit twee keer in. `rol` alleen opgeven voor vaste controlefragmenten;
        anders bepaalt de camera de rol. model = (klasse, zekerheid, versie) volgens het model van dat moment."""
        data = Path(bron_bestand).read_bytes()
        item_id = hashlib.sha1(data).hexdigest()[:16]
        if item_id in self.items:
            if rol == CONTROLE and self.items[item_id]["rol"] == TRAINING:
                # Hetzelfde beeld zit ook in een controlefragment: dan hoort het bij de meting, niet bij de training.
                self.items[item_id]["rol"] = CONTROLE
                self._nieuw["uitsnedes"].append(self.items[item_id])
            return item_id
        cam_rol = self.rol_van_camera(camera)
        if cam_rol == BLIND or rol is None:
            rol = cam_rol                       # een blinde camera blijft altijd blind
        # Het id staat in de naam: twee pc's die tegelijk een ander beeld met dezelfde naam toevoegen botsen zo niet.
        rel = Path("uitsnedes") / _veilig(bron) / _veilig(stuk) / _veilig(naam or Path(bron_bestand).name)
        rel = rel.with_name(f"{rel.stem}_{item_id[:6]}{rel.suffix}")
        (self.root / rel).parent.mkdir(parents=True, exist_ok=True)
        (self.root / rel).write_bytes(data)
        self.items[item_id] = {
            "id": item_id, "bestand": rel.as_posix(), "bron": bron, "camera": camera, "stuk": stuk, "rol": rol,
            "coco": json.dumps(coco or {}), "snelweg": "1" if snelweg else "", "toegevoegd": _nu_s(), "reden": reden,
            "model_klasse": model[0] if model else "", "model_zekerheid": f"{model[1]:.3f}" if model else "",
            "model_versie": model[2] if model else "",
        }
        self.herkomst[item_id] = self.pc
        self._nieuw["uitsnedes"].append(self.items[item_id])
        return item_id

    # ------------------------------------------------------------------ labels
    def zet_label(self, item_id: str, klasse: str, door: str | None = None, opmerking: str = "",
                  wanneer: str | None = None) -> bool:
        """Legt het label vast (of wijzigt het); `bewaar` schrijft het weg. Elke wijziging blijft in de historie.
        Geeft True bij een wijziging. Een uitsnede die twee pc's verschillend labelden is hiermee nagekeken, ook
        als het label hetzelfde blijft."""
        if klasse not in KEUZES:
            raise ValueError(f"onbekende klasse: {klasse}")
        if item_id not in self.items:
            raise KeyError(item_id)
        door, wanneer = door or gebruiker(), wanneer or _nu_s()
        oud = self.labels.get(item_id, {}).get("klasse", "")
        if oud == klasse and item_id not in self.verschil:
            return False
        self.verschil.pop(item_id, None)
        self.labels[item_id] = {"id": item_id, "klasse": klasse, "door": door, "wanneer": wanneer, "opmerking": opmerking,
                                "pc": self.pc}
        self._nieuw["labels"].append({"wanneer": wanneer, "id": item_id, "oud": oud, "nieuw": klasse, "door": door,
                                      "opmerking": opmerking})
        return True

    def klasse(self, item_id: str) -> str:
        return self.labels.get(item_id, {}).get("klasse", "")

    def voorbeelden(self, rollen=(TRAINING,)) -> list:
        """Uitsnedes met een echte klasse in de gevraagde rollen: (item, index van de klasse)."""
        out = []
        for i, lab in self.labels.items():
            it = self.items.get(i)
            if it and it["rol"] in rollen and lab["klasse"] in cat.FINE:
                out.append((it, cat.FINE.index(lab["klasse"])))
        return out

    def stand(self) -> dict:
        """Aantallen voor het overzicht: per rol het aantal labels per klasse, en de wachtrij."""
        per = {r: {} for r in (TRAINING, BLIND, CONTROLE)}
        anders = 0
        for i, lab in self.labels.items():
            it = self.items.get(i)
            if not it:
                continue
            if lab["klasse"] in cat.FINE:
                d = per.setdefault(it["rol"], {})
                d[lab["klasse"]] = d.get(lab["klasse"], 0) + 1
            else:
                anders += 1
        open_ = [it for i, it in self.items.items() if i not in self.labels]
        return {"per_rol": per, "niet_bruikbaar": anders, "wachtrij": len(open_),
                "wachtrij_twijfel": sum(1 for it in open_ if it["reden"] == TWIJFEL),
                "wachtrij_steekproef": sum(1 for it in open_ if it["reden"] == STEEKPROEF),
                "uitsnedes": len(self.items), "cameras": len(self.cameras),
                "blinde_cameras": sum(1 for c in self.cameras.values() if c["rol"] == BLIND),
                "verschil": len(self.verschil), "pcs": len(self.overzicht())}

    # ------------------------------------------------------------------ wachtrij
    def actieve_pcs(self) -> list:
        """De pc's die de afgelopen dagen labels gaven, plus deze pc."""
        grens = (datetime.now() - timedelta(days=ACTIEF_DAGEN)).strftime("%Y-%m-%d %H:%M")
        return sorted({self.pc} | {p["pc"] for p in self.pcs.values() if p["laatst_label"] >= grens})

    def wachtrij(self, aantal: int = 30, soort: str = "") -> list:
        """De uitsnedes zonder label waar een mens het meeste toevoegt, beste eerst.

        Voorrang: zeldzame klassen (waar weinig voorbeelden van zijn), camera's met nog weinig labels en lage
        zekerheid van het model. De steekproef van 'zekere' voertuigen komt er doorheen, zodat een model dat
        ergens ongemerkt fout gaat ook opvalt. soort: "" = alles, of TWIJFEL / STEEKPROEF.

        Labelen er meer pc's in dezelfde dagen, dan krijgt elke pc eerst zijn eigen deel van de wachtrij. Zo
        doen twee mensen niet hetzelfde werk terwijl de gedeelde schijf nog bijwerkt. Is het eigen deel op, dan
        volgt de rest."""
        n_klasse, n_cam = {}, {}
        for i, lab in self.labels.items():
            it = self.items.get(i)
            if it and lab["klasse"] in cat.FINE:
                n_klasse[lab["klasse"]] = n_klasse.get(lab["klasse"], 0) + 1
                n_cam[it["camera"]] = n_cam.get(it["camera"], 0) + 1

        def score(it):
            try:
                z = float(it["model_zekerheid"] or 0.5)
            except ValueError:
                z = 0.5
            zeldzaam = 1.0 / (1.0 + n_klasse.get(it["model_klasse"], 0) / 50.0)       # 1 = nog geen voorbeelden
            nieuw = 1.0 / (1.0 + n_cam.get(it["camera"], 0) / 20.0)
            if it["reden"] == STEEKPROEF:
                # Los van zekerheid en klasse: de steekproef moet een eerlijke doorsnede blijven.
                return 0.9 + int(it["id"][:6], 16) / 16 ** 6 * 0.6
            return 1.2 * zeldzaam + 0.8 * nieuw + (1.0 - z)

        actief = self.actieve_pcs()
        mijn = actief.index(self.pc)
        van_ander = lambda it: len(actief) > 1 and int(it["id"][-6:], 16) % len(actief) != mijn
        open_ = [it for i, it in self.items.items() if i not in self.labels and (not soort or it["reden"] == soort)]
        open_.sort(key=lambda it: (van_ander(it), -score(it), it["id"]))
        return open_[:aantal]

    # ------------------------------------------------------------------ modelversies
    def _met_wissel(self, k: dict) -> dict:
        """Zet op de kaart wanneer en door wie de versie in gebruik is genomen (uit de wissels van alle pc's)."""
        w = [r for r in self._wissels + self._nieuw["wissels"] if r["versie"] == k.get("versie")]
        if w:
            k["overgenomen"], k["overgenomen_reden"], k["overgenomen_door"] = w[-1]["wanneer"], w[-1]["reden"], w[-1]["door"]
            k["overgenomen_pc"] = w[-1].get("pc", self.pc)
        return k

    def versies(self) -> list:
        out = []
        for f in sorted((self.root / "modellen").glob("*/kaart.json")):
            try:
                out.append(self._met_wissel(json.loads(f.read_text(encoding="utf-8"))))
            except Exception:
                pass
        return sorted(out, key=lambda k: k.get("gemaakt", ""))

    def kaart(self, versie: str) -> dict | None:
        f = self.root / "modellen" / versie / "kaart.json"
        return self._met_wissel(json.loads(f.read_text(encoding="utf-8"))) if f.exists() else None

    def schrijf_kaart(self, kaart: dict) -> Path:
        d = self.root / "modellen" / kaart["versie"]
        d.mkdir(parents=True, exist_ok=True)
        (d / "kaart.json").write_text(json.dumps(kaart, ensure_ascii=False, indent=1), encoding="utf-8")
        (d / "kaart.txt").write_text(kaart_tekst(kaart), encoding="utf-8")
        return d

    def actief(self) -> str:
        """De modelversie die voor iedereen met deze bibliotheek gekozen is ('' = het meegeleverde model). Dat is
        de laatste wissel, op welke pc ook."""
        if self._nieuw["wissels"]:
            v = self._nieuw["wissels"][-1]["versie"]
            return "" if v == "meegeleverd" else v
        g = gekozen_model(self.root)
        return g["versie"] if g else ""

    def haal_model(self, versie: str, doel=None) -> None:
        """Zet een modelversie op deze pc klaar: kopieert de modelbestanden uit de bibliotheek naar de map waar
        het programma eerst kijkt. versie "" zet het meegeleverde model terug."""
        from .detector import models_dir
        doel = Path(doel) if doel else models_dir() / "eigen"
        bron = self.root / "modellen" / versie
        if versie and not (bron / "clip_vision.onnx").exists():
            raise FileNotFoundError(f"modelversie {versie} heeft geen modelbestand")
        if doel.exists():
            shutil.rmtree(doel)
        if versie:
            doel.mkdir(parents=True)
            for f in bron.glob("*.onnx*"):
                shutil.copy2(f, doel / f.name)
            (doel / "versie.txt").write_text(versie, encoding="utf-8")

    def neem_over(self, versie: str, reden: str, door: str | None = None, doel=None) -> None:
        """Kiest een modelversie voor iedereen die deze bibliotheek gebruikt en zet hem op deze pc klaar. De
        andere pc's halen hem op zodra ze het programma starten. versie "" kiest het meegeleverde model."""
        self.haal_model(versie, doel)
        self._nieuw["wissels"].append({"wanneer": _nu_s(), "versie": versie or "meegeleverd", "door": door or gebruiker(),
                                       "reden": reden})
        self.bewaar()
        self._wissels = _wissels(self.root)


# ---------------------------------------------------------------------- kopie en reservekopie
def _kopieer(bron: Path, doel: Path) -> bool:
    """Kopieert een bestand als het er nog niet (heel) staat. Eerst naar een tijdelijke naam, zodat een
    afgebroken kopie nooit voor een heel bestand wordt aangezien."""
    try:
        if doel.exists() and doel.stat().st_size == bron.stat().st_size:
            return False
        doel.parent.mkdir(parents=True, exist_ok=True)
        tmp = doel.with_name(doel.name + ".deel")
        shutil.copyfile(bron, tmp)
        tmp.replace(doel)
        return True
    except OSError:
        return False


def _lijsten(root: Path) -> list:
    """De bestanden waarin alle kennis behalve de beelden staat: de lijsten, per pc, en de modelkaarten."""
    uit = [f for f in root.glob("*.csv")] + [f for f in root.glob("pcs/*/*.csv")]
    uit += [f for pat in ("modellen/*.csv", "modellen/*.txt", "modellen/*/kaart.*", "modellen/*/labels.csv")
            for f in root.glob(pat)]
    return [f for f in uit if f.is_file()]


def kopieer_bibliotheek(bron, doel, voortgang=None) -> int:
    """Kopieert een hele bibliotheek (lijsten, beelden, modelversies) naar een andere map, bijvoorbeeld van deze pc
    naar de gedeelde schijf. Wat er al staat blijft staan. voortgang(gedaan, totaal) mag False geven om te stoppen.
    Geeft het aantal gekopieerde bestanden."""
    bron, doel = Path(bron), Path(doel)
    alle = [f for f in bron.rglob("*") if f.is_file() and "cache" not in f.relative_to(bron).parts[:1]
            and not f.name.endswith((".deel", ".tmp"))]
    n = 0
    for i, f in enumerate(alle):
        n += _kopieer(f, doel / f.relative_to(bron))
        if voortgang and i % 25 == 0 and voortgang(i, len(alle)) is False:
            break
    return n


def reservemap(root=None) -> Path:
    """Waar de reservekopie van deze bibliotheek op deze pc staat."""
    root = Path(root) if root else standaard_map()
    return _appmap() / "reservekopie" / hashlib.sha1(str(root).lower().encode()).hexdigest()[:8]


def reserve_stand(root=None) -> dict | None:
    """Wat er in de reservekopie op deze pc staat: {'wanneer', 'uitsnedes', 'map'}; None als er geen is."""
    f = reservemap(root) / "stand.json"
    try:
        return dict(json.loads(f.read_text(encoding="utf-8")), map=str(f.parent))
    except (OSError, ValueError):
        return None


def reservekopieen() -> list:
    """Alle reservekopieën op deze pc (ook van een bibliotheek die eerder op een andere plek stond), nieuwste eerst.
    Elk: {'wanneer', 'uitsnedes', 'labels', 'bron', 'map'}."""
    uit = []
    for f in (_appmap() / "reservekopie").glob("*/stand.json"):
        try:
            uit.append(dict(json.loads(f.read_text(encoding="utf-8")), map=str(f.parent)))
        except (OSError, ValueError):
            pass
    return sorted(uit, key=lambda s: s.get("wanneer", ""), reverse=True)


def reservekopie(bib: "Bibliotheek | None" = None, voortgang=None) -> dict | None:
    """Werkt de reservekopie op deze pc bij: de lijsten van vandaag (de laatste dagen blijven bewaard) en alle
    beelden die er nog niet in stonden. Er wordt nooit iets uit de reservekopie weggehaald omdat het in de
    bibliotheek ontbreekt, en een lege bibliotheek wordt niet over een gevulde reservekopie gezet: zo overleeft
    de kopie ook een bibliotheek die per ongeluk is leeggemaakt."""
    bib = bib or Bibliotheek()
    d, vorig = reservemap(bib.root), reserve_stand(bib.root)
    if not bib.items and (vorig or {}).get("uitsnedes"):
        return vorig
    if not bib.items:
        return None
    dag = d / "lijsten" / datetime.now().strftime("%Y-%m-%d")
    for f in _lijsten(bib.root):
        doel = dag / f.relative_to(bib.root)
        try:
            doel.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, doel)
        except OSError:
            pass
    for oud in sorted(p for p in (d / "lijsten").glob("*") if p.is_dir())[:-RESERVE_DAGEN]:
        shutil.rmtree(oud, ignore_errors=True)
    items = list(bib.items.values())
    aanwezig = 0
    for i, it in enumerate(items):
        _kopieer(bib.root / it["bestand"], d / it["bestand"])
        aanwezig += (d / it["bestand"]).exists()
        if voortgang and i % 25 == 0 and voortgang(i, len(items)) is False:
            break
    stand = {"wanneer": nu(), "uitsnedes": aanwezig, "labels": len(bib.labels), "bron": str(bib.root)}
    (d / "stand.json").write_text(json.dumps(stand), encoding="utf-8")
    return dict(stand, map=str(d))


def reservekopie_als_nodig(root=None, uren: float = 20.0) -> None:
    """Werkt de reservekopie hooguit eens per dag bij. Bedoeld om op de achtergrond te draaien; een probleem
    (schijf niet bereikbaar) wordt overgeslagen."""
    try:
        root = Path(root) if root else standaard_map()
        if not root.is_dir():
            return
        s = reserve_stand(root)
        if s and datetime.now() - datetime.strptime(s["wanneer"], "%Y-%m-%d %H:%M") < timedelta(hours=uren):
            return
        reservekopie(Bibliotheek(root))
    except Exception:
        pass


def zet_reserve_terug(doel, root=None, voortgang=None) -> int:
    """Zet de reservekopie van deze pc terug in een (lege of beschadigde) bibliotheekmap: de laatst bewaarde
    lijsten en alle beelden. Wat er in de map al staat blijft staan. Geeft het aantal teruggezette bestanden.
    root: de bibliotheek waarvan de reservekopie is (standaard de gekozen bibliotheek), of `bron` uit
    reservekopieen()."""
    d, doel = reservemap(root), Path(doel)
    dagen = sorted(p for p in (d / "lijsten").glob("*") if p.is_dir())
    if not dagen:
        raise FileNotFoundError("er is geen reservekopie op deze pc")
    alle = [(f, doel / f.relative_to(dagen[-1])) for f in dagen[-1].rglob("*") if f.is_file()]
    alle += [(f, doel / f.relative_to(d)) for f in (d / "uitsnedes").rglob("*") if f.is_file() and not f.name.endswith(".deel")]
    n = 0
    for i, (f, naar) in enumerate(alle):
        n += _kopieer(f, naar)
        if voortgang and i % 25 == 0 and voortgang(i, len(alle)) is False:
            break
    return n


def kaart_tekst(k: dict) -> str:
    """De modelkaart als leesbare tekst."""
    maker = " op " + k["pc"] + (f" door {k['door']}" if k.get("door") else "") if k.get("pc") else ""
    r = [f"MODELVERSIE {k['versie']}", f"Gemaakt: {k.get('gemaakt', '')}{maker}", ""]
    if k.get("toelichting"):
        r += [k["toelichting"], ""]
    t = k.get("training", {})
    if t:
        r += [f"Getraind op {t.get('aantal', '?')} uitsnedes van {t.get('cameras', '?')} camera's "
              f"(labels tot en met {t.get('labels_tot', '?')}).",
              "Per klasse: " + ", ".join(f"{c} {n}" for c, n in t.get("per_klasse", {}).items()), ""]
    for naam, m in k.get("meting", {}).items():
        r.append(f"Meting {naam}: {m['juist']} van {m['aantal']} juist ({m['procent']:.1f}%), "
                 f"fout zonder twijfel {m['fout_zeker']} van {m['zeker']}, twijfel {m['twijfel_procent']:.1f}%")
        v = k.get("vorige_meting", {}).get(naam)
        if v:
            r.append(f"   vorige versie ({k.get('vergeleken_met') or 'meegeleverd'}): {v['juist']} van {v['aantal']} "
                     f"({v['procent']:.1f}%), fout zonder twijfel {v['fout_zeker']} van {v['zeker']}")
        for c, p in m.get("per_klasse", {}).items():
            r.append(f"   {c:28s} {p['aantal']:5d}  herkend {p['herkend']:>4s}  zuiver {p['zuiver']:>4s}")
        r.append("")
    if k.get("advies"):
        r += [f"Advies: {k['advies']}", *("   " + x for x in k.get("advies_redenen", [])), ""]
    if k.get("overgenomen"):
        waar = f" op {k['overgenomen_pc']}" if k.get("overgenomen_pc") else ""
        r.append(f"In gebruik genomen op {k['overgenomen']} door {k.get('overgenomen_door', '')}{waar}: {k.get('overgenomen_reden', '')}")
    else:
        r.append("Niet in gebruik genomen.")
    return "\n".join(r) + "\n"


def meting(y, pred, conf, drempel: float = 0.7) -> dict:
    """Vat een meting samen voor de modelkaart: totaal, per klasse herkend/zuiver, en fout zonder twijfel."""
    import numpy as np
    y, pred, conf = np.asarray(y), np.asarray(pred), np.asarray(conf)
    ok, zeker = y == pred, conf >= drempel
    per = {}
    for k, c in enumerate(cat.FINE):
        n, m = int((y == k).sum()), int((pred == k).sum())
        if n or m:
            tp = int(((y == k) & ok).sum())
            per[c] = {"aantal": n, "juist": tp, "voorspeld": m, "herkend": f"{100 * tp / n:.0f}%" if n else "-",
                      "zuiver": f"{100 * tp / m:.0f}%" if m else "-"}
    return {"aantal": int(len(y)), "juist": int(ok.sum()), "procent": float(100 * ok.mean()) if len(y) else 0.0,
            "zeker": int(zeker.sum()), "fout_zeker": int((~ok & zeker).sum()),
            "twijfel_procent": float(100 * (~zeker).mean()) if len(y) else 0.0, "per_klasse": per}


MIN_KLASSE = 30        # een klasse telt mee in het advies vanaf zoveel voorbeelden in de meting
MAX_DALING = 2.0       # zoveel procentpunt mag een klasse hooguit zakken


def advies(nieuw: dict, oud: dict) -> tuple:
    """Moet de nieuwe versie het overnemen? Alleen bij aantoonbare winst op de blinde camera's, zonder dat de
    controlestukken, een veelvoorkomende klasse of het aantal fouten zonder twijfel erop achteruitgaat."""
    redenen, ok = [], True
    b_n, b_o = nieuw.get(BLIND), oud.get(BLIND)
    if not b_n or not b_o or not b_n["aantal"]:
        return "niet overnemen", ["er is geen blinde meting om mee te vergelijken"]
    d = b_n["juist"] - b_o["juist"]
    redenen.append(f"blind: {b_n['juist']} tegen {b_o['juist']} van {b_n['aantal']} juist ({d:+d})")
    if d <= 0:
        ok = False
    dz = b_n["fout_zeker"] - b_o["fout_zeker"]
    redenen.append(f"blind, fout zonder twijfel: {b_n['fout_zeker']} tegen {b_o['fout_zeker']} ({dz:+d})")
    if dz > 0 and dz >= d:
        ok = False
    c_n, c_o = nieuw.get(CONTROLE), oud.get(CONTROLE)
    if c_n and c_o and c_n["aantal"]:
        redenen.append(f"controle: {c_n['juist']} tegen {c_o['juist']} van {c_n['aantal']} juist")
        if c_n["procent"] < c_o["procent"] - 0.5:
            ok = False
    for c, p in b_o["per_klasse"].items():
        q = b_n["per_klasse"].get(c)
        if p["aantal"] >= MIN_KLASSE and q and 100 * q["juist"] / p["aantal"] < 100 * p["juist"] / p["aantal"] - MAX_DALING:
            redenen.append(f"blind, {c}: {q['juist']} tegen {p['juist']} van {p['aantal']} (zakt meer dan {MAX_DALING:.0f} punt)")
            ok = False
    return ("overnemen" if ok else "niet overnemen"), redenen


# ---------------------------------------------------------------------- koppeling met een telling
def _kans(item_id: str) -> float:
    return int(item_id[:8], 16) / 16 ** 8


def oogst(project, bib: Bibliotheek | None = None, versie: str = "") -> int:
    """Zet na het verwerken van een video de uitsnedes klaar waar een mens naar moet kijken: alle twijfelgevallen
    over de klasse en een kleine steekproef van wat het model zeker noemt. Geeft het aantal nieuwe uitsnedes."""
    bib = bib or Bibliotheek()
    camera, stuk = camera_van(project.video), Path(project.video).stem
    kandidaten = []
    for e in project.events:
        if not e.crop or not (project.folder / e.crop).exists() or e.category not in cat.FINE:
            continue
        twijfel = getattr(e, "oneens", False) or any(
            r.startswith("lage zekerheid") or "onzeker" in r or r == "motor of brom-/snorfiets" for r in e.reasons)
        data_id = hashlib.sha1((project.folder / e.crop).read_bytes()).hexdigest()[:16]
        if twijfel:
            kandidaten.append((0, e.confidence, e, TWIJFEL))
        elif _kans(data_id) < STEEKPROEF_DEEL:
            kandidaten.append((1, e.confidence, e, STEEKPROEF))
    # Bij heel veel twijfel: de steekproef blijft heel, van de twijfelgevallen de onzekerste.
    kandidaten.sort(key=lambda k: (-k[0], k[1]))
    n = 0
    for _, _, e, reden in kandidaten[:MAX_PER_TELLING]:
        voor = len(bib.items)
        bib.voeg_toe(project.folder / e.crop, "telling", camera, stuk, f"f{e.frame}_t{e.track_id}.jpg",
                     coco={str(k): round(float(v), 2) for k, v in e.votes.items()},
                     snelweg=bool(project.settings.motorway), reden=reden,
                     model=(e.category_auto, float(e.confidence), versie or bib.actief() or "meegeleverd"))
        n += len(bib.items) - voor
    bib.bewaar()
    return n


def beoordeeld(project, ev, bib: Bibliotheek | None = None) -> None:
    """Een beoordeling in het controlescherm is ook een label: leg hem vast in de bibliotheek."""
    if not ev.crop or not (project.folder / ev.crop).exists():
        return
    bib = bib or Bibliotheek()
    klasse = GEEN if ev.status == "verwijderd" else ev.category
    if klasse not in KEUZES:
        return
    item_id = bib.voeg_toe(project.folder / ev.crop, "telling", camera_van(project.video), Path(project.video).stem,
                           f"f{ev.frame}_t{ev.track_id}.jpg", coco={str(k): round(float(v), 2) for k, v in ev.votes.items()},
                           snelweg=bool(project.settings.motorway), reden=NAGEKEKEN,
                           model=(ev.category_auto, float(ev.confidence), bib.actief() or "meegeleverd"))
    bib.zet_label(item_id, klasse, opmerking="controlescherm")
    bib.bewaar()
