"""De trainingsbibliotheek: één map met alle uitsnedes, labels, de vaste meetset en de modelversies.

Het model zelf bewaart geen beelden, alleen gewichten. Wat er ooit geleerd is en waarvan, staat daarom hier:

    uitsnedes/<bron>/<stuk>/<naam>.jpg   de beelden zelf
    uitsnedes.csv                        per uitsnede: herkomst (bron, camera, stuk), rol en wat het model ervan vond
    labels.csv                           het geldende label per uitsnede, met wie het gaf en wanneer
    historie.csv                         elke wijziging van een label (wordt alleen aangevuld, nooit herschreven)
    cameras.csv                          per camera de rol: training of blind. Eenmaal vastgelegd verandert die niet.
    modellen/<versie>/kaart.json         per modelversie: waarmee getraind, de blinde meting, waarom wel of niet overgenomen

Rollen. Een uitsnede met rol "training" mag gebruikt worden om te trainen. "blind" (een hele camera die nooit in de
training komt) en "controle" (vaste fragmenten van trainingscamera's op een ander moment) dienen alleen om te meten.
Zo blijft elke modelversie eerlijk vergelijkbaar met de vorige.

De bestanden zijn gewone CSV (puntkomma, UTF-8) en dus ook in Excel te lezen. Wijzigen gaat via het programma, zodat
de historie klopt.
"""
from __future__ import annotations

import csv
import getpass
import hashlib
import json
import os
import shutil
from datetime import datetime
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

_ITEM = ["id", "bestand", "bron", "camera", "stuk", "rol", "coco", "snelweg", "toegevoegd", "reden",
         "model_klasse", "model_zekerheid", "model_versie"]
_LABEL = ["id", "klasse", "door", "wanneer", "opmerking"]
_HIST = ["wanneer", "id", "oud", "nieuw", "door", "opmerking"]
_CAM = ["camera", "rol", "sinds"]

LEESMIJ = """TRAININGSBIBLIOTHEEK VERKEERSTELLING

Deze map is het geheugen van het voertuigklassenmodel. Het model zelf bewaart geen beelden; alles waarvan
het geleerd heeft staat hier, zodat altijd na te gaan is waarmee een modelversie is getraind.

  uitsnedes\\        de beelden, per bron en per videostuk
  uitsnedes.csv     per uitsnede: bron, camera, stuk, rol (training / blind / controle)
  labels.csv        het geldende label per uitsnede, wie het gaf en wanneer
  historie.csv      elke wijziging van een label
  cameras.csv       welke camera's blind zijn (nooit in de training, alleen om te meten)
  modellen\\         per modelversie een kaart (kaart.txt) met de meting en de reden van overnemen

Labels wijzig je in het programma Verkeerstelling, tabblad "4. Leren". Verplaats of hernoem geen bestanden
in de map uitsnedes: de lijsten verwijzen ernaar. De hele map kopieren of verplaatsen mag wel; kies de
nieuwe plek daarna in het tabblad "4. Leren".
"""


def nu() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def gebruiker() -> str:
    try:
        return getpass.getuser()
    except Exception:
        return "onbekend"


def _instelling() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Verkeerstelling"
    base.mkdir(parents=True, exist_ok=True)
    return base / "bibliotheek.txt"


def standaard_map() -> Path:
    """De map van de bibliotheek: de gekozen plek, anders een map in de gebruikersgegevens van het programma."""
    f = _instelling()
    if f.exists() and f.read_text(encoding="utf-8").strip():
        return Path(f.read_text(encoding="utf-8").strip())
    return f.parent / "Trainingsbibliotheek"


def kies_map(root) -> None:
    _instelling().write_text(str(root), encoding="utf-8")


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
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [{k: (r.get(k) or "") for k in kolommen} for r in csv.DictReader(f, delimiter=";")]


def _schrijf(path: Path, kolommen: list, rijen) -> None:
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, kolommen, delimiter=";", extrasaction="ignore")
        w.writeheader()
        w.writerows(rijen)
    tmp.replace(path)


class Bibliotheek:
    def __init__(self, root=None):
        self.root = Path(root) if root else standaard_map()
        (self.root / "uitsnedes").mkdir(parents=True, exist_ok=True)
        (self.root / "modellen").mkdir(exist_ok=True)
        if not (self.root / "LEESMIJ.txt").exists():
            (self.root / "LEESMIJ.txt").write_text(LEESMIJ, encoding="utf-8")
        self.items = {r["id"]: r for r in _lees(self.root / "uitsnedes.csv", _ITEM)}
        self.labels = {r["id"]: r for r in _lees(self.root / "labels.csv", _LABEL)}
        self.cameras = {r["camera"]: r for r in _lees(self.root / "cameras.csv", _CAM)}
        self._vuil = set()

    # ------------------------------------------------------------------ opslaan
    def bewaar(self) -> None:
        if "items" in self._vuil:
            _schrijf(self.root / "uitsnedes.csv", _ITEM, self.items.values())
        if "labels" in self._vuil:
            _schrijf(self.root / "labels.csv", _LABEL, self.labels.values())
        if "cameras" in self._vuil:
            _schrijf(self.root / "cameras.csv", _CAM, self.cameras.values())
        self._vuil.clear()

    def pad(self, item_id: str) -> Path:
        return self.root / self.items[item_id]["bestand"]

    # ------------------------------------------------------------------ rollen
    def rol_van_camera(self, camera: str, rol: str | None = None) -> str:
        """De rol van een camera. De eerste keer wordt hij vastgelegd (blind volgens de vaste regel, of de
        opgegeven rol); daarna verandert hij niet meer, ook niet als er een andere rol wordt opgegeven."""
        if camera not in self.cameras:
            rol = rol or (BLIND if blinde_camera(camera) else TRAINING)
            self.cameras[camera] = {"camera": camera, "rol": rol, "sinds": nu()}
            self._vuil.add("cameras")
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
                self._vuil.add("items")
            return item_id
        cam_rol = self.rol_van_camera(camera)
        if cam_rol == BLIND or rol is None:
            rol = cam_rol                       # een blinde camera blijft altijd blind
        veilig = lambda s: "".join(c if c.isalnum() or c in "-_.()" else "_" for c in s)
        rel = Path("uitsnedes") / veilig(bron) / veilig(stuk) / veilig(naam or Path(bron_bestand).name)
        if (self.root / rel).exists():
            rel = rel.with_name(f"{rel.stem}_{item_id[:6]}{rel.suffix}")
        (self.root / rel).parent.mkdir(parents=True, exist_ok=True)
        (self.root / rel).write_bytes(data)
        self.items[item_id] = {
            "id": item_id, "bestand": rel.as_posix(), "bron": bron, "camera": camera, "stuk": stuk, "rol": rol,
            "coco": json.dumps(coco or {}), "snelweg": "1" if snelweg else "", "toegevoegd": nu(), "reden": reden,
            "model_klasse": model[0] if model else "", "model_zekerheid": f"{model[1]:.3f}" if model else "",
            "model_versie": model[2] if model else "",
        }
        self._vuil.add("items")
        return item_id

    # ------------------------------------------------------------------ labels
    def zet_label(self, item_id: str, klasse: str, door: str | None = None, opmerking: str = "",
                  wanneer: str | None = None) -> bool:
        """Legt het label vast (of wijzigt het). Elke wijziging komt in historie.csv. Geeft True bij een wijziging."""
        if klasse not in KEUZES:
            raise ValueError(f"onbekende klasse: {klasse}")
        if item_id not in self.items:
            raise KeyError(item_id)
        door, wanneer = door or gebruiker(), wanneer or nu()
        oud = self.labels.get(item_id, {}).get("klasse", "")
        if oud == klasse:
            return False
        self.labels[item_id] = {"id": item_id, "klasse": klasse, "door": door, "wanneer": wanneer, "opmerking": opmerking}
        self._vuil.add("labels")
        hist = self.root / "historie.csv"
        nieuw = not hist.exists()
        with open(hist, "a", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f, delimiter=";")
            if nieuw:
                w.writerow(_HIST)
            w.writerow([wanneer, item_id, oud, klasse, door, opmerking])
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
                "blinde_cameras": sum(1 for c in self.cameras.values() if c["rol"] == BLIND)}

    # ------------------------------------------------------------------ wachtrij
    def wachtrij(self, aantal: int = 30, soort: str = "") -> list:
        """De uitsnedes zonder label waar een mens het meeste toevoegt, beste eerst.

        Voorrang: zeldzame klassen (waar weinig voorbeelden van zijn), camera's met nog weinig labels en lage
        zekerheid van het model. De steekproef van 'zekere' voertuigen komt er doorheen, zodat een model dat
        ergens ongemerkt fout gaat ook opvalt. soort: "" = alles, of TWIJFEL / STEEKPROEF."""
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

        open_ = [it for i, it in self.items.items() if i not in self.labels and (not soort or it["reden"] == soort)]
        open_.sort(key=lambda it: (-score(it), it["id"]))
        return open_[:aantal]

    # ------------------------------------------------------------------ modelversies
    def versies(self) -> list:
        out = []
        for f in sorted((self.root / "modellen").glob("*/kaart.json")):
            try:
                out.append(json.loads(f.read_text(encoding="utf-8")))
            except Exception:
                pass
        return sorted(out, key=lambda k: k.get("gemaakt", ""))

    def kaart(self, versie: str) -> dict | None:
        f = self.root / "modellen" / versie / "kaart.json"
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None

    def schrijf_kaart(self, kaart: dict) -> Path:
        d = self.root / "modellen" / kaart["versie"]
        d.mkdir(parents=True, exist_ok=True)
        (d / "kaart.json").write_text(json.dumps(kaart, ensure_ascii=False, indent=1), encoding="utf-8")
        (d / "kaart.txt").write_text(kaart_tekst(kaart), encoding="utf-8")
        return d

    def actief(self) -> str:
        """De modelversie die het programma nu gebruikt ('' = het met de installatie meegeleverde model)."""
        f = self.root / "modellen" / "actief.txt"
        return f.read_text(encoding="utf-8").strip() if f.exists() else ""

    def neem_over(self, versie: str, reden: str, door: str | None = None, doel=None) -> None:
        """Zet een modelversie in gebruik: kopieert de modelbestanden naar de map waar het programma eerst kijkt.
        versie "" zet het meegeleverde model terug. Elke wissel komt in modellen/wissels.csv."""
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
            k = self.kaart(versie)
            if k:
                k["overgenomen"], k["overgenomen_reden"], k["overgenomen_door"] = nu(), reden, door or gebruiker()
                self.schrijf_kaart(k)
        (self.root / "modellen" / "actief.txt").write_text(versie, encoding="utf-8")
        log = self.root / "modellen" / "wissels.csv"
        nieuw = not log.exists()
        with open(log, "a", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f, delimiter=";")
            if nieuw:
                w.writerow(["wanneer", "versie", "door", "reden"])
            w.writerow([nu(), versie or "meegeleverd", door or gebruiker(), reden])


def kaart_tekst(k: dict) -> str:
    """De modelkaart als leesbare tekst."""
    r = [f"MODELVERSIE {k['versie']}", f"Gemaakt: {k.get('gemaakt', '')}", ""]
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
        r.append(f"Overgenomen op {k['overgenomen']} door {k.get('overgenomen_door', '')}: {k.get('overgenomen_reden', '')}")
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
