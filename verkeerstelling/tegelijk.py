"""Verwerkt meerdere video's naast elkaar, in een paar werkprocessen.

Waarom eigen processen: twee modellen tegelijk in één proces lopen op een videokaart (DirectML) vast; twee losse
processen niet (gemeten op een RTX 3090 Ti, 25 december 2026: samen 18% eerder klaar, alle tellingen identiek).
Elk proces doet precies wat de gewone verwerking doet, dus de uitkomst per video is dezelfde.

Het hoofdprogramma start `WORKERS` keer `Verkeerstelling.exe --verwerk-rij <rijmap> <nummer>`. Zo'n werkproces
blijft leven voor de hele rij: het laadt de modellen één keer en pakt steeds de volgende video. (Tot en met 1.9.3
startte elke video een eigen proces dat alle modellen opnieuw laadde; bij een lange rij korte video's ging daar
een groot deel van de tijd aan op.) De rijmap staat op de eigen schijf, niet bij de video's: voortgang schrijven
naar een Drive-map kost per keer een upload.

    0007.taak        een video die klaarstaat (inhoud: het pad); het hoofdprogramma zet er steeds een paar klaar
    0007.bezig       een werkproces heeft hem gepakt (inhoud: zijn nummer). Het bestand wordt aangemaakt met
                     "alleen als het nog niet bestaat", dus precies één proces krijgt de video. Hernoemen van de
                     taak kan dat op Windows niet garanderen: twee processen kunnen hetzelfde bestand na elkaar
                     hernoemen en dan denken ze allebei dat ze hem hebben.
    0007.af          klaar, gestopt of mislukt; de uitkomst staat in 0007.json
    0007.json        voortgang (beeld, totaal, tempo, geteld, fase, model, apparaat) of de foutmelding
    0007.jpg         het laatste voorbeeldbeeld
    leeft            het hoofdprogramma raakt dit steeds aan; blijft dat uit, dan stoppen de werkprocessen
    stop             bestaat dit bestand, dan stoppen de werkprocessen met hun video en sluiten af
    einde            de rij is op: afsluiten zodra er geen taak meer klaarstaat
    werk2.log        wat werkproces 2 zelf meldt als het niet start

`Verkeerstelling.exe --verwerk <video>` verwerkt nog steeds één losse video (voortgang in de projectmap, als
verwerken.json); de bouwstraat test daarmee het gebouwde programma.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2

from .project import Project

STATUS, PREVIEW, STOP, LOG = "verwerken.json", "verwerken.jpg", "verwerken.stop", "verwerken.log"
WORKERS = 2          # zoveel video's naast elkaar op een videokaart
WRITE_EVERY = 0.3    # s tussen twee keer voortgang schrijven
POLL = 0.2           # s tussen twee keer meelezen
VOORUIT = 2          # zoveel video's staan hooguit klaar; meer vooraf bewaren houdt het begin van een lange rij op
MELDINGEN: list[str] = []     # wat omgevallen werkprocessen als laatste meldden, van de laatste keer run_many
STIL = 60.0          # s zonder teken van het hoofdprogramma waarna een werkproces zichzelf afsluit


def _write(path: Path, data: dict):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    for _ in range(20):            # het hoofdprogramma kan het bestand net aan het lezen zijn (Windows)
        try:
            tmp.replace(path)
            return
        except OSError:
            time.sleep(0.02)


def _read(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# ------------------------------------------------------------------------------------------ in het werkproces
def _verwerk(video: str, status: Path, preview: Path, should_stop, pools: dict, shared: dict) -> bool:
    """Verwerkt één video en schrijft voortgang en uitkomst naar `status`. Geeft True als het gelukt is of netjes
    gestopt. `pools` en `shared` houden de geladen modellen vast voor de volgende video in hetzelfde proces."""
    state = {"apparaat": "", "klaar": False, "gestopt": False}
    last = [0.0]
    try:
        project = Project.for_video(video)
        project.folder.mkdir(parents=True, exist_ok=True)

        def report(pr, force: bool = False):
            now = time.time()
            if pr.preview is not None:
                tmp = preview.with_name(preview.stem + "_tmp.jpg")
                cv2.imwrite(str(tmp), pr.preview, [cv2.IMWRITE_JPEG_QUALITY, 80])
                try:
                    tmp.replace(preview)
                    state["beeld_op"] = now
                except OSError:
                    pass
            if force or now - last[0] >= WRITE_EVERY:
                last[0] = now
                _write(status, {**state, "frame": pr.frame, "total": pr.total, "fps": pr.fps, "counted": pr.counted,
                                "phase": pr.phase, "model": pr.model, "dark": bool(pr.dark)})

        from . import bibliotheek, controlevideo, pipeline
        from .classifier import Classifier
        from .detector import Detector

        _write(status, {**state, "phase": "laden"})
        s = project.settings
        # Een voorraad modellen per soort video, zodat elke video precies de modellen krijgt die een vers proces
        # voor hem zou laden (de drempel waarmee een model geladen wordt hangt af van de instellingen).
        detectors = pools.setdefault((s.model, s.confidence, s.junction), {})
        if s.model not in detectors:
            detectors[s.model] = Detector(s.model, conf=min(s.confidence, 0.1))
        state["apparaat"] = detectors[s.model].device_label
        if "classifier" not in shared:
            try:
                shared["classifier"] = Classifier()
            except Exception:
                shared["classifier"] = None      # zonder categoriemodel valt het programma terug op eenvoudige regels
        classifier = shared["classifier"]
        _write(status, {**state, "phase": "laden"})
        pipeline.run(project, report, should_stop, classifier=classifier, detectors=detectors)
        state["gestopt"] = bool(should_stop())
        if classifier is not None and not state["gestopt"]:
            try:
                bibliotheek.oogst(project)
            except Exception:
                pass               # een probleem met de bibliotheek mag de telling niet ophouden
        if s.controlevideo and not state["gestopt"]:
            n = sum(e.counted for e in project.events)
            try:
                controlevideo.maak(project, controlevideo.standaardpad(project), lambda a, b: report(
                    pipeline.Progress(a, b, 0.0, n, phase="controlevideo")), should_stop)
            except Exception:
                pass               # de telling zelf is klaar; het hoofdprogramma meldt dat de video ontbreekt
        state["klaar"] = True
        _write(status, {**state, "phase": "klaar", "counted": sum(e.counted for e in project.events)})
        return True
    except Exception as e:
        import traceback
        _write(status, {**state, "fout": f"{e}" or type(e).__name__, "spoor": traceback.format_exc()})
        return False


def _af_en_toe(check, every: float = 0.25):
    """Maakt van een controle op een bestand een goedkope vraag: hooguit een paar keer per seconde echt kijken."""
    seen = [0.0, False]

    def ask() -> bool:
        now = time.time()
        if not seen[1] and now - seen[0] >= every:
            seen[0], seen[1] = now, bool(check())
        return seen[1]
    return ask


def child(video: str) -> int:
    """Verwerkt één losse video (aanroep: --verwerk <video>). Geeft 0 terug als het gelukt is of netjes gestopt."""
    folder = Project(video=str(video)).folder
    folder.mkdir(parents=True, exist_ok=True)
    return 0 if _verwerk(video, folder / STATUS, folder / PREVIEW, _af_en_toe((folder / STOP).exists), {}, {}) else 1


def child_rij(rij: str, nummer: str) -> int:
    """Werkproces voor een rij (aanroep: --verwerk-rij <rijmap> <nummer>): pakt steeds de volgende video die
    klaarstaat en houdt de modellen geladen tot de rij op is."""
    rij = Path(rij)
    pools: dict = {}
    shared: dict = {}
    stop = (rij / "stop").exists
    while True:
        if stop():
            return 0
        try:
            if time.time() - (rij / "leeft").stat().st_mtime > STIL:
                return 0           # het hoofdprogramma is weg (afgesloten of vastgelopen): niet blijven hangen
        except OSError:
            return 0               # de rijmap is opgeruimd
        naam = None
        for taak in sorted(rij.glob("*.taak")):
            try:
                fd = os.open(str(taak.with_suffix(".bezig")), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except OSError:
                continue                   # een ander werkproces heeft deze al
            with os.fdopen(fd, "w") as f:
                f.write(str(nummer))
            naam = taak.stem
            break
        if naam is None:
            if (rij / "einde").exists():
                return 0
            time.sleep(POLL)
            continue
        try:
            video = (rij / f"{naam}.taak").read_text(encoding="utf-8")
            _verwerk(video, rij / f"{naam}.json", rij / f"{naam}.jpg", _af_en_toe(stop), pools, shared)
        finally:
            (rij / f"{naam}.af").touch()


# -------------------------------------------------------------------------------------------- het hoofdprogramma
def command(rij: str, nummer: int) -> list[str]:
    """De opdracht die een werkproces start: het programma zelf, of Python bij draaien uit de broncode."""
    if getattr(sys, "frozen", False):
        return [sys.executable, "--verwerk-rij", rij, str(nummer)]
    return [sys.executable, "-m", "verkeerstelling", "--verwerk-rij", rij, str(nummer)]


def gpu_available() -> bool:
    """Is er een rekenkern voor de videokaart? Op de processor alleen helpt naast elkaar verwerken niet."""
    if os.environ.get("VERKEERSTELLING_TEGELIJK", "") == "1":
        return False               # uitgezet door de gebruiker
    try:
        import onnxruntime as ort
        return any(p in ort.get_available_providers()
                   for p in ("DmlExecutionProvider", "CUDAExecutionProvider", "TensorrtExecutionProvider"))
    except Exception:
        return False


def _last_words(log: Path) -> str:
    try:
        lines = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()
    except OSError:
        return ""
    return lines[-1] if lines else ""


def run_many(projects: list[Project], on_progress=None, should_stop=None, on_start=None, on_done=None,
             workers: int = WORKERS, make_command=command, prepare=None, skip=None) -> str:
    """Verwerkt de projecten, `workers` tegelijk, en werkt elk project bij met wat het werkproces heeft bewaard.

    on_start(index, project), on_progress(index, Progress), on_done(index, project) worden vanuit deze draad
    aangeroepen. Een video die mislukt, wordt daarna nog één keer alleen geprobeerd (bijvoorbeeld te weinig
    geheugen op de videokaart voor twee tegelijk). Lukt het dan weer niet, dan volgt een RuntimeError nadat de
    andere video's klaar zijn. Geeft de naam van de rekenkern terug die de werkprocessen meldden."""
    from .pipeline import Progress

    MELDINGEN.clear()
    rij = Path(tempfile.mkdtemp(prefix="verkeerstelling-rij-"))
    (rij / "leeft").touch()
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    # Uit de broncode gedraaid moet Python het pakket kunnen vinden, waar het hoofdprogramma ook gestart is.
    cwd = None if getattr(sys, "frozen", False) else str(Path(__file__).resolve().parent.parent)
    todo = list(range(len(projects)))          # nog niet klaargezet
    again: list[int] = []                      # herkansingen: lopen alleen
    retried: set[int] = set()
    tasks: dict[str, int] = {}                 # taaknaam -> index, zolang de video niet af is
    started: set[str] = set()
    seen: dict[str, dict] = {}
    shown: dict[str, float] = {}
    procs: dict[int, subprocess.Popen] = {}
    errors: list[str] = []
    device = ""
    stopping = False
    solo = None                                # taaknaam van de herkansing die nu alleen loopt
    serial = spawned = 0
    limit = workers + 2 * len(projects) + 2    # een werkproces dat steeds omvalt mag niet eindeloos opnieuw starten

    def offer(index: int) -> str:
        nonlocal serial
        serial += 1
        naam = f"{serial:04d}"
        if prepare:
            prepare(projects[index])           # telling lezen als alleen de lijst de video kende
        projects[index].save()                 # het werkproces leest tellijnen en instellingen van schijf
        tmp = rij / f"{naam}.tmp"
        tmp.write_text(projects[index].video, encoding="utf-8")
        tmp.replace(rij / f"{naam}.taak")
        tasks[naam] = index
        return naam

    def failed(index: int, why: str):
        if stopping:
            return
        if index not in retried:
            retried.add(index)
            again.append(index)
        else:
            errors.append(f"{Path(projects[index].video).name}: {why}")

    def settle(naam: str, crashed: str = ""):
        """Een video is af (of zijn werkproces is omgevallen): uitkomst overnemen."""
        index = tasks.pop(naam)
        data = _read(rij / f"{naam}.json") or {}
        if data.get("klaar") and not crashed:
            fresh = Project.for_video(projects[index].video)
            projects[index].__dict__.update(fresh.__dict__)
            if on_done and not data.get("gestopt"):
                on_done(index, projects[index])
        else:
            failed(index, data.get("fout") or crashed or "gestopt zonder uitkomst")

    try:
        while True:
            (rij / "leeft").touch()
            if should_stop and should_stop() and not stopping:
                stopping = True
                todo.clear()
                again.clear()
                (rij / "stop").touch()
            names = {f.name for f in rij.iterdir()}
            busy = {n for n in tasks if f"{n}.bezig" in names}
            # Uitkomsten en voortgang.
            for naam in list(tasks):
                if f"{naam}.af" in names:
                    if naam not in started and on_start:
                        on_start(tasks[naam], projects[tasks[naam]])
                    settle(naam)
                    solo = None if solo == naam else solo
                    continue
                if naam not in busy:
                    continue
                index = tasks[naam]
                if naam not in started:
                    started.add(naam)
                    if on_start:
                        on_start(index, projects[index])
                data = _read(rij / f"{naam}.json")
                if data is None or data == seen.get(naam):
                    continue
                seen[naam] = data
                device = data.get("apparaat") or device
                if on_progress and "frame" in data:
                    preview = None
                    if data.get("beeld_op") and data["beeld_op"] != shown.get(naam):
                        preview = cv2.imread(str(rij / f"{naam}.jpg"))
                        if preview is not None:
                            shown[naam] = data["beeld_op"]
                    on_progress(index, Progress(data["frame"], data["total"], data["fps"], data["counted"], preview,
                                                data.get("phase", "tellen"), data.get("model", ""), data.get("dark", False)))
            # Omgevallen werkprocessen: hun video geldt als mislukt (en krijgt zo nodig een herkansing).
            for nummer, proc in list(procs.items()):
                code = proc.poll()
                if code is None:
                    continue
                del procs[nummer]
                why = _last_words(rij / f"werk{nummer}.log") or f"gestopt met code {code}"
                MELDINGEN.append(f"werkproces {nummer} stopte met code {code}: {why}")
                for naam in busy:
                    try:
                        owner = (rij / f"{naam}.bezig").read_text(encoding="utf-8").strip()
                    except OSError:
                        owner = ""
                    if naam in tasks and owner == str(nummer) and not (rij / f"{naam}.af").exists():
                        settle(naam, why)
                        solo = None if solo == naam else solo
            if stopping:
                if not procs:
                    break
                time.sleep(POLL)
                continue
            # Nieuwe video's klaarzetten: gewone video's een paar vooruit, een herkansing alleen als verder niets loopt.
            if solo is None:
                if again:
                    if not tasks:
                        solo = offer(again.pop(0))
                else:
                    while todo and len([n for n in tasks if n not in started]) < max(1, min(VOORUIT, workers)):
                        index = todo.pop(0)
                        if not (skip and skip(projects[index])):   # onderweg uit de wachtrij gehaald
                            offer(index)
            if not tasks and not todo and not again:
                break
            # Genoeg werkprocessen in leven houden.
            want = 1 if solo is not None else min(workers, len(tasks))
            while len(procs) < want:
                if spawned >= limit:
                    if not procs:
                        raise RuntimeError("; ".join(errors) or "Het verwerkproces start niet: "
                                           + (_last_words(rij / f"werk{spawned}.log") or "geen melding"))
                    break
                spawned += 1
                with open(rij / f"werk{spawned}.log", "wb") as log:    # wat het proces meldt als het niet eens start
                    procs[spawned] = subprocess.Popen(make_command(str(rij), spawned), stdin=subprocess.DEVNULL,
                                                      stdout=log, stderr=log, creationflags=flags, cwd=cwd)
            time.sleep(POLL)
    finally:
        (rij / "einde").touch()
        if procs and not stopping:
            (rij / "stop").touch()             # alleen na een fout hier: lopende video's netjes laten ophouden
        deadline = time.time() + 30
        for proc in procs.values():
            try:
                proc.wait(max(0.1, deadline - time.time()))
            except subprocess.TimeoutExpired:
                proc.kill()
        shutil.rmtree(rij, ignore_errors=True)
    if errors:
        raise RuntimeError("; ".join(errors))
    return device
