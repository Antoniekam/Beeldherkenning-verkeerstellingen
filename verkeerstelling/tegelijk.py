"""Verwerkt meerdere video's naast elkaar, elk in een eigen proces.

Waarom eigen processen: twee modellen tegelijk in één proces lopen op een videokaart (DirectML) vast; twee losse
processen niet (gemeten op een RTX 3090 Ti, 25 december 2026: samen 18% eerder klaar, alle tellingen identiek).
Elk proces doet precies wat de gewone verwerking doet, dus de uitkomst per video is dezelfde.

Het hoofdprogramma start per video `Verkeerstelling.exe --verwerk <video>`. Dat proces leest het project van
schijf, verwerkt het en bewaart het weer. Onderweg schrijft het zijn voortgang in de projectmap; het hoofdprogramma
leest die mee. Bestanden in plaats van een pijp, omdat het programma zonder console is gebouwd.

    verwerken.json   voortgang (beeld, totaal, tempo, geteld, fase, model, apparaat) of de foutmelding
    verwerken.jpg    het laatste voorbeeldbeeld
    verwerken.stop   bestaat dit bestand, dan stopt het proces
    verwerken.log    wat het proces zelf meldt als het niet start
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2

from .project import Project

STATUS, PREVIEW, STOP, LOG = "verwerken.json", "verwerken.jpg", "verwerken.stop", "verwerken.log"
WORKERS = 2          # zoveel video's naast elkaar op een videokaart
WRITE_EVERY = 0.3    # s tussen twee keer voortgang schrijven
POLL = 0.2           # s tussen twee keer meelezen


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


# ------------------------------------------------------------------------------------------ het proces per video
def child(video: str) -> int:
    """Verwerkt één video (aanroep: --verwerk <video>). Geeft 0 terug als het gelukt is of netjes gestopt."""
    project = Project.for_video(video)
    folder = project.folder
    folder.mkdir(parents=True, exist_ok=True)
    status, stop = folder / STATUS, folder / STOP
    state = {"apparaat": "", "klaar": False, "gestopt": False}
    last = [0.0]

    def report(pr, force: bool = False):
        now = time.time()
        if pr.preview is not None:
            tmp = folder / "verwerken_tmp.jpg"
            cv2.imwrite(str(tmp), pr.preview, [cv2.IMWRITE_JPEG_QUALITY, 80])
            try:
                tmp.replace(folder / PREVIEW)
                state["beeld_op"] = now
            except OSError:
                pass
        if force or now - last[0] >= WRITE_EVERY:
            last[0] = now
            _write(status, {**state, "frame": pr.frame, "total": pr.total, "fps": pr.fps, "counted": pr.counted,
                            "phase": pr.phase, "model": pr.model, "dark": bool(pr.dark)})

    try:
        from . import bibliotheek, controlevideo, pipeline
        from .classifier import Classifier
        from .detector import Detector

        _write(status, {**state, "phase": "laden"})
        s = project.settings
        detectors = {s.model: Detector(s.model, conf=min(s.confidence, 0.1))}
        state["apparaat"] = detectors[s.model].device_label
        try:
            classifier = Classifier()
        except Exception:
            classifier = None      # zonder categoriemodel valt het programma terug op eenvoudige regels
        _write(status, {**state, "phase": "laden"})
        pipeline.run(project, report, stop.exists, classifier=classifier, detectors=detectors)
        state["gestopt"] = stop.exists()
        if classifier is not None and not state["gestopt"]:
            try:
                bibliotheek.oogst(project)
            except Exception:
                pass               # een probleem met de bibliotheek mag de telling niet ophouden
        if s.controlevideo and not state["gestopt"]:
            n = sum(e.counted for e in project.events)
            try:
                controlevideo.maak(project, controlevideo.standaardpad(project), lambda a, b: report(
                    pipeline.Progress(a, b, 0.0, n, phase="controlevideo")), stop.exists)
            except Exception:
                pass               # de telling zelf is klaar; het hoofdprogramma meldt dat de video ontbreekt
        state["klaar"] = True
        _write(status, {**state, "phase": "klaar", "counted": sum(e.counted for e in project.events)})
        return 0
    except Exception as e:
        import traceback
        _write(status, {**state, "fout": f"{e}", "spoor": traceback.format_exc()})
        return 1


# -------------------------------------------------------------------------------------------- het hoofdprogramma
def command(video: str) -> list[str]:
    """De opdracht die het proces voor één video start: het programma zelf, of Python bij draaien uit de broncode."""
    if getattr(sys, "frozen", False):
        return [sys.executable, "--verwerk", video]
    return [sys.executable, "-m", "verkeerstelling", "--verwerk", video]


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


class _Job:
    def __init__(self, index: int, project: Project, make_command):
        self.index, self.project = index, project
        self.folder = project.folder
        self.folder.mkdir(parents=True, exist_ok=True)
        for name in (STATUS, PREVIEW, STOP, LOG):
            (self.folder / name).unlink(missing_ok=True)
        project.save()             # het proces leest tellijnen en instellingen van schijf
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        # Uit de broncode gedraaid moet Python het pakket kunnen vinden, waar het hoofdprogramma ook gestart is.
        cwd = None if getattr(sys, "frozen", False) else str(Path(__file__).resolve().parent.parent)
        with open(self.folder / LOG, "wb") as log:      # wat het proces zelf nog meldt als het niet eens start
            self.proc = subprocess.Popen(make_command(project.video), stdin=subprocess.DEVNULL, stdout=log,
                                         stderr=log, creationflags=flags, cwd=cwd)
        self.seen = None           # laatst gelezen voortgang
        self.solo = False          # herkansing: loopt zonder andere video ernaast
        self.preview_at = None

    def poll(self):
        """Geeft (voortgang of None, voorbeeldbeeld of None) sinds de vorige keer."""
        data = _read(self.folder / STATUS)
        if data is None or data == self.seen:
            return None, None
        self.seen = data
        preview = None
        if data.get("beeld_op") and data["beeld_op"] != self.preview_at:
            preview = cv2.imread(str(self.folder / PREVIEW))
            if preview is not None:
                self.preview_at = data["beeld_op"]
        return data, preview

    def last_words(self) -> str:
        try:
            lines = (self.folder / LOG).read_text(encoding="utf-8", errors="replace").strip().splitlines()
        except OSError:
            return ""
        return lines[-1] if lines else ""

    def cleanup(self):
        for name in (STATUS, PREVIEW, STOP, LOG, "verwerken.tmp", "verwerken_tmp.jpg"):
            (self.folder / name).unlink(missing_ok=True)


def run_many(projects: list[Project], on_progress=None, should_stop=None, on_start=None, on_done=None,
             workers: int = WORKERS, make_command=command) -> str:
    """Verwerkt de projecten, `workers` tegelijk, en werkt elk project bij met wat het proces heeft bewaard.

    on_start(index, project), on_progress(index, Progress), on_done(index, project) worden vanuit deze draad
    aangeroepen. Een video die naast een andere mislukt, wordt daarna nog één keer alleen geprobeerd (bijvoorbeeld
    te weinig geheugen op de videokaart voor twee tegelijk). Lukt het dan weer niet, dan volgt een RuntimeError
    nadat de andere video's klaar zijn. Geeft de naam van de rekenkern terug die de processen meldden."""
    from .pipeline import Progress

    queue = list(enumerate(projects))
    retried: set[int] = set()
    running: list[_Job] = []
    errors: list[str] = []
    device = ""
    stopping = False
    while queue or running:
        if should_stop and should_stop() and not stopping:
            stopping = True
            queue.clear()
            for job in running:
                (job.folder / STOP).touch()
        while queue and not stopping:
            index, project = queue[0]
            if len(running) >= workers or any(j.solo for j in running) or (index in retried and running):
                break              # vol, of een herkansing: die loopt alleen
            queue.pop(0)
            job = _Job(index, project, make_command)
            job.solo = index in retried
            running.append(job)
            if on_start:
                on_start(index, project)
        for job in list(running):
            data, preview = job.poll()
            if data is not None:
                device = data.get("apparaat") or device
                if on_progress and "frame" in data:
                    on_progress(job.index, Progress(data["frame"], data["total"], data["fps"], data["counted"],
                                                    preview, data.get("phase", "tellen"), data.get("model", ""),
                                                    data.get("dark", False)))
            code = job.proc.poll()
            if code is None:
                continue
            data = _read(job.folder / STATUS) or {}
            running.remove(job)
            ok = code == 0 and data.get("klaar")
            why = data.get("fout") or job.last_words() or f"gestopt met code {code}"
            job.cleanup()
            if ok:
                fresh = Project.for_video(job.project.video)
                job.project.__dict__.update(fresh.__dict__)
                if on_done:
                    on_done(job.index, job.project)
            elif stopping:
                pass
            elif job.index not in retried:
                retried.add(job.index)
                queue.append((job.index, job.project))
            else:
                errors.append(f"{Path(job.project.video).name}: {why}")
        time.sleep(POLL)
    if errors:
        raise RuntimeError("; ".join(errors))
    return device
