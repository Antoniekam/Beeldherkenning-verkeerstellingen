"""Bewaart elke handmatige beoordeling als trainingsvoorbeeld voor het bijtrainen van het model."""
from __future__ import annotations

import csv
import os
import shutil
from pathlib import Path

from .project import Project


def training_dir() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Verkeerstelling" / "trainingsdata"
    base.mkdir(parents=True, exist_ok=True)
    return base


def record(project: Project, ev) -> None:
    """Legt vast welke categorie de gebruiker koos, met de uitsnede en de plek in de video."""
    root = training_dir()
    src = project.folder / ev.snapshot if ev.snapshot else None
    stem = f"{Path(project.video).stem}_f{ev.frame}_t{ev.track_id}"
    # Een eerdere beoordeling van hetzelfde voertuig vervangen.
    for old in root.glob(f"*/{stem}.jpg"):
        old.unlink()
    label = "geen_voertuig" if ev.status == "verwijderd" else ev.category.replace("/", "-")
    if src and src.exists():
        (root / label).mkdir(exist_ok=True)
        shutil.copy2(src, root / label / f"{stem}.jpg")
    log = root / "labels.csv"
    new = not log.exists()
    with open(log, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        if new:
            w.writerow(["video", "frame", "x1", "y1", "x2", "y2", "categorie_automatisch", "categorie_gebruiker"])
        w.writerow([project.video, ev.frame, *ev.box, ev.category_auto, label])
