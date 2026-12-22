"""Bewaart elke handmatige beoordeling als trainingsvoorbeeld voor het bijtrainen van het model."""
from __future__ import annotations

import csv
import os
import shutil

import numpy as np
from pathlib import Path

from .project import Project


def training_dir() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Verkeerstelling" / "trainingsdata"
    base.mkdir(parents=True, exist_ok=True)
    return base


def load_examples():
    """Alle voorbeelden: de meegeleverde startkennis plus wat de gebruiker zelf heeft beoordeeld."""
    base = Path(__file__).with_name("voorbeelden_basis.npz")
    emb, labels = np.zeros((0, 512), np.float32), []
    for f in (base, training_dir() / "voorbeelden.npz"):
        if f.exists():
            d = np.load(f, allow_pickle=False)
            emb = np.vstack([emb, d["emb"].astype(np.float32)])
            labels += [str(x) for x in d["label"]]
    return emb, labels


def _store_example(project: Project, ev, key: str, label: str) -> None:
    """Bewaart het beeldkenmerk van deze uitsnede, zodat volgende video's ervan leren."""
    names = project.folder / "embeddings.txt"
    if not ev.crop or not names.exists():
        return
    crops = names.read_text(encoding="utf-8").split("\n")
    if ev.crop not in crops:
        return
    vec = np.load(project.folder / "embeddings.npy")[crops.index(ev.crop)]
    f = training_dir() / "voorbeelden.npz"
    if f.exists():
        d = np.load(f, allow_pickle=False)
        emb, label_arr, keys = d["emb"], list(d["label"]), list(d["key"])
    else:
        emb, label_arr, keys = np.zeros((0, 512), np.float32), [], []
    if key in keys:
        i = keys.index(key)
        emb[i], label_arr[i] = vec, label
    else:
        emb, label_arr, keys = np.vstack([emb, vec[None]]), label_arr + [label], keys + [key]
    tmp = f.with_suffix(".tmp.npz")
    np.savez(tmp, emb=emb.astype(np.float32), label=np.array(label_arr), key=np.array(keys))
    tmp.replace(f)


def record(project: Project, ev) -> None:
    """Legt vast welke categorie de gebruiker koos, met de uitsnede en de plek in de video."""
    root = training_dir()
    src = project.folder / (ev.crop or ev.snapshot) if (ev.crop or ev.snapshot) else None
    stem = f"{Path(project.video).stem}_f{ev.frame}_t{ev.track_id}"
    # Een eerdere beoordeling van hetzelfde voertuig vervangen.
    for old in root.glob(f"*/{stem}.jpg"):
        old.unlink()
    label = "geen_voertuig" if ev.status == "verwijderd" else ev.category.replace("/", "-")
    if src and src.exists():
        (root / label).mkdir(exist_ok=True)
        shutil.copy2(src, root / label / f"{stem}.jpg")
    _store_example(project, ev, stem, label)
    log = root / "labels.csv"
    new = not log.exists()
    with open(log, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        if new:
            w.writerow(["video", "frame", "x1", "y1", "x2", "y2", "categorie_automatisch", "categorie_gebruiker"])
        w.writerow([project.video, ev.frame, *ev.box, ev.category_auto, label])
    try:
        # Dezelfde beoordeling ook als label in de trainingsbibliotheek (met wie en wanneer), voor het bijtrainen.
        from . import bibliotheek
        bibliotheek.beoordeeld(project, ev)
    except Exception:
        pass                                   # een probleem met de bibliotheek mag het controleren niet ophouden
