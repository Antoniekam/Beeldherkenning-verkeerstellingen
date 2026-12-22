"""Zet de uitsnedes en labels van voor de trainingsbibliotheek (december 2026) eenmalig over.

    python tools/leerkring/importeer_bestaand.py <bibliotheek> --oud <map uitsnedes-en-labels> \
        --nieuw <map met <stuk>/crops/*.jpg> [--nieuw <map> ...] --labels labels3.json \
        [--fix fix_labels.json] [--uitgesloten uitgesloten.json]

Oud: de 3.943 uitsnedes van tools/meten/klassen/data.npz (vaste controlefragmenten krijgen de rol controle).
Nieuw: de uitsnedes uit het eigen projectarchief; de camera bepaalt de rol (één op de vier camera's blind).
Opnieuw draaien kan: wat er al in staat wordt overgeslagen. De uitsnedes en labels horen niet in de repository.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "meten" / "klassen"))
import train as T                                             # noqa: E402
from verkeerstelling import bibliotheek as B                  # noqa: E402
from verkeerstelling import categories as cat                 # noqa: E402

DOOR = "Claude (trainsessies december 2026)"


def camkey(stuk: str) -> str:
    return "_".join(stuk.split("_")[:-2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bibliotheek")
    ap.add_argument("--oud")
    ap.add_argument("--nieuw", action="append", default=[])
    ap.add_argument("--labels")
    ap.add_argument("--fix")
    ap.add_argument("--uitgesloten")
    a = ap.parse_args()
    bib = B.Bibliotheek(a.bibliotheek)
    n0 = len(bib.items)

    if a.oud:
        d = np.load(ROOT / "tools" / "meten" / "klassen" / "data.npz", allow_pickle=False)
        W, mis = Path(a.oud), 0
        for i, s in enumerate(d["sleutel"].astype(str)):
            f, rest = s.split("/", 1)
            p = next((q for q in (W / "proj" / f / f"{f}_telling" / rest,
                                  W / s.replace("/", "/crops/", 2).replace("mine/crops/", "mine/", 1)) if q.exists()), None)
            if p is None:
                mis += 1
                continue
            frag, cam = str(d["fragment"][i]), "eerste-set/" + str(d["camera"][i])
            bib.rol_van_camera(cam, B.TRAINING)
            item = bib.voeg_toe(p, "eerste-set", cam, frag, rol=B.CONTROLE if frag in T.CONTROLE else B.TRAINING,
                                coco=json.loads(str(d["votes"][i])), snelweg=str(d["camera"][i]) in T.SNELWEG)
            bib.zet_label(item, cat.FINE[int(d["klasse"][i])], DOOR, "eerste set (data.npz)", "2026-12-15 00:00")
        print("eerste set:", len(d["sleutel"]) - mis, "overgezet,", mis, "zonder beeld")

    if a.labels:
        L = json.load(open(a.labels, encoding="utf-8"))
        wanneer = datetime.fromtimestamp(Path(a.labels).stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        uit = set(json.load(open(a.uitgesloten))) if a.uitgesloten else set()
        fix = {}
        if a.fix:
            for p, v in json.load(open(a.fix, encoding="utf-8")).items():
                q = p.split("/")
                if "mined" in q:
                    fix[q[-3] + "/" + q[-1]] = v
        gedaan, mis = 0, 0
        for sleutel, v in L.items():
            stuk, naam = sleutel.split("/", 1)
            if stuk in uit:
                continue
            p = next((q for m in a.nieuw for q in (Path(m) / stuk / "crops" / naam, Path(m) / "mined" / stuk / "crops" / naam)
                      if q.exists()), None)
            if p is None:
                mis += bool(v)
                continue
            cls = None
            sel = p.parent.parent / "sel.json"
            if sel.exists():
                cls = next((r["cls"] for r in json.load(open(sel)) if r["f"] == naam), None)
            item = bib.voeg_toe(p, "projectarchief", camkey(stuk), stuk, coco={str(cls): 1.0} if cls is not None else None)
            if v:
                bib.zet_label(item, v, DOOR, "", wanneer)
            else:
                bib.zet_label(item, B.ONBEPAALD, DOOR, "bekeken, geen duidelijke klasse", wanneer)
            if sleutel in fix:
                bib.zet_label(item, fix[sleutel] or B.ONBEPAALD, DOOR, "opnieuw beoordeeld op groot formaat", "2026-12-20 12:31")
            gedaan += 1
        print("projectarchief:", gedaan, "overgezet,", mis, "labels met klasse zonder beeld")
    bib.bewaar()
    s = bib.stand()
    print(len(bib.items) - n0, "nieuwe uitsnedes; totaal", s["uitsnedes"], "|", s["cameras"], "camera's, waarvan", s["blinde_cameras"], "blind")
    for rol, per in s["per_rol"].items():
        print(f"  {rol}: {sum(per.values())}")


if __name__ == "__main__":
    main()
