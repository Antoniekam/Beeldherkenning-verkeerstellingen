"""Controlevideo: de opname met tellijnen, kaders, voertuigsoort en een oplopende teller erin.

Bedoeld om na te gaan of er niets gemist is: speel de video af, tel zelf mee en vergelijk met de teller in beeld.
Elke telling licht op het moment van tellen op, met zijn nummer en soort; een telling die niet meetelt (weggehaald
of buiten de telkeuze) staat er grijs in."""
from __future__ import annotations

from pathlib import Path

import cv2

from .project import Project

BREED = 1280                               # breder beeld wordt verkleind: scheelt tijd en schijfruimte
TOON_S = 0.6                               # zo lang voor en na het tellen blijft het kader staan
LIJN_BGR = [(58, 69, 255), (88, 209, 48), (255, 156, 64), (10, 159, 255), (242, 90, 191), (216, 200, 90)]
_ASCII = str.maketrans({"→": "->", "é": "e", "ë": "e", "ï": "i", "ö": "o", "ü": "u", "‘": "'", "’": "'"})


def _tekst(beeld, tekst: str, x: int, y: int, schaal: float = 0.6, kleur=(255, 255, 255), dik: int = 1):
    tekst = tekst.translate(_ASCII)
    (w, h), _ = cv2.getTextSize(tekst, cv2.FONT_HERSHEY_SIMPLEX, schaal, dik)
    cv2.rectangle(beeld, (x - 4, y - h - 6), (x + w + 4, y + 5), (0, 0, 0), -1)
    cv2.putText(beeld, tekst, (x, y), cv2.FONT_HERSHEY_SIMPLEX, schaal, kleur, dik, cv2.LINE_AA)
    return h + 13


def teken_teller(beeld, tellers: dict, totaal: int, kop: str = ""):
    """Linksboven de stand per stroom en het totaal."""
    y = 28
    if kop:
        y += _tekst(beeld, kop, 12, y, 0.55, (200, 200, 200))
    y += _tekst(beeld, f"Geteld: {totaal}", 12, y, 0.8, (255, 255, 255), 2)
    for naam, n in list(tellers.items())[:10]:
        y += _tekst(beeld, f"{naam}: {n}", 12, y, 0.55)


def maak(project: Project, pad: str | Path, on_progress=None, should_stop=None) -> Path | None:
    """Schrijft de controlevideo (mp4). Bij een proefrun alleen het verwerkte deel. Geeft None na afbreken."""
    pad = Path(pad)
    cap = cv2.VideoCapture(project.video)
    if not cap.isOpened():
        raise RuntimeError(f"Kan de video niet openen: {project.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    totaal = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if project.proef_s:
        totaal = min(totaal, int(project.proef_s * fps))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    s = min(1.0, BREED / max(1, w))
    maat = (int(w * s) // 2 * 2, int(h * s) // 2 * 2)
    uit = cv2.VideoWriter(str(pad), cv2.VideoWriter_fourcc(*"mp4v"), fps, maat)
    if not uit.isOpened():
        cap.release()
        raise RuntimeError(f"Kan de controlevideo niet schrijven: {pad}")
    events = sorted(project.events, key=lambda e: e.frame)
    marge = int(TOON_S * fps)
    eerste, k, tellers, geteld, afgebroken = 0, 0, {}, 0, False
    start = project.start_dt()
    try:
        for f in range(totaal):
            if should_stop and should_stop():
                afgebroken = True
                break
            ok, beeld = cap.read()
            if not ok:
                break
            if s < 1.0:
                beeld = cv2.resize(beeld, maat, interpolation=cv2.INTER_AREA)
            while k < len(events) and events[k].frame <= f:        # de teller loopt op het moment van tellen op
                if events[k].counted:
                    tellers[events[k].stream] = tellers.get(events[k].stream, 0) + 1
                    geteld += 1
                k += 1
            for i, l in enumerate(project.lines):
                p1, p2 = (int(l.p1[0] * s), int(l.p1[1] * s)), (int(l.p2[0] * s), int(l.p2[1] * s))
                cv2.line(beeld, p1, p2, LIJN_BGR[i % len(LIJN_BGR)], 2, cv2.LINE_AA)
            while eerste < len(events) and events[eerste].frame < f - marge:
                eerste += 1
            j = eerste
            while j < len(events) and events[j].frame <= f + marge:
                e = events[j]
                j += 1
                if len(e.box) != 4:
                    continue
                x1, y1, x2, y2 = (int(v * s) for v in e.box)
                kleur = (0, 214, 255) if e.counted else (150, 150, 150)
                cv2.rectangle(beeld, (x1, y1), (x2, y2), kleur, 3 if e.frame == f else 2, cv2.LINE_AA)
                _tekst(beeld, f"{e.id} {e.category}" + ("" if e.counted else " (telt niet mee)"), x1, max(18, y1 - 8), 0.5, kleur)
            klok = ""
            if start:
                from datetime import timedelta
                klok = (start + timedelta(seconds=f / project.time_fps)).strftime("%d-%m-%Y %H:%M:%S")
            teken_teller(beeld, dict(sorted(tellers.items())), geteld, klok)
            uit.write(beeld)
            if on_progress and f % 50 == 0:
                on_progress(f, totaal)
    finally:
        cap.release()
        uit.release()
    if afgebroken:
        pad.unlink(missing_ok=True)
        return None
    return pad
