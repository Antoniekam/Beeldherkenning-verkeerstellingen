"""Export naar Excel en CSV. Verwijderde tellingen tellen niet mee, maar blijven wel zichtbaar."""
from __future__ import annotations

import csv
import os
from collections import Counter as Tally
import numpy as np
from datetime import date, datetime, timedelta
from functools import partial
from pathlib import Path
from urllib.parse import quote

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from . import categories as cat
from .categories import CATEGORIES
from .kruispunt import split_stream
from .project import Project

_letter = partial(Font, name="Calibri", size=11)      # zelfde letter als de gewone cellen
HEAD = PatternFill("solid", fgColor="1F3864")
DOUBT = PatternFill("solid", fgColor="FFF2CC")
GONE = PatternFill("solid", fgColor="E7E6E6")


def _header(ws, row, values):
    for c, v in enumerate(values, 1):
        cell = ws.cell(row=row, column=c, value=v)
        cell.font = _letter(bold=True, color="FFFFFF")
        cell.fill = HEAD
        cell.alignment = Alignment(horizontal="center", wrap_text=True)


def _widths(ws, widths):
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w


def _verberg_lege(ws, eerste: int, geteld: set) -> int:
    """Verbergt de kolommen van voertuigsoorten die niet voorkwamen. De kolommen blijven bestaan, zodat elke telling
    dezelfde indeling houdt. Geeft het aantal verborgen kolommen."""
    leeg = [i for i, k in enumerate(CATEGORIES, eerste) if k not in geteld]
    for i in leeg:
        ws.column_dimensions[get_column_letter(i)].hidden = True
    return len(leeg)


def _link(project: Project, rel: str) -> str:
    """Koppeling naar een foto van de telling, als volledig pad. Een pad ten opzichte van het Excel-bestand
    werkt alleen zolang dat bestand in de map van de telling staat; elders opent een klik dan niets."""
    return (project.folder / rel).absolute().as_uri()


def _interval_label(project: Project, time_s: float) -> str:
    step = project.settings.interval_min * 60
    start = project.start_dt()
    if start:
        t = start + timedelta(seconds=time_s)
        base = t.replace(second=0, microsecond=0) - timedelta(minutes=t.minute % project.settings.interval_min)
        return base.strftime("%d-%m-%Y %H:%M")
    return str(timedelta(seconds=int(time_s // step) * step))


def export_excel(project: Project, path: str | Path) -> Path:
    path = Path(path)
    events = project.events
    valid = [e for e in events if e.counted]
    wb = Workbook()

    ws = wb.active
    ws.title = "Samenvatting"
    ws["A1"] = "Verkeerstelling"
    ws["A1"].font = _letter(bold=True, size=14)
    ws["A2"], ws["B2"] = "Video", Path(project.video).name
    ws["A3"], ws["B3"] = "Start opname", project.start_dt().strftime("%d-%m-%Y %H:%M:%S") if project.start else "onbekend"
    todo = sum(1 for e in valid if e.open_twijfel)
    ws["A4"], ws["B4"] = "Twijfelgevallen nog te controleren", todo
    for rij in range(2, 6):
        ws.cell(row=rij, column=2).alignment = Alignment(horizontal="left")
    ws["A5"], ws["B5"] = "Handmatig gecorrigeerd", sum(1 for e in events if e.status in ("gecorrigeerd", "verwijderd"))
    c = project.ijking
    herkomst = ([("Locatie", project.locatie)] if project.locatie else []) + \
               ([("Camera", project.camera)] if project.camera else []) + \
               ([("Gestopt" if project.gestopt else "Proefrun", f"alleen de eerste {project.proef_s / 60:.0f} minuten van de video zijn verwerkt")]
                if project.proef_s else []) + [("Tijdbasis", project.tijd_uitleg or f"{project.fps:g} beelden per seconde (bestand)"),
                ("Snelheidsijking", (f"wegmarkering over {c.y_max - c.y_min:.0f} m, {c.controle}; schaalfout "
                                     f"±{c.rel_fout * 196:.1f}% (95%)".replace(".", ",")) if c else "geen (snelheid niet gemeten)")]
    keuze = project.telkeuze.omschrijving()
    if keuze:
        ws["A6"], ws["B6"] = "Telkeuze", "; ".join(keuze) + f". Daardoor niet meegeteld: {sum(1 for e in events if e.buiten)}"
        ws["A6"].font = ws["B6"].font = _letter(bold=True, color="C00000")
    n = len(CATEGORIES)
    _header(ws, 7, ["Stroom", "Totaal"] + CATEGORIES)
    tally = Tally((e.stream, e.category) for e in valid)
    streams = sorted({e.stream for e in valid})
    r = 8
    for st in streams:
        ws.cell(row=r, column=1, value=st)
        ws.cell(row=r, column=2, value=f"=SUM(C{r}:{get_column_letter(n + 2)}{r})").font = _letter(bold=True)
        for c, k in enumerate(CATEGORIES, 3):
            ws.cell(row=r, column=c, value=tally[(st, k)])
        r += 1
    ws.cell(row=r, column=1, value="Totaal").font = _letter(bold=True)
    if streams:
        for c in range(2, len(CATEGORIES) + 3):
            L = get_column_letter(c)
            ws.cell(row=r, column=c, value=f"=SUM({L}8:{L}{r - 1})").font = _letter(bold=True)
    _widths(ws, [34] + [14] * (len(CATEGORIES) + 1))
    ws.row_dimensions[7].height = 48
    geteld = {e.category for e in valid}
    if geteld and _verberg_lege(ws, 3, geteld):
        herkomst.append(("Voertuigsoorten", "soorten die niet voorkwamen zijn verborgen; maak de kolommen zichtbaar om ze te zien"))
    for i, (naam, uitleg) in enumerate(herkomst, r + 2):
        ws.cell(row=i, column=1, value=naam).font = _letter(color="6E6E73")
        ws.cell(row=i, column=2, value=uitleg).font = _letter(color="6E6E73")

    wi = wb.create_sheet("Per interval")
    _header(wi, 1, ["Interval", "Stroom", "Totaal"] + CATEGORIES)
    per = Tally((_interval_label(project, e.time_s), e.stream, e.category) for e in valid)
    order: dict[str, int] = {}
    for e in sorted(valid, key=lambda e: e.time_s):
        order.setdefault(_interval_label(project, e.time_s), len(order))
    keys = sorted({(iv, st) for iv, st, _ in per}, key=lambda k: (order[k[0]], k[1]))
    for r, (iv, st) in enumerate(keys, 2):
        wi.cell(row=r, column=1, value=iv)
        wi.cell(row=r, column=2, value=st)
        wi.cell(row=r, column=3, value=f"=SUM(D{r}:{get_column_letter(n + 3)}{r})").font = _letter(bold=True)
        for c, k in enumerate(CATEGORIES, 4):
            wi.cell(row=r, column=c, value=per[(iv, st, k)])
    _widths(wi, [18, 34] + [14] * (len(CATEGORIES) + 1))
    wi.row_dimensions[1].height = 48
    wi.freeze_panes = "D2"
    if geteld:
        _verberg_lege(wi, 4, geteld)

    _turn_sheets(wb, project, valid)
    _lane_sheet(wb, project, valid)
    if any(e.kmh is not None for e in valid):
        _speed_sheet(wb, project, valid)

    wt = wb.create_sheet("Tellingen")
    _header(wt, 1, ["Nr", "Tijdstip", "Tijd in video (s)", "Stroom", "Categorie", "Categorie automatisch",
                    "Zekerheid", "Twijfel", "Reden", "Status", "Snapshot", "Snelheid (km/h)", "Marge ± (km/h)",
                    "NDW 5 lengteklassen", "NDW 3 lengteklassen", "RDW-categorie"])
    for r, e in enumerate(events, 2):
        row = [e.id, project.clock(e), round(e.time_s, 1), e.stream, e.category, e.category_auto,
               e.confidence, "ja" if e.doubt else "", "; ".join(e.reasons),
               f"niet meegeteld: {e.buiten}" if e.buiten else e.status, e.snapshot, e.kmh, e.kmh_marge,
               *_ndw(e.category)[:2], cat.RDW.get(e.category, "")]
        for c, v in enumerate(row, 1):
            wt.cell(row=r, column=c, value=v)
        if e.snapshot:
            cell = wt.cell(row=r, column=11)
            cell.hyperlink = _link(project, e.snapshot)
            cell.font = _letter(color="0563C1", underline="single")
        fill = GONE if not e.counted else DOUBT if e.open_twijfel else None
        if fill:
            for c in range(1, len(row) + 1):
                wt.cell(row=r, column=c).fill = fill
    _widths(wt, [6, 20, 12, 30, 18, 20, 10, 8, 40, 14, 26, 12, 12, 36, 34, 24])
    wt.freeze_panes = "A2"
    wt.auto_filter.ref = f"A1:P{max(1, len(events) + 1)}"

    raw = raw_rows(project)
    _raw_sheet(wb, raw, projects=[project] * len(raw))
    _ndw_sheet(wb, project, valid)
    _bundles(wb, valid)
    _classes(wb)
    wb.save(path)
    return path


def _ndw(klasse: str) -> tuple[str, str, str]:
    """(NDW 5 lengteklassen, NDW 3 lengteklassen, waarop bepaald) van een klasse. De lengte van een voertuig wordt niet
    gemeten: de lengteklasse volgt uit de voertuigsoort. Langzaam verkeer heeft geen NDW-klasse."""
    if klasse not in cat.NDW:
        return "", "", ""
    return (cat.NDW_NAMES[cat.NDW[klasse]], cat.NDW3_NAMES[cat.NDW3[klasse]],
            "voertuigsoort" if cat.NDW[klasse] else "")


def _ndw_sheet(wb, project: Project, valid) -> None:
    """Tabblad met per interval en stroom de aantallen in de lengteklassen van een NDW-meetlus. Langzaam verkeer telt een
    lus niet; het staat apart en zit niet in het NDW-totaal."""
    ws = wb.create_sheet("NDW per interval")
    vijf, drie = cat.NDW_NAMES[1:], cat.NDW3_NAMES[1:]
    _header(ws, 1, ["Interval", "Stroom", "Totaal NDW"] + vijf + [f"In drie klassen: {n}" for n in drie]
            + ["Buiten NDW: langzaam verkeer"])
    per: dict = {}
    for e in sorted((e for e in valid if e.category in cat.NDW), key=lambda e: e.time_s):
        per.setdefault(_interval_label(project, e.time_s), {}).setdefault(e.stream, Tally())[cat.NDW[e.category]] += 1
    r = 2
    for iv, stromen in per.items():
        for st, t in sorted(stromen.items()):
            row = [iv, st, f"=SUM(D{r}:H{r})", *(t[k] for k in range(1, 6)), f"=D{r}+E{r}", f"=F{r}+G{r}", f"=H{r}", t[0]]
            for c, v in enumerate(row, 1):
                ws.cell(row=r, column=c, value=v)
            r += 1
    _widths(ws, [18, 34, 12] + [20] * 9)
    ws.row_dimensions[1].height = 48
    ws.freeze_panes = "D2"
    ws.auto_filter.ref = f"A1:L{max(1, r - 1)}"


def _bundles(wb, valid) -> None:
    """Tabblad met de fijne klassen gebundeld naar NDW-lengteklasse, de driedeling en de oude 9 categorieën."""
    ws = wb.create_sheet("Bundelingen")
    streams = sorted({e.stream for e in valid})
    r = 1
    blocks = (("NDW 5 lengteklassen", cat.NDW_NAMES, lambda c: cat.NDW_NAMES[cat.NDW[c]]),
              ("NDW 3 lengteklassen", cat.NDW3_NAMES, lambda c: cat.NDW3_NAMES[cat.NDW3[c]]),
              ("Driedeling", cat.THREE_NAMES, lambda c: cat.THREE_NAMES[cat.THREE[c]]),
              ("Categorieën van versie 1", cat.OLD_NAMES, lambda c: cat.OLD[c]))
    for title, names, key in blocks:
        ws.cell(row=r, column=1, value=title).font = _letter(bold=True, size=12)
        _header(ws, r + 1, ["Stroom"] + names + ["Totaal"])
        ws.row_dimensions[r + 1].height = 48
        tally = Tally((e.stream, key(e.category)) for e in valid if e.category in cat.NDW)
        first = r + 2
        r = first
        for st in streams:
            ws.cell(row=r, column=1, value=st)
            for c, k in enumerate(names, 2):
                ws.cell(row=r, column=c, value=tally[(st, k)])
            ws.cell(row=r, column=len(names) + 2, value=f"=SUM(B{r}:{get_column_letter(len(names) + 1)}{r})")
            r += 1
        ws.cell(row=r, column=1, value="Totaal").font = _letter(bold=True)
        if streams:
            for c in range(2, len(names) + 3):
                L = get_column_letter(c)
                ws.cell(row=r, column=c, value=f"=SUM({L}{first}:{L}{r - 1})").font = _letter(bold=True)
        r += 3
    _widths(ws, [34] + [18] * 10)


def _classes(wb) -> None:
    """Tabblad dat per klasse uitlegt wat erin valt en waarnaar hij gebundeld wordt."""
    ws = wb.create_sheet("Klassen")
    _header(ws, 1, ["Klasse", "Wat valt erin", "Groep", "RDW-categorieën", "NDW 5 lengteklassen",
                    "NDW 3 lengteklassen", "Driedeling",
                    "Categorie versie 1"])
    for r, c in enumerate(CATEGORIES, 2):
        row = [c, cat.DESCRIPTIONS[c], cat.GROUP[c], cat.RDW[c], *_ndw(c)[:2],
               cat.THREE_NAMES[cat.THREE[c]], cat.OLD[c]]
        for col, v in enumerate(row, 1):
            ws.cell(row=r, column=col, value=v).alignment = Alignment(wrap_text=True, vertical="top")
    _widths(ws, [26, 70, 22, 34, 36, 34, 18, 20])


def _matrix(ws, row: int, title: str, arms: list[str], tally) -> int:
    """Schrijft één herkomst-bestemmingstabel (rijen = herkomst, kolommen = bestemming). Geeft de volgende vrije rij."""
    ws.cell(row=row, column=1, value=title).font = _letter(bold=True, size=12)
    _header(ws, row + 1, ["Van \\ naar"] + arms + ["Totaal"])
    r = row + 2
    last = get_column_letter(len(arms) + 1)
    for a in arms:
        ws.cell(row=r, column=1, value=a).font = _letter(bold=True)
        for c, b in enumerate(arms, 2):
            ws.cell(row=r, column=c, value=tally[(a, b)])
        ws.cell(row=r, column=len(arms) + 2, value=f"=SUM(B{r}:{last}{r})")
        r += 1
    ws.cell(row=r, column=1, value="Totaal").font = _letter(bold=True)
    for c in range(2, len(arms) + 3):
        L = get_column_letter(c)
        ws.cell(row=r, column=c, value=f"=SUM({L}{row + 2}:{L}{r - 1})").font = _letter(bold=True)
    return r + 2


def _turn_sheets(wb, project: Project, valid):
    """Kruispunt of rotonde: herkomst-bestemmingstabellen (totaal en per categorie) en de bewegingen per interval."""
    turns = [(e, split_stream(e.stream)) for e in valid]
    turns = [(e, od) for e, od in turns if od]
    if not turns:
        return
    arms = [l.name for l in project.lines if any(l.name in od for _, od in turns)]
    arms += sorted({a for _, od in turns for a in od} - set(arms))
    ws = wb.create_sheet("Afslagbewegingen")
    row = _matrix(ws, 1, "Alle voertuigen", arms, Tally(od for _, od in turns))
    for k in CATEGORIES:
        tally = Tally(od for e, od in turns if e.category == k)
        if tally:
            row = _matrix(ws, row, k, arms, tally)
    _widths(ws, [22] + [12] * (len(arms) + 1))

    wi = wb.create_sheet("Afslag per interval")
    _header(wi, 1, ["Interval", "Van", "Naar"] + CATEGORIES + ["Totaal"])
    per = Tally((_interval_label(project, e.time_s), od[0], od[1], e.category) for e, od in turns)
    order: dict[str, int] = {}
    for e, _ in sorted(turns, key=lambda t: t[0].time_s):
        order.setdefault(_interval_label(project, e.time_s), len(order))
    rank = {a: i for i, a in enumerate(arms)}
    keys = sorted({k[:3] for k in per}, key=lambda k: (order[k[0]], rank[k[1]], rank[k[2]]))
    for r, (iv, a, b) in enumerate(keys, 2):
        for c, v in enumerate((iv, a, b), 1):
            wi.cell(row=r, column=c, value=v)
        for c, k in enumerate(CATEGORIES, 4):
            wi.cell(row=r, column=c, value=per[(iv, a, b, k)])
        wi.cell(row=r, column=len(CATEGORIES) + 4, value=f"=SUM(D{r}:{get_column_letter(len(CATEGORIES) + 3)}{r})")
    _widths(wi, [18, 16, 16] + [14] * (len(CATEGORIES) + 1))
    wi.row_dimensions[1].height = 32
    wi.freeze_panes = "D2"
    wi.auto_filter.ref = f"A1:{get_column_letter(len(CATEGORIES) + 4)}{max(1, len(keys) + 1)}"


def _lane_sheet(wb, project: Project, valid):
    """Per tellijn met stroken: het aantal voertuigen per strook en richting, per categorie."""
    lijnen = [(l.name, project.telkeuze.stroken[l.name]) for l in project.lines
              if l.name in project.telkeuze.stroken and project.telkeuze.stroken[l.name].grenzen]
    if not lijnen:
        return
    ws = wb.create_sheet("Per strook")
    _header(ws, 1, ["Tellijn", "Strook", "Stroom"] + CATEGORIES + ["Totaal", "Waarvan strook onzeker"])
    n = len(CATEGORIES)
    r = 2
    for naam, stroken in lijnen:
        evs = [e for e in valid if naam in e.stroken]
        for nr in range(1, stroken.aantal + 1):
            own = [e for e in evs if e.stroken[naam] == nr]
            for st in sorted({e.stream for e in own}) or [""]:
                rij = [e for e in own if e.stream == st]
                tally = Tally(e.category for e in rij)
                waarden = [naam, nr, st or ("telt niet mee" if nr in stroken.uit else "geen voertuigen")]
                waarden += [tally[k] for k in CATEGORIES]
                waarden += [f"=SUM(D{r}:{get_column_letter(n + 3)}{r})", sum(e.strook_onzeker for e in rij)]
                for c, v in enumerate(waarden, 1):
                    ws.cell(row=r, column=c, value=v)
                r += 1
    _widths(ws, [16, 8, 26] + [14] * (n + 2))
    ws.row_dimensions[1].height = 48
    ws.freeze_panes = "D2"


SPEED_BINS = list(range(0, 160, 10))


def _speed_sheet(wb, project: Project, valid):
    """Per stroom en categorie: aantal gemeten, gemiddelde, V50, V85 en de verdeling per 10 km/h."""
    ws = wb.create_sheet("Snelheid", 1)
    ws["A1"] = "Snelheid per stroom"
    ws["A1"].font = _letter(bold=True, size=14)
    ws["A2"] = ("V85 = de snelheid die 85% van de voertuigen niet overschrijdt. Alleen voertuigen die binnen het "
                "geijkte stuk weg zijn gevolgd hebben een snelheid. Marge per voertuig staat in het blad Tellingen.")
    head = ["Stroom", "Categorie", "Geteld", "Met snelheid", "Gemiddeld", "V50", "V85", "Max", "Gem. marge ±"]
    bins = [f"{a}-{a + 10}" for a in SPEED_BINS] + [f"{SPEED_BINS[-1] + 10}+"]
    _header(ws, 4, head + bins)
    groups: dict = {}
    for e in valid:
        groups.setdefault((e.stream, "Alle"), []).append(e)
        groups.setdefault((e.stream, e.category), []).append(e)
    r = 5
    for (st, klasse), evs in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1] != "Alle", kv[0][1])):
        v = np.array([e.kmh for e in evs if e.kmh is not None])
        m = [e.kmh_marge for e in evs if e.kmh is not None]
        row = [st, klasse, len(evs), len(v)]
        row += ([round(float(v.mean()), 1), round(float(np.percentile(v, 50)), 1), round(float(np.percentile(v, 85)), 1),
                 round(float(v.max()), 1), round(float(np.mean(m)), 1)] if len(v) else [None] * 5)
        hist = np.histogram(v, bins=SPEED_BINS + [SPEED_BINS[-1] + 10, 1000])[0] if len(v) else [0] * len(bins)
        row += [int(x) for x in hist]
        for c, val in enumerate(row, 1):
            cell = ws.cell(row=r, column=c, value=val)
            if klasse == "Alle":
                cell.font = _letter(bold=True)
        r += 1
    _widths(ws, [30, 18, 9, 12, 11, 8, 8, 8, 12] + [8] * len(bins))
    ws.row_dimensions[4].height = 32
    ws.freeze_panes = "C5"


# Kolommen van de ruwe data: één rij per passage, alles wat het programma van die passage weet. Bedoeld als
# bron voor draaitabellen; de namen zijn kort, uniek en zonder spaties, en veranderen niet tussen versies.
RAW_COLUMNS = [
    "nr", "video", "tijdstip", "datum", "weekdag", "uur", "interval", "tijd_in_video_s", "beeldnummer",
    "stroom", "tellijn", "richting", "herkomst", "bestemming",
    "klasse", "klasse_automatisch", "zekerheid", "groep", "rdw", "ndw_lengteklasse", "driedeling", "categorie_v1",
    "snelheid_kmh", "marge_kmh",
    "telt_mee", "status", "twijfel", "reden",
    "dag_nacht", "gezien_door", "model",
    "track_id", "beeld_eerste", "beeld_laatste", "kader_x1", "kader_y1", "kader_x2", "kader_y2",
    "snapshot", "uitsnede",
    "strook", "strook_onzeker", "buiten_telkeuze",
    "locatie", "camera", "stroom_automatisch",
    "ndw_3_lengteklassen", "ndw_bepaald_op",
]
RAW_WIDTHS = {"video": 28, "tijdstip": 19, "datum": 11, "interval": 17, "stroom": 24, "klasse": 22,
              "klasse_automatisch": 22, "groep": 20, "rdw": 24, "ndw_lengteklasse": 36, "ndw_3_lengteklassen": 34, "driedeling": 16,
              "categorie_v1": 16, "reden": 44, "model": 10, "snapshot": 30, "uitsnede": 22}
WEEKDAYS = ["maandag", "dinsdag", "woensdag", "donderdag", "vrijdag", "zaterdag", "zondag"]


def _split(stream: str) -> tuple[str, str, str, str]:
    """(tellijn, richting, herkomst, bestemming) uit een stroomnaam: 'A (heen)' of 'Noord → Oost'."""
    od = split_stream(stream)
    if od:
        return "", "", od[0], od[1]
    if stream.endswith(")") and " (" in stream:
        line, way = stream[:-1].rsplit(" (", 1)
        return line, way, "", ""
    return stream, "", "", ""


def raw_rows(project: Project) -> list[list]:
    """De ruwe data van één video: per passage een rij met de waarden van RAW_COLUMNS (getallen en tijdstippen
    als echte getallen en tijdstippen). Verwijderde tellingen staan er ook in, met telt_mee = nee."""
    from .nachtlicht import LIGHT_HINT
    start = project.start_dt()
    video = Path(project.video).name
    rows = []
    for e in project.events:
        t = start + timedelta(seconds=e.time_s) if start else None
        line, way, origin, dest = _split(e.stream)
        k = e.category
        known = k in cat.NDW
        box = list(e.box) + [None] * 4
        lamps = e.track_id < 0 or LIGHT_HINT in e.reasons
        rows.append([
            e.id, video, t.replace(microsecond=0) if t else None, t.date() if t else None,
            WEEKDAYS[t.weekday()] if t else None, t.hour if t else int(e.time_s // 3600),
            _interval_label(project, e.time_s), round(e.time_s, 2), e.frame,
            e.stream, line, way, origin, dest,
            k, e.category_auto, round(e.confidence, 3), cat.GROUP.get(k, ""), cat.RDW.get(k, ""),
            _ndw(k)[0], cat.THREE_NAMES[cat.THREE[k]] if known else "",
            cat.OLD.get(k, ""), e.kmh, e.kmh_marge,
            "ja" if e.counted else "nee", e.status, "ja" if e.doubt else "nee", "; ".join(e.reasons),
            "nacht" if e.dark else "dag", "lampen" if lamps else "model", e.model,
            e.track_id, e.frame_start, e.frame_end, *box[:4],
            e.snapshot.replace("\\", "/"), e.crop.replace("\\", "/"),
            ", ".join(str(n) if len(e.stroken) == 1 else f"{k}: {n}" for k, n in e.stroken.items()),
            "ja" if e.strook_onzeker else "nee", e.buiten,
            project.locatie, project.camera, e.stroom_auto or e.stream,
            *_ndw(k)[1:],
        ])
    return rows


def _raw_sheet(wb, rows: list[list], title: str = "Ruwe data", projects: list | None = None):
    """Tabblad met de ruwe data als Excel-tabel, zodat Invoegen > Draaitabel hem direct als bron pakt.
    `projects` (één per rij) maakt van de kolommen snapshot en uitsnede klikbare koppelingen."""
    from openpyxl.worksheet.table import Table, TableStyleInfo
    ws = wb.create_sheet(title)
    ws.append(RAW_COLUMNS)
    when, day = RAW_COLUMNS.index("tijdstip") + 1, RAW_COLUMNS.index("datum") + 1
    for r, row in enumerate(rows, 2):
        ws.append(row)
        ws.cell(row=r, column=when).number_format = "dd-mm-yyyy hh:mm:ss"
        ws.cell(row=r, column=day).number_format = "dd-mm-yyyy"
        for name in ("snapshot", "uitsnede") if projects else ():
            cell = ws.cell(row=r, column=RAW_COLUMNS.index(name) + 1)
            if cell.value:
                cell.hyperlink = _link(projects[r - 2], cell.value)
                cell.font = _letter(color="0563C1", underline="single")
    for i, name in enumerate(RAW_COLUMNS, 1):
        ws.column_dimensions[get_column_letter(i)].width = RAW_WIDTHS.get(name, max(9, len(name) + 3))
    ws.freeze_panes = "B2"
    if rows:     # een Excel-tabel zonder rijen is ongeldig
        table = Table(displayName="RuweData", ref=f"A1:{get_column_letter(len(RAW_COLUMNS))}{len(rows) + 1}")
        table.tableStyleInfo = TableStyleInfo(name="TableStyleLight9", showRowStripes=True)
        ws.add_table(table)
    return ws


def _csv_value(v) -> str:
    """Zoals Nederlandse Excel het leest: komma als decimaalteken, datum als dag-maand-jaar."""
    if v is None:
        return ""
    if isinstance(v, datetime):
        return v.strftime("%d-%m-%Y %H:%M:%S")
    if isinstance(v, date):
        return v.strftime("%d-%m-%Y")
    if isinstance(v, float):
        return f"{v:.3f}".rstrip("0").rstrip(".").replace(".", ",")
    return str(v)


def _write_csv(path: Path, rows: list[list]) -> Path:
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(RAW_COLUMNS)
        w.writerows([_csv_value(v) for v in row] for row in rows)
    return path


def export_csv(project: Project, path: str | Path) -> Path:
    """De ruwe data van één video als CSV (puntkomma-gescheiden, leesbaar voor Excel)."""
    return _write_csv(Path(path), raw_rows(project))


def export_raw_all(projects: list[Project], path: str | Path) -> Path:
    """Eén totaalbestand met de ruwe data van alle verwerkte video's onder elkaar (kolom `video` zegt welke).
    Met de extensie .xlsx een Excel-bestand met het tabblad "Ruwe data", anders CSV. De nummering loopt per
    video; `video` + `nr` samen zijn uniek."""
    path = Path(path)
    per = [(p, raw_rows(p)) for p in projects if p.processed]
    rows = [r for _, rr in per for r in rr]
    if path.suffix.lower() != ".xlsx":
        return _write_csv(path, rows)
    wb = Workbook()
    wb.remove(wb.active)
    _raw_sheet(wb, rows, projects=[p for p, rr in per for _ in rr])
    wb.save(path)
    return path
