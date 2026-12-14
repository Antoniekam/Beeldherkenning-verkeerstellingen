"""Export naar Excel en CSV. Verwijderde tellingen tellen niet mee, maar blijven wel zichtbaar."""
from __future__ import annotations

import csv
from collections import Counter as Tally
import numpy as np
from datetime import timedelta
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from . import categories as cat
from .categories import CATEGORIES
from .kruispunt import split_stream
from .project import Project

HEAD = PatternFill("solid", fgColor="1F3864")
DOUBT = PatternFill("solid", fgColor="FFF2CC")
GONE = PatternFill("solid", fgColor="E7E6E6")


def _header(ws, row, values):
    for c, v in enumerate(values, 1):
        cell = ws.cell(row=row, column=c, value=v)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = HEAD
        cell.alignment = Alignment(horizontal="center", wrap_text=True)


def _widths(ws, widths):
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w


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
    ws["A1"].font = Font(bold=True, size=14)
    ws["A2"], ws["B2"] = "Video", Path(project.video).name
    ws["A3"], ws["B3"] = "Start opname", project.start_dt().strftime("%d-%m-%Y %H:%M:%S") if project.start else "onbekend"
    todo = sum(1 for e in valid if e.doubt and e.status == "auto")
    ws["A4"], ws["B4"] = "Twijfelgevallen nog te controleren", todo
    ws["A5"], ws["B5"] = "Handmatig gecorrigeerd", sum(1 for e in events if e.status in ("gecorrigeerd", "verwijderd"))
    ws["D2"], ws["E2"] = "Tijdbasis", project.tijd_uitleg or f"{project.fps:g} beelden per seconde (bestand)"
    c = project.ijking
    ws["D3"], ws["E3"] = "Snelheidsijking", (f"wegmarkering over {c.y_max - c.y_min:.0f} m, {c.controle}; schaalfout "
                                             f"±{c.rel_fout * 196:.1f}% (95%)".replace(".", ",")) if c else "geen (snelheid niet gemeten)"
    _header(ws, 7, ["Stroom"] + CATEGORIES + ["Totaal"])
    tally = Tally((e.stream, e.category) for e in valid)
    streams = sorted({e.stream for e in valid})
    r = 8
    for st in streams:
        ws.cell(row=r, column=1, value=st)
        for c, k in enumerate(CATEGORIES, 2):
            ws.cell(row=r, column=c, value=tally[(st, k)])
        ws.cell(row=r, column=len(CATEGORIES) + 2, value=f"=SUM(B{r}:{get_column_letter(len(CATEGORIES) + 1)}{r})")
        r += 1
    ws.cell(row=r, column=1, value="Totaal").font = Font(bold=True)
    if streams:
        for c in range(2, len(CATEGORIES) + 3):
            L = get_column_letter(c)
            ws.cell(row=r, column=c, value=f"=SUM({L}8:{L}{r - 1})").font = Font(bold=True)
    _widths(ws, [34] + [14] * (len(CATEGORIES) + 1))
    ws.row_dimensions[7].height = 48

    wi = wb.create_sheet("Per interval")
    _header(wi, 1, ["Interval", "Stroom"] + CATEGORIES + ["Totaal"])
    per = Tally((_interval_label(project, e.time_s), e.stream, e.category) for e in valid)
    order: dict[str, int] = {}
    for e in sorted(valid, key=lambda e: e.time_s):
        order.setdefault(_interval_label(project, e.time_s), len(order))
    keys = sorted({(iv, st) for iv, st, _ in per}, key=lambda k: (order[k[0]], k[1]))
    for r, (iv, st) in enumerate(keys, 2):
        wi.cell(row=r, column=1, value=iv)
        wi.cell(row=r, column=2, value=st)
        for c, k in enumerate(CATEGORIES, 3):
            wi.cell(row=r, column=c, value=per[(iv, st, k)])
        wi.cell(row=r, column=len(CATEGORIES) + 3, value=f"=SUM(C{r}:{get_column_letter(len(CATEGORIES) + 2)}{r})")
    _widths(wi, [18, 34] + [14] * (len(CATEGORIES) + 1))
    wi.row_dimensions[1].height = 48
    wi.freeze_panes = "C2"

    _turn_sheets(wb, project, valid)
    if any(e.kmh is not None for e in valid):
        _speed_sheet(wb, project, valid)

    wt = wb.create_sheet("Tellingen")
    _header(wt, 1, ["Nr", "Tijdstip", "Tijd in video (s)", "Stroom", "Categorie", "Categorie automatisch",
                    "Zekerheid", "Twijfel", "Reden", "Status", "Snapshot", "Snelheid (km/h)", "Marge ± (km/h)"])
    for r, e in enumerate(events, 2):
        row = [e.id, project.clock(e), round(e.time_s, 1), e.stream, e.category, e.category_auto,
               e.confidence, "ja" if e.doubt else "", "; ".join(e.reasons), e.status, e.snapshot, e.kmh, e.kmh_marge]
        for c, v in enumerate(row, 1):
            wt.cell(row=r, column=c, value=v)
        if e.snapshot:
            cell = wt.cell(row=r, column=11)
            cell.hyperlink = e.snapshot.replace("\\", "/")
            cell.font = Font(color="0563C1", underline="single")
        fill = GONE if not e.counted else DOUBT if (e.doubt and e.status == "auto") else None
        if fill:
            for c in range(1, 14):
                wt.cell(row=r, column=c).fill = fill
    _widths(wt, [6, 20, 12, 30, 18, 20, 10, 8, 40, 14, 26, 12, 12])
    wt.freeze_panes = "A2"
    wt.auto_filter.ref = f"A1:M{max(1, len(events) + 1)}"

    _bundles(wb, valid)
    _classes(wb)
    wb.save(path)
    return path


def _bundles(wb, valid) -> None:
    """Tabblad met de fijne klassen gebundeld naar NDW-lengteklasse, de driedeling en de oude 9 categorieën."""
    ws = wb.create_sheet("Bundelingen")
    streams = sorted({e.stream for e in valid})
    r = 1
    blocks = (("NDW-lengteklassen", cat.NDW_NAMES, lambda c: cat.NDW_NAMES[cat.NDW[c]]),
              ("Driedeling", cat.THREE_NAMES, lambda c: cat.THREE_NAMES[cat.THREE[c]]),
              ("Categorieën van versie 1", cat.OLD_NAMES, lambda c: cat.OLD[c]))
    for title, names, key in blocks:
        ws.cell(row=r, column=1, value=title).font = Font(bold=True, size=12)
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
        ws.cell(row=r, column=1, value="Totaal").font = Font(bold=True)
        if streams:
            for c in range(2, len(names) + 3):
                L = get_column_letter(c)
                ws.cell(row=r, column=c, value=f"=SUM({L}{first}:{L}{r - 1})").font = Font(bold=True)
        r += 3
    _widths(ws, [34] + [18] * 10)


def _classes(wb) -> None:
    """Tabblad dat per klasse uitlegt wat erin valt en waarnaar hij gebundeld wordt."""
    ws = wb.create_sheet("Klassen")
    _header(ws, 1, ["Klasse", "Wat valt erin", "Groep", "RDW-categorieën", "NDW-lengteklasse", "Driedeling",
                    "Categorie versie 1"])
    for r, c in enumerate(CATEGORIES, 2):
        row = [c, cat.DESCRIPTIONS[c], cat.GROUP[c], cat.RDW[c], cat.NDW_NAMES[cat.NDW[c]],
               cat.THREE_NAMES[cat.THREE[c]], cat.OLD[c]]
        for col, v in enumerate(row, 1):
            ws.cell(row=r, column=col, value=v).alignment = Alignment(wrap_text=True, vertical="top")
    _widths(ws, [26, 70, 22, 34, 34, 18, 20])


def _matrix(ws, row: int, title: str, arms: list[str], tally) -> int:
    """Schrijft één herkomst-bestemmingstabel (rijen = herkomst, kolommen = bestemming). Geeft de volgende vrije rij."""
    ws.cell(row=row, column=1, value=title).font = Font(bold=True, size=12)
    _header(ws, row + 1, ["Van \\ naar"] + arms + ["Totaal"])
    r = row + 2
    last = get_column_letter(len(arms) + 1)
    for a in arms:
        ws.cell(row=r, column=1, value=a).font = Font(bold=True)
        for c, b in enumerate(arms, 2):
            ws.cell(row=r, column=c, value=tally[(a, b)])
        ws.cell(row=r, column=len(arms) + 2, value=f"=SUM(B{r}:{last}{r})")
        r += 1
    ws.cell(row=r, column=1, value="Totaal").font = Font(bold=True)
    for c in range(2, len(arms) + 3):
        L = get_column_letter(c)
        ws.cell(row=r, column=c, value=f"=SUM({L}{row + 2}:{L}{r - 1})").font = Font(bold=True)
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


SPEED_BINS = list(range(0, 160, 10))


def _speed_sheet(wb, project: Project, valid):
    """Per stroom en categorie: aantal gemeten, gemiddelde, V50, V85 en de verdeling per 10 km/h."""
    ws = wb.create_sheet("Snelheid", 1)
    ws["A1"] = "Snelheid per stroom"
    ws["A1"].font = Font(bold=True, size=14)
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
                cell.font = Font(bold=True)
        r += 1
    _widths(ws, [30, 18, 9, 12, 11, 8, 8, 8, 12] + [8] * len(bins))
    ws.row_dimensions[4].height = 32
    ws.freeze_panes = "C5"


def export_csv(project: Project, path: str | Path) -> Path:
    path = Path(path)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["nr", "tijdstip", "tijd_in_video_s", "stroom", "categorie", "categorie_automatisch",
                    "zekerheid", "twijfel", "reden", "status", "snapshot", "snelheid_kmh", "marge_kmh"])
        num = lambda v: "" if v is None else f"{v:.1f}".replace(".", ",")
        for e in project.events:
            w.writerow([e.id, project.clock(e), f"{e.time_s:.1f}", e.stream, e.category, e.category_auto,
                        f"{e.confidence:.2f}".replace(".", ","), "ja" if e.doubt else "nee", "; ".join(e.reasons),
                        e.status, e.snapshot, num(e.kmh), num(e.kmh_marge)])
    return path
