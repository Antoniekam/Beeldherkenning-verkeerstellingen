"""Export naar Excel en CSV. Verwijderde tellingen tellen niet mee, maar blijven wel zichtbaar."""
from __future__ import annotations

import csv
from collections import Counter as Tally
from datetime import timedelta
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from . import categories as cat
from .categories import CATEGORIES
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

    wt = wb.create_sheet("Tellingen")
    _header(wt, 1, ["Nr", "Tijdstip", "Tijd in video (s)", "Stroom", "Categorie", "Categorie automatisch",
                    "Zekerheid", "Twijfel", "Reden", "Status", "Snapshot"])
    for r, e in enumerate(events, 2):
        row = [e.id, project.clock(e), round(e.time_s, 1), e.stream, e.category, e.category_auto,
               e.confidence, "ja" if e.doubt else "", "; ".join(e.reasons), e.status, e.snapshot]
        for c, v in enumerate(row, 1):
            wt.cell(row=r, column=c, value=v)
        if e.snapshot:
            cell = wt.cell(row=r, column=11)
            cell.hyperlink = e.snapshot.replace("\\", "/")
            cell.font = Font(color="0563C1", underline="single")
        fill = GONE if not e.counted else DOUBT if (e.doubt and e.status == "auto") else None
        if fill:
            for c in range(1, 12):
                wt.cell(row=r, column=c).fill = fill
    _widths(wt, [6, 20, 12, 30, 18, 20, 10, 8, 40, 14, 26])
    wt.freeze_panes = "A2"
    wt.auto_filter.ref = f"A1:K{max(1, len(events) + 1)}"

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


def export_csv(project: Project, path: str | Path) -> Path:
    path = Path(path)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["nr", "tijdstip", "tijd_in_video_s", "stroom", "categorie", "categorie_automatisch",
                    "zekerheid", "twijfel", "reden", "status", "snapshot"])
        for e in project.events:
            w.writerow([e.id, project.clock(e), f"{e.time_s:.1f}", e.stream, e.category, e.category_auto,
                        f"{e.confidence:.2f}".replace(".", ","), "ja" if e.doubt else "nee", "; ".join(e.reasons),
                        e.status, e.snapshot])
    return path
