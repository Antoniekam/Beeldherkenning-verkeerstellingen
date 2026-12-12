"""Hoofdvenster: 1. Instellen, 2. Verwerken, 3. Controleren en exporteren."""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QDateTime, QPointF, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QKeySequence, QPainter, QPen, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDateTimeEdit, QFileDialog, QFormLayout, QGridLayout, QGroupBox,
    QHBoxLayout, QHeaderView, QInputDialog, QLabel, QListWidget, QMainWindow, QMessageBox, QProgressBar,
    QPushButton, QSlider, QSplitter, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)

from .. import export, pipeline, training
from ..categories import CATEGORIES, DESCRIPTIONS
from ..counting import CountLine
from ..detector import MODEL_LABELS, Detector
from ..project import Project

LINE_COLORS = ["#ff4d4d", "#33cc66", "#3399ff", "#ffaa00", "#cc66ff", "#00cccc", "#ff66aa", "#aaaa00"]
STYLE = """
QWidget { font-size: 10.5pt; }
QPushButton { padding: 7px 14px; }
QPushButton#primary { background: #1f6feb; color: white; font-weight: bold; border-radius: 4px; padding: 10px 18px; }
QPushButton#primary:disabled { background: #9db7de; }
QPushButton#danger { color: #b00020; }
QLabel#hint { color: #555; }
QLabel#big { font-size: 15pt; font-weight: bold; }
"""


def to_pixmap(frame: np.ndarray) -> QPixmap:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    return QPixmap.fromImage(QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy())


class LineCanvas(QWidget):
    """Toont een beeld uit de video. Sleep met de muis om een tellijn te tekenen."""
    lineDrawn = Signal(tuple, tuple)

    def __init__(self):
        super().__init__()
        self.pix: QPixmap | None = None
        self.lines: list[CountLine] = []
        self._drag = None
        self.setMinimumSize(640, 360)
        self.setCursor(Qt.CrossCursor)

    def set_frame(self, frame):
        self.pix = to_pixmap(frame)
        self.update()

    def _geom(self):
        s = min(self.width() / self.pix.width(), self.height() / self.pix.height())
        ox, oy = (self.width() - self.pix.width() * s) / 2, (self.height() - self.pix.height() * s) / 2
        return s, ox, oy

    def _to_img(self, pos):
        s, ox, oy = self._geom()
        x = min(max((pos.x() - ox) / s, 0), self.pix.width())
        y = min(max((pos.y() - oy) / s, 0), self.pix.height())
        return (round(x, 1), round(y, 1))

    def mousePressEvent(self, e):
        if self.pix and e.button() == Qt.LeftButton:
            p = self._to_img(e.position())
            self._drag = [p, p]

    def mouseMoveEvent(self, e):
        if self._drag:
            self._drag[1] = self._to_img(e.position())
            self.update()

    def mouseReleaseEvent(self, e):
        if self._drag:
            a, b = self._drag
            self._drag = None
            if abs(a[0] - b[0]) + abs(a[1] - b[1]) > 15:
                self.lineDrawn.emit(a, b)
            self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#202020"))
        if not self.pix:
            p.setPen(QColor("#bbbbbb"))
            p.drawText(self.rect(), Qt.AlignCenter, "Open eerst een video")
            return
        s, ox, oy = self._geom()
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.drawPixmap(int(ox), int(oy), int(self.pix.width() * s), int(self.pix.height() * s), self.pix)
        items = [(l.name, l.p1, l.p2, LINE_COLORS[i % len(LINE_COLORS)]) for i, l in enumerate(self.lines)]
        if self._drag:
            items.append(("", self._drag[0], self._drag[1], "#ffffff"))
        f = QFont()
        f.setBold(True)
        p.setFont(f)
        for name, a, b, color in items:
            A, B = QPointF(ox + a[0] * s, oy + a[1] * s), QPointF(ox + b[0] * s, oy + b[1] * s)
            p.setPen(QPen(QColor(color), 3))
            p.drawLine(A, B)
            # Pijl die richting 'heen' aangeeft (haaks op de lijn).
            mid = (A + B) / 2
            d = B - A
            n = max(1.0, (d.x() ** 2 + d.y() ** 2) ** 0.5)
            nx, ny = -d.y() / n, d.x() / n
            tip = QPointF(mid.x() + nx * 34, mid.y() + ny * 34)
            p.drawLine(mid, tip)
            for sgn in (1, -1):
                p.drawLine(tip, QPointF(tip.x() - nx * 10 + sgn * ny * 7, tip.y() - ny * 10 - sgn * nx * 7))
            if name:
                p.setPen(QColor("black"))
                p.drawText(A + QPointF(7, -5), name)
                p.setPen(QColor(color))
                p.drawText(A + QPointF(6, -6), name)
                p.drawText(tip + QPointF(6, 4), "heen")


class Worker(QThread):
    progress = Signal(object)
    done = Signal(float)
    failed = Signal(str)

    def __init__(self, project: Project):
        super().__init__()
        self.project = project
        self.stop = False
        self.device = ""

    def run(self):
        try:
            s = self.project.settings
            det = Detector(s.model, conf=min(s.confidence, 0.1))
            self.device = det.device_label
            speed = pipeline.run(self.project, self.progress.emit, lambda: self.stop, det)
            self.done.emit(speed)
        except Exception as e:  # tonen aan de gebruiker in plaats van stil stoppen
            self.failed.emit(str(e))


class ClipPlayer(QLabel):
    """Speelt in een lus de paar seconden video rond een telling af."""

    def __init__(self):
        super().__init__("Kies een telling in de lijst")
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(480, 300)
        self.setStyleSheet("background:#202020; color:#bbb;")
        self.cap = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.range = (0, 0)
        self.pos = 0
        self.box = None
        self.cross = 0

    def open(self, video: str):
        self.close_video()
        self.cap = cv2.VideoCapture(video)

    def close_video(self):
        self.timer.stop()
        if self.cap:
            self.cap.release()
            self.cap = None

    def show_event(self, ev, fps: float):
        if not self.cap:
            return
        a = max(0, min(ev.frame_start, ev.frame) - int(0.3 * fps), ev.frame - int(2.5 * fps))
        b = min(max(ev.frame_end, ev.frame) + int(0.3 * fps), ev.frame + int(2.5 * fps))
        self.range, self.box, self.cross = (a, max(b, a + 2)), ev.box, ev.frame
        self._seek()
        self.timer.start(int(1000 / max(1.0, fps)))

    def _seek(self):
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.range[0])
        self.pos = self.range[0]

    def _tick(self):
        if self.pos >= self.range[1]:
            self._seek()
        ok, frame = self.cap.read()
        if not ok:
            self._seek()
            return
        self.pos += 1
        if self.box:
            x1, y1, x2, y2 = (int(v) for v in self.box)
            near = abs(self.pos - self.cross) <= 3
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 255) if near else (150, 150, 150), 3 if near else 1)
            # Inzoomen op het gebied rond het voertuig, zodat het ook op een laptopscherm goed te zien is.
            h, w = frame.shape[:2]
            side = max(x2 - x1, y2 - y1) * 4 + 200
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            cw, ch = int(min(w, side * 1.6)), int(min(h, side))
            ax, ay = int(min(max(0, cx - cw // 2), w - cw)), int(min(max(0, cy - ch // 2), h - ch))
            frame = frame[ay:ay + ch, ax:ax + cw]
        pm = to_pixmap(np.ascontiguousarray(frame))
        self.setPixmap(pm.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Verkeerstelling")
        self.resize(1360, 820)
        self.project: Project | None = None
        self.worker: Worker | None = None
        self.visible_events: list = []

        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)
        self.tabs.addTab(self._build_setup(), "1. Instellen")
        self.tabs.addTab(self._build_run(), "2. Verwerken")
        self.tabs.addTab(self._build_review(), "3. Controleren en exporteren")
        self.tabs.setTabEnabled(1, False)
        self.tabs.setTabEnabled(2, False)
        self.setStyleSheet(STYLE)

    # ---------------------------------------------------------------- 1. Instellen
    def _build_setup(self):
        w = QWidget()
        lay = QHBoxLayout(w)
        left = QVBoxLayout()
        top = QHBoxLayout()
        b = QPushButton("Video openen…")
        b.setObjectName("primary")
        b.clicked.connect(self.open_video_dialog)
        self.video_label = QLabel("Nog geen video gekozen")
        top.addWidget(b)
        top.addWidget(self.video_label, 1)
        left.addLayout(top)
        self.canvas = LineCanvas()
        self.canvas.lineDrawn.connect(self.add_line)
        left.addWidget(self.canvas, 1)
        hint = QLabel("Sleep met de muis over de weg om een tellijn te tekenen. Elk voertuig dat de lijn kruist wordt "
                      "geteld. De pijl laat zien welke rijrichting ‘heen’ heet; de andere kant heet ‘terug’.")
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        left.addWidget(hint)
        lay.addLayout(left, 3)

        right = QVBoxLayout()
        g = QGroupBox("Tellijnen")
        gl = QVBoxLayout(g)
        self.line_list = QListWidget()
        gl.addWidget(self.line_list)
        row = QHBoxLayout()
        for text, fn in (("Naam wijzigen", self.rename_line), ("Omdraaien", self.flip_line), ("Verwijderen", self.delete_line)):
            bb = QPushButton(text)
            bb.clicked.connect(fn)
            row.addWidget(bb)
        gl.addLayout(row)
        self.junction = QCheckBox("Kruispunt: tel per stroom van lijn naar lijn")
        self.junction.setToolTip("Teken een lijn op elke arm van het kruispunt. Een voertuig dat lijn A en daarna "
                                 "lijn B kruist telt als stroom ‘A → B’.")
        gl.addWidget(self.junction)
        right.addWidget(g)

        g2 = QGroupBox("Opname")
        f = QFormLayout(g2)
        self.start_edit = QDateTimeEdit()
        self.start_edit.setDisplayFormat("dd-MM-yyyy HH:mm:ss")
        self.start_edit.setCalendarPopup(True)
        f.addRow("Begin van de opname", self.start_edit)
        self.interval = QComboBox()
        for m in (5, 15, 30, 60):
            self.interval.addItem(f"{m} minuten", m)
        self.interval.setCurrentIndex(1)
        f.addRow("Tellen per", self.interval)
        right.addWidget(g2)

        g3 = QGroupBox("Verwerking")
        f3 = QFormLayout(g3)
        self.model = QComboBox()
        for key, label in MODEL_LABELS.items():
            self.model.addItem(label, key)
        f3.addRow("Model", self.model)
        self.stride = QComboBox()
        self.stride.addItem("Automatisch (aanbevolen)", 0)
        self.stride.addItem("Elk beeld (traagst, meest nauwkeurig)", 1)
        self.stride.addItem("Elk 2e beeld", 2)
        self.stride.addItem("Elk 3e beeld", 3)
        self.stride.addItem("Elk 5e beeld (snelst)", 5)
        f3.addRow("Beelden analyseren", self.stride)
        self.doubt = QSlider(Qt.Horizontal)
        self.doubt.setRange(30, 90)
        self.doubt.setValue(60)
        self.doubt_label = QLabel()
        self.doubt.valueChanged.connect(lambda v: self.doubt_label.setText(f"onder {v}% zekerheid"))
        self.doubt.valueChanged.emit(60)
        dr = QHBoxLayout()
        dr.addWidget(self.doubt)
        dr.addWidget(self.doubt_label)
        f3.addRow("Twijfelgeval", dr)
        right.addWidget(g3)
        right.addStretch(1)
        self.start_btn = QPushButton("Start verwerking")
        self.start_btn.setObjectName("primary")
        self.start_btn.setEnabled(False)
        self.start_btn.clicked.connect(self.start_processing)
        right.addWidget(self.start_btn)
        lay.addLayout(right, 1)
        return w

    def open_video_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "Video kiezen", "", "Video (*.mp4 *.m4v *.avi *.mov *.mkv *.ts);;Alle bestanden (*)")
        if path:
            self.open_video(path)

    def open_video(self, path: str):
        cap = cv2.VideoCapture(path)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(n // 2, 250))
        ok, frame = cap.read()
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        cap.release()
        if not ok:
            QMessageBox.warning(self, "Video", "Deze video kan niet worden geopend.")
            return
        self.project = Project.for_video(path)
        self.project.fps = fps
        p = self.project
        self.video_label.setText(f"{Path(path).name}   ({n / fps / 60:.0f} min, {frame.shape[1]}×{frame.shape[0]})")
        self.canvas.set_frame(frame)
        self.canvas.lines = p.lines
        self.junction.setChecked(p.settings.junction)
        self.model.setCurrentIndex(max(0, self.model.findData(p.settings.model)))
        self.stride.setCurrentIndex(max(0, self.stride.findData(p.settings.frame_stride)))
        self.interval.setCurrentIndex(max(0, self.interval.findData(p.settings.interval_min)))
        self.doubt.setValue(int(p.settings.doubt_threshold * 100))
        dt = p.start_dt() or datetime.now().replace(microsecond=0)
        self.start_edit.setDateTime(QDateTime(dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second))
        self.refresh_lines()
        self.player.open(path)
        self.tabs.setTabEnabled(2, p.processed)
        if p.processed:
            self.load_review()
            self.tabs.setCurrentIndex(2)

    def refresh_lines(self):
        self.line_list.clear()
        for l in self.project.lines:
            self.line_list.addItem(l.name)
        self.canvas.update()
        self.start_btn.setEnabled(bool(self.project.lines))

    def add_line(self, a, b):
        if not self.project:
            return
        used = {l.name for l in self.project.lines}
        name = next(f"Lijn {c}" for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if f"Lijn {c}" not in used)
        self.project.lines.append(CountLine(name, a, b))
        self.refresh_lines()

    def _sel_line(self):
        i = self.line_list.currentRow()
        return i if self.project and 0 <= i < len(self.project.lines) else None

    def rename_line(self):
        i = self._sel_line()
        if i is None:
            return
        name, ok = QInputDialog.getText(self, "Tellijn", "Naam (bijvoorbeeld ‘Noord’ of ‘Dorpsstraat’):",
                                        text=self.project.lines[i].name)
        if ok and name.strip():
            self.project.lines[i].name = name.strip()
            self.refresh_lines()

    def flip_line(self):
        i = self._sel_line()
        if i is not None:
            l = self.project.lines[i]
            l.p1, l.p2 = l.p2, l.p1
            self.refresh_lines()

    def delete_line(self):
        i = self._sel_line()
        if i is not None:
            del self.project.lines[i]
            self.refresh_lines()

    # ---------------------------------------------------------------- 2. Verwerken
    def _build_run(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        self.run_status = QLabel("")
        self.run_status.setObjectName("big")
        lay.addWidget(self.run_status)
        self.bar = QProgressBar()
        lay.addWidget(self.bar)
        self.run_detail = QLabel("")
        lay.addWidget(self.run_detail)
        self.preview = QLabel()
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setStyleSheet("background:#202020;")
        self.preview.setMinimumHeight(360)
        lay.addWidget(self.preview, 1)
        self.stop_btn = QPushButton("Stoppen")
        self.stop_btn.setObjectName("danger")
        self.stop_btn.clicked.connect(self.stop_processing)
        lay.addWidget(self.stop_btn, 0, Qt.AlignRight)
        return w

    def start_processing(self):
        p = self.project
        if p.processed and any(e.status != "auto" for e in p.events):
            if QMessageBox.question(self, "Opnieuw verwerken", "Deze video is al verwerkt en er zijn tellingen "
                                    "gecontroleerd. Opnieuw verwerken wist die controles. Doorgaan?") != QMessageBox.Yes:
                return
        s = p.settings
        s.model, s.frame_stride = self.model.currentData(), self.stride.currentData()
        s.interval_min, s.junction = self.interval.currentData(), self.junction.isChecked()
        s.doubt_threshold = self.doubt.value() / 100
        p.start = self.start_edit.dateTime().toPython().isoformat()
        p.processed = False
        p.save()
        self.player.timer.stop()
        self.tabs.setTabEnabled(1, True)
        self.tabs.setTabEnabled(0, False)
        self.tabs.setTabEnabled(2, False)
        self.tabs.setCurrentIndex(1)
        self.run_status.setText("Model laden… (de eerste keer wordt het model gedownload en geoptimaliseerd)")
        self.bar.setValue(0)
        self.stop_btn.setEnabled(True)
        self.worker = Worker(p)
        self.worker.progress.connect(self.on_progress)
        self.worker.done.connect(self.on_done)
        self.worker.failed.connect(self.on_failed)
        self.worker.start()

    def stop_processing(self):
        if self.worker:
            self.worker.stop = True
            self.stop_btn.setEnabled(False)

    def on_progress(self, pr):
        self.bar.setMaximum(max(1, pr.total))
        self.bar.setValue(pr.frame)
        left = (pr.total - pr.frame) / max(pr.fps, 1e-6)
        self.run_status.setText(f"Bezig met verwerken: {pr.counted} voertuigen geteld")
        self.run_detail.setText(f"{self.worker.device}   |   {pr.fps / self.project.fps:.1f}× afspeelsnelheid "
                                f"({pr.fps:.0f} beelden per seconde)   |   nog ongeveer {int(left // 60)} min {int(left % 60)} s")
        if pr.preview is not None:
            self.preview.setPixmap(to_pixmap(pr.preview).scaled(self.preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def on_done(self, speed):
        self.tabs.setTabEnabled(0, True)
        self.tabs.setTabEnabled(2, True)
        self.load_review()
        self.tabs.setCurrentIndex(2)

    def on_failed(self, msg):
        self.tabs.setTabEnabled(0, True)
        self.tabs.setCurrentIndex(0)
        QMessageBox.critical(self, "Verwerken mislukt", msg)

    # ---------------------------------------------------------------- 3. Controleren
    def _build_review(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        top = QHBoxLayout()
        self.review_status = QLabel("")
        self.review_status.setObjectName("big")
        top.addWidget(self.review_status, 1)
        self.filter = QComboBox()
        self.filter.addItem("Twijfelgevallen (nog te controleren)", "todo")
        self.filter.addItem("Alle tellingen", "all")
        self.filter.addItem("Gecorrigeerd of verwijderd", "changed")
        for c in CATEGORIES:
            self.filter.addItem(f"Alleen: {c}", c)
        self.filter.currentIndexChanged.connect(lambda _: self.fill_table())
        top.addWidget(QLabel("Toon:"))
        top.addWidget(self.filter)
        for text, fn in (("Exporteer Excel", self.do_export_excel), ("Exporteer CSV", self.do_export_csv)):
            b = QPushButton(text)
            b.setObjectName("primary")
            b.clicked.connect(fn)
            top.addWidget(b)
        lay.addLayout(top)

        split = QSplitter()
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Nr", "Tijdstip", "Stroom", "Categorie", "Zekerheid", "Status"])
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemSelectionChanged.connect(self.on_select)
        split.addWidget(self.table)

        right = QWidget()
        rl = QVBoxLayout(right)
        self.player = ClipPlayer()
        rl.addWidget(self.player, 1)
        self.ev_info = QLabel("")
        self.ev_info.setWordWrap(True)
        rl.addWidget(self.ev_info)
        grid = QGridLayout()
        self.cat_buttons = []
        for i, c in enumerate(CATEGORIES):
            b = QPushButton(f"{i + 1}  {c}")
            b.setToolTip(DESCRIPTIONS[c])
            b.clicked.connect(lambda _, c=c: self.set_category(c))
            grid.addWidget(b, i // 3, i % 3)
            self.cat_buttons.append(b)
            QShortcut(QKeySequence(str(i + 1)), w, activated=lambda c=c: self.set_category(c))
        rl.addLayout(grid)
        row = QHBoxLayout()
        ok = QPushButton("Klopt  (Enter)")
        ok.clicked.connect(self.confirm)
        rm = QPushButton("Geen voertuig / dubbel  (Delete)")
        rm.setObjectName("danger")
        rm.clicked.connect(self.remove)
        row.addWidget(ok)
        row.addWidget(rm)
        rl.addLayout(row)
        for key, fn in ((Qt.Key_Return, self.confirm), (Qt.Key_Enter, self.confirm), (Qt.Key_Space, self.confirm),
                        (Qt.Key_Delete, self.remove)):
            QShortcut(QKeySequence(key), w, activated=fn)
        hint = QLabel("Sneltoetsen: 1 t/m 9 kiest de categorie, Enter of spatie bevestigt, Delete verwijdert de telling. "
                      "Daarna springt de lijst vanzelf naar de volgende. Met de pijltjes blader je zelf.")
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        rl.addWidget(hint)
        split.addWidget(right)
        split.setSizes([560, 800])
        lay.addWidget(split, 1)
        return w

    def load_review(self):
        self.player.open(self.project.video)
        self.filter.setCurrentIndex(0)
        self.fill_table()

    def _matches(self, e, mode):
        if mode == "todo":
            return e.doubt and e.status == "auto"
        if mode == "all":
            return True
        if mode == "changed":
            return e.status in ("gecorrigeerd", "verwijderd")
        return e.category == mode and e.status != "verwijderd"

    def fill_table(self, keep_row: int = 0):
        if not self.project:
            return
        mode = self.filter.currentData()
        self.visible_events = [e for e in self.project.events if self._matches(e, mode)]
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.visible_events))
        for r, e in enumerate(self.visible_events):
            self._fill_row(r, e)
        self.table.blockSignals(False)
        self.update_status()
        if self.visible_events:
            self.table.selectRow(min(keep_row, len(self.visible_events) - 1))
            self.on_select()
        else:
            self.player.timer.stop()
            self.player.setPixmap(QPixmap())
            self.player.setText("Geen tellingen in deze lijst" if mode != "todo" else "Alle twijfelgevallen zijn gecontroleerd")
            self.ev_info.setText("")

    def _fill_row(self, r, e):
        vals = [str(e.id), self.project.clock(e), e.stream, e.category, f"{e.confidence * 100:.0f}%", e.status]
        for c, v in enumerate(vals):
            it = QTableWidgetItem(v)
            if e.status == "verwijderd":
                it.setForeground(QColor("#999999"))
            elif e.doubt and e.status == "auto":
                it.setBackground(QColor("#fff2cc"))
            self.table.setItem(r, c, it)

    def update_status(self):
        ev = self.project.events
        valid = sum(1 for e in ev if e.status != "verwijderd")
        todo = sum(1 for e in ev if e.doubt and e.status == "auto")
        self.review_status.setText(f"{valid} voertuigen geteld   |   {todo} twijfelgevallen nog te controleren")

    def current(self):
        r = self.table.currentRow()
        return (r, self.visible_events[r]) if 0 <= r < len(self.visible_events) else (None, None)

    def on_select(self):
        r, e = self.current()
        if e is None:
            return
        self.player.show_event(e, self.project.fps)
        reason = ("Reden van twijfel: " + ", ".join(e.reasons)) if e.reasons else "Geen twijfel"
        auto = "" if e.category == e.category_auto else f" (automatisch: {e.category_auto})"
        self.ev_info.setText(f"<b>Telling {e.id}</b>: {e.category}{auto}, stroom {e.stream}, {self.project.clock(e)}<br>{reason}")
        for b, c in zip(self.cat_buttons, CATEGORIES):
            b.setStyleSheet("font-weight:bold; background:#cfe3ff;" if c == e.category and e.status != "verwijderd" else "")

    def _apply(self, e, r):
        self.project.save()
        training.record(self.project, e)
        if self.filter.currentData() == "todo":
            self.fill_table(keep_row=r)        # beoordeelde telling verdwijnt uit de lijst, volgende schuift op
        else:
            self._fill_row(r, e)
            self.update_status()
            if r + 1 < len(self.visible_events):
                self.table.selectRow(r + 1)
            else:
                self.on_select()

    def set_category(self, c):
        r, e = self.current()
        if e is None or self.tabs.currentIndex() != 2:
            return
        e.category = c
        e.status = "bevestigd" if c == e.category_auto else "gecorrigeerd"
        self._apply(e, r)

    def confirm(self):
        r, e = self.current()
        if e is None or self.tabs.currentIndex() != 2:
            return
        if e.status == "verwijderd":
            e.category = e.category_auto
        e.status = "bevestigd" if e.category == e.category_auto else "gecorrigeerd"
        self._apply(e, r)

    def remove(self):
        r, e = self.current()
        if e is None or self.tabs.currentIndex() != 2:
            return
        e.status = "verwijderd"
        self._apply(e, r)

    def _export(self, fn, suffix, flt):
        default = str(self.project.folder / f"{Path(self.project.video).stem}_telling{suffix}")
        path, _ = QFileDialog.getSaveFileName(self, "Exporteren", default, flt)
        if not path:
            return
        try:
            fn(self.project, path)
        except PermissionError:
            QMessageBox.warning(self, "Exporteren", "Het bestand is nog geopend in een ander programma. Sluit het en probeer opnieuw.")
            return
        todo = sum(1 for e in self.project.events if e.doubt and e.status == "auto")
        extra = f"\n\nLet op: er staan nog {todo} twijfelgevallen open." if todo else ""
        QMessageBox.information(self, "Exporteren", f"Opgeslagen als:\n{path}{extra}")

    def do_export_excel(self):
        self._export(export.export_excel, ".xlsx", "Excel (*.xlsx)")

    def do_export_csv(self):
        self._export(export.export_csv, ".csv", "CSV (*.csv)")

    def closeEvent(self, e):
        if self.worker and self.worker.isRunning():
            self.worker.stop = True
            self.worker.wait(5000)
        self.player.close_video()
        super().closeEvent(e)


def main():
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    if len(sys.argv) > 1 and Path(sys.argv[1]).is_file():
        win.open_video(sys.argv[1])
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
