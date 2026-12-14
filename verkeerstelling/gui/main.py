"""Hoofdvenster: 1. Instellen, 2. Verwerken, 3. Controleren en exporteren."""
from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QDateTime, QPointF, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QKeySequence, QPainter, QPen, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDateTimeEdit, QFileDialog, QFormLayout, QGridLayout, QGroupBox,
    QHBoxLayout, QHeaderView, QInputDialog, QLabel, QListWidget, QListWidgetItem, QMainWindow, QMenu, QMessageBox, QProgressBar,
    QPushButton, QSlider, QSplitter, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)

from .. import export, pipeline, snelheid, training
from ..categories import CATEGORIES, DESCRIPTIONS, SHORTCUTS
from ..counting import BESIDE, CountLine
from ..classifier import Classifier
from ..detector import MODEL_LABELS, Detector, models_dir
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
    """Toont een beeld uit de video. Sleep met de muis om een tellijn te tekenen (of, in de stand 'ijk', een
    ijklijn langs de wegmarkering voor de snelheid)."""
    lineDrawn = Signal(tuple, tuple)
    ijkDrawn = Signal(tuple, tuple)

    def __init__(self):
        super().__init__()
        self.pix: QPixmap | None = None
        self.lines: list[CountLine] = []
        self.ijk_mode = False
        self.ijklijnen: list = []          # snelheid.IjkLijn
        self.ijking = None                 # snelheid.Ijking, voor het raster ter controle
        self._drag = None
        self.setMinimumSize(400, 240)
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
                (self.ijkDrawn if self.ijk_mode else self.lineDrawn).emit(a, b)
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
        self._paint_ijk(p, s, ox, oy)
        items = [(l.name, l.p1, l.p2, LINE_COLORS[i % len(LINE_COLORS)]) for i, l in enumerate(self.lines)]
        if self._drag and not self.ijk_mode:
            items.append(("", self._drag[0], self._drag[1], "#ffffff"))
        elif self._drag:
            p.setPen(QPen(QColor("#ffe600"), 2, Qt.DashLine))
            a, b = self._drag
            p.drawLine(QPointF(ox + a[0] * s, oy + a[1] * s), QPointF(ox + b[0] * s, oy + b[1] * s))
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


    def _paint_ijk(self, p, s, ox, oy):
        """Ijklijnen (geel gestreept), gevonden streepjes (rood: begin, groen: eind) en een raster van 6 m langs
        en 3,5 m dwars, zodat de gebruiker ziet of de omrekening naar meters klopt."""
        P = lambda x, y: QPointF(ox + x * s, oy + y * s)
        if self.ijking is not None:
            c = self.ijking
            p.setPen(QPen(QColor(255, 230, 0, 110), 1))
            span = c.y_max - c.y_min
            for k in range(-2, int(span // 6) + 3):
                yy = c.y_min + 6 * k
                g = c.naar_beeld([(c.x_min - 7, yy), (c.x_max + 7, yy)])
                p.drawLine(P(*g[0]), P(*g[1]))
            x = c.x_min - 7.0
            while x <= c.x_max + 7.01:
                g = c.naar_beeld([(x, c.y_min - 12), (x, c.y_max + 12)])
                p.drawLine(P(*g[0]), P(*g[1]))
                x += 3.5
        for l in self.ijklijnen:
            p.setPen(QPen(QColor("#ffe600"), 2, Qt.DashLine))
            p.drawLine(P(*l.p1), P(*l.p2))
            for _, kind, x, y in l.punten:
                p.setPen(Qt.NoPen)
                p.setBrush({"b": QColor("#ff3030"), "e": QColor("#30ff60")}.get(kind, QColor("#ff40ff")))
                p.drawEllipse(P(x, y), 3, 3)
            p.setBrush(Qt.NoBrush)
            p.setPen(QColor("#ffe600"))
            p.drawText(P(*l.p1) + QPointF(6, 14), f"{l.lateraal:g} m")


class Worker(QThread):
    """Verwerkt een of meer video's na elkaar; de modellen worden één keer geladen."""
    progress = Signal(object)
    videoStarted = Signal(int, int, str)
    videoDone = Signal(str)
    done = Signal()
    failed = Signal(str)

    def __init__(self, projects: list[Project]):
        super().__init__()
        self.projects = projects
        self.stop = False
        self.device = ""

    def run(self):
        try:
            detectors: dict[str, Detector] = {}
            try:
                classifier = Classifier()
            except Exception:
                classifier = None      # zonder categoriemodel valt het programma terug op eenvoudige regels
            for i, p in enumerate(self.projects):
                if self.stop:
                    break
                s = p.settings
                model = pipeline.model_for(p)          # nachtbeeld: automatisch minstens YOLOX-M
                if model not in detectors:
                    detectors[model] = Detector(model, conf=min(s.confidence, 0.1))
                self.device = detectors[model].device_label
                if model != s.model:
                    self.device += " · nachtbeeld, model YOLOX-M"
                self.videoStarted.emit(i + 1, len(self.projects), Path(p.video).name)
                pipeline.run(p, self.progress.emit, lambda: self.stop, detectors[model], classifier=classifier)
                self.videoDone.emit(p.video)
            self.done.emit()
        except Exception as e:  # tonen aan de gebruiker in plaats van stil stoppen
            self.failed.emit(str(e))


class ClipPlayer(QLabel):
    """Speelt in een lus de paar seconden video rond een telling af."""

    def __init__(self):
        super().__init__("Kies een telling in de lijst")
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(360, 220)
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

        self.projects: dict[str, Project] = {}
        self.follow: dict[str, str] = {}     # video -> video van dezelfde camera waarvan de tellijnen worden gevolgd
        self.tabs = QTabWidget()
        split = QSplitter()
        split.addWidget(self._build_list())
        split.addWidget(self.tabs)
        split.setSizes([270, 1090])
        self.setCentralWidget(split)
        self.tabs.addTab(self._build_setup(), "1. Instellen")
        self.tabs.addTab(self._build_run(), "2. Verwerken")
        self.tabs.addTab(self._build_review(), "3. Controleren en exporteren")
        self.tabs.setTabEnabled(1, False)
        self.tabs.setTabEnabled(2, False)
        self.setStyleSheet(STYLE)
        self.load_list()

    # ---------------------------------------------------------------- Lijst met video's
    def _build_list(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        title = QLabel("Video's")
        title.setObjectName("big")
        lay.addWidget(title)
        self.video_list = QListWidget()
        self.video_list.setWordWrap(True)
        self.video_list.currentItemChanged.connect(self.on_video_selected)
        lay.addWidget(self.video_list, 1)
        add = QPushButton("Video's toevoegen…")
        add.setObjectName("primary")
        add.clicked.connect(self.open_video_dialog)
        lay.addWidget(add)
        rm = QPushButton("Uit de lijst halen")
        rm.clicked.connect(self.remove_video)
        lay.addWidget(rm)
        self.run_all_btn = QPushButton("Verwerk alle klaarstaande video's")
        self.run_all_btn.setObjectName("primary")
        self.run_all_btn.clicked.connect(self.start_all)
        lay.addWidget(self.run_all_btn)
        return w

    @staticmethod
    def _list_file() -> Path:
        return models_dir().parent / "videolijst.json"

    def load_list(self):
        f = self._list_file()
        if f.exists():
            for path in json.loads(f.read_text(encoding="utf-8")):
                if Path(path).exists():
                    self.add_video(path, select=False)
        self.refresh_list()

    def save_list(self):
        self._list_file().write_text(json.dumps(list(self.projects)), encoding="utf-8")

    @staticmethod
    def status_of(p: Project) -> str:
        if p.processed:
            todo = sum(1 for e in p.events if e.doubt and e.status == "auto")
            n = sum(1 for e in p.events if e.counted)
            return f"Verwerkt: {n} geteld, {todo} te controleren" if todo else f"Klaar: {n} geteld, alles gecontroleerd"
        return "Klaar om te verwerken" if p.lines else "Nog tellijnen tekenen"

    def refresh_list(self):
        self.video_list.blockSignals(True)
        current = self.project.video if self.project else None
        self.video_list.clear()
        for path, p in self.projects.items():
            it = QListWidgetItem(f"{Path(path).name}\n{self.status_of(p)}")
            it.setData(Qt.UserRole, path)
            it.setForeground(QColor("#1a7f37") if p.processed else QColor("#9a6700") if p.lines else QColor("#b00020"))
            self.video_list.addItem(it)
            if path == current:
                self.video_list.setCurrentItem(it)
        self.video_list.blockSignals(False)
        ready = sum(1 for p in self.projects.values() if p.lines and not p.processed)
        self.run_all_btn.setText(f"Verwerk alle klaarstaande video's ({ready})")
        self.run_all_btn.setEnabled(ready > 0 and not (self.worker and self.worker.isRunning()))

    @staticmethod
    def _camera(path: str) -> str:
        """Cameranummer voor in de bestandsnaam, zoals '27' in '27-1109175557-148'."""
        m = re.match(r"^(\d{1,4})-\d{6,}", Path(path).stem)
        return m.group(1) if m else ""

    def add_video(self, path: str, select: bool = True):
        path = str(Path(path))
        if path not in self.projects:
            cap = cv2.VideoCapture(path)
            ok = cap.isOpened() and cap.get(cv2.CAP_PROP_FRAME_COUNT) > 0
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            cap.release()
            if not ok:
                QMessageBox.warning(self, "Video", f"Deze video kan niet worden geopend:\n{path}")
                return
            p = Project.for_video(path)
            p.fps = fps
            cam = self._camera(path)
            if not p.lines and not p.processed and cam:
                # Zelfde camera als een andere video in de lijst: die video volgen. De tellijnen en instellingen
                # worden overgenomen, ook als ze daar pas later worden getekend of aangepast.
                for other in self.projects.values():
                    if self._camera(other.video) == cam and (other.lines or other.video not in self.follow):
                        self.follow[path] = self.follow.get(other.video, other.video)
                        if other.lines:
                            self.copy_setup(other, p)
                        break
            self.projects[path] = p
            self.save_list()
        if select:
            self.refresh_list()
            self.open_video(path)

    @staticmethod
    def copy_setup(src: Project, dst: Project):
        dst.lines = [CountLine(l.name, l.p1, l.p2) for l in src.lines]
        dst.settings = type(src.settings)(**src.settings.__dict__)
        dst.ijking = snelheid.Ijking.from_dict(src.ijking.to_dict()) if src.ijking else None

    def sync_followers(self):
        """Geeft de tellijnen en instellingen van de huidige video door aan de video's die hem volgen."""
        p = self.project
        if not p:
            return
        for path, leader in self.follow.items():
            q = self.projects.get(path)
            if leader == p.video and q is not None and q is not p and not q.processed:
                self.copy_setup(p, q)
                if q.lines or q.file.exists():
                    q.save()

    def remove_video(self):
        it = self.video_list.currentItem()
        if not it or (self.worker and self.worker.isRunning()):
            return
        path = it.data(Qt.UserRole)
        self.projects.pop(path, None)
        self.follow = {k: v for k, v in self.follow.items() if k != path and v != path}
        self.save_list()
        if self.project and self.project.video == path:
            self.project = None
            self.canvas.pix = None
            self.canvas.lines = []
            self.canvas.update()
            self.video_label.setText("Nog geen video gekozen")
            self.tabs.setTabEnabled(2, False)
            self.tabs.setCurrentIndex(0)
        self.refresh_list()

    def on_video_selected(self, item, _prev=None):
        if item and not (self.worker and self.worker.isRunning()):
            path = item.data(Qt.UserRole)
            if not self.project or self.project.video != path:
                self.store_setup()
                self.open_video(path)

    # ---------------------------------------------------------------- 1. Instellen
    def _build_setup(self):
        w = QWidget()
        lay = QHBoxLayout(w)
        left = QVBoxLayout()
        top = QHBoxLayout()
        self.video_label = QLabel("Voeg links een video toe om te beginnen")
        self.video_label.setMinimumWidth(50)
        top.addWidget(self.video_label, 1)
        self.copy_btn = QPushButton("Tellijnen overnemen van…")
        self.copy_btn.setToolTip("Neem de tellijnen en instellingen over van een andere video van dezelfde camera.")
        self.copy_btn.clicked.connect(self.copy_from_menu)
        top.addWidget(self.copy_btn)
        left.addLayout(top)
        self.canvas = LineCanvas()
        self.canvas.lineDrawn.connect(self.add_line)
        self.canvas.ijkDrawn.connect(self.add_ijk)
        left.addWidget(self.canvas, 1)
        hint = QLabel("Sleep met de muis over de weg om een tellijn te tekenen. Teken de lijn ruim: laat hem aan beide "
                      "kanten een stuk buiten de weg uitsteken, dan worden ook brede of deels afgedekte voertuigen "
                      "geteld. De pijl laat zien welke rijrichting ‘heen’ heet; de andere kant heet ‘terug’. Andere video's van "
                      "dezelfde camera in de lijst nemen de tellijnen vanzelf over. Voor de snelheid: klik rechts op "
                      "‘IJklijn tekenen’ en sleep over twee onderbroken strepen op de weg, zo lang mogelijk: de snelheid wordt "
                      "alleen gemeten op het stuk weg dat je ijkt.")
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
        self.junction = QCheckBox("Kruispunt of rotonde: tel afslagbewegingen (van arm naar arm)")
        self.junction.setToolTip(
            "Teken op elke arm één lijn, dwars over alle rijstroken in beide richtingen, en geef hem de naam van "
            "de arm (bijvoorbeeld de straatnaam of Noord). Leg de lijn een stukje van het midden af, op een plek "
            "waar de voertuigen goed zichtbaar zijn, en niet vlak naast de lijn van een andere arm.\n\n"
            "Een voertuig dat het kruispunt via arm A oprijdt en via arm B verlaat telt als ‘A → B’. Raakt het "
            "onderweg even uit beeld, dan worden de stukken aan elkaar geknoopt. Kwam het pas midden op het "
            "kruispunt in beeld, dan wordt de herkomst geschat en krijgt de telling een twijfelvlag.\n\n"
            "In Excel komt er een tabblad ‘Afslagbewegingen’ bij met de herkomst-bestemmingstabel.")
        gl.addWidget(self.junction)
        self.motorway = QCheckBox("Autosnelweg: geen fietsers, brommers en voetgangers")
        self.motorway.setToolTip("Aanvinken bij een weg waar alleen snelverkeer rijdt. Een tweewieler telt dan "
                                 "altijd als motor, nooit als brommer of fiets.")
        gl.addWidget(self.motorway)
        right.addWidget(g)

        gs = QGroupBox("Snelheid meten")
        sl = QVBoxLayout(gs)
        self.ijk_btn = QPushButton("IJklijn tekenen langs wegmarkering")
        self.ijk_btn.setCheckable(True)
        self.ijk_btn.setToolTip("Sleep langs een onderbroken streep op de weg, van dichtbij naar veraf, zo lang "
                                "mogelijk. Doe daarna hetzelfde op een tweede lijn die er evenwijdig naast ligt "
                                "(onderbroken of doorgetrokken). De streepjes worden zelf gevonden.")
        self.ijk_btn.toggled.connect(self.toggle_ijk)
        sl.addWidget(self.ijk_btn)
        self.ijk_patroon = QComboBox()
        for name, (a, b) in snelheid.PATRONEN.items():
            self.ijk_patroon.addItem(name, (a, b))
        self.ijk_patroon.addItem("Doorgetrokken lijn (alleen dwarsafstand)", (0.0, 0.0))
        self.ijk_patroon.addItem("Eigen maat…", None)
        sl.addWidget(self.ijk_patroon)
        rowi = QHBoxLayout()
        wis = QPushButton("IJking wissen")
        wis.clicked.connect(self.clear_ijk)
        rowi.addWidget(wis)
        rowi.addStretch(1)
        sl.addLayout(rowi)
        self.ijk_status = QLabel("Geen snelheid: teken twee ijklijnen.")
        self.ijk_status.setObjectName("hint")
        self.ijk_status.setWordWrap(True)
        sl.addWidget(self.ijk_status)
        right.addWidget(gs)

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
        self.stride.addItem("Automatisch (aanbevolen: overdag elk beeld, mist het minst)", 0)
        self.stride.addItem("Elk beeld", 1)
        self.stride.addItem("Elk 2e beeld (sneller, kan voertuigen missen)", 2)
        self.stride.addItem("Elk 3e beeld", 3)
        self.stride.addItem("Elk 5e beeld (snelst, mist het meest)", 5)
        f3.addRow("Beelden analyseren", self.stride)
        self.doubt = QSlider(Qt.Horizontal)
        self.doubt.setRange(30, 90)
        self.doubt.setValue(70)
        self.doubt_label = QLabel()
        self.doubt.valueChanged.connect(lambda v: self.doubt_label.setText(f"onder {v}% zekerheid"))
        self.doubt.valueChanged.emit(70)
        dr = QHBoxLayout()
        dr.addWidget(self.doubt)
        dr.addWidget(self.doubt_label)
        f3.addRow("Twijfelgeval", dr)
        right.addWidget(g3)
        right.addStretch(1)
        self.start_btn = QPushButton("Verwerk deze video")
        self.start_btn.setObjectName("primary")
        self.start_btn.setEnabled(False)
        self.start_btn.clicked.connect(self.start_processing)
        right.addWidget(self.start_btn)
        lay.addLayout(right, 1)
        return w

    def open_video_dialog(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Video's kiezen", "", "Video (*.mp4 *.m4v *.avi *.mov *.mkv *.ts);;Alle bestanden (*)")
        for i, path in enumerate(paths):
            self.add_video(path, select=(i == len(paths) - 1))
        self.refresh_list()

    def copy_from_menu(self):
        if not self.project:
            return
        menu = QMenu(self)
        for path, p in self.projects.items():
            if p.lines and p is not self.project:
                menu.addAction(Path(path).name, lambda p=p: self._copy_from(p))
        if menu.isEmpty():
            menu.addAction("Er is nog geen andere video met tellijnen").setEnabled(False)
        menu.exec(self.copy_btn.mapToGlobal(self.copy_btn.rect().bottomLeft()))

    def _copy_from(self, src: Project):
        self.copy_setup(src, self.project)
        self.open_video(self.project.video)

    def store_setup(self):
        """Neemt de instellingen uit het scherm over in het huidige project en bewaart ze."""
        p = self.project
        if not p or (self.worker and self.worker.isRunning()):
            return
        s = p.settings
        s.model, s.frame_stride = self.model.currentData(), self.stride.currentData()
        s.interval_min, s.junction = self.interval.currentData(), self.junction.isChecked()
        s.motorway = self.motorway.isChecked()
        s.doubt_threshold = self.doubt.value() / 100
        p.start = self.start_edit.dateTime().toPython().isoformat()
        if p.lines or p.file.exists():
            p.save()
        self.sync_followers()

    def open_video(self, path: str):
        path = str(Path(path))
        if path not in self.projects:
            self.add_video(path)
            return
        cap = cv2.VideoCapture(path)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(n // 2, 250))
        ok, frame = cap.read()
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        cap.release()
        if not ok:
            QMessageBox.warning(self, "Video", "Deze video kan niet worden geopend.")
            return
        self.project = self.projects[path]
        p = self.project
        secs = n / fps
        length = f"{secs / 60:.0f} min" if secs >= 90 else f"{secs:.0f} s"
        self.video_label.setText(f"{Path(path).name}   ({length}, {frame.shape[1]}×{frame.shape[0]})")
        self.canvas.set_frame(frame)
        self.canvas.lines = p.lines
        self._bg = None
        self.ijk_btn.setChecked(False)
        self.canvas.ijking = p.ijking
        self.canvas.ijklijnen = list(p.ijking.lijnen) if p.ijking else []
        self.show_ijk_status()
        self.junction.setChecked(p.settings.junction)
        self.motorway.setChecked(p.settings.motorway)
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
        else:
            self.tabs.setCurrentIndex(0)
        self.refresh_list()

    def refresh_lines(self):
        self.line_list.clear()
        for l in self.project.lines:
            self.line_list.addItem(l.name)
        self.canvas.update()
        self.start_btn.setEnabled(bool(self.project.lines))
        self.sync_followers()
        self.refresh_list()

    def add_line(self, a, b):
        if not self.project:
            return
        used = {l.name for l in self.project.lines}
        name = next(f"Lijn {c}" for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if f"Lijn {c}" not in used)
        self.follow.pop(self.project.video, None)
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
            self.follow.pop(self.project.video, None)
            self.refresh_lines()

    def flip_line(self):
        i = self._sel_line()
        if i is not None:
            l = self.project.lines[i]
            l.p1, l.p2 = l.p2, l.p1
            self.follow.pop(self.project.video, None)
            self.refresh_lines()

    def delete_line(self):
        i = self._sel_line()
        if i is not None:
            del self.project.lines[i]
            self.follow.pop(self.project.video, None)
            self.refresh_lines()

    # ---------------------------------------------------------------- Snelheid
    def toggle_ijk(self, on):
        self.canvas.ijk_mode = on
        self.canvas.setCursor(Qt.CrossCursor)

    def _background(self):
        """Mediaan van een aantal beelden: wegmarkering zonder voertuigen erop."""
        if getattr(self, "_bg", None) is None:
            cap = cv2.VideoCapture(self.project.video)
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            frames = []
            for k in range(15):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int((k + 0.5) * n / 15))
                ok, f = cap.read()
                if ok:
                    frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
            cap.release()
            self._bg = np.median(np.array(frames), 0).astype(np.uint8)
        return self._bg

    def add_ijk(self, a, b):
        if not self.project:
            return
        pat = self.ijk_patroon.currentData()
        if pat is None:
            st, ok1 = QInputDialog.getDouble(self, "Eigen maat", "Lengte van een streep (m):", 3.0, 0.1, 50, 2)
            gp, ok2 = QInputDialog.getDouble(self, "Eigen maat", "Tussenruimte tussen twee strepen (m):", 9.0, 0.1, 100, 2)
            if not (ok1 and ok2):
                return
            pat = (st, gp)
        lijnen = self.canvas.ijklijnen
        lat = 0.0
        if lijnen:
            lat, ok = QInputDialog.getDouble(
                self, "IJklijn", "Afstand dwars op de weg tot de eerste ijklijn, in meter (rijstrook op de autosnelweg: "
                "3,5 m; negatief = aan de andere kant). Voor de snelheid hoeft dit niet precies te kloppen.",
                3.5 * len(lijnen), -60, 60, 2)
            if not ok:
                return
        lijn = snelheid.IjkLijn(a, b, lat, pat[0], pat[1])
        if lijn.streep <= 0:
            lijn.punten = [(-1, "l", x, y) for x, y in snelheid.zoek_lijn(self._background(), lijn)]
        else:
            lijn.punten = snelheid.zoek_strepen(self._background(), lijn)
            if len(lijn.punten) < 8:
                self.ijk_status.setText("Langs deze lijn zijn geen vier of meer streepjes gevonden. Teken precies over "
                                        "de onderbroken streep en zo lang mogelijk (tot ver in beeld).")
                return
        lijnen.append(lijn)
        self.project.ijking = None
        fout = ""
        if len({round(l.lateraal, 2) for l in lijnen}) >= 2:
            try:
                self.project.ijking = snelheid.ijk(lijnen, self._background())
            except ValueError as e:
                fout = str(e)
        self.canvas.ijking = self.project.ijking
        self.follow.pop(self.project.video, None)
        self.show_ijk_status()
        if fout:
            self.ijk_status.setText(f"<span style='color:#b00020'>Geen snelheid: {fout}</span>")
        self.canvas.update()
        if self.project.lines or self.project.file.exists():
            self.project.save()
        self.sync_followers()

    def clear_ijk(self):
        if not self.project:
            return
        self.project.ijking = None
        self.canvas.ijking = None
        self.canvas.ijklijnen = []
        self.show_ijk_status()
        self.canvas.update()
        if self.project.file.exists():
            self.project.save()
        self.sync_followers()

    def show_ijk_status(self):
        c = self.project.ijking if self.project else None
        n = len(self.canvas.ijklijnen)
        if c is None:
            self.ijk_status.setText("Geen snelheid: teken twee onderbroken ijklijnen." if n == 0 else
                                    f"{n} ijklijn(en) getekend. Nodig: twee onderbroken lijnen langs de weg (de tweede "
                                    f"mag op de andere rijbaan liggen).")
            return
        self.ijk_status.setText(
            f"Geijkt over {c.y_max - c.y_min:.0f} m weg. Controle: {c.controle}. Restfout {c.rest_px:.1f} beeldpunt. "
            f"Onzekerheid van de schaal ±{c.rel_fout * 196:.1f}% (95%). Snelheid wordt alleen op dit stuk gemeten, tot "
            f"ca. 12 m naast de buitenste ijklijn. Het gele raster hoort 6 m langs en 3,5 m "
            f"dwars op de weg te liggen.")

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
        if p.processed and any(e.status not in ("auto", BESIDE) for e in p.events):
            if QMessageBox.question(self, "Opnieuw verwerken", "Deze video is al verwerkt en er zijn tellingen "
                                    "gecontroleerd. Opnieuw verwerken wist die controles. Doorgaan?") != QMessageBox.Yes:
                return
        self.store_setup()
        self._start([p])

    def start_all(self):
        self.store_setup()
        todo = [p for p in self.projects.values() if p.lines and not p.processed]
        if todo:
            self._start(todo)

    def _start(self, projects: list[Project]):
        for p in projects:
            p.processed = False
            p.save()
        self.player.timer.stop()
        self.tabs.setTabEnabled(1, True)
        self.tabs.setTabEnabled(0, False)
        self.tabs.setTabEnabled(2, False)
        self.tabs.setCurrentIndex(1)
        self.video_list.setEnabled(False)
        self.run_title = ""
        self.run_status.setText("Modellen laden…")
        self.bar.setValue(0)
        self.stop_btn.setEnabled(True)
        self.worker = Worker(projects)
        self.worker.progress.connect(self.on_progress)
        self.worker.videoStarted.connect(self.on_video_started)
        self.worker.videoDone.connect(lambda _: self.refresh_list())
        self.worker.done.connect(self.on_done)
        self.worker.failed.connect(self.on_failed)
        self.worker.start()
        self.refresh_list()

    def on_video_started(self, i, n, name):
        self.run_title = f"Video {i} van {n}: {name}" if n > 1 else name

    def stop_processing(self):
        if self.worker:
            self.worker.stop = True
            self.stop_btn.setEnabled(False)

    def on_progress(self, pr):
        self.bar.setMaximum(max(1, pr.total))
        self.bar.setValue(pr.frame)
        if pr.phase == "categorie":
            self.run_status.setText(f"{self.run_title}: categorieën bepalen ({pr.frame} van {pr.total})")
            return
        fps = self.worker.projects[0].fps if self.worker else 25.0
        left = (pr.total - pr.frame) / max(pr.fps, 1e-6)
        self.run_status.setText(f"{self.run_title}: {pr.counted} {'voertuig' if pr.counted == 1 else 'voertuigen'} geteld")
        self.run_detail.setText(f"{self.worker.device}   |   {pr.fps / fps:.1f}× afspeelsnelheid "
                                f"({pr.fps:.0f} beelden per seconde)   |   nog ongeveer {int(left // 60)} min {int(left % 60)} s")
        if pr.preview is not None:
            self.preview.setPixmap(to_pixmap(pr.preview).scaled(self.preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def _after_run(self):
        self.tabs.setTabEnabled(0, True)
        self.video_list.setEnabled(True)
        self.refresh_list()

    def on_done(self):
        self._after_run()
        target = self.project if (self.project and self.project.processed) else next(
            (p for p in self.worker.projects if p.processed), None)
        if target:
            self.project = None
            self.open_video(target.video)
        else:
            self.tabs.setCurrentIndex(0)

    def on_failed(self, msg):
        self._after_run()
        self.tabs.setCurrentIndex(0)
        QMessageBox.critical(self, "Verwerken mislukt", msg)

    # ---------------------------------------------------------------- 3. Controleren
    def _build_review(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        self.review_status = QLabel("")
        self.review_status.setObjectName("big")
        lay.addWidget(self.review_status)
        top = QHBoxLayout()
        self.filter = QComboBox()
        self.filter.addItem("Twijfelgevallen (nog te controleren)", "todo")
        self.filter.addItem("Alle tellingen", "all")
        self.filter.addItem("Gecorrigeerd of verwijderd", "changed")
        self.filter.addItem("Langs het einde van een tellijn", "beside")
        for c in CATEGORIES:
            self.filter.addItem(f"Alleen: {c}", c)
        self.filter.currentIndexChanged.connect(lambda _: self.fill_table())
        top.addWidget(QLabel("Toon:"))
        top.addWidget(self.filter)
        top.addStretch(1)
        for text, fn in (("Exporteer Excel", self.do_export_excel), ("Exporteer CSV", self.do_export_csv)):
            b = QPushButton(text)
            b.setObjectName("primary")
            b.clicked.connect(fn)
            top.addWidget(b)
        lay.addLayout(top)

        split = QSplitter()
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["Nr", "Tijdstip", "Stroom", "Categorie", "Zekerheid", "km/h", "Status"])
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
            b = QPushButton(f"{SHORTCUTS[i]}  {c}")
            b.setToolTip(DESCRIPTIONS[c])
            b.clicked.connect(lambda _, c=c: self.set_category(c))
            grid.addWidget(b, i // 3, i % 3)
            self.cat_buttons.append(b)
            QShortcut(QKeySequence(SHORTCUTS[i]), w, activated=lambda c=c: self.set_category(c))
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
        hint = QLabel("Sneltoetsen: de letter of het cijfer op de knop kiest de categorie, Enter of spatie bevestigt, Delete verwijdert de telling. "
                      "Daarna springt de lijst vanzelf naar de volgende. Met de pijltjes blader je zelf.")
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        rl.addWidget(hint)
        split.addWidget(right)
        split.setSizes([640, 720])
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
        if mode == "beside":
            return e.status == BESIDE
        return e.category == mode and e.counted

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
            for b in self.cat_buttons:
                b.setStyleSheet("")

    def _fill_row(self, r, e):
        clock = self.project.clock(e)
        kmh = f"{e.kmh:.0f}" if e.kmh is not None else ""
        vals = [str(e.id), clock.split(" ")[-1], e.stream, e.category, f"{e.confidence * 100:.0f}%", kmh, e.status]
        for c, v in enumerate(vals):
            it = QTableWidgetItem(v)
            if c == 1:
                it.setToolTip(clock)
            if not e.counted:
                it.setForeground(QColor("#999999"))
            elif e.doubt and e.status == "auto":
                it.setBackground(QColor("#fff2cc"))
            self.table.setItem(r, c, it)

    def update_status(self):
        self.refresh_list()
        ev = self.project.events
        valid = sum(1 for e in ev if e.counted)
        todo = sum(1 for e in ev if e.doubt and e.status == "auto")
        beside = sum(1 for e in ev if e.status == BESIDE)
        text = (f"{valid} geteld   |   {todo} {'twijfelgeval' if todo == 1 else 'twijfelgevallen'} te controleren" if todo
                else f"{valid} geteld   |   alles gecontroleerd")
        if beside:
            # Deze passages tellen niet mee. Zijn het er veel, dan is de tellijn te kort getekend.
            text += f"   |   {beside} langs het einde van een tellijn (niet meegeteld)"
        self.review_status.setText(text)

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
        speed = f", {e.kmh:.0f} km/h (±{e.kmh_marge:.0f})" if e.kmh is not None else ""
        self.ev_info.setText(f"<b>Telling {e.id}</b>: {e.category}{auto}, stroom {e.stream}, {self.project.clock(e)}{speed}<br>{reason}")
        for b, c in zip(self.cat_buttons, CATEGORIES):
            b.setStyleSheet("font-weight:bold; background:#cfe3ff;" if c == e.category and e.counted else "")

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
        if not e.counted:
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
        self.store_setup()
        if self.worker and self.worker.isRunning():
            self.worker.stop = True
            self.worker.wait(5000)
        self.player.close_video()
        super().closeEvent(e)


def self_test() -> int:
    """Controleert zonder venster dat de modellen laden en rekenen (gebruikt bij het bouwen van de installer)."""
    from ..classifier import Classifier
    from ..detector import models_dir
    lines = []
    try:
        frame = np.zeros((720, 1280, 3), np.uint8)
        det = Detector("yolox_s")
        det.detect(frame)
        lines.append(f"detectie: {det.device_label}")
        clf = Classifier()
        emb = clf.embed([frame[:200, :300]])
        lines.append(f"categoriemodel: {clf.provider}, {emb.shape}")
        code = 0
    except Exception as e:
        import traceback
        lines.append(f"FOUT: {e!r}\n{traceback.format_exc()}")
        code = 1
    (models_dir().parent / "zelftest.txt").write_text("\n".join(lines), encoding="utf-8")
    return code


def main():
    if "--zelftest" in sys.argv:
        sys.exit(self_test())
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    for arg in sys.argv[1:]:
        if Path(arg).is_file():
            win.add_video(arg)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
