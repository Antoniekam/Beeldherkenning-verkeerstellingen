"""Hoofdvenster: 1. Instellen, 2. Verwerken, 3. Controleren (en exporteren), 4. Leren. Het uiterlijk staat in stijl.py."""
from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QDateTime, QPointF, QRectF, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QImage, QKeySequence, QPainter, QPainterPath, QPen, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDateTimeEdit, QFileDialog, QFormLayout, QFrame, QGridLayout, QGroupBox,
    QHBoxLayout, QHeaderView, QInputDialog, QLabel, QListWidget, QListWidgetItem, QMainWindow, QMenu, QMessageBox, QProgressBar,
    QPushButton, QScrollArea, QSlider, QSplitter, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)

from .. import bibliotheek, export, instelcheck, klok, pipeline, snelheid, training
from ..categories import CATEGORIES, DESCRIPTIONS, SHORTCUTS
from ..counting import BESIDE, CountLine
from ..classifier import Classifier
from ..detector import MODEL_LABELS, Detector, models_dir
from ..project import Project
from . import stijl
from .leren import LerenTab
from .onderdelen import KLEUR_ROL, BeeldVlak, Schakelaar, Stappenbalk, ToetsKnop, VideoRegel, keuzelijst, tekstlabel


def nl(x: float, d: int = 1) -> str:
    """Getal met decimale komma, zoals in het Nederlands."""
    return f"{x:.{d}f}".replace(".", ",")


LINE_COLORS = stijl.LIJNKLEUREN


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
        self.junction = False              # kruispunt: lijnen zijn armen, zonder heen-pijl
        self.langs: list = []              # voetpunten van voertuigen langs een lijneinde (proefbeelden)
        self.setMinimumSize(400, 240)
        self.setCursor(Qt.CrossCursor)

    def set_frame(self, frame):
        self.pix = to_pixmap(frame)
        self._pas_hoogte()
        self.update()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._pas_hoogte()

    def _pas_hoogte(self):
        """Niet hoger dan het beeld zelf, zodat er geen lege balken boven en onder het beeld komen."""
        if self.pix:
            self.setMaximumHeight(max(self.minimumHeight(), round(self.width() * self.pix.height() / self.pix.width())))
        else:
            self.setMaximumHeight(16777215)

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
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        if not self.pix:
            self._paint_leeg(p)
            return
        s, ox, oy = self._geom()
        vak = QRectF(ox, oy, self.pix.width() * s, self.pix.height() * s)
        rond = QPainterPath()
        rond.addRoundedRect(vak, 10, 10)
        p.setClipPath(rond)
        p.drawPixmap(vak, self.pix, QRectF(self.pix.rect()))
        self._paint_ijk(p, s, ox, oy)
        items = [(l.name, l.p1, l.p2, LINE_COLORS[i % len(LINE_COLORS)]) for i, l in enumerate(self.lines)]
        if self._drag and not self.ijk_mode:
            items.append(("", self._drag[0], self._drag[1], "#ffffff"))
        elif self._drag:
            p.setPen(QPen(QColor("#ffe600"), 2, Qt.DashLine))
            a, b = self._drag
            p.drawLine(QPointF(ox + a[0] * s, oy + a[1] * s), QPointF(ox + b[0] * s, oy + b[1] * s))
        labels = []                        # als laatste tekenen, zodat er geen lijn overheen loopt
        for name, a, b, color in items:
            A, B = QPointF(ox + a[0] * s, oy + a[1] * s), QPointF(ox + b[0] * s, oy + b[1] * s)
            mid = (A + B) / 2
            stukken = [(A, B)]
            if not (self.junction and name):
                # Pijl die richting 'heen' aangeeft (haaks op de lijn).
                d = B - A
                n = max(1.0, (d.x() ** 2 + d.y() ** 2) ** 0.5)
                nx, ny = -d.y() / n, d.x() / n
                tip = QPointF(mid.x() + nx * 34, mid.y() + ny * 34)
                stukken.append((mid, tip))
                stukken += [(tip, QPointF(tip.x() - nx * 9 + sgn * ny * 7, tip.y() - ny * 9 - sgn * nx * 7)) for sgn in (1, -1)]
                if name:
                    labels += [(A + QPointF(8, -18), name, color), (tip + QPointF(12, 0), "heen", "")]
            else:
                labels.append((mid + QPointF(10, -18), name, color))
            for kleur, dikte in ((QColor(0, 0, 0, 90), 5.5), (QColor(color), 3)):     # donkere rand: ook op lichte weg te zien
                p.setPen(QPen(kleur, dikte, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                for q1, q2 in stukken:
                    p.drawLine(q1, q2)
            p.setPen(QPen(QColor(color), 2))
            p.setBrush(QColor("white"))
            for q in (A, B):
                p.drawEllipse(q, 4, 4)
            p.setBrush(Qt.NoBrush)
        if self.langs:
            p.setPen(QPen(QColor("white"), 1.5))
            p.setBrush(QColor("#ff8c00"))
            for x, y in self.langs:
                p.drawEllipse(QPointF(ox + x * s, oy + y * s), 6, 6)
            p.setBrush(Qt.NoBrush)
        for punt, tekst, color in labels:
            self._paint_label(p, vak, punt, tekst, color)

    def _paint_label(self, p, vak, punt, tekst, color):
        """Naam in een donker afgerond vakje met een stip in de lijnkleur; blijft altijd binnen het beeld."""
        f = QFont(self.font())
        f.setPixelSize(12)
        f.setWeight(QFont.DemiBold)
        p.setFont(f)
        links = 20 if color else 8
        r = QRectF(punt.x(), punt.y() - 11, links + QFontMetrics(f).horizontalAdvance(tekst) + 9, 22)
        r.moveLeft(max(vak.left() + 6, min(r.left(), vak.right() - r.width() - 6)))
        r.moveTop(max(vak.top() + 6, min(r.top(), vak.bottom() - r.height() - 6)))
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(20, 20, 22, 205))
        p.drawRoundedRect(r, 7, 7)
        if color:
            p.setBrush(QColor(color))
            p.drawEllipse(QPointF(r.left() + 11, r.center().y()), 3.5, 3.5)
        p.setBrush(Qt.NoBrush)
        p.setPen(QColor("white"))
        p.drawText(r.adjusted(links, 0, 0, 0), Qt.AlignLeft | Qt.AlignVCenter, tekst)

    def _paint_leeg(self, p):
        """Leeg scherm: uitnodiging om een video toe te voegen."""
        p.setPen(QPen(QColor(stijl.RAND), 1))
        p.setBrush(QColor(stijl.KAART))
        p.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 12, 12)
        m = self.rect().center()
        p.drawPixmap(m.x() - 28, m.y() - 82, stijl.tekening("film", "#9c9ca3", 56))
        f = QFont(self.font())
        for px, gewicht, kleur, dy, tekst in ((17, QFont.DemiBold, stijl.TEKST, -8, "Nog geen video gekozen"),
                                              (13, QFont.Normal, stijl.TEKST_2, 20, "Voeg links een video toe om te beginnen.")):
            f.setPixelSize(px)
            f.setWeight(gewicht)
            p.setFont(f)
            p.setPen(QColor(kleur))
            p.drawText(QRectF(0, m.y() + dy, self.width(), 26), Qt.AlignCenter, tekst)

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
                # Het model wisselt tijdens het verwerken mee met dag en nacht (zie pipeline.run); de voorraad
                # geladen modellen wordt tussen de video's gedeeld.
                if s.model not in detectors:
                    detectors[s.model] = Detector(s.model, conf=min(s.confidence, 0.1))
                self.device = detectors[s.model].device_label
                self.videoStarted.emit(i + 1, len(self.projects), Path(p.video).name)
                pipeline.run(p, self.progress.emit, lambda: self.stop, classifier=classifier, detectors=detectors)
                if classifier is not None and not self.stop:
                    try:
                        # Twijfelgevallen en een kleine steekproef klaarzetten om na te kijken (tabblad 4. Leren).
                        bibliotheek.oogst(p)
                    except Exception:
                        pass               # een probleem met de bibliotheek mag de telling niet ophouden
                self.videoDone.emit(p.video)
            self.done.emit()
        except Exception as e:  # tonen aan de gebruiker in plaats van stil stoppen
            self.failed.emit(str(e))


class ClipPlayer(BeeldVlak):
    """Speelt in een lus de paar seconden video rond een telling af."""

    def __init__(self):
        super().__init__("Kies een telling in de lijst")
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(320, 170)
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
        self.toon(to_pixmap(np.ascontiguousarray(frame)))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        stijl.pas_toe(QApplication.instance())
        self.setWindowTitle("Verkeerstelling")
        self.resize(1360, 820)
        self.project: Project | None = None
        self.worker: Worker | None = None
        self.visible_events: list = []
        self.review_shortcuts: list = []

        self.projects: dict[str, Project] = {}
        self.proef: dict[str, instelcheck.Proef] = {}   # video -> uitkomst van de controle met proefbeelden
        self._probe_det = None
        self._start_unknown = False
        self.follow: dict[str, str] = {}     # video -> video van dezelfde camera waarvan de tellijnen worden gevolgd
        self.tabs = QTabWidget()
        self.tabs.setTabBar(Stappenbalk())
        split = QSplitter()
        split.setHandleWidth(1)
        split.setChildrenCollapsible(False)
        split.addWidget(self._build_list())
        split.addWidget(self.tabs)
        split.setSizes([256, 1104])
        split.setStretchFactor(1, 1)
        self.setCentralWidget(split)
        self.tabs.addTab(self._build_setup(), "1. Instellen")
        self.tabs.addTab(self._build_run(), "2. Verwerken")
        self.tabs.addTab(self._build_review(), "3. Controleren")
        self.leren = LerenTab()
        self.tabs.addTab(self.leren, "4. Leren")
        self.tabs.setTabEnabled(1, False)
        self.tabs.setTabEnabled(2, False)
        self.tabs.currentChanged.connect(self._tab_changed)
        self._tab_changed(0)
        stijl.titelbalk(self)
        self.load_list()

    def _tab_changed(self, i):
        # Controleren en Leren gebruiken dezelfde sneltoetsen; alleen die van het zichtbare tabblad staan aan.
        for sc in self.review_shortcuts:
            sc.setEnabled(i == 2)
        for sc in self.leren.sneltoetsen:
            sc.setEnabled(i == 3)
        if i == 3:
            self.leren.laad()

    # ---------------------------------------------------------------- Lijst met video's
    def _build_list(self):
        w = QWidget()
        w.setObjectName("zijbalk")
        w.setAttribute(Qt.WA_StyledBackground)
        w.setMinimumWidth(248)
        lay = QVBoxLayout(w)
        lay.setContentsMargins(12, 16, 12, 16)
        lay.setSpacing(8)
        title = tekstlabel("Video's", "titel")
        title.setContentsMargins(6, 0, 0, 4)
        lay.addWidget(title)
        self.video_list = QListWidget()
        self.video_list.setObjectName("kaal")
        self.video_list.setItemDelegate(VideoRegel(self.video_list))
        self.video_list.setMouseTracking(True)
        self.video_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.video_list.currentItemChanged.connect(self.on_video_selected)
        lay.addWidget(self.video_list, 1)
        self.add_btn = QPushButton("Video's toevoegen…")
        stijl.knopicoon(self.add_btn, "plus", "#ffffff")
        self.add_btn.setObjectName("primary")
        self.add_btn.clicked.connect(self.open_video_dialog)
        lay.addWidget(self.add_btn)
        self.run_all_btn = QPushButton("Verwerk klaarstaande")
        stijl.knopicoon(self.run_all_btn, "start")
        self.run_all_btn.setToolTip("Verwerkt alle video's in de lijst waarvoor tellijnen zijn getekend, na elkaar.")
        self.run_all_btn.clicked.connect(self.start_all)
        lay.addWidget(self.run_all_btn)
        rm = QPushButton("Uit de lijst halen")
        stijl.knopicoon(rm, "min")
        rm.setToolTip("Haalt de gekozen video uit deze lijst. De video en de telling zelf blijven bewaard.")
        rm.clicked.connect(self.remove_video)
        lay.addWidget(rm)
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
            return f"{n} geteld, {todo} te controleren" if todo else f"{n} geteld, alles gecontroleerd"
        return "Klaar om te verwerken" if p.lines else "Nog tellijnen tekenen"

    def refresh_list(self):
        self.video_list.blockSignals(True)
        current = self.project.video if self.project else None
        self.video_list.clear()
        busy = getattr(self, "_busy", None) if self.worker and self.worker.isRunning() else None
        for path, p in self.projects.items():
            status = "Bezig met verwerken…" if path == busy else self.status_of(p)
            it = QListWidgetItem(f"{Path(path).name}\n{status}")
            it.setData(Qt.UserRole, path)
            it.setData(KLEUR_ROL, stijl.ACCENT if path == busy else "#30a14e" if p.processed else "#ff9f0a" if p.lines else "#a9a9af")
            it.setToolTip(f"{Path(path).name}\n{status}")
            self.video_list.addItem(it)
            if path == current:
                self.video_list.setCurrentItem(it)
        self.video_list.blockSignals(False)
        ready = sum(1 for p in self.projects.values() if p.lines and not p.processed)
        self.run_all_btn.setText(f"Verwerk klaarstaande ({ready})" if ready else "Verwerk klaarstaande")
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
            self.canvas._pas_hoogte()
            self.canvas.lines = []
            self.canvas.update()
            self.video_label.setText("")
            self.video_meta.setText("")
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
        lay.setContentsMargins(24, 4, 12, 20)
        lay.setSpacing(20)
        left = QVBoxLayout()
        left.setSpacing(12)
        top = QHBoxLayout()
        namen = QVBoxLayout()
        namen.setSpacing(2)
        self.video_label = tekstlabel("", "titel")
        self.video_label.setMinimumWidth(50)
        self.video_meta = tekstlabel("", "uitleg")
        namen.addWidget(self.video_label)
        namen.addWidget(self.video_meta)
        top.addLayout(namen, 1)
        self.copy_btn = QPushButton("Tellijnen overnemen van…")
        self.copy_btn.setToolTip("Neem de tellijnen en instellingen over van een andere video van dezelfde camera.")
        self.copy_btn.clicked.connect(self.copy_from_menu)
        top.addWidget(self.copy_btn)
        left.addLayout(top)
        self.canvas = LineCanvas()
        self.canvas.lineDrawn.connect(self.add_line)
        self.canvas.ijkDrawn.connect(self.add_ijk)
        hint = self.hint = tekstlabel("", "uitleg")
        hint.setWordWrap(True)
        left.addWidget(hint)
        left.addWidget(self.canvas, 1)
        # Aandachtspunten staan onder het beeld, zodat ze altijd zichtbaar zijn.
        self.checks = QLabel("")
        self.checks.setWordWrap(True)
        self.checks.setTextFormat(Qt.RichText)
        self.checks.setObjectName("doorzichtig")
        self.checks.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.checks_box = QFrame()
        self.checks_box.setObjectName("kaart")
        cl = QVBoxLayout(self.checks_box)
        cl.setContentsMargins(16, 10, 8, 10)
        self.checks_rol = QScrollArea()
        self.checks_rol.setWidgetResizable(True)
        self.checks_rol.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.checks_rol.setWidget(self.checks)
        cl.addWidget(self.checks_rol)
        self.checks_box.hide()
        left.addWidget(self.checks_box)
        left.addStretch(0)
        lay.addLayout(left, 1)

        panel = QWidget()
        panel.setObjectName("doorzichtig")
        right = QVBoxLayout(panel)
        right.setContentsMargins(0, 0, 12, 0)
        right.setSpacing(4)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(panel)
        side = QWidget()
        side.setFixedWidth(348)
        sv = QVBoxLayout(side)
        sv.setContentsMargins(0, 0, 0, 0)
        sv.setSpacing(12)
        sv.addWidget(scroll, 1)
        g = QGroupBox("Tellijnen")
        gl = QVBoxLayout(g)
        gl.setSpacing(10)
        self.line_list = QListWidget()
        self.line_list.setObjectName("kaal")
        self.line_list.setFixedHeight(33)
        self.line_list.itemSelectionChanged.connect(self._lijn_gekozen)
        gl.addWidget(self.line_list)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.line_btns = []
        for text, fn in (("Hernoemen", self.rename_line), ("Omdraaien", self.flip_line), ("Verwijderen", self.delete_line)):
            bb = QPushButton(text)
            bb.setObjectName("smal")
            bb.clicked.connect(fn)
            self.line_btns.append(bb)
            row.addWidget(bb)
        self._lijn_gekozen()
        gl.addLayout(row)
        self.junction = Schakelaar("Kruispunt of rotonde", "Telt afslagbewegingen")
        self.junction.setToolTip(
            "Teken op elke arm één lijn, dwars over alle rijstroken in beide richtingen, en geef hem de naam van "
            "de arm (bijvoorbeeld de straatnaam of Noord). Leg de lijn een stukje van het midden af, op een plek "
            "waar de voertuigen goed zichtbaar zijn, en niet vlak naast de lijn van een andere arm.\n\n"
            "Een voertuig dat het kruispunt via arm A oprijdt en via arm B verlaat telt als ‘A → B’. Raakt het "
            "onderweg even uit beeld, dan worden de stukken aan elkaar geknoopt. Kwam het pas midden op het "
            "kruispunt in beeld, dan wordt de herkomst geschat en krijgt de telling een twijfelvlag.\n\n"
            "In Excel komt er een tabblad ‘Afslagbewegingen’ bij met de herkomst-bestemmingstabel.")
        self.junction.toggled.connect(self.on_junction)
        gl.addWidget(self.junction)
        self.motorway = Schakelaar("Autosnelweg", "Geen fiets, brommer of voetganger")
        self.motorway.setToolTip("Aanvinken bij een weg waar alleen snelverkeer rijdt. Een tweewieler telt dan "
                                 "altijd als motor, nooit als brommer of fiets.")
        gl.addWidget(self.motorway)
        self.probe_btn = QPushButton("Controleer met proefbeelden")
        self.probe_btn.setToolTip("Herkent voertuigen op een aantal beelden uit de video en laat met oranje stippen "
                                  "zien waar verkeer langs het einde van een lijn rijdt. Dat verkeer zou niet geteld "
                                  "worden.")
        self.probe_btn.clicked.connect(self.run_probe)
        gl.addWidget(self.probe_btn)
        right.addWidget(g)

        gs = QGroupBox("Snelheid meten")
        sl = QVBoxLayout(gs)
        sl.setSpacing(10)
        self.ijk_btn = QPushButton("IJklijn tekenen")
        self.ijk_btn.setCheckable(True)
        self.ijk_btn.setToolTip("Sleep langs een onderbroken streep op de weg, van dichtbij naar veraf, zo lang "
                                "mogelijk. Doe daarna hetzelfde op een tweede lijn die er evenwijdig naast ligt "
                                "(onderbroken of doorgetrokken). De streepjes worden zelf gevonden.")
        self.ijk_btn.toggled.connect(self.toggle_ijk)
        self.ijk_btn.toggled.connect(lambda _: self.update_hint())
        self.ijk_patroon = keuzelijst()
        for name, (a, b) in snelheid.PATRONEN.items():
            self.ijk_patroon.addItem(name, (a, b))
        self.ijk_patroon.addItem("Doorgetrokken lijn (alleen dwarsafstand)", (0.0, 0.0))
        self.ijk_patroon.addItem("Eigen maat…", None)
        self.ijk_patroon.setToolTip("Maat van de onderbroken streep waarlangs je de ijklijn tekent.")
        sl.addWidget(self.ijk_patroon)
        rowi = QHBoxLayout()
        rowi.setSpacing(6)
        wis = QPushButton("IJking wissen")
        wis.clicked.connect(self.clear_ijk)
        rowi.addWidget(self.ijk_btn, 1)
        rowi.addWidget(wis, 1)
        sl.addLayout(rowi)
        self.ijk_status = QLabel("Geen snelheid: teken twee ijklijnen.")
        self.ijk_status.setObjectName("hint")
        self.ijk_status.setWordWrap(True)
        sl.addWidget(self.ijk_status)

        g2 = QGroupBox("Opname")
        f = self._formulier(g2)
        self.start_edit = QDateTimeEdit()
        self.start_edit.setDisplayFormat("dd-MM-yyyy HH:mm:ss")
        self.start_edit.setCalendarPopup(True)
        self.start_edit.dateTimeChanged.connect(self.on_start_edited)
        f.addRow("Begintijd", self.start_edit)
        self.clock_img = QLabel()
        self.clock_img.setToolTip("De klok uit de video, om de begintijd mee te vergelijken.")
        f.addRow("Klok in beeld", self.clock_img)
        self.interval = keuzelijst()
        for m in (5, 15, 30, 60):
            self.interval.addItem(f"{m} minuten", m)
        self.interval.setCurrentIndex(1)
        f.addRow("Tellen per", self.interval)
        right.addWidget(g2)
        right.addWidget(gs)

        g3 = QGroupBox("Verwerking")
        f3 = self._formulier(g3)
        self.model = keuzelijst()
        for key, label in MODEL_LABELS.items():
            self.model.addItem(label, key)
        f3.addRow("Model", self.model)
        self.stride = keuzelijst()
        self.stride.addItem("Automatisch (aanbevolen)", 0)
        self.stride.setToolTip("Automatisch: overdag elk beeld (mist het minst), in het donker ca. 10 per seconde.")
        self.stride.addItem("Elk beeld", 1)
        self.stride.addItem("Elk 2e beeld (kan missen)", 2)
        self.stride.addItem("Elk 3e beeld", 3)
        self.stride.addItem("Elk 5e beeld (mist het meest)", 5)
        f3.addRow("Analyse", self.stride)
        self.doubt = QSlider(Qt.Horizontal)
        self.doubt.setRange(30, 90)
        self.doubt.setValue(70)
        self.doubt_label = QLabel()
        self.doubt.setToolTip("Tellingen waarvan het programma minder zeker is dan dit, komen als twijfelgeval in het controlescherm.")
        self.doubt.valueChanged.connect(lambda v: self.doubt_label.setText(f"onder {v}%"))
        self.doubt.valueChanged.emit(70)
        dr = QHBoxLayout()
        dr.setSpacing(12)
        dr.addWidget(self.doubt)
        dr.addWidget(self.doubt_label)
        f3.addRow("Twijfel", dr)
        right.addWidget(g3)
        right.addStretch(1)
        for combo in panel.findChildren(QComboBox):
            combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(12)
        # De startknop blijft altijd in beeld, onder het schuifpaneel.
        self.start_btn = QPushButton("Verwerk deze video")
        self.start_btn.setObjectName("primary")
        self.start_btn.setEnabled(False)
        self.start_btn.clicked.connect(self.start_processing)
        knop = QHBoxLayout()
        knop.setContentsMargins(0, 0, 12, 0)
        knop.addWidget(self.start_btn)
        sv.addLayout(knop)
        lay.addWidget(side, 0)
        self.update_hint()
        return w

    @staticmethod
    def _formulier(kaart) -> QFormLayout:
        f = QFormLayout(kaart)
        f.setVerticalSpacing(10)
        f.setHorizontalSpacing(14)
        f.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        f.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        return f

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
        if not self._start_unknown:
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
        self.video_label.setText(Path(path).stem)
        self.video_meta.setText(f"{length}, {frame.shape[1]} × {frame.shape[0]} beeldpunten")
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
        self._start_unknown = not p.start
        dt = p.start_dt() or datetime.now().replace(microsecond=0)
        self.start_edit.blockSignals(True)
        self.start_edit.setDateTime(QDateTime(dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second))
        self.start_edit.blockSignals(False)
        box = klok.klokvak(frame)
        if box is not None:
            r0, r1, c0, c1 = box
            # Alleen tijd en datum (rechts in het vak), groot genoeg om te lezen.
            c0 = max(c0, c1 - int(9.4 * (r1 - r0)))      # 19 tekens: uu:mm:ss dd/mm/jjjj
            self.clock_img.setPixmap(to_pixmap(np.ascontiguousarray(frame[r0:r1, c0:c1])).scaledToHeight(20, Qt.SmoothTransformation))
        else:
            self.clock_img.setPixmap(QPixmap())
            self.clock_img.setText("geen klok gevonden")
        self.start_edit.setToolTip({"klok": "Gelezen uit de klok in beeld.",
                                    "bestandsnaam": "Uit de bestandsnaam; het jaar staat daar niet in en is geschat."}
                                   .get(p.start_bron, ""))
        self.frame_size = (frame.shape[1], frame.shape[0])
        self.canvas.junction = p.settings.junction
        self.canvas.langs = self._langs(p)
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
        for i, l in enumerate(self.project.lines):
            self.line_list.addItem(QListWidgetItem(stijl.stip(LINE_COLORS[i % len(LINE_COLORS)]), l.name))
        n = len(self.project.lines)
        self.line_list.setFixedHeight(min(4, max(1, n)) * max(30, self.line_list.sizeHintForRow(0)) + 2)
        self.canvas.update()
        self.start_btn.setEnabled(bool(self.project.lines))
        self.canvas.langs = self._langs(self.project)
        self.sync_followers()
        self.refresh_list()
        self.refresh_checks()

    def add_line(self, a, b):
        if not self.project:
            return
        used = {l.name for l in self.project.lines}
        name = next(f"Lijn {c}" for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if f"Lijn {c}" not in used)
        if self.junction.isChecked():
            name = next(f"Arm {k}" for k in range(1, 99) if f"Arm {k}" not in used)
            new, ok = QInputDialog.getText(self, "Arm van het kruispunt",
                                           "Naam van deze arm (straatnaam, of Noord/Oost/Zuid/West):", text=name)
            if ok and new.strip() and new.strip() not in used:
                name = new.strip()
        self.follow.pop(self.project.video, None)
        self.project.lines.append(CountLine(name, a, b))
        self.refresh_lines()

    def _lijn_gekozen(self):
        for b in self.line_btns:
            b.setEnabled(bool(self.line_list.selectedItems()))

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
            self.ijk_status.setText(f"<span style='color:{stijl.ROOD}'>Geen snelheid: {fout}</span>")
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
        self.refresh_checks()
        self.ijk_status.setToolTip("")
        c = self.project.ijking if self.project else None
        n = len(self.canvas.ijklijnen)
        if c is None:
            self.ijk_status.setText("Geen snelheid: teken twee onderbroken ijklijnen." if n == 0 else
                                    f"{n} ijklijn(en) getekend. Nodig: twee onderbroken lijnen langs de weg (de tweede "
                                    f"mag op de andere rijbaan liggen).")
            return
        self.ijk_status.setText(
            f"<span style='color:{stijl.GROEN}'>Snelheid wordt gemeten</span> op {c.y_max - c.y_min:.0f} m weg "
            f"(±{nl(c.rel_fout * 196)}%). Klopt het gele raster met de weg (vakjes van 6 m lang, 3,5 m breed)? "
            f"Dan is de ijking goed.")
        self.ijk_status.setToolTip(
            f"Controle: {c.controle}. Restfout {nl(c.rest_px)} beeldpunt. Onzekerheid van de schaal "
            f"±{nl(c.rel_fout * 196)}% (95%). Snelheid wordt alleen op dit stuk gemeten, tot ca. 12 m naast de "
            f"buitenste ijklijn.")

    # ---------------------------------------------------------------- Hulp bij het instellen
    def update_hint(self):
        if self.ijk_btn.isChecked():
            t = ("<b>IJklijn:</b> sleep precies over een onderbroken streep, van dichtbij tot zo ver mogelijk in "
                 "beeld. Teken daarna een tweede lijn over de streep ernaast (mag op de andere rijbaan).")
        elif self.junction.isChecked():
            t = ("<b>Kruispunt:</b> teken op élke arm één lijn dwars over alle rijstroken, een stukje van het "
                 "midden af. Laat de lijnen van naast elkaar liggende armen op elkaar aansluiten, zodat er geen "
                 "gat is waar verkeer tussendoor kan.")
        else:
            t = ("<b>Tellijn:</b> sleep dwars over de hele weg, van berm tot berm, liefst midden in beeld. "
                 "De pijl wijst de richting ‘heen’ aan. Twijfel? Klik op ‘Controleer met proefbeelden’.")
        self.hint.setText(t)

    def on_junction(self, on):
        self.canvas.junction = on
        self.canvas.update()
        self.update_hint()
        if self.project:
            self.project.settings.junction = on
        self.refresh_checks()

    def on_start_edited(self, _dt):
        self._start_unknown = False
        if self.project:
            self.project.start = self.start_edit.dateTime().toPython().isoformat()
            self.project.start_bron = "hand"
        self.refresh_checks()

    @staticmethod
    def _sig(p: Project):
        return tuple((l.name, tuple(l.p1), tuple(l.p2)) for l in p.lines)

    def _proef(self, p: Project):
        """Laatste controle met proefbeelden, alleen als de lijnen sindsdien niet zijn veranderd."""
        pr = self.proef.get(p.video)
        return pr if pr is not None and pr.lijnen == self._sig(p) else None

    def _langs(self, p: Project) -> list:
        pr = self._proef(p)
        return [pt for pts in pr.langs.values() for pt in pts] if pr else []

    def check_points(self, p: Project, size=None) -> list:
        """Aandachtspunten voor één video (instellingen + laatste controle met proefbeelden)."""
        if size is None:
            cap = cv2.VideoCapture(p.video)
            size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            cap.release()
        ijk = self.canvas.ijklijnen if p is self.project else []
        out = instelcheck.geometrie(p.lines, *size, junction=p.settings.junction, ijklijnen=len(ijk),
                                    geijkt=p.ijking is not None)
        pr = self._proef(p)
        if pr is not None:
            out += instelcheck.proef_punten(pr)
        if p is self.project and self._start_unknown:
            out.append(instelcheck.Punt(1, "Vul de begintijd van de opname in (vergelijk met de klok in beeld). "
                                           "Anders kloppen de tijden in Excel niet."))
        elif p.start_bron == "bestandsnaam":
            out.append(instelcheck.Punt(1, "De begintijd komt uit de bestandsnaam; het jaar staat daar niet in en is "
                                           "geschat. Vergelijk met de klok in beeld."))
        return out

    def refresh_checks(self):
        if not hasattr(self, "checks"):
            return
        self._refresh_checks()
        self.refresh_checks_hoogte()

    def refresh_checks_hoogte(self):
        tekst = self.checks.text()
        self.checks_box.setVisible(bool(tekst))
        if tekst:
            breed = max(200, self.canvas.width() - 40)
            self.checks_box.setFixedHeight(min(158, self.checks.heightForWidth(breed) + 24))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        QTimer.singleShot(0, self.refresh_checks_hoogte)

    def _refresh_checks(self):
        p = self.project
        if not p or not p.lines and not getattr(self, "frame_size", None):
            self.checks.setText("")
            return
        pts = self.check_points(p, getattr(self, "frame_size", None))
        pr = self._proef(p)
        if not pts:
            ok = "Gecontroleerd met proefbeelden: geen verkeer langs de lijneinden." if pr else \
                 "Geen aandachtspunten. Klik eventueel op ‘Controleer met proefbeelden’."
            self.checks.setText(f"<span style='color:{stijl.GROEN}'><b>✓</b>&nbsp; {ok}</span>")
            return
        rows = "".join(f"<tr><td style='color:{stijl.ROOD if q.ernst > 1 else '#d98200'}; padding:3px 9px 0 0'>●</td>"
                       f"<td style='padding:3px 0 0 0'>{q.tekst}</td></tr>" for q in pts)
        self.checks.setText(f"<b>Aandachtspunten</b><table cellspacing='0' cellpadding='0'>{rows}</table>")

    def run_probe(self):
        p = self.project
        if not p or not p.lines:
            return
        self.store_setup()
        self.probe_btn.setEnabled(False)
        self.probe_btn.setText("Bezig met proefbeelden…")
        QApplication.setOverrideCursor(Qt.WaitCursor)
        QApplication.processEvents()
        try:
            model = pipeline.model_for(p)
            if self._probe_det is None or self._probe_det[0] != model:
                self._probe_det = (model, Detector(model, conf=0.3))
            frames = instelcheck.sample_frames(p.video, 24)
            pr = instelcheck.proefbeelden(frames, self._probe_det[1], p.lines)
        except Exception as e:  # noqa: BLE001 - de gebruiker moet gewoon verder kunnen
            QMessageBox.warning(self, "Controle", f"De controle met proefbeelden lukte niet:\n{e}")
            return
        finally:
            QApplication.restoreOverrideCursor()
            self.probe_btn.setEnabled(True)
            self.probe_btn.setText("Controleer met proefbeelden")
        pr.lijnen = self._sig(p)
        self.proef[p.video] = pr
        self.canvas.langs = self._langs(p)
        self.canvas.update()
        self.refresh_checks()

    def confirm_start(self, projects: list[Project]) -> bool:
        """Waarschuwt vóór het verwerken als de instelling tellingen kan missen."""
        lines = []
        for p in projects:
            ernstig = [q.tekst for q in self.check_points(p, getattr(self, "frame_size", None) if p is self.project else None)
                       if q.ernst > 1]
            if ernstig:
                lines.append(f"{Path(p.video).name}:\n  • " + "\n  • ".join(ernstig))
        if not lines:
            return True
        return QMessageBox.question(
            self, "Instelling controleren",
            "Er zijn aandachtspunten waardoor voertuigen gemist kunnen worden:\n\n" + "\n\n".join(lines[:5])
            + ("\n\n…" if len(lines) > 5 else "") + "\n\nToch verwerken?") == QMessageBox.Yes

    # ---------------------------------------------------------------- 2. Verwerken
    def _build_run(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(24, 4, 24, 20)
        lay.setSpacing(12)
        kop = QHBoxLayout()
        tekst = QVBoxLayout()
        tekst.setSpacing(3)
        self.run_name = tekstlabel("", "uitleg")
        self.run_status = tekstlabel("", "titel")
        tekst.addWidget(self.run_name)
        tekst.addWidget(self.run_status)
        kop.addLayout(tekst, 1)
        self.stop_btn = QPushButton("Stoppen")
        self.stop_btn.setObjectName("danger")
        self.stop_btn.clicked.connect(self.stop_processing)
        kop.addWidget(self.stop_btn, 0, Qt.AlignBottom)
        lay.addLayout(kop)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        lay.addWidget(self.bar)
        self.run_detail = tekstlabel("", "uitleg")
        lay.addWidget(self.run_detail)
        self.preview = BeeldVlak(omlijst=False)
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumHeight(240)
        lay.addWidget(self.preview, 1)
        return w

    def start_processing(self):
        p = self.project
        if p.processed and any(e.status not in ("auto", BESIDE) for e in p.events):
            if QMessageBox.question(self, "Opnieuw verwerken", "Deze video is al verwerkt en er zijn tellingen "
                                    "gecontroleerd. Opnieuw verwerken wist die controles. Doorgaan?") != QMessageBox.Yes:
                return
        self.store_setup()
        if not self.confirm_start([p]):
            return
        self._start([p])

    def start_all(self):
        self.store_setup()
        todo = [p for p in self.projects.values() if p.lines and not p.processed]
        if todo and self.confirm_start(todo):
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
        self.run_name.setText("")
        self.run_detail.setText("")
        self.preview.setPixmap(QPixmap())
        self.preview.setText("Het beeld verschijnt zodra het verwerken begint")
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
        self.run_name.setText(f"Video {i} van {n}: {name}" if n > 1 else name)
        self._busy = self.worker.projects[i - 1].video if self.worker else None
        self.refresh_list()

    def stop_processing(self):
        if self.worker:
            self.worker.stop = True
            self.stop_btn.setEnabled(False)

    def on_progress(self, pr):
        self.bar.setMaximum(max(1, pr.total))
        self.bar.setValue(pr.frame)
        if pr.phase == "categorie":
            self.run_status.setText(f"Categorieën bepalen, {pr.frame} van {pr.total}")
            return
        fps = self.worker.projects[0].fps if self.worker else 25.0
        left = (pr.total - pr.frame) / max(pr.fps, 1e-6)
        self.run_status.setText(f"{pr.counted} {'voertuig' if pr.counted == 1 else 'voertuigen'} geteld")
        night = f", donker beeld, model {MODEL_LABELS.get(pr.model, pr.model)}" if pr.dark and pr.model else ""
        if pr.frame == 0:                  # nog geen snelheid bekend, dus ook geen resterende tijd
            self.run_detail.setText(self.worker.device)
        else:
            self.run_detail.setText(f"{self.worker.device}{night}   ·   {nl(pr.fps / fps)}× afspeelsnelheid "
                                    f"({pr.fps:.0f} beelden per seconde)   ·   nog ongeveer {int(left // 60)} min {int(left % 60)} s")
        if pr.preview is not None:
            self.preview.toon(to_pixmap(pr.preview))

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
        lay.setContentsMargins(24, 4, 24, 20)
        lay.setSpacing(14)
        top = QHBoxLayout()
        top.setSpacing(8)
        kop = QVBoxLayout()
        kop.setSpacing(2)
        self.review_status = tekstlabel("", "titel")
        self.review_sub = tekstlabel("", "uitleg")
        kop.addWidget(self.review_status)
        kop.addWidget(self.review_sub)
        top.addLayout(kop, 1)
        self.filter = keuzelijst()
        self.filter.setMaxVisibleItems(24)
        self.filter.addItem("Twijfelgevallen (nog te controleren)", "todo")
        self.filter.addItem("Alle tellingen", "all")
        self.filter.addItem("Gecorrigeerd of verwijderd", "changed")
        self.filter.addItem("Langs het einde van een tellijn", "beside")
        for c in CATEGORIES:
            self.filter.addItem(f"Alleen: {c}", c)
        self.filter.currentIndexChanged.connect(lambda _: self.fill_table())
        for text, fn, tip in (
                ("Alle video's", self.do_export_all, "Eén totaalbestand (Excel of CSV) met de ruwe data van alle verwerkte video's in de lijst."),
                ("CSV", self.do_export_csv, "Ruwe data van deze video: één rij per passage, voor draaitabellen."),
                ("Exporteer naar Excel", self.do_export_excel, "Tabellen van deze video, plus het tabblad Ruwe data (één rij per passage).")):
            b = QPushButton(text)
            hoofd = fn == self.do_export_excel
            stijl.knopicoon(b, "export", "#ffffff" if hoofd else stijl.TEKST)
            if hoofd:
                b.setObjectName("primary")
            b.setToolTip(tip)
            b.clicked.connect(fn)
            top.addWidget(b, 0, Qt.AlignVCenter)
        lay.addLayout(top)

        split = QSplitter()
        split.setHandleWidth(20)
        split.setChildrenCollapsible(False)
        links = QWidget()
        ll = QVBoxLayout(links)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(10)
        ll.addWidget(self.filter)
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["Nr", "Tijdstip", "Stroom", "Categorie", "Zeker", "km/h", "Status"])
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(38)
        self.table.setShowGrid(False)
        self.table.setFont(stijl.cijfers(QApplication.font()))
        self.table.horizontalHeader().setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.table.horizontalHeader().setHighlightSections(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemSelectionChanged.connect(self.on_select)
        ll.addWidget(self.table, 1)
        split.addWidget(links)

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(12)
        self.player = ClipPlayer()
        rl.addWidget(self.player, 1)
        self.ev_info = QLabel("")
        self.ev_info.setWordWrap(True)
        rl.addWidget(self.ev_info)
        grid = QGridLayout()
        grid.setSpacing(6)
        self.cat_buttons = []
        for i, c in enumerate(CATEGORIES):
            b = ToetsKnop(c, SHORTCUTS[i])
            b.setToolTip(DESCRIPTIONS[c])
            b.clicked.connect(lambda _, c=c: self.set_category(c))
            grid.addWidget(b, i // 3, i % 3)
            self.cat_buttons.append(b)
            self.review_shortcuts.append(QShortcut(QKeySequence(SHORTCUTS[i]), w, activated=lambda c=c: self.set_category(c)))
        rl.addLayout(grid)
        row = QHBoxLayout()
        row.setSpacing(6)
        ok = ToetsKnop("Klopt", "Enter", midden=True)
        ok.zet_gekozen(True)               # de hoofdknop van dit scherm
        ok.clicked.connect(self.confirm)
        rm = ToetsKnop("Geen voertuig of dubbel", "Delete", gevaar=True, midden=True)
        rm.clicked.connect(self.remove)
        for b in (rm, ok):
            b.setMinimumHeight(38)
            row.addWidget(b, 1)
        rl.addLayout(row)
        for key, fn in ((Qt.Key_Return, self.confirm), (Qt.Key_Enter, self.confirm), (Qt.Key_Space, self.confirm),
                        (Qt.Key_Delete, self.remove)):
            self.review_shortcuts.append(QShortcut(QKeySequence(key), w, activated=fn))
        hint = tekstlabel("Na elke keuze springt de lijst naar de volgende telling. Blader zelf met de pijltjes.", "hint")
        hint.setToolTip("Sneltoetsen: de letter of het cijfer op de knop kiest de categorie, Enter of spatie bevestigt, "
                        "Delete verwijdert de telling.")
        hint.setWordWrap(True)
        rl.addWidget(hint)
        split.addWidget(right)
        split.setSizes([385, 655])
        split.setStretchFactor(0, 2)
        split.setStretchFactor(1, 3)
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
        # Kolommen die in deze lijst niets zeggen weglaten: geen snelheid gemeten, of overal dezelfde status.
        self.table.setColumnHidden(5, all(e.kmh is None for e in self.project.events))
        self.table.setColumnHidden(6, mode == "todo")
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
                b.zet_gekozen(False)

    @staticmethod
    def status_tekst(e) -> str:
        if e.status == "auto":
            return "●  Twijfel" if e.doubt else "Automatisch"
        return e.status[:1].upper() + e.status[1:]

    def _fill_row(self, r, e):
        clock = self.project.clock(e)
        kmh = f"{e.kmh:.0f}" if e.kmh is not None else ""
        vals = [str(e.id), clock.split(" ")[-1], e.stream, e.category, f"{e.confidence * 100:.0f}%", kmh, self.status_tekst(e)]
        for c, v in enumerate(vals):
            it = QTableWidgetItem(v)
            if c == 1:
                it.setToolTip(clock)
            if not e.counted:
                it.setForeground(QColor("#97979d"))
            elif c in (4, 6) and e.doubt and e.status == "auto":
                it.setForeground(QColor(stijl.ORANJE))        # ook bij de zekerheid: Status valt soms buiten beeld
            elif c == 6 and e.status == "auto":
                it.setForeground(QColor(stijl.TEKST_2))
            elif c == 6:
                it.setForeground(QColor(stijl.GROEN))
            self.table.setItem(r, c, it)

    def update_status(self):
        self.refresh_list()
        ev = self.project.events
        valid = sum(1 for e in ev if e.counted)
        todo = sum(1 for e in ev if e.doubt and e.status == "auto")
        beside = sum(1 for e in ev if e.status == BESIDE)
        text = f"{todo} {'twijfelgeval' if todo == 1 else 'twijfelgevallen'} te controleren" if todo else "Alles gecontroleerd"
        if beside:
            # Deze passages tellen niet mee. Zijn het er veel, dan is de tellijn te kort getekend.
            text += f"   ·   {beside} langs het einde van een tellijn (niet meegeteld)"
        self.review_status.setText(f"{valid} geteld")
        self.review_sub.setText(text)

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
        self.ev_info.setText(f"<b>Telling {e.id}</b>: {e.category}{auto}, stroom {e.stream}, {self.project.clock(e)}{speed}<br><span style='color:{stijl.TEKST_2}'>{reason}</span>")
        for b, c in zip(self.cat_buttons, CATEGORIES):
            b.zet_gekozen(c == e.category and e.counted)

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
        extra = (f"\n\nLet op: er staat nog 1 twijfelgeval open." if todo == 1 else
                 f"\n\nLet op: er staan nog {todo} twijfelgevallen open." if todo else "")
        QMessageBox.information(self, "Exporteren", f"Opgeslagen als:\n{path}{extra}")

    def do_export_excel(self):
        self._export(export.export_excel, ".xlsx", "Excel (*.xlsx)")

    def do_export_csv(self):
        self._export(export.export_csv, ".csv", "CSV (*.csv)")

    def do_export_all(self):
        done = [p for p in self.projects.values() if p.processed]
        if not done:
            QMessageBox.information(self, "Exporteren", "Er is nog geen video verwerkt.")
            return
        folder = self.project.folder.parent if self.project else Path(done[0].video).parent
        path, _ = QFileDialog.getSaveFileName(self, "Ruwe data van alle video's", str(folder / "ruwe_data_alle_videos.xlsx"),
                                              "Excel (*.xlsx);;CSV (*.csv)")
        if not path:
            return
        try:
            export.export_raw_all(done, path)
        except PermissionError:
            QMessageBox.warning(self, "Exporteren", "Het bestand is nog geopend in een ander programma. Sluit het en probeer opnieuw.")
            return
        n = sum(len(p.events) for p in done)
        QMessageBox.information(self, "Exporteren", f"{n} passages uit {len(done)} video's opgeslagen als:\n{path}")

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
        if clf.head is None:
            raise RuntimeError("klassenlaag (klassen_model.npz) ontbreekt: alleen tekstbeschrijvingen beschikbaar")
        lines.append(f"klassenlaag: {clf.head[0].shape}, klok-tekens: {len(klok._CHARS)}")
        if not clf.has_fine:
            raise RuntimeError("bijgetrainde beeldlaag ontbreekt in clip_vision.onnx (tools/meten/klassen/beeldlaag.npz)")
        lines.append("beeldlaag: aanwezig")
        if stijl.ontbrekend():
            raise RuntimeError(f"opmaakbestanden ontbreken: {', '.join(stijl.ontbrekend())}")
        if clf.groot is None:
            raise RuntimeError("groot beeldmodel (clip_groot.onnx) ontbreekt of laadt niet (tools/export_groot.py)")
        _, kansen = clf.embed([frame[:200, :300]], with_classes=True)
        lines.append(f"groot beeldmodel: {clf.groot_provider}, {kansen.shape}")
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
    if "--snelheidstest" in sys.argv:
        from .. import snelheidstest
        videos = [a for a in sys.argv[1:] if Path(a).is_file()]
        sys.exit(snelheidstest.write(videos[0] if videos else None))
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    for arg in sys.argv[1:]:
        if Path(arg).is_file():
            win.add_video(arg)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
