"""Hoofdvenster: 1. Instellen, 2. Verwerken, 3. Controleren (en exporteren), 4. Leren. Het uiterlijk staat in stijl.py."""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QDateTime, QEvent, QEventLoop, QLockFile, QPointF, QRectF, QSize, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import (
    QColor, QDesktopServices, QFont, QFontMetrics, QImage, QKeySequence, QPainter, QPainterPath, QPen, QPixmap, QShortcut,
)
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QComboBox, QDateTimeEdit, QFileDialog, QFormLayout, QFrame, QGridLayout, QGroupBox,
    QHBoxLayout, QHeaderView, QInputDialog, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMenu, QMessageBox, QProgressBar, QProgressDialog,
    QPushButton, QScrollArea, QSlider, QSplitter, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)

from .. import versie
from .. import bibliotheek, controlevideo, export, instelcheck, klok, pipeline, projecten, snelheid, tegelijk, telkeuze, training
from ..categories import CATEGORIES, DESCRIPTIONS, SHORTCUTS, VEELGEBRUIKT
from ..counting import BESIDE, CountLine
from ..classifier import Classifier
from ..detector import MODEL_LABELS, MODEL_UITLEG, Detector, models_dir
from ..project import Project, camera_uit_naam, find_start, start_from_filename
from . import stijl
from .controle import ClipPlayer, ControleTabel, Galerij, to_pixmap
from .leren import LerenTab
from .telkeuze import TelkeuzeVenster
from .onderdelen import (
    KLEUR_ROL, BeeldVlak, InfoKnop, Schakelaar, Stappenbalk, ToetsKnop, UitklapKop, VideoRegel, keuzelijst, melding, met_info,
    rij_met_info, tekstlabel, vraag,
)


def nl(x: float, d: int = 1) -> str:
    """Getal met decimale komma, zoals in het Nederlands."""
    return f"{x:.{d}f}".replace(".", ",")


def beeldmaat(video: str) -> tuple[int, int] | None:
    """Breedte en hoogte van een video, of None als het bestand er niet (meer) is."""
    cap = cv2.VideoCapture(video)
    maat = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return maat if all(maat) else None


def verken(path: str) -> Project | None:
    """Kijkt of een video te openen is en maakt er het project bij (begintijd, beelden per seconde, camera).
    Geeft None als het bestand niet als video te lezen is. Raakt het venster niet aan, dus mag buiten de
    hoofddraad draaien: bij een lange rij op een netwerk- of Drive-map kost dit per video al gauw seconden."""
    cap = cv2.VideoCapture(path)
    try:
        if not (cap.isOpened() and cap.get(cv2.CAP_PROP_FRAME_COUNT) > 0):
            return None
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        p = Project.for_video(path)
        p.fps = fps
        if not p.camera:
            p.camera = camera_uit_naam(path)
        if not p.camera:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fps))
            gelezen, beeld = cap.read()
            p.camera = klok.camera(beeld) if gelezen else ""
        return p
    finally:
        cap.release()


def aantal_videos(n: int) -> str:
    return "1 video" if n == 1 else f"{n} video's"


def resttijd(sec: float) -> str:
    """Resterende tijd in gewone woorden; op de seconde nauwkeurig is schijnzekerheid."""
    if sec < 50:
        return "Nog minder dan een minuut"
    m = max(1, round(sec / 60))
    if m < 60:
        return f"Nog ongeveer {m} {'minuut' if m == 1 else 'minuten'}"
    return f"Nog ongeveer {m // 60} uur" + (f" en {m % 60} minuten" if m % 60 else "")


def log_error(exc_info=None) -> None:
    """Schrijft een onverwachte fout naar fouten.log naast de modellenmap (%LOCALAPPDATA%\\Verkeerstelling), zodat
    achteraf te zien is wat er misging. Het programma zelf heeft geen venster voor foutmeldingen."""
    import traceback
    try:
        with open(models_dir().parent / "fouten.log", "a", encoding="utf-8") as f:
            f.write(f"\n--- {datetime.now():%Y-%m-%d %H:%M:%S}\n")
            f.write("".join(traceback.format_exception(*(exc_info or sys.exc_info()))))
    except OSError:
        pass


LINE_COLORS = stijl.LIJNKLEUREN
PROEF_S = 300.0                            # lengte van een proefrun, in seconden
KEUZE_TIP = ("Tel alleen bepaalde stroken, routes of voertuigen, of sluit een stuk van het beeld uit. Het is een "
             "filter op de uitkomst: de video hoeft niet opnieuw en je kunt altijd terug.")
VIDEO_EXT = {".mp4", ".m4v", ".avi", ".mov", ".mkv", ".ts"}

# Uitleg achter de info-knoppen. Op het scherm zelf staat alleen de korte versie.
UITLEG = {
    "tellijn": ("Een goede tellijn", "De plek van de tellijn bepaalt hoe goed er geteld wordt.<br><br>"
                "<b>Dwars over de weg</b>, van berm tot berm en aan beide kanten een stukje verder dan de rijbaan. "
                "Zo rijdt niemand langs het uiteinde.<br><br>"
                "<b>Midden in beeld en dichtbij</b>, waar de voertuigen groot en helemaal te zien zijn. Niet tegen de "
                "rand van het beeld: daar is een voertuig nog maar half in beeld en is de rijrichting onzeker.<br><br>"
                "<b>Niet achter een obstakel</b>: geen boom, mast, reling of geparkeerde auto op de lijn.<br><br>"
                "<b>Niet waar verkeer stilstaat</b>, zoals vlak voor een stopstreep of oversteek.<br><br>"
                "De pijl wijst de richting ‘heen’ aan. De andere kant op telt als ‘terug’. Klopt de pijl niet, kies "
                "dan Omdraaien. Versleep een uiteinde om de lijn bij te stellen.<br><br>Het programma kijkt vóór het "
                "verwerken zelf op proefbeelden of er verkeer langs de uiteinden rijdt. Wil je maar één strook of "
                "richting tellen, trek de lijn dan toch over de hele weg en kies daarna Wat telt mee?"),
    "kruispunt": ("Kruispunt of rotonde", "Teken op elke arm één lijn, dwars over alle rijstroken en een stukje van "
                  "het midden af. Geef hem de naam van de arm, zoals Noord of de straatnaam.<br><br>Wie via Noord "
                  "oprijdt en via Oost verlaat, telt als ‘Noord → Oost’. Raakt een voertuig even uit beeld, dan "
                  "worden de stukken aan elkaar geknoopt. Is de herkomst geschat, dan staat de telling bij de "
                  "twijfelgevallen.<br><br>In Excel komt er een tabblad Afslagbewegingen bij."),
    "snelweg": ("Autosnelweg", "Voor wegen met alleen snelverkeer. Een tweewieler telt dan altijd als motor, nooit "
                "als fiets of brommer."),
    "ijk": ("Snelheid meten", "Om snelheid te meten moet het programma weten hoeveel meter een beeldpunt is. Dat "
            "leert het van de strepen op de weg, want die hebben een vaste maat.<br><br>"
            "<b>1.</b> Kies het soort streep. De maat wordt dan vanzelf ingevuld: op een autosnelweg is een streep 3 "
            "meter lang met 9 meter ertussen, op andere wegen gelden andere vaste maten. Wijkt jouw weg af, kies dan "
            "Eigen maat en vul in wat je buiten of op een luchtfoto hebt gemeten.<br><br>"
            "<b>2.</b> Teken een ijklijn precies over een onderbroken streep, van dichtbij tot zo ver mogelijk in "
            "beeld. De streepjes worden zelf gevonden.<br><br>"
            "<b>3.</b> Teken een tweede ijklijn over een streep ernaast en vul in hoe ver die van de eerste ligt. Een "
            "rijstrook op de snelweg is 3,5 meter breed; dat staat er daarom al.<br><br>"
            "Daarna verschijnt een geel raster van 6 bij 3,5 meter. Ligt dat netjes op de weg, dan klopt de ijking."
            "<br><br><b>Gewone weg met alleen een middenstreep.</b> Teken de eerste ijklijn over de middenstreep. "
            "Teken daarna de kantstreep links en de kantstreep rechts, elk met 'Doorgetrokken lijn', en vul de "
            "afstand tot de middenstreep in (de ene kant plus, de andere min; een rijstrook is ongeveer 3 meter). "
            "Is er maar één andere lijn, dan kan het ook; de marge is dan groter.<br><br>"
            "<b>Te weinig of geen streepjes.</b> Kies 'Eigen afstand'. Trek de lijn langs de weg tussen twee punten "
            "waarvan je de afstand weet en vul die in. Het handigst: van het begin van een streepje tot het begin "
            "van een streepje verderop (streep plus tussenruimte is buiten de bebouwde kom meestal 12 meter). Een "
            "afstand van een luchtfoto of kaart kan ook. Teken er daarna één of twee kantstrepen bij."),
    "tijd": ("Begintijd", "Het tijdstip waarop de opname begint. Alle tijden in Excel rekenen vanaf hier.<br><br>Staat "
             "de datum en tijd in de bestandsnaam, zoals bij ReoLink, dan komt de begintijd daaruit. Anders wordt de "
             "klok in beeld gelezen. Onder het vak staat waar de begintijd vandaan komt.<br><br><b>Klok in beeld</b> "
             "is de klok uit het eerste beeld van de video, om mee te vergelijken. Een seconde verschil is "
             "gewoon."),
    "opties": ("Meer opties", "<b>Tellen per</b> is de tijd per rij in Excel.<br><br><b>Model</b>: Snel is genoeg voor de "
               "meeste beelden en schakelt zelf over als het beeld donker of lastig is. Onder de keuzelijst staat "
               "voor welk beeld elk model bedoeld is.<br><br><b>Analyse</b>: automatisch bekijkt overdag elk beeld en in het donker "
               "ongeveer tien per seconde. Beelden overslaan gaat sneller, maar kan voertuigen missen.<br><br>"
               "<b>Twijfel</b>: is het programma minder zeker dan dit, dan vraagt het jou om mee te kijken."),
    "toetsen": ("Zo controleer je snel", "In beeld zie je de tellijn, het voertuig in een geel kader, de stroom en een "
                "pijl in de rijrichting.<br><br><b>Klopt het?</b> Druk op pijl omlaag. De telling krijgt een groen "
                "vinkje en de volgende verschijnt.<br><br><b>Andere soort?</b> Druk op het cijfer of de letter op de "
                "tegel. 1 tot en met 9 zijn de soorten die het meest voorkomen.<br><br><b>Reed hij de andere kant "
                "op?</b> Druk op R en daarna op pijl omlaag.<br><br><b>Geen voertuig, of dubbel?</b> Druk op X. Een voertuig dat vlak ervoor of erna op dezelfde "
                "lijn al geteld is, staat met een blauw kader in beeld. Zie je twee kaders om hetzelfde voertuig, dan "
                "is deze telling dubbel."
                "<br><br>Met pijl omhoog ga je terug. Met F wissel je tussen een foto en een versneld filmpje."),
}


class LineCanvas(QWidget):
    """Toont een beeld uit de video. Sleep met de muis om een tellijn te tekenen (of, in de stand 'ijk', een
    ijklijn langs de wegmarkering voor de snelheid)."""
    lineDrawn = Signal(tuple, tuple)
    ijkDrawn = Signal(tuple, tuple)
    lineMoved = Signal(int)
    lineClicked = Signal(int)          # -1: naast alle lijnen geklikt
    GREEP = 10                         # zo dichtbij (beeldpunten op het scherm) pak je een lijneinde vast

    def __init__(self):
        super().__init__()
        self.pix: QPixmap | None = None
        self.frame = None
        self.lines: list[CountLine] = []
        self.ijk_mode = False
        self.ijklijnen: list = []          # snelheid.IjkLijn
        self.ijking = None                 # snelheid.Ijking, voor het raster ter controle
        self._drag = None
        self._greep = None                 # (lijn, "p1" of "p2") die nu versleept wordt
        self._over = None                  # lijneinde onder de muis
        self.gekozen = -1
        self.setMouseTracking(True)
        self.toevoegen = QPushButton("Video toevoegen", self)
        self.toevoegen.setObjectName("primary")
        stijl.knopicoon(self.toevoegen, "plus", "#ffffff")
        self.toevoegen.setCursor(Qt.PointingHandCursor)
        self.openen = ""                   # naam van de video die nu geopend wordt
        self.junction = False              # kruispunt: lijnen zijn armen, zonder heen-pijl
        self.langs: list = []              # voetpunten van voertuigen langs een lijneinde (proefbeelden)
        self.setMinimumSize(400, 240)

    def set_frame(self, frame):
        self.frame = frame
        self.pix = to_pixmap(frame)
        self.toevoegen.hide()
        self.setCursor(Qt.CrossCursor)
        self._pas_hoogte()
        self.update()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._pas_hoogte()

    def toon_openen(self, naam: str):
        """Laat meteen zien dat er iets gebeurt; een grote video openen kan een paar tellen duren."""
        self.openen = naam
        self.toevoegen.setVisible(not naam and self.pix is None)
        self.repaint()

    def leeg(self):
        self.pix, self.lines, self.langs, self.ijklijnen, self.ijking, self.gekozen = None, [], [], [], None, -1
        self.toevoegen.show()
        self.setCursor(Qt.ArrowCursor)
        self._pas_hoogte()
        self.update()

    def _pas_hoogte(self):
        """Niet hoger dan het beeld zelf, zodat er geen lege balken boven en onder het beeld komen."""
        if self.pix:
            self.setMaximumHeight(max(self.minimumHeight(), round(self.width() * self.pix.height() / self.pix.width())))
        else:
            self.setMaximumHeight(16777215)
            self.toevoegen.adjustSize()
            self.toevoegen.move((self.width() - self.toevoegen.width()) // 2, self.height() // 2 + 38)

    def _geom(self):
        s = min(self.width() / self.pix.width(), self.height() / self.pix.height())
        ox, oy = (self.width() - self.pix.width() * s) / 2, (self.height() - self.pix.height() * s) / 2
        return s, ox, oy

    def _to_img(self, pos):
        s, ox, oy = self._geom()
        x = min(max((pos.x() - ox) / s, 0), self.pix.width())
        y = min(max((pos.y() - oy) / s, 0), self.pix.height())
        return (round(x, 1), round(y, 1))

    def _op_scherm(self, q) -> QPointF:
        s, ox, oy = self._geom()
        return QPointF(ox + q[0] * s, oy + q[1] * s)

    def _eind_bij(self, pos):
        """Lijneinde vlak bij de muis, als (lijn, "p1" of "p2")."""
        if not self.pix or self.ijk_mode:
            return None
        best = [((self._op_scherm(getattr(l, k)) - pos).manhattanLength(), i, k)
                for i, l in enumerate(self.lines) for k in ("p1", "p2")]
        d, i, k = min(best, default=(1e9, 0, ""))
        return (i, k) if d <= self.GREEP * 1.4 else None

    def _lijn_bij(self, pos) -> int:
        """Lijn vlak bij de muis, of -1."""
        for i, l in enumerate(self.lines):
            a, b = self._op_scherm(l.p1), self._op_scherm(l.p2)
            v = b - a
            n = max(1e-6, QPointF.dotProduct(v, v))
            t = min(1.0, max(0.0, QPointF.dotProduct(pos - a, v) / n))
            if (a + v * t - pos).manhattanLength() <= 12:
                return i
        return -1

    def mousePressEvent(self, e):
        if self.pix and e.button() == Qt.LeftButton:
            self._greep = self._eind_bij(e.position())
            if self._greep:
                self.lineClicked.emit(self._greep[0])
                return
            p = self._to_img(e.position())
            self._drag = [p, p]

    def mouseMoveEvent(self, e):
        if self._greep:
            i, k = self._greep
            setattr(self.lines[i], k, self._to_img(e.position()))
            self.langs = []                # de stippen horen bij de oude lijn
            self.update()
        elif self._drag:
            self._drag[1] = self._to_img(e.position())
            self.update()
        elif self.pix:
            over = self._eind_bij(e.position())
            if over != self._over:
                self._over = over
                self.setCursor(Qt.SizeAllCursor if over else Qt.CrossCursor)
                self.update()

    def mouseReleaseEvent(self, e):
        if self._greep:
            i, self._greep = self._greep[0], None
            self.lineMoved.emit(i)
        elif self._drag:
            a, b = self._drag
            self._drag = None
            if abs(a[0] - b[0]) + abs(a[1] - b[1]) > 15:
                (self.ijkDrawn if self.ijk_mode else self.lineDrawn).emit(a, b)
            elif not self.ijk_mode:
                self.lineClicked.emit(self._lijn_bij(e.position()))
        self.update()

    def leaveEvent(self, e):
        super().leaveEvent(e)
        self._over = None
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
        actief = self._greep or self._over
        if self._drag and not self.ijk_mode:
            items.append(("", self._drag[0], self._drag[1], "#ffffff"))
        elif self._drag:
            p.setPen(QPen(QColor("#ffe600"), 2, Qt.DashLine))
            a, b = self._drag
            p.drawLine(QPointF(ox + a[0] * s, oy + a[1] * s), QPointF(ox + b[0] * s, oy + b[1] * s))
        labels = []                        # als laatste tekenen, zodat er geen lijn overheen loopt
        for nr, (name, a, b, color) in enumerate(items):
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
            for q, k in ((A, "p1"), (B, "p2")):
                maat = 8 if actief == (nr, k) else 6 if nr == self.gekozen else 4.5
                p.drawEllipse(q, maat, maat)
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
        p.drawPixmap(m.x() - 28, m.y() - 92, stijl.tekening("film", "#9c9ca3", 56))
        f = QFont(self.font())
        kop, uitleg = (("Video openen…", self.openen) if self.openen else
                       ("Welke video wil je tellen?", "Sleep hem hierheen, of kies er een."))
        for px, gewicht, kleur, dy, tekst in ((17, QFont.DemiBold, stijl.TEKST, -22, kop),
                                              (13, QFont.Normal, stijl.TEKST_2, 4, uitleg)):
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
    progressVan = Signal(int, object)      # bij twee tegelijk: nummer van de video erbij
    done = Signal()
    failed = Signal(str)

    def __init__(self, projects: list[Project], proef_s: float = 0.0, naast_elkaar: bool = False):
        super().__init__()
        self.projects = projects
        self.proef_s = proef_s             # > 0: alleen de eerste zoveel seconden verwerken (proefrun)
        # Twee video's naast elkaar, elk in een eigen proces (zie tegelijk.py). Alleen met een videokaart en
        # niet bij een proefrun.
        self.naast_elkaar = naast_elkaar and len(projects) > 1 and not proef_s
        self.stop = False
        self.device = ""
        self.fouten: list[tuple[str, str]] = []     # (video, reden) van video's die ook de tweede keer niet lukten
        self.overslaan: set[str] = set()   # tijdens het verwerken uit de wachtrij gehaald: niet meer aan beginnen
        self.controlevideo = None          # voor video's die de verwerking zelf nog moet lezen: controlevideo maken?

    def _klaarzetten(self, p: Project):
        """Vlak voor de beurt van een video: de telling bij de video lezen als alleen de lijst hem kende. Vooraf
        alles lezen zou bij een lange rij op een Drive-map minuten kosten."""
        if not p.lui:
            return
        p.laad()
        p.processed = p.gestopt = False    # wat het venster bij het starten zette, geldt ook na het lezen
        p.proef_s = self.proef_s
        if self.controlevideo is not None:
            p.settings.controlevideo = self.controlevideo

    def run(self):
        try:
            if self.naast_elkaar:
                n = len(self.projects)
                self.device = "videokaart"
                self.device = tegelijk.run_many(
                    self.projects, self.progressVan.emit, lambda: self.stop,
                    lambda i, p: self.videoStarted.emit(i + 1, n, Path(p.video).name),
                    lambda i, p: self.videoDone.emit(p.video), prepare=self._klaarzetten,
                    skip=lambda p: p.video in self.overslaan) or self.device
                self.done.emit()
                return
            detectors: dict[str, Detector] = {}
            try:
                classifier = Classifier()
            except Exception:
                classifier = None      # zonder categoriemodel valt het programma terug op eenvoudige regels
            op_rij = 0
            for i, p in enumerate(self.projects):
                if self.stop:
                    break
                if p.video in self.overslaan:
                    continue
                # Eén video die niet lukt (bestand even niet bereikbaar op een Drive-map, beschadigd bestand) mag
                # een lange rij niet stilleggen: één keer opnieuw proberen, anders overslaan en doorgaan.
                for poging in (1, 2):
                    try:
                        self._verwerk(i, p, detectors, classifier)
                        op_rij = 0
                        break
                    except Exception as e:  # noqa: BLE001
                        log_error()
                        if poging == 1 and not self.stop:
                            for _ in range(50):
                                if self.stop:
                                    break
                                self.msleep(100)
                            continue
                        p.processed = False
                        self.fouten.append((p.video, str(e) or type(e).__name__))
                        op_rij += 1
                self.videoDone.emit(p.video)
                if op_rij >= 3:
                    # Drie achter elkaar: dan ligt het niet aan de video's (schijf weg, model laadt niet). Stoppen.
                    break
            self.done.emit()
        except Exception as e:  # tonen aan de gebruiker in plaats van stil stoppen
            log_error()
            self.failed.emit(str(e))

    def _verwerk(self, i: int, p: Project, detectors: dict, classifier):
        self._klaarzetten(p)
        s = p.settings
        # Het model wisselt tijdens het verwerken mee met dag en nacht (zie pipeline.run); de voorraad
        # geladen modellen wordt tussen de video's gedeeld.
        if s.model not in detectors:
            detectors[s.model] = Detector(s.model, conf=min(s.confidence, 0.1))
        self.device = detectors[s.model].device_label
        self.videoStarted.emit(i + 1, len(self.projects), Path(p.video).name)
        p.save()               # pas nu: bij een lange rij kost alles vooraf bewaren op een Drive-map minuten
        grens = int(self.proef_s * (p.fps or 25.0)) if self.proef_s else None
        pipeline.run(p, self.progress.emit, lambda: self.stop, classifier=classifier, detectors=detectors,
                     max_frames=grens)
        if classifier is not None and not self.stop:
            try:
                # Twijfelgevallen en een kleine steekproef klaarzetten om na te kijken (tabblad 4. Leren).
                bibliotheek.oogst(p)
            except Exception:
                pass               # een probleem met de bibliotheek mag de telling niet ophouden
        if p.settings.controlevideo and not self.stop:
            try:
                n = sum(e.counted for e in p.events)
                controlevideo.maak(p, controlevideo.standaardpad(p), lambda a, b: self.progress.emit(
                    pipeline.Progress(a, b, 0.0, n, phase="controlevideo")), lambda: self.stop)
            except Exception:
                pass               # de telling zelf is klaar; het venster meldt dat de video ontbreekt


class VideoDraad(QThread):
    """Maakt de controlevideo, terwijl je in het venster gewoon verder kunt werken."""
    voortgang = Signal(int, int)
    klaar = Signal(object)                 # controlevideo.Uitkomst, of None na stoppen
    mislukt = Signal(str)

    def __init__(self, project: Project, pad: str):
        super().__init__()
        self.project, self.pad = project, pad
        self.stop = False

    def run(self):
        try:
            self.klaar.emit(controlevideo.maak(self.project, self.pad, self.voortgang.emit, lambda: self.stop))
        except Exception as e:  # noqa: BLE001 - tonen aan de gebruiker in plaats van stil stoppen
            self.mislukt.emit(str(e))


class ProefDraad(QThread):
    """Kijkt op proefbeelden of er verkeer langs een lijneinde rijdt, zonder het venster vast te zetten."""
    klaar = Signal(str, object)            # video, Proef (of een foutmelding als tekst)

    def __init__(self, projects: list[Project], detectors: dict):
        super().__init__()
        self.projects, self.detectors = projects, detectors
        self.stop = False

    def run(self):
        for p in self.projects:
            if self.stop:
                return
            lijnen = MainWindow._sig(p)
            try:
                model = pipeline.model_for(p)
                if model not in self.detectors:
                    self.detectors[model] = Detector(model, conf=0.3)
                uit = instelcheck.proefbeelden(instelcheck.sample_frames(p.video, 24), self.detectors[model], p.lines)
                uit.lijnen = lijnen
            except Exception as e:  # noqa: BLE001 - de gebruiker moet gewoon verder kunnen
                uit = str(e)
            self.klaar.emit(p.video, uit)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        stijl.pas_toe(QApplication.instance())
        self.setWindowTitle(f"Verkeerstelling {versie()}")
        self.resize(1360, 820)
        self.project: Project | None = None
        self.worker: Worker | None = None
        self.visible_events: list = []
        self.review_shortcuts: list = []
        self.setup_shortcuts: list = []

        self.projects: dict[str, Project] = {}
        self.proef: dict[str, instelcheck.Proef] = {}   # video -> uitkomst van de controle met proefbeelden
        self._proef_det: dict = {}       # geladen modellen voor de proefbeelden
        self._proef_draad: ProefDraad | None = None
        self._video_draad: VideoDraad | None = None
        self._start_unknown = False
        self.follow: dict[str, str] = {}     # video -> video van dezelfde camera waarvan de tellijnen worden gevolgd
        self._mislukt: dict[str, str] = {}   # video -> reden, van de laatste keer verwerken
        self._onvolledig: set[str] = set()   # uit een lijst van een oudere versie: begintijd nog niet opgezocht
        self._onbekend: set[str] = set()     # uit een lijst van een oudere versie: stand van de telling nog niet gelezen
        self._gehad: set[str] = set()        # in deze ronde al aan de beurt geweest (gelukt of niet)
        self.rij_id = ""                     # het project waarvan de rij open staat (zie projecten.py)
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
        for knop in self.findChildren(QPushButton):
            knop.setFocusPolicy(Qt.TabFocus)           # de blauwe rand is er voor het toetsenbord, niet na een klik
        self.setFocusPolicy(Qt.ClickFocus)             # rustplek voor de focus als het onderdeel dat hem had verdwijnt
        self.setFocus()
        self.setAcceptDrops(True)
        stijl.titelbalk(self)
        self.load_list()

    def _tab_changed(self, i):
        # Controleren en Leren gebruiken dezelfde sneltoetsen; alleen die van het zichtbare tabblad staan aan.
        for sc in self.review_shortcuts:
            sc.setEnabled(i == 2)
        for sc in self.setup_shortcuts:
            sc.setEnabled(i == 0)
        for sc in self.leren.sneltoetsen:
            sc.setEnabled(i == 3)
        if i == 3:
            self.leren.laad()
        if not self.tabs.tabBar().hasFocus():
            self.setFocus()

    def keyPressEvent(self, e):
        """Pijltjes werken in Controleren ook als de lijst zelf de focus niet heeft (bijvoorbeeld na een klik)."""
        if self.tabs.currentIndex() == 2 and not self.klaar.isVisible() and not e.modifiers() & ~Qt.KeypadModifier:
            if e.key() in (Qt.Key_Down, Qt.Key_Right):
                return self.volgende()
            if e.key() in (Qt.Key_Up, Qt.Key_Left):
                return self.vorige()
        super().keyPressEvent(e)

    # ---------------------------------------------------------------- Slepen naar het venster
    @staticmethod
    def _gesleept(e) -> list[str]:
        return [u.toLocalFile() for u in e.mimeData().urls() if Path(u.toLocalFile()).suffix.lower() in VIDEO_EXT]

    def dragEnterEvent(self, e):
        if self._gesleept(e) and not self.bezig():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.add_videos(self._gesleept(e))

    def bezig(self) -> bool:
        """Er wordt verwerkt of gecontroleerd; de lijst en de lijnen staan dan vast."""
        return any(d is not None and d.isRunning() for d in (self.worker, self._proef_draad))

    # ---------------------------------------------------------------- Lijst met video's
    FILTERS = (("Alle video's", ""), ("Nog instellen", "instellen"), ("Klaar om te verwerken", "klaar"),
               ("Verwerkt", "verwerkt"), ("Nog te controleren", "controleren"), ("Niet gelukt", "mislukt"))
    ZOEK_VANAF = 8                         # bij een korte lijst staan zoeken en filteren alleen in de weg

    def _build_list(self):
        w = QWidget()
        w.setObjectName("zijbalk")
        w.setAttribute(Qt.WA_StyledBackground)
        w.setMinimumWidth(248)
        lay = QVBoxLayout(w)
        lay.setContentsMargins(12, 16, 12, 16)
        lay.setSpacing(8)
        self.project_btn = QPushButton("")
        self.project_btn.setLayoutDirection(Qt.RightToLeft)      # het pijltje achteraan
        stijl.knopicoon(self.project_btn, "omlaag")
        self.project_btn.setObjectName("projectknop")
        self.project_btn.setToolTip("Elk project heeft zijn eigen rij video's. Klik om te wisselen of een nieuw project te maken.")
        self.project_btn.clicked.connect(self._toon_projectmenu)
        lay.addWidget(self.project_btn)
        self.telling_lbl = tekstlabel("", "hint")
        self.telling_lbl.setContentsMargins(6, 0, 0, 0)
        lay.addWidget(self.telling_lbl)
        self.zoekrij = QWidget()
        zoek = QVBoxLayout(self.zoekrij)
        zoek.setContentsMargins(0, 0, 0, 0)
        zoek.setSpacing(6)
        self.zoek = QLineEdit()
        self.zoek.setPlaceholderText("Zoeken")
        self.zoek.setClearButtonEnabled(True)
        self.zoek.setToolTip("Zoekt in de naam van de video, de camera en de locatie.")
        self.zoek.textChanged.connect(lambda _t: self.refresh_list())
        zoek.addWidget(self.zoek)
        self.rijfilter = keuzelijst()
        for tekst, soort in self.FILTERS:
            self.rijfilter.addItem(tekst, soort)
        self.rijfilter.setToolTip("Laat alleen de video's in deze stand zien.")
        self.rijfilter.currentIndexChanged.connect(lambda _i: self.refresh_list())
        zoek.addWidget(self.rijfilter)
        self.zoekrij.hide()
        lay.addWidget(self.zoekrij)
        self.video_list = QListWidget()
        self.video_list.setObjectName("kaal")
        self.video_list.setItemDelegate(VideoRegel(self.video_list))
        self.video_list.setMouseTracking(True)
        self.video_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.video_list.setSelectionMode(QAbstractItemView.ExtendedSelection)     # Shift en Ctrl: meer tegelijk kiezen
        self.video_list.setUniformItemSizes(True)
        self.video_list.currentItemChanged.connect(self.on_video_selected)
        lay.addWidget(self.video_list, 1)
        self.video_list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.video_list.customContextMenuRequested.connect(self._lijstmenu)
        self.video_list.installEventFilter(self)       # Delete haalt de gekozen video's uit de lijst
        self.run_all_btn = QPushButton("")
        stijl.knopicoon(self.run_all_btn, "start")
        self.run_all_btn.setToolTip("Verwerkt alle video's met een tellijn, na elkaar.")
        self.run_all_btn.clicked.connect(self.start_all)
        lay.addWidget(self.run_all_btn)
        self.tegelijk = Schakelaar("Twee tegelijk")
        self.tegelijk.setToolTip("Verwerkt twee video's naast elkaar op de videokaart. Gemeten op een RTX 3090 Ti: "
                                 "de hele lijst is ongeveer 18% eerder klaar, de telling blijft precies gelijk.\n"
                                 "Nieuw en nog niet op veel pc's geprobeerd: gaat er iets mis, zet dit dan uit.")
        self.tegelijk.setChecked(bool(self._instelling("tegelijk", False)))
        self.tegelijk.toggled.connect(lambda aan: self._instelling_zet("tegelijk", aan))
        self._gpu = None                   # pas opvragen als het nodig is
        self.tegelijk.hide()
        lay.addWidget(self.tegelijk)
        onder = QHBoxLayout()
        onder.setSpacing(8)
        self.add_btn = QPushButton("Toevoegen")
        stijl.knopicoon(self.add_btn, "plus")
        self.add_btn.clicked.connect(self.open_video_dialog)
        onder.addWidget(self.add_btn, 1)
        self.versie_lbl = tekstlabel(f"Versie {versie()}", "hint")
        self.versie_lbl.setToolTip("De versie van het programma dat nu draait.")
        self.rm_btn = QPushButton()
        self.rm_btn.setObjectName("smal")
        self.rm_btn.setFixedWidth(36)
        stijl.knopicoon(self.rm_btn, "min")
        self.rm_btn.setAccessibleName("Uit de lijst halen")
        self.rm_btn.setToolTip("Haal de gekozen video's uit de lijst (Delete). De video's en de tellingen blijven bewaard.\n"
                               "Meer tegelijk kiezen: Shift of Ctrl ingedrukt houden, of Ctrl+A voor alles.")
        self.rm_btn.clicked.connect(self.remove_video)
        onder.addWidget(self.rm_btn)
        self.meer_btn = QPushButton()
        self.meer_btn.setObjectName("smal")
        self.meer_btn.setFixedWidth(36)
        stijl.knopicoon(self.meer_btn, "meer")
        self.meer_btn.setAccessibleName("Rij beheren")
        self.meer_btn.setToolTip("Rij beheren: leegmaken, opruimen, sorteren.")
        self.meer_btn.clicked.connect(lambda: self._rijmenu().exec(self.meer_btn.mapToGlobal(self.meer_btn.rect().topLeft())))
        onder.addWidget(self.meer_btn)
        lay.addLayout(onder)
        self.versie_lbl.setContentsMargins(6, 2, 0, 0)
        lay.addWidget(self.versie_lbl)
        return w

    def eventFilter(self, wat, e):
        if wat is self.video_list and e.type() in (QEvent.KeyPress, QEvent.ShortcutOverride) and e.key() == Qt.Key_Delete:
            if e.type() == QEvent.ShortcutOverride:
                e.accept()                 # in de lijst hoort Delete bij de lijst, niet bij de tellijn of de telling
            else:
                self.remove_video()
            return True
        return super().eventFilter(wat, e)

    def gekozen(self) -> list[str]:
        """De video's die in de lijst zijn aangewezen, in de volgorde van de lijst."""
        kies = {it.data(Qt.UserRole) for it in self.video_list.selectedItems()}
        it = self.video_list.currentItem()
        if not kies and it is not None:
            kies = {it.data(Qt.UserRole)}
        return [q for q in self.projects if q in kies]

    def _loopt(self) -> bool:
        return bool(self.worker and self.worker.isRunning())

    def _wachtend(self) -> set[str]:
        """Video's die in deze ronde nog aan de beurt komen."""
        if not self._loopt():
            return set()
        bezig = {self.worker.projects[i].video for i in getattr(self, "_lopend", set())} | {getattr(self, "_busy", None)}
        return {q.video for q in self.worker.projects
                if not q.processed and q.video not in self.worker.overslaan and q.video not in bezig
                and q.video not in self._gehad}

    def _lijstmenu(self, pos):
        it = self.video_list.itemAt(pos)
        if not it:
            return
        if not it.isSelected():
            self.video_list.setCurrentItem(it)
        paden = self.gekozen()
        menu = QMenu(self)
        if self._loopt():
            wacht = [q for q in paden if q in self._wachtend()]
            if not wacht:
                return
            menu.addAction("Uit de wachtrij halen" if len(wacht) == 1 else f"{len(wacht)} video's uit de wachtrij halen",
                           lambda: self._uit_wachtrij(wacht))
            menu.exec(self.video_list.viewport().mapToGlobal(pos))
            return
        if self.bezig():
            return
        if len(paden) == 1:
            p = self.projects[paden[0]]
            if p.lines and p.processed and self.project is p:
                menu.addAction("Opnieuw verwerken", self.start_processing)
            menu.addAction("Map openen", lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(p.video).parent))))
        n = len(paden)
        andere = [r for r in projecten.overzicht() if r["id"] != self.rij_id]
        naar = menu.addMenu("Verplaatsen naar project")
        for r in andere:
            naar.addAction(r["naam"], lambda r=r: self._verplaats(paden, r["id"]))
        if andere:
            naar.addSeparator()
        naar.addAction("Nieuw project…", lambda: self._verplaats(paden, None))
        menu.addAction("Uit de lijst halen" if n == 1 else f"{n} video's uit de lijst halen", self.remove_video)
        menu.exec(self.video_list.viewport().mapToGlobal(pos))

    def _rijmenu(self) -> QMenu:
        """Beheer van de hele rij. Niets hiervan raakt de video's of de tellingen zelf."""
        menu = QMenu(self)
        vrij = not self.bezig()
        n = len(self.projects)
        verwerkt = [q for q, p in self.projects.items() if p.processed and not p.gestopt]
        a = menu.addAction(f"Verwerkte video's uit de lijst halen ({len(verwerkt)})", lambda: self._haal_weg(verwerkt))
        a.setEnabled(vrij and bool(verwerkt))
        a = menu.addAction("Ontbrekende video's uit de lijst halen", self._ruim_ontbrekend)
        a.setEnabled(vrij and n > 0)
        menu.addSeparator()
        a = menu.addAction("Sorteren op naam", lambda: self._sorteer("naam"))
        a.setEnabled(vrij and n > 1)
        a = menu.addAction("Sorteren op begintijd", lambda: self._sorteer("start"))
        a.setEnabled(vrij and n > 1)
        a = menu.addAction("Sorteren op camera", lambda: self._sorteer("camera"))
        a.setEnabled(vrij and n > 1)
        menu.addSeparator()
        a = menu.addAction("Alles kiezen", self.video_list.selectAll)
        a.setEnabled(n > 0)
        a = menu.addAction(f"Rij leegmaken ({n})", lambda: self._haal_weg(list(self.projects), leeg=True))
        a.setEnabled(vrij and n > 0)
        return menu

    @staticmethod
    def _instelling(naam: str, standaard):
        """Een keuze van de gebruiker die tussen sessies bewaard blijft (instellingen.json naast de videolijst)."""
        try:
            return json.loads((MainWindow._list_file().parent / "instellingen.json").read_text(encoding="utf-8")).get(naam, standaard)
        except (OSError, ValueError):
            return standaard

    @staticmethod
    def _instelling_zet(naam: str, waarde):
        f = MainWindow._list_file().parent / "instellingen.json"
        try:
            alles = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
            alles[naam] = waarde
            f.write_text(json.dumps(alles), encoding="utf-8")
        except (OSError, ValueError):
            pass

    @staticmethod
    def _list_file() -> Path:
        """De lijst van versie 1.9.5 en ouder; die wordt bij de eerste start het eerste project (zie projecten.py)."""
        return models_dir().parent / "videolijst.json"

    def load_list(self):
        """Zet de rij van het project klaar zonder ook maar één bestand bij de video's te lezen. Alles wat de lijst
        toont (begintijd, camera, tellijnen, stand van de telling) staat in het projectbestand op de eigen schijf.
        De telling zelf wordt pas gelezen als de video wordt geopend of verwerkt. Honderden tellingen van een
        Drive-map halen hield het starten vijf minuten op."""
        self.rij_id = projecten.actief()
        videos, volgt = projecten.lees(self.rij_id)
        for e in videos:
            path = e["pad"]
            if path in self.projects:
                continue
            p = projecten.uit_regel(e)
            if "lijnen" not in e:          # lijst van een oudere versie: de stand van de telling staat er niet in
                self._onbekend.add(path)
            if e.get("zonder_start") or "start" not in e:
                dt, met_jaar = start_from_filename(path)
                if dt is not None and met_jaar:
                    p.start, p.start_bron = dt.isoformat(), "bestandsnaam+jaar"
                else:
                    self._onvolledig.add(path)         # de klok in beeld lezen kan wachten tot de video nodig is
            p.camera = p.camera or camera_uit_naam(path)
            self.projects[path] = p
        self.follow = {k: v for k, v in volgt.items() if k in self.projects and v in self.projects}
        self._toon_project()
        self.refresh_list()
        if self._onbekend:
            QTimer.singleShot(0, self._werk_rij_bij)

    def save_list(self):
        projecten.bewaar(self.rij_id, [self._regel(p) for p in self.projects.values()], self.follow)

    def _regel(self, p: Project) -> dict:
        return projecten.regel(p, onbekend=p.video in self._onbekend, zonder_start=p.video in self._onvolledig)

    def _werk_rij_bij(self):
        """Eenmalig na een nieuwe versie: de stand van elke telling ophalen en in het projectbestand zetten. Het
        venster staat er dan al; dit loopt met een voortgangsbalk en is af te breken (dan gaat het de volgende
        keer verder)."""
        todo = [self.projects[q] for q in list(self._onbekend) if q in self.projects]
        self._laad_alle(todo, "Rij bijwerken", "Tellingen ophalen")
        for p in todo:
            if not p.lui:
                self._onbekend.discard(p.video)
                self._volg(p)
        self.save_list()
        self.refresh_list()

    def _laad_alle(self, todo: list[Project], titel: str, wat: str) -> bool:
        """Leest de tellingen van deze video's buiten de hoofddraad, een paar tegelijk, met voortgang en een knop om
        af te breken. Geeft False als er is afgebroken."""
        todo = [p for p in todo if p.lui]
        if not todo:
            return True
        return self._met_balk([p.laad for p in todo], titel, wat)[1]

    def _met_balk(self, taken: list, titel: str, wat: str) -> tuple[list, bool]:
        """Voert `taken` (functies zonder argumenten) uit buiten de hoofddraad, acht tegelijk, met een voortgangsbalk.
        Geeft de uitkomsten (None voor wat niet is gedaan of mislukte) en of alles is afgemaakt."""
        venster = QProgressDialog("", "Stoppen", 0, len(taken), self)
        venster.setWindowTitle(titel)
        venster.setWindowModality(Qt.WindowModal)
        venster.setMinimumDuration(400)
        venster.setAutoClose(False)
        venster.setAutoReset(False)
        af = True
        with ThreadPoolExecutor(max_workers=8) as pool:
            lopend = [pool.submit(t) for t in taken]
            while True:
                klaar = sum(t.done() for t in lopend)
                venster.setLabelText(f"{wat}: {klaar} van {len(lopend)}")
                venster.setValue(klaar)                # werkt het venster bij en laat de knop Stoppen werken
                QApplication.processEvents()
                if klaar == len(lopend):
                    break
                if venster.wasCanceled():
                    af = False
                    for t in lopend:
                        t.cancel()                     # wat al loopt maakt zijn video nog af
                    break
                QThread.msleep(30)
        venster.close()
        uit = []
        for t in lopend:
            try:
                uit.append(None if t.cancelled() else t.result())
            except Exception:  # noqa: BLE001 - één onleesbaar bestand mag de rest niet tegenhouden
                uit.append(None)
        return uit, af

    def _volg(self, p: Project):
        """Een volger die nog niet verwerkt is, krijgt de lijnen en instellingen van zijn voorbeeld."""
        leider = self.projects.get(self.follow.get(p.video, ""))
        if leider is None or leider is p or p.processed:
            return False
        if leider.lui:
            leider.laad()
            self._onbekend.discard(leider.video)
        if not leider.lines:
            return False
        self.copy_setup(leider, p)
        return True

    def _laad(self, p: Project) -> Project:
        """Zorgt dat alles van deze video in het geheugen staat (instellingen, passages). Uit de lijst is alleen
        bekend wat de lijst toont. Een volger leest niets: die krijgt alles van zijn voorbeeld."""
        if not p.lui:
            return p
        if p.video in self._onbekend:
            p.laad()
            self._onbekend.discard(p.video)
            self._volg(p)
        elif self._volg(p):
            p.lui = False
        else:
            p.laad()
        return p

    def _vul_aan(self, p: Project):
        """Begintijd alsnog opzoeken voor een video uit een lijst van een oudere versie."""
        if p.video in self._onvolledig:
            self._onvolledig.discard(p.video)
            if not p.start:
                dt, p.start_bron = find_start(p.video)
                p.start = dt.isoformat() if dt else ""

    def _los(self, path: str):
        """Deze video volgt niet langer de lijnen van een andere."""
        if self.follow.pop(path, None) is not None:
            self.save_list()

    @staticmethod
    def status_of(p: Project) -> str:
        if p.processed:
            n, todo = p.aantallen()
            proef = (f"Gestopt na {p.proef_s / 60:.0f} min: " if p.gestopt
                     else f"Proef {p.proef_s / 60:.0f} min: " if p.proef_s else "")
            return f"{proef}{n} geteld, {todo} te controleren" if todo else f"{proef}{n} geteld, alles gecontroleerd"
        return "Klaar om te verwerken" if p.lines else "Nog tellijnen tekenen"

    def _soort(self, p: Project) -> set[str]:
        """In welke filters deze video valt."""
        if p.video in self._mislukt and not p.processed:
            return {"mislukt", "klaar"} if p.lines else {"mislukt"}
        if p.processed and not p.gestopt:
            return {"verwerkt", "controleren"} if p.aantallen()[1] else {"verwerkt"}
        return {"klaar"} if p.lines else {"instellen"}

    def _zichtbaar(self) -> list[str]:
        zoek = self.zoek.text().strip().casefold()
        soort = self.rijfilter.currentData() or ""
        uit = []
        for path, p in self.projects.items():
            if soort and soort not in self._soort(p):
                continue
            if zoek and not all(w in f"{Path(path).name} {p.camera} {p.locatie}".casefold() for w in zoek.split()):
                continue
            uit.append(path)
        return uit

    def refresh_list(self):
        self.video_list.blockSignals(True)
        current = self.project.video if self.project else None
        kies = {it.data(Qt.UserRole) for it in self.video_list.selectedItems()}
        schuif = self.video_list.verticalScrollBar().value()      # bij een lange lijst niet terugspringen naar boven
        self.video_list.clear()
        running = self._loopt()
        busy = getattr(self, "_busy", None) if running else None
        waiting = self._wachtend()
        veel = len(self.projects) >= self.ZOEK_VANAF
        if not veel and (self.zoek.text() or self.rijfilter.currentIndex()):
            self.zoek.blockSignals(True), self.rijfilter.blockSignals(True)
            self.zoek.clear(), self.rijfilter.setCurrentIndex(0)
            self.zoek.blockSignals(False), self.rijfilter.blockSignals(False)
        self.zoekrij.setVisible(veel)
        zichtbaar = self._zichtbaar()
        for path in zichtbaar:
            p = self.projects[path]
            status = (getattr(self, "_busy_tekst", "") or "Bezig met verwerken…" if path == busy
                      else "Wacht op zijn beurt…" if path in waiting
                      else "Niet gelukt. Verwerk opnieuw." if path in self._mislukt and not p.processed
                      else self.status_of(p))
            it = QListWidgetItem(f"{Path(path).name}\n{status}")
            it.setData(Qt.UserRole, path)
            it.setData(KLEUR_ROL, stijl.ACCENT if path == busy else "#30a14e" if p.processed and not p.gestopt else "#ff9f0a" if p.lines else "#a9a9af")
            it.setToolTip(f"{Path(path).name}\n{status}" + (f"\n{self._mislukt[path]}" if path in self._mislukt else ""))
            self.video_list.addItem(it)
            if path == current:
                self.video_list.setCurrentItem(it)
            elif path in kies:
                it.setSelected(True)
        self.video_list.verticalScrollBar().setValue(schuif)
        self.video_list.blockSignals(False)
        n = len(self.projects)
        klaar = sum(1 for p in self.projects.values() if p.processed and not p.gestopt)
        if len(zichtbaar) != n:
            self.telling_lbl.setText(f"{len(zichtbaar)} van {n} video's")
        elif n:
            self.telling_lbl.setText(aantal_videos(n) + (f", {klaar} verwerkt" if klaar else ""))
        else:
            self.telling_lbl.setText("Nog geen video's")
        ready = sum(1 for p in self.projects.values() if p.lines and (not p.processed or p.gestopt))
        self.run_all_btn.setText(f"Verwerk alle {ready}")
        self.run_all_btn.setVisible(ready > 1 and not self.bezig())
        if ready > 1 and self._gpu is None:
            self._gpu = tegelijk.gpu_available()
        self.tegelijk.setVisible(ready > 1 and not self.bezig() and bool(self._gpu))
        self.rm_btn.setEnabled(bool(self.projects) and (not self.bezig() or running))
        self.project_btn.setEnabled(not self.bezig())

    @staticmethod
    def _camera(path: str) -> str:
        """Cameranummer voor in de bestandsnaam, zoals '27' in '27-1109175557-148'."""
        m = re.match(r"^(\d{1,4})-\d{6,}", Path(path).stem)
        return m.group(1) if m else ""

    def add_video(self, path: str, select: bool = True):
        path = str(Path(path))
        if path not in self.projects:
            p = verken(path)
            if p is None:
                melding(self, "Deze video gaat niet open", f"{Path(path).name} is beschadigd of heeft een indeling die "
                        "het programma niet kent.")
                return
            self._neem_op(p)
            self.save_list()
        if select and self.worker and self.worker.isRunning():
            self.refresh_list()         # tijdens het verwerken alleen in de lijst zetten; instellen kan daarna
        elif select:
            self.refresh_list()
            self.open_video(path)

    def _neem_op(self, p: Project):
        """Zet een bekeken video in de lijst en koppelt hem aan een video van dezelfde camera."""
        path, cam = p.video, p.camera
        if not p.lines and not p.processed and cam:
            # Zelfde camera als een andere video in de lijst: die video volgen. De tellijnen en instellingen
            # worden overgenomen, ook als ze daar pas later worden getekend of aangepast.
            for other in self.projects.values():
                if other.camera == cam and (other.lines or other.video not in self.follow):
                    self.follow[path] = self.follow.get(other.video, other.video)
                    if other.lines:
                        self.copy_setup(self._laad(other), p)
                    break
        self.projects[path] = p

    @staticmethod
    def copy_setup(src: Project, dst: Project):
        dst.lines = [CountLine(l.name, l.p1, l.p2) for l in src.lines]
        dst.settings = type(src.settings)(**src.settings.__dict__)
        dst.telkeuze = telkeuze.Telkeuze.from_dict(src.telkeuze.to_dict())
        dst.ijking = snelheid.Ijking.from_dict(src.ijking.to_dict()) if src.ijking else None
        # Zelfde camerastandpunt, dus ook dezelfde locatie en camera, tenzij daar al iets anders is ingevuld.
        dst.locatie, dst.camera = dst.locatie or src.locatie, dst.camera or src.camera

    def sync_followers(self):
        """Geeft de tellijnen en instellingen van de huidige video door aan de video's die hem volgen."""
        p = self.project
        if not p or self.bezig():          # tijdens het verwerken blijven de video's in de wachtrij zoals ze zijn
            return
        for path, leader in self.follow.items():
            q = self.projects.get(path)
            if leader == p.video and q is not None and q is not p and not q.processed:
                # Alleen in het geheugen: wie wie volgt staat in de lijst, en een volger wordt bewaard zodra hij
                # aan de beurt is. Honderd volgers bij elke aangepaste lijn wegschrijven zette het venster vast.
                self.copy_setup(p, q)
                if q.video not in self._onbekend:
                    q.lui = False

    # ---------------------------------------------------------------- Rij beheren
    def remove_video(self):
        """Haalt de gekozen video's uit de lijst; tijdens het verwerken uit de wachtrij van deze ronde."""
        paden = self.gekozen()
        if self._loopt():
            self._uit_wachtrij([q for q in paden if q in self._wachtend()])
        elif not self.bezig():
            self._haal_weg(paden)

    def _uit_wachtrij(self, paden: list[str]):
        """Deze video's komen in deze ronde niet meer aan de beurt. Ze blijven in de lijst staan."""
        if not paden or not self._loopt():
            return
        self.worker.overslaan.update(paden)
        self.refresh_list()

    def _haal_weg(self, paden: list[str], leeg: bool = False) -> bool:
        """Haalt video's uit de lijst. De video's en de tellingen bij de video's blijven staan."""
        paden = [q for q in paden if q in self.projects]
        if not paden or self.bezig():
            return False
        n = len(paden)
        if n > 1 or leeg:
            kop = "De rij leegmaken?" if leeg else f"{n} video's uit de lijst halen?"
            if not vraag(self, kop, f"{aantal_videos(n)} {'verdwijnt' if n == 1 else 'verdwijnen'} "
                         "uit de lijst. De video's zelf en de tellingen blijven bewaard; je kunt ze later weer toevoegen.",
                         "Leegmaken" if leeg else "Uit de lijst halen"):
                return False
        self.store_setup()
        self._vergeet(paden)
        self.save_list()
        if self.project and self.project.video not in self.projects:
            self._sluit_video()
            rest = self._zichtbaar() or list(self.projects)
            if rest:                       # meteen de volgende tonen in plaats van een leeg scherm
                self.open_video(rest[0])
        self.refresh_list()
        return True

    def _vergeet(self, paden: list[str]):
        """Haalt video's uit het geheugen van de lijst. Volgers van een video die weggaat, volgen voortaan de
        eerste van hen die blijft; die krijgt de lijnen en instellingen en wordt bewaard."""
        weg = set(paden)
        for leider in {v for k, v in self.follow.items() if v in weg and k not in weg}:
            blijvers = [k for k, v in self.follow.items() if v == leider and k not in weg]
            nieuw = self.projects[blijvers[0]]
            if not nieuw.processed:
                self._laad(nieuw)
                if nieuw.lines:
                    try:
                        nieuw.save()
                    except OSError:
                        pass
            for k in blijvers[1:]:
                self.follow[k] = nieuw.video
        for q in weg:
            self.projects.pop(q, None)
            self.proef.pop(q, None)
            self._mislukt.pop(q, None)
            self._onbekend.discard(q)
            self._onvolledig.discard(q)
        self.follow = {k: v for k, v in self.follow.items() if k not in weg and v not in weg}

    def _sluit_video(self):
        """Geen video meer gekozen: terug naar het lege scherm."""
        self.project = None
        self.tabs.setTabEnabled(2, False)
        self.tabs.setCurrentIndex(0)
        self.player.close_video()
        self.canvas.leeg()
        self._toon_leeg(True)

    def _ruim_ontbrekend(self):
        """Zoekt video's waarvan het bestand er niet meer is (verplaatst, verwijderd, schijf niet aangesloten)."""
        paden = list(self.projects)
        uit, af = self._met_balk([lambda q=q: Path(q).exists() for q in paden], "Rij opruimen", "Video's nakijken")
        weg = [q for q, er in zip(paden, uit) if er is False]
        if not weg:
            if af:
                melding(self, "Alle video's zijn er nog", "Er staat niets in de lijst waarvan het bestand ontbreekt.")
            return
        if len(weg) == len(paden):
            tekst = ("Geen enkele video in de lijst is te vinden. Is de schijf of de Drive-map wel aangesloten? Dan "
                     "hoef je niets weg te halen.")
        else:
            tekst = "<br>".join(Path(q).name for q in weg[:5]) + ("<br>…" if len(weg) > 5 else "")
        if vraag(self, f"{aantal_videos(len(weg))} {'is' if len(weg) == 1 else 'zijn'} niet te vinden", tekst,
                 "Uit de lijst halen", gevaar=len(weg) == len(paden)):
            self.store_setup()
            self._vergeet(weg)
            self.save_list()
            if self.project and self.project.video not in self.projects:
                self._sluit_video()
            self.refresh_list()

    def _sorteer(self, op: str):
        """Zet de rij in een andere volgorde; in die volgorde wordt ook verwerkt."""
        if self.bezig():
            return
        sleutel = {"naam": lambda p: (Path(p.video).name.casefold(),),
                   "start": lambda p: (not p.start, p.start, Path(p.video).name.casefold()),
                   "camera": lambda p: (p.locatie.casefold(), p.camera.casefold(), not p.start, p.start,
                                        Path(p.video).name.casefold())}[op]
        self.projects = {p.video: p for p in sorted(self.projects.values(), key=sleutel)}
        self.save_list()
        self.refresh_list()

    # ---------------------------------------------------------------- Projecten
    def _toon_project(self):
        naam = projecten.naam(self.rij_id) or projecten.STANDAARD
        self.project_btn.setText(naam)
        self.project_btn.setAccessibleName(f"Project {naam}")

    def _toon_projectmenu(self):
        menu = QMenu(self)
        for r in projecten.overzicht():
            n = len(self.projects) if r["id"] == self.rij_id else r.get("aantal", 0)
            a = menu.addAction(f"{r['naam']}   ({n})", lambda r=r: self.wissel_project(r["id"]))
            a.setCheckable(True)
            a.setChecked(r["id"] == self.rij_id)
        menu.addSeparator()
        menu.addAction("Nieuw project…", self._nieuw_project)
        menu.addAction("Nieuw project van een map…", self._project_van_map)
        menu.addSeparator()
        menu.addAction("Naam wijzigen…", self._hernoem_project)
        menu.addAction("Dit project verwijderen…", self._verwijder_project)
        menu.exec(self.project_btn.mapToGlobal(self.project_btn.rect().bottomLeft()))

    def _vraag_naam(self, kop: str, naam: str = "") -> str:
        tekst, ok = QInputDialog.getText(self, "Verkeerstelling", kop, QLineEdit.Normal, naam)
        return tekst.strip() if ok else ""

    def wissel_project(self, id_: str) -> bool:
        """Opent een ander project: de rij van nu wordt bewaard en die van het andere project komt ervoor terug."""
        if self.bezig():
            return False
        if id_ == self.rij_id:
            return True
        self.store_setup()
        self.save_list()
        self._open_project(id_)
        return True

    def _open_project(self, id_: str):
        projecten.zet_actief(id_)
        self.projects, self.follow, self.proef, self._mislukt = {}, {}, {}, {}
        self._onbekend, self._onvolledig = set(), set()
        self.zoek.blockSignals(True), self.rijfilter.blockSignals(True)
        self.zoek.clear(), self.rijfilter.setCurrentIndex(0)
        self.zoek.blockSignals(False), self.rijfilter.blockSignals(False)
        self._sluit_video()
        self.load_list()

    def _nieuw_project(self) -> bool:
        if self.bezig():
            return False
        naam = self._vraag_naam("Naam van het nieuwe project")
        return bool(naam) and self.wissel_project(projecten.nieuw(naam))

    def _project_van_map(self):
        """Eén stap voor een nieuwe telling: kies de map met de opnamen, het project krijgt de naam van de map en
        alle video's erin komen in de rij."""
        if self.bezig():
            return
        map_ = QFileDialog.getExistingDirectory(self, "Map met video's kiezen")
        if not map_:
            return
        videos = sorted(str(f) for f in Path(map_).iterdir() if f.is_file() and f.suffix.lower() in VIDEO_EXT)
        if not videos:
            videos = sorted(str(f) for f in Path(map_).rglob("*") if f.is_file() and f.suffix.lower() in VIDEO_EXT)
        if not videos:
            melding(self, "In deze map staan geen video's", "Kies de map waarin de opnamen staan.")
            return
        self.wissel_project(projecten.nieuw(Path(map_).name or "Nieuw project"))
        self.add_videos(videos)

    def _hernoem_project(self):
        naam = self._vraag_naam("Naam van het project", projecten.naam(self.rij_id))
        if naam:
            projecten.hernoem(self.rij_id, naam)
            self._toon_project()

    def _verwijder_project(self):
        if self.bezig():
            return
        n = len(self.projects)
        if not vraag(self, f"Project {projecten.naam(self.rij_id)} verwijderen?",
                     (f"De rij met {aantal_videos(n)} verdwijnt. " if n else "") +
                     "De video's zelf en de tellingen blijven bewaard.", "Verwijderen", gevaar=True):
            return
        self.store_setup()
        projecten.verwijder(self.rij_id)
        self._open_project(projecten.actief())         # is er geen project meer, dan komt er een leeg voor terug

    def _verplaats(self, paden: list[str], doel: str | None):
        """Zet video's over naar een ander project (of een nieuw), met hun lijnen en wie wie volgt."""
        paden = [q for q in paden if q in self.projects]
        if not paden or self.bezig():
            return
        if doel is None:
            naam = self._vraag_naam("Naam van het nieuwe project")
            if not naam:
                return
            doel = projecten.nieuw(naam)
        self.store_setup()
        # Wie zijn voorbeeld achterlaat, volgt in het andere project de eerste van de groep die meegaat. Die krijgt
        # de lijnen en instellingen en wordt bewaard, zodat hij daar zelf het voorbeeld kan zijn.
        mee, volgt, nieuw = set(paden), {}, {}
        for q in paden:
            leider = self.follow.get(q)
            if leider is None or leider in mee:
                if leider:
                    volgt[q] = leider
                continue
            if leider not in nieuw:
                nieuw[leider] = q
                p = self.projects[q]
                if not p.processed:
                    self._laad(p)
                    if p.lines:
                        try:
                            p.save()
                        except OSError:
                            pass
            else:
                volgt[q] = nieuw[leider]
        projecten.voeg_toe(doel, [self._regel(self.projects[q]) for q in paden], volgt)
        self._vergeet(paden)
        self.save_list()
        if self.project and self.project.video not in self.projects:
            self._sluit_video()
            if self.projects:
                self.open_video(next(iter(self.projects)))
        self.refresh_list()

    def on_video_selected(self, item, _prev=None):
        if not item:
            return
        if QApplication.keyboardModifiers() & (Qt.ShiftModifier | Qt.ControlModifier):
            return                         # meer video's aanwijzen om te beheren: niet elke aangeklikte video openen
        path = item.data(Qt.UserRole)
        if self.worker and self.worker.isRunning():
            # Tijdens het verwerken: een video die al klaar is kun je nakijken, de rest toont de voortgang.
            p = self.projects.get(path)
            if p is not None and p.processed and path != getattr(self, "_busy", None):
                if not self.project or self.project.video != path or not self.tabs.isTabEnabled(2):
                    self.open_video(path)
                self.tabs.setTabEnabled(2, True)
                self.tabs.setCurrentIndex(2)
            else:
                self.tabs.setCurrentIndex(1)
            return
        if self.bezig():
            return
        if not self.project or self.project.video != path:
            self.store_setup()
            self.open_video(path)

    # ---------------------------------------------------------------- 1. Instellen
    def _build_setup(self):
        w = QWidget()
        lay = self.setup_lay = QHBoxLayout(w)
        lay.setSpacing(20)
        left = QVBoxLayout()
        left.setSpacing(12)
        self.setup_kop = QWidget()
        top = QHBoxLayout(self.setup_kop)
        top.setContentsMargins(0, 0, 0, 0)
        namen = QVBoxLayout()
        namen.setSpacing(2)
        self.video_label = tekstlabel("", "titel")
        self.video_label.setMinimumWidth(50)
        namen.addWidget(self.video_label)
        regel = QHBoxLayout()
        regel.setSpacing(4)
        self.hint = tekstlabel("", "uitleg")
        self.hint_info = InfoKnop()
        regel.addWidget(self.hint)
        regel.addWidget(self.hint_info)
        regel.addStretch(1)
        namen.addLayout(regel)
        top.addLayout(namen, 1)
        self.copy_btn = QPushButton("Lijnen overnemen van…")
        self.copy_btn.setToolTip("Neem de tellijnen en instellingen over van een andere video van dezelfde camera:\neen "
                                 "video uit de lijst, of een opname die je eerder hebt geteld.")
        self.copy_btn.clicked.connect(self.copy_from_menu)
        top.addWidget(self.copy_btn, 0, Qt.AlignVCenter)
        left.addWidget(self.setup_kop)
        self.canvas = LineCanvas()
        self.canvas.lineDrawn.connect(self.add_line)
        self.canvas.ijkDrawn.connect(self.add_ijk)
        self.canvas.lineMoved.connect(self._lijn_versleept)
        self.canvas.lineClicked.connect(self.kies_lijn)
        self.canvas.toevoegen.clicked.connect(self.open_video_dialog)
        left.addWidget(self.canvas, 1)
        # Aandachtspunten staan onder het beeld, zodat ze altijd zichtbaar zijn.
        self.checks_box = QFrame()
        self.checks_box.setObjectName("kaart")
        self.checks = QVBoxLayout(self.checks_box)
        self.checks.setContentsMargins(16, 7, 10, 7)
        self.checks.setSpacing(0)
        self.checks_box.hide()
        left.addWidget(self.checks_box)
        left.addStretch(0)
        lay.addLayout(left, 1)

        panel = QWidget()
        panel.setObjectName("doorzichtig")
        right = QVBoxLayout(panel)
        right.setContentsMargins(0, 0, 12, 0)
        right.setSpacing(4)
        self.scroll = scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(panel)
        side = self.setup_side = QWidget()
        side.setFixedWidth(348)
        sv = QVBoxLayout(side)
        sv.setContentsMargins(0, 0, 0, 0)
        sv.setSpacing(12)
        sv.addWidget(scroll, 1)

        g = QGroupBox("Tellijnen")
        gl = QVBoxLayout(g)
        gl.setSpacing(10)
        self.geen_lijn = tekstlabel("Nog geen tellijn", "uitleg")
        gl.addWidget(self.geen_lijn)
        self.line_list = QListWidget()
        self.line_list.setObjectName("kaal")
        self.line_list.setEditTriggers(QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed)
        self.line_list.itemSelectionChanged.connect(self._lijn_gekozen)
        self.line_list.itemChanged.connect(self._lijn_hernoemd)
        gl.addWidget(self.line_list)
        self.line_row = QWidget()
        row = QHBoxLayout(self.line_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        self.line_btns = []
        for text, fn in (("Hernoemen", self.rename_line), ("Omdraaien", self.flip_line), ("Verwijderen", self.delete_line)):
            bb = QPushButton(text)
            bb.setObjectName("smal")
            bb.clicked.connect(fn)
            self.line_btns.append(bb)
            row.addWidget(bb)
        gl.addWidget(self.line_row)
        self.setup_shortcuts.append(QShortcut(QKeySequence(Qt.Key_Delete), w, activated=self.delete_line))
        self.junction = Schakelaar("Kruispunt of rotonde")
        self.junction.setToolTip("Aan: je tekent op elke arm een lijn en het programma telt van arm naar arm.")
        self.junction.toggled.connect(self.on_junction)
        gl.addLayout(met_info(self.junction, *UITLEG["kruispunt"]))
        self.motorway = Schakelaar("Autosnelweg")
        self.motorway.setToolTip("Aan: een tweewieler telt altijd als motor, nooit als fiets of brommer.")
        gl.addLayout(met_info(self.motorway, *UITLEG["snelweg"]))
        self.keuze_btn = QPushButton("Wat telt mee?")
        self.keuze_btn.setToolTip(KEUZE_TIP)
        self.keuze_btn.clicked.connect(self.kies_wat_telt)
        gl.addLayout(met_info(self.keuze_btn, "Wat telt mee?", KEUZE_TIP))
        right.addWidget(g)

        g2 = QGroupBox("Opname")
        f = self.opname = self._formulier(g2)
        self.start_edit = QDateTimeEdit()
        self.start_edit.setDisplayFormat("dd-MM-yyyy HH:mm:ss")
        self.start_edit.setCalendarPopup(True)
        self.start_edit.dateTimeChanged.connect(self.on_start_edited)
        f.addRow("Begintijd", rij_met_info(self.start_edit, *UITLEG["tijd"]))
        self.start_bron = tekstlabel("", "hint")
        f.addRow("", self.start_bron)
        self.clock_img = QLabel()
        self.clock_img.setToolTip("De klok uit het eerste beeld van de video, om de begintijd mee te vergelijken.")
        f.addRow("Klok in beeld", self.clock_img)
        self.locatie_edit = QLineEdit()
        self.locatie_edit.setPlaceholderText("Bijvoorbeeld Dorpsstraat – Kerklaan")
        self.locatie_edit.setToolTip("Naam van het kruispunt of wegvak. Komt als kolom in Excel en in het bestand met "
                                     "alle video's, zodat je per locatie kunt optellen.")
        f.addRow("Locatie", self.locatie_edit)
        self.camera_edit = QLineEdit()
        self.camera_edit.setPlaceholderText("Bijvoorbeeld 130 of Noord")
        self.camera_edit.setToolTip("Naam of nummer van de camera. Wordt voorgesteld uit de tekst in beeld of de "
                                    "bestandsnaam. Video's met dezelfde camera krijgen vanzelf dezelfde tellijnen.")
        f.addRow("Camera", self.camera_edit)
        right.addWidget(g2)

        # Alles wat vanzelf al goed staat, zit dichtgeklapt.
        gs = QFrame()
        gs.setObjectName("kaart")
        sl = QVBoxLayout(gs)
        sl.setContentsMargins(14, 12, 10, 12)
        sl.setSpacing(10)
        self.ijk_patroon = keuzelijst()
        for name, (a, b) in snelheid.PATRONEN.items():
            self.ijk_patroon.addItem(name, (a, b))
        self.ijk_patroon.addItem("Doorgetrokken lijn, kantstreep", (0.0, 0.0))
        self.ijk_patroon.addItem("Eigen maat…", None)
        self.ijk_patroon.addItem("Eigen afstand…", "eigen")
        self.ijk_patroon.setToolTip("Maat van de onderbroken streep waarlangs je de ijklijn tekent.")
        sl.addLayout(met_info(self.ijk_patroon, *UITLEG["ijk"]))
        self.patroon_uitleg = tekstlabel("", "hint")
        self.patroon_uitleg.setWordWrap(True)
        self.ijk_patroon.currentIndexChanged.connect(self._toon_patroon)
        self._toon_patroon()
        sl.addWidget(self.patroon_uitleg)
        rowi = QHBoxLayout()
        rowi.setSpacing(6)
        self.ijk_btn = QPushButton("IJklijn tekenen")
        self.ijk_btn.setToolTip("Sleep daarna in het beeld een lijn over een onderbroken streep op de weg.")
        self.start_edit.setToolTip("Het tijdstip waarop de opname begint.")
        self.ijk_btn.setCheckable(True)
        self.ijk_btn.toggled.connect(self.toggle_ijk)
        self.ijk_btn.toggled.connect(lambda _: self.update_hint())
        self.ijk_wis = QPushButton("Wissen")
        self.ijk_wis.setToolTip("Haalt de ijklijnen weg; er wordt dan geen snelheid gemeten.")
        self.ijk_wis.clicked.connect(self.clear_ijk)
        rowi.addWidget(self.ijk_btn, 1)
        rowi.addWidget(self.ijk_wis)
        sl.addLayout(rowi)
        rowt = QHBoxLayout()
        rowt.setSpacing(6)
        self.ijk_status = tekstlabel("", "hint")
        self.ijk_status.setWordWrap(True)
        self.ijk_info = InfoKnop()
        rowt.addWidget(self.ijk_status, 1)
        rowt.addWidget(self.ijk_info, 0, Qt.AlignTop)
        sl.addLayout(rowt)
        right.addSpacing(6)
        self.ijk_kop = UitklapKop("Snelheid meten", gs)
        right.addWidget(self.ijk_kop)
        right.addWidget(gs)

        g3 = QFrame()
        g3.setObjectName("kaart")
        f3 = self._formulier(g3)
        f3.setContentsMargins(14, 12, 14, 14)
        self.interval = keuzelijst()
        for m in (5, 15, 30, 60):
            self.interval.addItem(f"{m} minuten", m)
        self.interval.setCurrentIndex(1)
        self.interval.setToolTip("De tijd per rij in Excel. De ruwe data houdt altijd elke passage apart.")
        f3.addRow("Tellen per", self.interval)
        self.model = keuzelijst()
        for key, label in MODEL_LABELS.items():
            self.model.addItem(label, key)
            self.model.setItemData(self.model.count() - 1, MODEL_UITLEG[key], Qt.ToolTipRole)
        f3.addRow("Model", self.model)
        self.model_uitleg = tekstlabel("", "hint")
        self.model_uitleg.setWordWrap(True)
        self.model.currentIndexChanged.connect(self._toon_model)
        f3.addRow(self.model_uitleg)
        self._toon_model()
        self.stride = keuzelijst()
        self.stride.addItem("Automatisch (aanbevolen)", 0)
        self.stride.addItem("Elk beeld", 1)
        self.stride.addItem("Elk 2e beeld (kan missen)", 2)
        self.stride.addItem("Elk 3e beeld", 3)
        self.stride.addItem("Elk 5e beeld (mist meest)", 5)
        self.stride.setToolTip("Hoeveel beelden het programma bekijkt. Automatisch bekijkt overdag elk beeld en in het "
                               "donker ongeveer tien per seconde. Overslaan gaat sneller, maar mist voertuigen.")
        f3.addRow("Analyse", self.stride)
        self.doubt = QSlider(Qt.Horizontal)
        self.doubt.setRange(30, 90)
        self.doubt.setValue(70)
        self.doubt_label = QLabel()
        self.doubt.valueChanged.connect(lambda v: self.doubt_label.setText(f"onder {v}%"))
        self.doubt.valueChanged.emit(70)
        dr = QHBoxLayout()
        dr.setSpacing(12)
        dr.addWidget(self.doubt)
        dr.addWidget(self.doubt_label)
        self.doubt.setToolTip("Is het programma minder zeker van de soort dan dit, dan zet het de telling bij de "
                              "twijfelgevallen. Hoger = meer nakijken, minder fouten.")
        f3.addRow("Twijfel", dr)
        self.probe_btn = QPushButton("Controleer de tellijn nu")
        self.probe_btn.setToolTip("Dit gebeurt ook vanzelf vlak voor het verwerken.")
        self.probe_btn.clicked.connect(self.run_probe)
        f3.addRow(self.probe_btn)
        self.meer_kop = UitklapKop("Meer opties", g3)
        right.addLayout(met_info(self.meer_kop, *UITLEG["opties"]))
        right.addWidget(g3)
        for kop, inhoud in ((self.ijk_kop, gs), (self.meer_kop, g3)):
            # Meteen naar het opengeklapte deel schuiven, anders lijkt er op een laag scherm niets te gebeuren.
            kop.toggled.connect(lambda aan, i=inhoud: aan and QTimer.singleShot(30, lambda: self.scroll.ensureWidgetVisible(i, 0, 8)))
        right.addStretch(1)
        for combo in panel.findChildren(QComboBox):
            combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(12)
        # De startknop blijft altijd in beeld, onder het schuifpaneel.
        self.start_btn = QPushButton("Verwerk video")
        self.start_btn.setObjectName("primary")
        self.start_btn.setEnabled(False)
        self.start_btn.clicked.connect(self.start_processing)
        self.start_btn.setToolTip("Telt de hele video. Daarna kijk je de twijfelgevallen na.")
        self.proef_btn = QPushButton("Proef: eerste 5 minuten")
        self.proef_btn.setEnabled(False)
        self.proef_btn.setToolTip("Verwerkt alleen de eerste 5 minuten. Daarna zie je de uitkomst en kun je een "
                                  "controlevideo maken met de teller in beeld, om zelf mee te tellen voordat je de hele "
                                  "video verwerkt.")
        self.proef_btn.clicked.connect(lambda: self.start_processing(proef=True))
        knop = QVBoxLayout()
        knop.setContentsMargins(0, 0, 12, 0)
        knop.setSpacing(6)
        self.met_video = Schakelaar("Controlevideo erbij maken")
        self.met_video.setToolTip("Maakt na het verwerken meteen een controlevideo van de hele opname: kaders met nummer, "
                                  "soort en richting, en tellers die oplopen. Zo kun je één op één nakijken of er niets "
                                  "gemist of dubbel geteld is.\nHij komt naast de opname te staan en kost extra tijd en "
                                  "schijfruimte. Achteraf maken kan ook, onder Exporteren.")
        self.met_video.setChecked(bool(self._instelling("controlevideo", False)))
        self.met_video.toggled.connect(lambda aan: self._instelling_zet("controlevideo", aan))
        knop.addWidget(self.met_video)
        knop.addWidget(self.start_btn)
        knop.addWidget(self.proef_btn)
        sv.addLayout(knop)
        lay.addWidget(side, 0)
        self._toon_leeg(True)
        self._toon_lijnen()
        self.update_hint()
        return w

    def _toon_patroon(self):
        self.patroon_uitleg.setText(snelheid.patroon_uitleg(self.ijk_patroon.currentData()))

    def _toon_model(self):
        self.model_uitleg.setText(MODEL_UITLEG.get(self.model.currentData(), ""))

    def _toon_leeg(self, leeg: bool):
        """Zonder video alleen de uitnodiging tonen; de instellingen zeggen dan nog niets."""
        self.setup_side.setVisible(not leeg)
        self.setup_kop.setVisible(not leeg)
        self.setup_lay.setContentsMargins(24, 4, 24 if leeg else 12, 20)
        if leeg:
            self.checks_box.hide()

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
        self.add_videos(paths)

    def add_videos(self, paths: list[str]):
        """Voegt video's toe en opent de eerste, zodat je van boven naar beneden kunt werken."""
        if self.bezig() or not paths:
            return
        self.store_setup()
        paths = list(dict.fromkeys(str(Path(q)) for q in paths))
        self.canvas.toon_openen(Path(paths[0]).stem if len(paths) == 1 else f"{len(paths)} video's")
        QApplication.processEvents(QEventLoop.ExcludeUserInputEvents)
        try:
            nieuw = [q for q in paths if q not in self.projects]
            mislukt = []
            for q, p in zip(nieuw, self._verken_alle(nieuw)):
                if p is None:
                    mislukt.append(q)
                elif p is not False:       # False: afgebroken voordat deze video aan de beurt was
                    self._neem_op(p)
            self.save_list()
            if mislukt:
                namen = ", ".join(Path(q).name for q in mislukt[:5]) + (" en andere" if len(mislukt) > 5 else "")
                melding(self, "Deze video gaat niet open" if len(mislukt) == 1 else f"{len(mislukt)} video's gaan niet open",
                        f"{namen}: beschadigd of een indeling die het programma niet kent.")
            self._zelfde_standpunt([q for q in nieuw if q in self.projects])
            self.save_list()
            self.refresh_list()
            eerste = next((q for q in paths if q in self.projects), None)
            if eerste:
                self.open_video(eerste)
        finally:
            self.canvas.toon_openen("")

    def _verken_alle(self, paths: list[str]) -> list:
        """Bekijkt de video's buiten de hoofddraad, een paar tegelijk, met voortgang en een knop om af te breken.
        Per video: het project, None als de video niet opengaat, of False als er eerder is afgebroken."""
        if len(paths) < 4:
            return [verken(q) for q in paths]
        venster = QProgressDialog("", "Stoppen", 0, len(paths), self)
        venster.setWindowTitle("Video's toevoegen")
        venster.setWindowModality(Qt.WindowModal)
        venster.setMinimumDuration(400)
        venster.setAutoClose(False)
        venster.setAutoReset(False)
        with ThreadPoolExecutor(max_workers=4) as pool:
            taken = [pool.submit(verken, q) for q in paths]
            while True:
                klaar = sum(t.done() for t in taken)
                venster.setLabelText(f"Video's bekijken: {klaar} van {len(paths)}")
                venster.setValue(klaar)                # werkt het venster bij en laat de knop Stoppen werken
                QApplication.processEvents()
                if klaar == len(taken):
                    break
                if venster.wasCanceled():
                    for t in taken:
                        t.cancel()                     # wat al loopt maakt zijn video nog af
                    break
                QThread.msleep(30)
        venster.close()
        uit = []
        for t in taken:
            try:
                uit.append(False if t.cancelled() else t.result())
            except Exception:  # noqa: BLE001 - één onleesbaar bestand mag de rest niet tegenhouden
                uit.append(None)
        return uit

    def _zelfde_standpunt(self, nieuw: list[str]):
        """Meerdere video's tegelijk toegevoegd zonder dat de camera te herkennen is: één keer vragen of ze op
        hetzelfde standpunt staan. Dan teken je de tellijnen bij de eerste en krijgen de andere ze vanzelf."""
        los = [q for q in nieuw if q not in self.follow and not self.projects[q].lines and not self.projects[q].processed
               and q not in self.follow.values()]
        if len(los) < 2:
            return
        if vraag(self, f"Staan deze {len(los)} video's op hetzelfde standpunt?",
                 "Dan teken je de tellijnen één keer, bij de eerste video. De andere krijgen dezelfde lijnen en "
                 "instellingen. Je kunt ze per video nog aanpassen.", "Ja, zelfde lijnen", "Nee, elk apart"):
            for q in los[1:]:
                self.follow[q] = los[0]

    def copy_from_menu(self):
        if not self.project:
            return
        menu = self._kopieermenu()
        menu.exec(self.copy_btn.mapToGlobal(self.copy_btn.rect().bottomLeft()))

    def _kopieermenu(self) -> QMenu:
        """Video's uit de lijst die al lijnen hebben, en altijd de weg naar een eerder getelde opname op schijf."""
        menu = QMenu(self)
        bronnen = [p for p in self.projects.values() if p.lines and p is not self.project]
        for p in bronnen:
            n = len(p.lines)
            menu.addAction(f"{Path(p.video).name}  ({n} {'lijn' if n == 1 else 'lijnen'})", lambda p=p: self._copy_from(p))
        if not bronnen:
            menu.addAction("Geen andere video in de lijst heeft al lijnen").setEnabled(False)
        menu.addSeparator()
        menu.addAction("Eerder getelde opname kiezen…", self._copy_van_schijf)
        return menu

    def _copy_van_schijf(self):
        pad, _ = QFileDialog.getOpenFileName(self, "Eerder getelde opname kiezen", str(Path(self.project.video).parent),
                                             "Video (*.mp4 *.m4v *.avi *.mov *.mkv *.ts);;Alle bestanden (*)")
        if not pad:
            return
        bron = self.projects.get(str(Path(pad)))
        if bron is None and Project(video=pad).file.exists():
            bron = Project.for_video(pad)
        if bron is self.project:
            melding(self, "Dit is dezelfde video", "Kies een andere opname van dezelfde camera.")
        elif bron is None or not bron.lines:
            melding(self, "Bij deze opname staan geen tellijnen",
                    f"{Path(pad).name} is nog niet eerder ingesteld. Kies een opname waarbij je al lijnen hebt getekend.")
        else:
            self._copy_from(bron)

    def _copy_from(self, src: Project):
        maat = beeldmaat(src.video)
        if maat and maat != self.frame_size:
            melding(self, "Deze video heeft een andere beeldmaat",
                    f"{Path(src.video).name} is {maat[0]} × {maat[1]} beeldpunten en deze video {self.frame_size[0]} × "
                    f"{self.frame_size[1]}. De lijnen zouden op de verkeerde plek komen. Teken ze hier opnieuw.")
            return
        if self.project.lines and not vraag(self, "De lijnen van deze video vervangen?",
                                            f"De lijnen en instellingen van {Path(src.video).name} komen ervoor in de plaats.",
                                            "Vervangen", "Annuleren"):
            return
        self._los(self.project.video)       # zelf gekozen: niet langer een andere video volgen
        self.copy_setup(self._laad(src), self.project)
        self.open_video(self.project.video)

    def store_setup(self):
        """Neemt de instellingen uit het scherm over in het huidige project en bewaart ze."""
        p = self.project
        if not p or self.bezig():
            return
        s = p.settings
        s.model, s.frame_stride = self.model.currentData(), self.stride.currentData()
        s.interval_min, s.junction = self.interval.currentData(), self.junction.isChecked()
        s.motorway = self.motorway.isChecked()
        s.doubt_threshold = self.doubt.value() / 100
        p.locatie, p.camera = self.locatie_edit.text().strip(), self.camera_edit.text().strip()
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
        _, eerste = cap.read()             # voor de klok: die hoort bij het begin van de opname, niet bij het getoonde beeld
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(n // 2, 250))
        ok, frame = cap.read()
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        cap.release()
        if not ok:
            melding(self, "Deze video gaat niet open", f"{Path(path).name} is verplaatst, verwijderd of beschadigd.")
            return
        self._toon_leeg(False)
        self.project = self._laad(self.projects[path])
        p = self.project
        self._vul_aan(p)
        self.canvas.gekozen = -1
        secs = n / fps
        length = f"{secs / 60:.0f} min" if secs >= 90 else f"{secs:.0f} s"
        self.video_label.setText(Path(path).stem)
        self.video_label.setToolTip(f"{path}\n{length}, {frame.shape[1]} × {frame.shape[0]} beeldpunten")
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
        if not p.camera:
            p.camera = camera_uit_naam(path) or klok.camera(frame)      # voorstel; de gebruiker kan het aanpassen
        self.locatie_edit.setText(p.locatie)
        self.camera_edit.setText(p.camera)
        self._start_unknown = not p.start
        dt = p.start_dt() or datetime.now().replace(microsecond=0)
        self.start_edit.blockSignals(True)
        self.start_edit.setDateTime(QDateTime(dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second))
        self.start_edit.blockSignals(False)
        # De klok uit het eerste beeld, zodat hij naast de begintijd te leggen is. Het getoonde beeld ligt verder
        # in de video (bij 15 beelden per seconde 17 s) en liet daardoor een latere tijd zien dan de begintijd.
        klokbeeld = eerste if eerste is not None and klok.tijdvak(eerste) is not None else frame
        box = klok.tijdvak(klokbeeld)  # alleen tijd en datum, groot genoeg om te lezen
        later = 0 if klokbeeld is eerste else round(min(n // 2, 250) / fps)
        self.opname.labelForField(self.clock_img).setText("Klok in beeld" if not later else f"Klok na {later} s")
        if box is not None:
            r0, r1, c0, c1 = box
            self.clock_img.setPixmap(to_pixmap(np.ascontiguousarray(klokbeeld[r0:r1, c0:c1])).scaledToHeight(20, Qt.SmoothTransformation))
        else:
            self.clock_img.setPixmap(QPixmap())
        # Uit de klok gelezen: dan valt er niets te vergelijken.
        self.opname.setRowVisible(self.clock_img, box is not None and p.start_bron != "klok")
        self.start_edit.setToolTip({"klok": "Gelezen uit de klok in beeld.",
                                    "bestandsnaam+jaar": "Uit de bestandsnaam.",
                                    "bestandsnaam": "Uit de bestandsnaam; het jaar staat daar niet in en is geschat."}
                                   .get(p.start_bron, ""))
        self._toon_bron()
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
        kies = self.canvas.gekozen
        self.line_list.blockSignals(True)
        self.line_list.clear()
        for i, l in enumerate(self.project.lines):
            it = QListWidgetItem(stijl.stip(LINE_COLORS[i % len(LINE_COLORS)]), l.name)
            it.setFlags(it.flags() | Qt.ItemIsEditable)
            it.setToolTip("Dubbelklik om de naam te wijzigen")
            self.line_list.addItem(it)
        n = len(self.project.lines)
        self.line_list.setFixedHeight(min(4, max(1, n)) * max(30, self.line_list.sizeHintForRow(0)) + 2)
        if 0 <= kies < n:
            self.line_list.setCurrentRow(kies)
        self.line_list.blockSignals(False)
        self.start_btn.setEnabled(bool(self.project.lines))
        self.proef_btn.setEnabled(bool(self.project.lines))
        klaar = self.project.processed and not self.project.proef_s
        self.start_btn.setText("Opnieuw verwerken" if klaar else "Verwerk hele video" if self.project.processed else "Verwerk video")
        self.canvas.langs = self._langs(self.project)
        # Altijd te zien zolang de video nog ingesteld wordt; na het tellen horen de lijnen bij de uitkomst.
        self.copy_btn.setVisible(not (self.project.lines and self.project.processed))
        self._lijn_gekozen()
        self._toon_lijnen()
        self.update_hint()
        self.sync_followers()
        self.refresh_list()
        self.refresh_checks()

    def _toon_lijnen(self):
        heeft = bool(self.project and self.project.lines)
        self.geen_lijn.setVisible(not heeft)
        self.line_list.setVisible(heeft)

    def _lijnen_gewijzigd(self):
        """De gebruiker heeft de lijnen van deze video aangepast: niet langer een andere video volgen."""
        self._los(self.project.video)
        self.refresh_lines()

    def add_line(self, a, b):
        if not self.project:
            return
        used = {l.name for l in self.project.lines}
        if self.junction.isChecked():
            name = next(f"Arm {k}" for k in range(1, 99) if f"Arm {k}" not in used)
        else:
            name = next(f"Lijn {c}" for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if f"Lijn {c}" not in used)
        self.project.lines.append(CountLine(name, a, b))
        self.canvas.gekozen = len(self.project.lines) - 1
        self._lijnen_gewijzigd()
        if self.junction.isChecked():
            self.rename_line()             # meteen de naam van de arm laten typen

    def kies_lijn(self, i: int):
        if i < 0:
            self.line_list.clearSelection()
            self.line_list.setCurrentRow(-1)
        else:
            self.line_list.setCurrentRow(i)

    def _lijn_gekozen(self):
        gekozen = bool(self.line_list.selectedItems())
        self.canvas.gekozen = self.line_list.currentRow() if gekozen else -1
        self.canvas.update()
        self.line_row.setVisible(gekozen)
        for b in self.line_btns:
            b.setEnabled(gekozen)

    def _lijn_versleept(self, _i: int):
        self._lijnen_gewijzigd()

    def _sel_line(self):
        i = self.canvas.gekozen
        return i if self.project and 0 <= i < len(self.project.lines) and not self.bezig() else None

    def rename_line(self):
        i = self._sel_line()
        if i is not None:
            self.line_list.setFocus()
            self.line_list.editItem(self.line_list.item(i))

    def _lijn_hernoemd(self, it):
        i = self.line_list.row(it)
        naam = it.text().strip()
        l = self.project.lines[i]
        if naam == l.name:
            return
        if naam and naam not in {x.name for x in self.project.lines}:       # leeg of dubbel: oude naam blijft staan
            self.project.telkeuze.hernoem_lijn(l.name, naam)
            l.name = naam
        QTimer.singleShot(0, self._lijnen_gewijzigd)     # pas na het sluiten van het invulveld de lijst verversen

    def flip_line(self):
        i = self._sel_line()
        if i is not None:
            l = self.project.lines[i]
            l.p1, l.p2 = l.p2, l.p1
            self.project.telkeuze.keer_lijn_om(l.name)
            self._lijnen_gewijzigd()

    def delete_line(self):
        i = self._sel_line()
        if i is not None:
            del self.project.lines[i]
            self.canvas.gekozen = -1
            self._lijnen_gewijzigd()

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
        if pat == "eigen":
            lang, ok = QInputDialog.getDouble(
                self, "Eigen afstand", "Hoe lang is de lijn die je net tekende in het echt, in meter?\n\n"
                "Tip: trek hem van het begin van een streepje tot het begin van een streepje verderop.\n"
                "Streep plus tussenruimte is buiten de bebouwde kom meestal 12 meter, dus twee verder = 24.\n"
                "Of meet de afstand op een luchtfoto of kaart, bijvoorbeeld tussen twee lantaarnpalen.",
                24.0, 2, 500, 1)
            if not ok:
                return
            pat = (lang, -1.0)
        elif pat is None:
            st, ok = QInputDialog.getDouble(self, "Eigen maat", "Lengte van een streep, in meter", 3.0, 0.1, 50, 2)
            if not ok:
                return
            gp, ok = QInputDialog.getDouble(self, "Eigen maat", "Ruimte tussen twee strepen, in meter", 9.0, 0.1, 100, 2)
            if not ok:
                return
            pat = (st, gp)
        lijnen = self.canvas.ijklijnen
        lat = 0.0
        if lijnen:
            lat, ok = QInputDialog.getDouble(
                self, "Volgende ijklijn", "Afstand tot de eerste ijklijn, in meter.\nEen rijstrook is op de snelweg 3,5 meter "
                "breed, op een gewone weg ongeveer 3 meter.\nLigt hij aan de andere kant, typ dan een min ervoor.",
                3.5 * len(lijnen), -60, 60, 2)
            if not ok:
                return
        lijn = snelheid.IjkLijn(a, b, lat, pat[0], pat[1])
        if lijn.streep <= 0:
            lijn.punten = [(-1, "l", x, y) for x, y in snelheid.zoek_lijn(self._background(), lijn)]
        elif lijn.eigen:
            lijn.punten = [(i + 1, "t", x, y) for i, (x, y) in enumerate(snelheid.tussenstrepen(self._background(), lijn))]
        else:
            lijn.punten = snelheid.zoek_strepen(self._background(), lijn)
            if len(lijn.punten) < 6:
                self._ijk_tekst(f"<span style='color:{stijl.ROOD}'>Geen streepjes gevonden</span>", "Geen streepjes gevonden",
                                "Er zijn minstens drie streepjes nodig. Teken precies over de onderbroken streep, en zo "
                                "lang mogelijk: van dichtbij tot ver in beeld.<br><br>Zijn er te weinig streepjes in beeld, "
                                "kies dan bovenaan 'Eigen afstand': trek een lijn van het begin van een streepje tot het "
                                "begin van een streepje verderop en vul in hoeveel meter dat is.")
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
        self._los(self.project.video)
        self.show_ijk_status()
        if fout:
            self._ijk_tekst(f"<span style='color:{stijl.ROOD}'>De ijking lukt niet</span>", "De ijking lukt niet", fout)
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

    def _ijk_tekst(self, kort: str, titel: str = "", uitleg: str = ""):
        self.ijk_status.setText(kort)
        self.ijk_info.zet(titel, uitleg)
        self.ijk_info.setVisible(bool(uitleg))

    def show_ijk_status(self):
        self.refresh_checks()
        c = self.project.ijking if self.project else None
        n = len(self.canvas.ijklijnen)
        self.ijk_wis.setEnabled(n > 0)
        if c is None:
            self._ijk_tekst(f"{min(n, 2)} van 2 ijklijnen getekend" if n else "Teken twee ijklijnen langs de weg.")
            return
        wijze = getattr(c, "wijze", "twee lijnen")
        naast = ("verder dan ongeveer 4,5 meter naast de gemeten lijn" if wijze == "horizon"
                 else "verder dan ongeveer 12 meter naast de buitenste ijklijn")
        tip = ""
        if wijze == "horizon":
            tip = ("<br><br><b>Nauwkeuriger maken:</b> teken ook de streep aan de andere kant van de weg als ijklijn "
                   "(kies 'Doorgetrokken lijn'). Nu neemt het programma aan dat de camera recht hangt.")
        self._ijk_tekst(
            f"<span style='color:{stijl.GROEN}'>✓ Snelheid wordt gemeten</span>", "Snelheid wordt gemeten",
            f"Op {c.y_max - c.y_min:.0f} meter weg, met een marge van {nl(c.rel_fout * 196)}%. Klopt het gele raster met "
            f"de weg, dan is de ijking goed.<br><br>Controle: {c.controle}. Restfout {nl(c.rest_px)} beeldpunt. Buiten dit "
            f"stuk, en {naast}, wordt geen snelheid gemeten.{tip}")

    # ---------------------------------------------------------------- Hulp bij het instellen
    def update_hint(self):
        heeft = bool(self.project and self.project.lines)
        if self.ijk_btn.isChecked():
            t, info = "Sleep over een onderbroken streep, van dichtbij tot veraf.", "ijk"
        elif self.junction.isChecked():
            t, info = "Sleep op elke arm een lijn dwars over de weg.", "kruispunt"
        elif heeft:
            t, info = "De pijl wijst de richting ‘heen’ aan.", "tellijn"
        else:
            t, info = "Sleep een lijn dwars over de weg.", "tellijn"
            if self.project and any(p.lines for p in self.projects.values() if p is not self.project):
                t = "Sleep een lijn dwars over de weg, of neem de lijnen van een andere video over."
        self.hint.setText(t)
        self.hint_info.zet(*UITLEG[info])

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
        self._toon_bron()
        self.refresh_checks()

    def _toon_bron(self):
        """Zegt onder de begintijd waar die vandaan komt, zodat een verschil met de klok in beeld te plaatsen is."""
        p = self.project
        tekst = "" if not p else "Niet gevonden. Vul zelf in." if self._start_unknown else {
            "klok": "Gelezen uit de klok in beeld",
            "bestandsnaam+jaar": "Uit de bestandsnaam",
            "bestandsnaam": "Uit de bestandsnaam, jaar geschat",
            "hand": "Zelf ingevuld"}.get(p.start_bron, "")
        self.start_bron.setText(tekst)
        self.opname.setRowVisible(self.start_bron, bool(tekst))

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
            out.append(instelcheck.Punt(1, "Er is geen begintijd gevonden. Vul rechts in wanneer de opname "
                                           "begint, anders kloppen de tijden in Excel niet.", "Vul de begintijd in"))
        naam, met_jaar = start_from_filename(p.video)
        if p.start_bron == "hand" and naam is not None and met_jaar and p.start_dt() \
                and abs((p.start_dt() - naam).total_seconds()) > 60:
            out.append(instelcheck.Punt(1, f"De ingevulde begintijd ({p.start_dt():%d-%m-%Y %H:%M:%S}) wijkt af van de "
                                           f"bestandsnaam ({naam:%d-%m-%Y %H:%M:%S}). Controleer welke klopt.",
                                        "Klopt de begintijd?"))
        elif p.start_bron == "bestandsnaam":
            out.append(instelcheck.Punt(1, "De begintijd komt uit de bestandsnaam; het jaar staat daar niet in en is "
                                           "geschat. Vergelijk met de klok in beeld.", "Klopt de begintijd?"))
        return out

    def refresh_checks(self):
        """Per aandachtspunt één korte regel, met de volledige uitleg achter de info-knop."""
        if not hasattr(self, "checks"):
            return
        while self.checks.count():
            oud = self.checks.takeAt(0).widget()
            oud.hide()
            oud.deleteLater()
        p = self.project
        if not p or not p.lines or p.processed:
            self.checks_box.hide()
            return
        pts = sorted(self.check_points(p, getattr(self, "frame_size", None)), key=lambda q: -q.ernst)
        regels = [(stijl.ROOD if q.ernst > 1 else "#ff9f0a", q.kort or q.tekst, q.tekst) for q in pts[:3]]
        if len(pts) > 3:
            regels.append(("#a9a9af", f"Nog {len(pts) - 3}", "<br><br>".join(q.tekst for q in pts[3:])))
        if not pts and self._proef(p):
            regels = [("#30a14e", "De tellijn ligt goed", "Op de proefbeelden reed er geen verkeer langs de uiteinden van de lijn.")]
        for kleur, kort, lang in regels:
            rij = QWidget()
            rl = QHBoxLayout(rij)
            rl.setContentsMargins(0, 3, 0, 3)
            rl.setSpacing(8)
            stip = QLabel()
            stip.setPixmap(stijl.stip(kleur).pixmap(QSize(14, 14)))
            rl.addWidget(stip)
            rl.addWidget(tekstlabel(kort, "vaknaam"))
            rl.addWidget(InfoKnop(kort, lang))
            rl.addStretch(1)
            self.checks.addWidget(rij)
        self.checks_box.setVisible(bool(regels))

    def run_probe(self):
        if self.project and self.project.lines:
            self.store_setup()
            self._controleer([self.project], None)

    def _controleer(self, projects: list[Project], daarna):
        """Kijkt op proefbeelden of de tellijnen goed liggen en roept daarna `daarna` aan."""
        if self.bezig():
            return
        # Video's die dezelfde lijnen volgen staan op hetzelfde standpunt: één ervan bekijken is genoeg. Bij een
        # rij van honderden video's zou elk apart bekijken (24 proefbeelden per video) een uur duren.
        self._proef_groep = {}
        todo = []
        for p in projects:
            if self._proef(p) is not None:
                continue
            sleutel = self._standpunt(p)
            if sleutel not in self._proef_groep:
                voorbeeld = self.projects.get(sleutel[0])
                if voorbeeld is None or self._sig(voorbeeld) != sleutel[1]:
                    voorbeeld = p
                self._laad(voorbeeld)      # het model voor de proefbeelden hangt van zijn instellingen af
                self._proef_groep[sleutel] = (voorbeeld, [])
                if self._proef(voorbeeld) is None:
                    todo.append(voorbeeld)
            self._proef_groep[sleutel][1].append(p)
        self._deel_proef()
        if not todo:
            if daarna:
                daarna()
            return
        self._zet_vast(True)
        self._proef_n = (0, len(todo))
        self.start_btn.setText("Tellijn controleren…")
        self._proef_draad = ProefDraad(todo, self._proef_det)
        self._proef_draad.klaar.connect(self._proef_klaar)
        self._proef_draad.finished.connect(lambda: self._controle_klaar(daarna))
        self._proef_draad.start()

    def _standpunt(self, p: Project) -> tuple:
        """Video's met dezelfde uitkomst hier delen één controle: ze volgen dezelfde video en hebben dezelfde lijnen."""
        return self.follow.get(p.video, p.video), self._sig(p)

    def _deel_proef(self):
        """Geeft de uitkomst van de bekeken video door aan de video's die dezelfde lijnen volgen."""
        for voorbeeld, leden in getattr(self, "_proef_groep", {}).values():
            pr = self._proef(voorbeeld)
            for q in leden:
                if pr is not None and q is not voorbeeld:
                    self.proef[q.video] = pr

    def _proef_klaar(self, video: str, uit):
        if isinstance(uit, instelcheck.Proef):       # lukt de controle niet, dan gaat het verwerken gewoon door
            self.proef[video] = uit
        k, n = self._proef_n
        self._proef_n = (k + 1, n)
        if n > 1:
            self.start_btn.setText(f"Tellijn controleren… {k + 1} van {n}")

    def _controle_klaar(self, daarna):
        gestopt = self._proef_draad.stop
        self._proef_draad = None
        self._zet_vast(False)
        if gestopt:
            return
        self._deel_proef()
        if self.project:               # "Verwerk alle" kan ook zonder gekozen video; dan valt er niets bij te werken
            self.refresh_lines()
        if daarna:
            daarna()

    def _zet_vast(self, vast: bool):
        self.setFocus()  # anders springt de focus naar het eerstvolgende onderdeel dat nog aan staat
        for onderdeel in (self.canvas, self.scroll, self.start_btn, self.video_list, self.add_btn, self.rm_btn, self.meer_btn,
                          self.project_btn, self.copy_btn):
            onderdeel.setEnabled(not vast)
        self.tabs.tabBar().setEnabled(not vast)

    def confirm_start(self, projects: list[Project]) -> bool:
        """Vraagt vóór het verwerken alleen iets als de instelling tellingen kan missen."""
        punten, gezien = [], {}
        for p in projects:
            # Zelfde standpunt, zelfde lijnen: zelfde aandachtspunten. Niet elke video apart openen.
            sleutel = self._standpunt(p)
            if sleutel not in gezien:
                maat = getattr(self, "frame_size", None) if p is self.project else None
                gezien[sleutel] = [q for q in self.check_points(p, maat) if q.ernst > 1]
            punten += [(p, q) for q in gezien[sleutel]]
        if not punten:
            return True
        if len(projects) == 1:
            kop, tekst = punten[0][1].kort, "<br><br>".join(q.tekst for _, q in punten[:3])
        else:
            namen = list(dict.fromkeys(Path(p.video).name for p, _ in punten))
            kop = f"Bij {len(namen)} {'video' if len(namen) == 1 else 'videos'} klopt de tellijn misschien niet".replace("videos", "video's")
            tekst = "<br>".join(namen[:5]) + ("<br>…" if len(namen) > 5 else "") + "<br><br>Daar kunnen voertuigen gemist worden."
        return vraag(self, kop, tekst, "Toch verwerken", "Lijn aanpassen", gevaar=True)

    # ---------------------------------------------------------------- 2. Verwerken
    def _build_run(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(24, 4, 24, 20)
        lay.setSpacing(12)
        kop = QHBoxLayout()
        tekst = QVBoxLayout()
        tekst.setSpacing(2)
        self.run_status = tekstlabel("", "titel")
        tekst.addWidget(self.run_status)
        regel = QHBoxLayout()
        regel.setSpacing(4)
        self.run_detail = tekstlabel("", "uitleg")
        self.run_info = InfoKnop()
        regel.addWidget(self.run_detail)
        regel.addWidget(self.run_info)
        regel.addStretch(1)
        tekst.addLayout(regel)
        kop.addLayout(tekst, 1)
        self.stop_btn = QPushButton("Stoppen")
        self.stop_btn.setObjectName("danger")
        self.stop_btn.clicked.connect(self.stop_processing)
        kop.addWidget(self.stop_btn, 0, Qt.AlignVCenter)
        lay.addLayout(kop)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        lay.addWidget(self.bar)
        self.preview = BeeldVlak(omlijst=False)
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumHeight(240)
        self.preview.setFocusPolicy(Qt.ClickFocus)
        lay.addWidget(self.preview, 1)
        return w

    def start_processing(self, proef: bool = False):
        p = self.project
        if self.bezig() or not p or not p.lines:
            return
        if p.processed and not p.proef_s and any(e.status not in ("auto", BESIDE) for e in p.events):
            if not vraag(self, "Opnieuw verwerken?", "Je hebt tellingen van deze video gecontroleerd. Die controles gaan verloren.",
                         "Opnieuw verwerken", gevaar=True):
                return
        self.store_setup()
        self._controleer([p], lambda: self.confirm_start([p]) and self._start([p], PROEF_S if proef else 0.0))

    def start_all(self):
        if self.bezig():
            return
        self.store_setup()
        todo = [p for p in self.projects.values() if p.lines and (not p.processed or p.gestopt)]
        if todo:
            self._controleer(todo, lambda: self.confirm_start(todo) and self._start(todo))

    def _start(self, projects: list[Project], proef_s: float = 0.0):
        self._mislukt = {}
        self._gehad = set()
        for p in projects:
            self._vul_aan(p)
            if p.lui and p.video in self.follow:
                self._laad(p)              # een volger leest niets van schijf: hij krijgt alles van zijn voorbeeld
            # De andere video's die alleen uit de lijst bekend zijn, leest de verwerking zelf op hun beurt.
            p.processed = False
            p.proef_s = proef_s
            p.gestopt = False
            p.settings.controlevideo = self.met_video.isChecked()
        # Bewaren doet de verwerking zelf, per video op het moment dat hij aan de beurt is.
        self._video_stand = {p.video: self._stempel(controlevideo.standaardpad(p)) for p in projects}
        # Een al verwerkte video die nu niet opnieuw wordt verwerkt, blijft na te kijken tijdens het verwerken.
        review = bool(self.project and self.project.processed)
        if not review:
            self.player.timer.stop()
        self.setFocus()
        self.tabs.setTabEnabled(1, True)
        self.tabs.setTabEnabled(0, False)
        self.tabs.setTabEnabled(2, review)
        self.tabs.setCurrentIndex(1)
        self.add_btn.setEnabled(False)
        self._run_naam = ""
        self._busy = None
        self.run_detail.setText("Dit duurt even")
        self.run_info.hide()
        if projects[0] is self.project and self.canvas.pix:
            self.preview.toon(self.canvas.pix)         # het beeld staat stil tot het tellen begint
        else:
            self.preview.setPixmap(QPixmap())
        self.run_status.setText("Voorbereiden…")
        self.bar.setRange(0, 0)
        self.stop_btn.setEnabled(True)
        self.preview.setFocus()                        # niet op Stoppen: een spatie zou het verwerken afbreken
        self.worker = Worker(projects, proef_s, self.tegelijk.isChecked() and bool(self._gpu))
        self.worker.controlevideo = self.met_video.isChecked()
        self.worker.progress.connect(self.on_progress)
        self.worker.progressVan.connect(self.on_progress_van)
        self._lopend = set()
        self.worker.videoStarted.connect(self.on_video_started)
        self.worker.videoDone.connect(self.on_video_done)
        self.worker.done.connect(self.on_done)
        self.worker.failed.connect(self.on_failed)
        self.worker.start()
        self.refresh_list()

    @staticmethod
    def _stempel(pad: Path):
        try:
            return pad.stat().st_mtime_ns
        except OSError:
            return None

    def on_video_started(self, i, n, name):
        if self.worker and self.worker.naast_elkaar:
            # Twee tegelijk: het grote beeld volgt de eerste die loopt, de lijst links toont ze allebei.
            self._lopend.add(i - 1)
            self._lijst_status(self.worker.projects[i - 1].video, "Voorbereiden…")
            if i - 1 != min(self._lopend):
                return
        self._run_naam = f"Video {i} van {n}   ·   " if n > 1 else ""
        self.run_status.setText("Voorbereiden…")
        self.run_detail.setText(f"{self._run_naam}{name}")
        self.run_info.hide()
        self.bar.setRange(0, 0)
        self._busy = self.worker.projects[i - 1].video if self.worker else None
        self._busy_tekst = ""
        self.refresh_list()

    def stop_processing(self):
        if self.worker and vraag(self, "Stoppen met verwerken?", "Wat tot nu toe is geteld, blijft bewaard. De rest van de "
                                 "video telt niet mee.", "Stoppen", "Doorgaan", gevaar=True) and self.worker.isRunning():
            self.worker.stop = True
            self.stop_btn.setEnabled(False)
            self.run_detail.setText("Bezig met stoppen…")

    def on_progress(self, pr):
        if self.worker is None or self.worker.stop:
            return
        if pr.phase in ("klok", "proef"):
            # Voorbereiding per video. Bij een video op een netwerk- of cloudmap kan dit minuten duren.
            self.run_status.setText("Voorbereiden…")
            wat = "De klok in beeld lezen" if pr.phase == "klok" else f"Het beeld beoordelen ({pr.frame} van {pr.total})"
            self.run_detail.setText(f"{self._run_naam}{wat}")
            self.run_info.zet("Voorbereiden", "Voor het tellen leest het programma de klok in beeld en bekijkt het een "
                              "aantal plekken in de video. Staat de video op een netwerk- of cloudmap, zoals Google "
                              "Drive, dan kan dat enkele minuten duren. Bij een volgende keer met dezelfde video wordt "
                              "deze stap overgeslagen.")
            self.run_info.show()
            return
        if pr.frame == 0 and pr.phase not in ("categorie", "controlevideo"):
            return                         # nog geen snelheid bekend, dus ook geen resterende tijd
        self.bar.setRange(0, max(1, pr.total))
        self.bar.setValue(pr.frame)
        # Ook in de lijst links, zodat de voortgang te zien is terwijl je een andere video nakijkt.
        deel = int(100 * pr.frame / max(1, pr.total))
        tekst = ("Soorten bepalen…" if pr.phase == "categorie" else f"Controlevideo maken: {deel}%"
                 if pr.phase == "controlevideo" else f"Bezig: {deel}%, {pr.counted} geteld")
        if tekst != getattr(self, "_busy_tekst", ""):
            self._busy_tekst = tekst
            self._lijst_status(getattr(self, "_busy", None), tekst)
        if pr.phase == "categorie":
            self.run_status.setText("Voertuigsoorten bepalen")
            self.run_detail.setText(f"{self._run_naam}{pr.frame} van {pr.total}")
            self.run_info.hide()
            return
        if pr.phase == "controlevideo":
            self.run_status.setText(f"{pr.counted} geteld, controlevideo maken")
            self.run_detail.setText(f"{self._run_naam}{deel}%")
            self.run_info.hide()
            return
        fps = self.worker.projects[0].fps or 25.0
        left = (pr.total - pr.frame) / max(pr.fps, 1e-6)
        self.run_status.setText(f"{pr.counted} geteld")
        self.run_detail.setText(self._run_naam + resttijd(left))
        nacht = f"<br>Donker beeld, model {MODEL_LABELS.get(pr.model, pr.model)}." if pr.dark and pr.model else ""
        self.run_info.zet("Zo snel gaat het", f"Rekent op: {self.worker.device}.<br>{nl(pr.fps / fps)}× afspeelsnelheid "
                          f"({pr.fps:.0f} beelden per seconde).{nacht}")
        self.run_info.show()
        if pr.preview is not None:
            self.preview.toon(to_pixmap(pr.preview))

    def on_video_done(self, video):
        self._gehad.add(video)
        self.save_list()                   # de stand in het projectbestand loopt mee, ook als het programma omvalt
        if self.worker and self.worker.naast_elkaar:
            self._lopend -= {i for i, p in enumerate(self.worker.projects) if p.video == video}
        self.refresh_list()

    def on_progress_van(self, i, pr):
        """Voortgang van één van de video's die naast elkaar lopen."""
        if self.worker is None or self.worker.stop or i >= len(self.worker.projects):
            return
        video = self.worker.projects[i].video
        deel = int(100 * pr.frame / max(1, pr.total))
        tekst = (f"Controlevideo maken: {deel}%" if pr.phase == "controlevideo"
                 else "Voorbereiden…" if pr.phase in ("klok", "proef", "laden") or (pr.frame == 0 and pr.phase != "categorie")
                 else "Soorten bepalen…" if pr.phase == "categorie" else f"Bezig: {deel}%, {pr.counted} geteld")
        self._lijst_status(video, tekst)
        if self._lopend and i == min(self._lopend):
            if self._busy != video:
                n = len(self.worker.projects)
                self._run_naam = f"Video {i + 1} van {n}, twee tegelijk   ·   "
            self._busy, self._busy_tekst = video, tekst
            self.on_progress(pr)

    def _lijst_status(self, video, tekst: str):
        for i in range(self.video_list.count()):
            it = self.video_list.item(i)
            if it.data(Qt.UserRole) == video:
                it.setText(f"{Path(video).name}\n{tekst}")

    def _after_run(self):
        self.worker.wait()                 # de draad is klaar met rekenen; na dit punt mag alles weer
        self.setFocus()
        self.tabs.setTabEnabled(0, True)
        self.tabs.setTabEnabled(1, False)
        self.add_btn.setEnabled(True)
        self.refresh_list()

    def on_done(self):
        reviewing = self.tabs.currentIndex() == 2 and self.project is not None and self.project.processed
        self._mislukt = dict(self.worker.fouten)
        self._after_run()
        self.save_list()
        if self._mislukt:
            namen = "<br>".join(f"{Path(v).name}: {r}" for v, r in list(self._mislukt.items())[:5])
            n, rest = len(self._mislukt), sum(1 for p in self.worker.projects if not p.processed) - len(self._mislukt)
            gestopt = (f"<br><br>Na drie mislukte video's achter elkaar is het verwerken gestopt; {rest} video's zijn nog "
                       "niet aan de beurt geweest. Controleer of de map met de video's bereikbaar is.") if rest > 0 and not self.worker.stop else ""
            QTimer.singleShot(0, lambda: melding(
                self, "Eén video is niet gelukt" if n == 1 else f"{n} video's zijn niet gelukt",
                "De andere video's zijn gewoon verwerkt. De mislukte staan nog in de lijst; met Verwerk gaan ze "
                f"opnieuw.<br><br>{namen}{'<br>…' if n > 5 else ''}{gestopt}"))
        zonder = [Path(p.video).name for p in self.worker.projects if p.processed and p.settings.controlevideo
                  and self._stempel(controlevideo.standaardpad(p)) == self._video_stand.get(p.video)]
        if zonder and not self.worker.stop:
            QTimer.singleShot(0, lambda: melding(
                self, "De controlevideo is niet gelukt", "De telling zelf is klaar. Maak de controlevideo opnieuw onder "
                "Exporteren, dan zie je wat er misgaat.<br><br>" + "<br>".join(zonder[:5])))
        if reviewing:
            return              # de gebruiker kijkt een andere video na: daar blijven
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
        melding(self, "Het verwerken is niet gelukt", msg)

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
        kop.addWidget(self.review_status)
        regel = QHBoxLayout()
        regel.setSpacing(4)
        self.review_sub = tekstlabel("", "uitleg")
        self.review_info = InfoKnop(*UITLEG["toetsen"])
        regel.addWidget(self.review_sub)
        regel.addWidget(self.review_info)
        regel.addStretch(1)
        kop.addLayout(regel)
        top.addLayout(kop, 1)
        self.filter = keuzelijst()
        self.filter.setMaxVisibleItems(24)
        self.filter.currentIndexChanged.connect(lambda _: self.fill_table())
        self.export_btn = QPushButton("Exporteren")
        stijl.knopicoon(self.export_btn, "export")
        menu = QMenu(self.export_btn)
        menu.setToolTipsVisible(True)
        for text, fn, tip in (
                ("Excel", self.do_export_excel, "Tabellen van deze video, plus een tabblad met alle passages."),
                ("CSV", self.do_export_csv, "Eén rij per passage, voor draaitabellen."),
                ("Alle video's in één bestand…", self.do_export_all, "De passages van alle verwerkte video's in de lijst.")):
            self.export_all = menu.addAction(text, fn)
            self.export_all.setToolTip(tip)
        self.video_actie = menu.addAction("Controlevideo van alles…", self.do_controlevideo)
        self.video_actie.setToolTip(
            "De hele verwerkte opname met kaders (nummer, soort, richting) en tellers die oplopen per stroom en soort.\n"
            "Elk voertuig voorbij de tellijn hoort één gekleurd kader te hebben. Rood = over de lijn, niet geteld.")
        self.export_btn.setMenu(menu)
        keuze = QPushButton("Wat telt mee?")
        keuze.setToolTip(KEUZE_TIP)
        keuze.clicked.connect(self.kies_wat_telt)
        top.addWidget(keuze, 0, Qt.AlignVCenter)
        top.addWidget(self.export_btn, 0, Qt.AlignVCenter)
        lay.addLayout(top)

        split = QSplitter()
        split.setHandleWidth(20)
        split.setChildrenCollapsible(False)
        links = QWidget()
        ll = QVBoxLayout(links)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(10)
        ll.addWidget(self.filter)
        self.voortgang = QProgressBar()
        self.voortgang.setTextVisible(False)
        self.voortgang.setObjectName("groen")
        ll.addWidget(self.voortgang)
        self.table = ControleTabel(0, 7)
        self.table.volgende.connect(self.volgende)
        self.table.vorige.connect(self.vorige)
        self.table.setHorizontalHeaderLabels(["", "Tijdstip", "Stroom", "Categorie", "Zeker", "km/h", "Status"])
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(38)
        self.table.setShowGrid(False)
        self.table.setFont(stijl.cijfers(QApplication.font()))
        self.table.horizontalHeader().setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.table.horizontalHeader().setHighlightSections(False)
        # Kolommen zijn met de muis breder te maken; een lange stroomnaam is anders niet te lezen.
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Fixed)
        self.table.horizontalHeader().setMinimumSectionSize(30)
        self.table.setTextElideMode(Qt.ElideMiddle)
        self.table.itemSelectionChanged.connect(self.on_select)
        ll.addWidget(self.table, 1)
        split.addWidget(links)

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(12)
        self.player = ClipPlayer()
        rl.addWidget(self.player, 1)
        inforij = QHBoxLayout()
        inforij.setSpacing(6)
        self.ev_info = QLabel("")
        self.ev_info.setWordWrap(True)
        self.ev_uitleg = InfoKnop()
        inforij.addWidget(self.ev_info, 1)
        inforij.addWidget(self.ev_uitleg, 0, Qt.AlignTop)
        rl.addLayout(inforij)
        grid = QGridLayout()
        grid.setSpacing(6)
        self.meer_soorten = QWidget()
        meer = QGridLayout(self.meer_soorten)
        meer.setContentsMargins(0, 0, 0, 0)
        meer.setSpacing(6)
        for g in (grid, meer):
            for k in range(3):
                g.setColumnStretch(k, 1)
        self.cat_buttons = []
        for i, c in enumerate(CATEGORIES):
            # De negen soorten die het meest voorkomen: grote tegels met de cijfers 1 tot en met 9.
            b = ToetsKnop(c, SHORTCUTS[i], groot=c in VEELGEBRUIKT)
            b.setToolTip(f"{DESCRIPTIONS[c]}\nSneltoets: {SHORTCUTS[i]}")
            b.clicked.connect(lambda _, c=c: self.set_category(c))
            if c in VEELGEBRUIKT:
                n = VEELGEBRUIKT.index(c)
                grid.addWidget(b, n // 3, n % 3)
            else:
                n = meer.count()
                meer.addWidget(b, n // 3, n % 3)
            self.cat_buttons.append(b)
            self.review_shortcuts.append(QShortcut(QKeySequence(SHORTCUTS[i]), w, activated=lambda c=c: self.set_category(c)))
        rl.addLayout(grid)
        self.soorten_kop = UitklapKop("Meer voertuigsoorten", self.meer_soorten)
        rl.addWidget(self.soorten_kop)
        rl.addWidget(self.meer_soorten)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.foto_knop = ToetsKnop("Foto", "F", midden=True)
        self.foto_knop.setToolTip("Wissel tussen een foto van het moment van tellen en een versneld filmpje eromheen.\n"
                                  "Een foto is het snelst; het filmpje laat zien waar het voertuig vandaan komt.")
        self.foto_knop.clicked.connect(self.wissel_foto)
        self.keer_knop = ToetsKnop("Richting omdraaien", "R", midden=True)
        self.keer_knop.setToolTip("Het voertuig reed de andere kant op dan de pijl in beeld aangeeft.")
        self.keer_knop.clicked.connect(self.keer_om)
        rm = ToetsKnop("Geen voertuig of dubbel", "X", gevaar=True, midden=True)
        rm.setToolTip("Haalt deze telling weg. Sneltoets: X of Delete.")
        rm.clicked.connect(self.remove)
        ok = ToetsKnop("Klopt, volgende", "↓", midden=True)
        ok.setToolTip("Keurt deze telling goed en gaat naar de volgende.\nSneltoets: pijl omlaag, pijl rechts, Enter of spatie.")
        ok.zet_gekozen(True)               # de hoofdknop van dit scherm
        ok.clicked.connect(self.confirm)
        self.keur_knoppen = [self.foto_knop, self.keer_knop, rm, ok]
        for b, rek in zip(self.keur_knoppen, (2, 4, 5, 5)):
            b.setMinimumHeight(40)
            row.addWidget(b, rek)
        rl.addLayout(row)
        for key, fn in ((Qt.Key_Return, self.confirm), (Qt.Key_Enter, self.confirm), (Qt.Key_Space, self.confirm),
                        (Qt.Key_Delete, self.remove), (Qt.Key_X, self.remove), (Qt.Key_R, self.keer_om),
                        (Qt.Key_F, self.wissel_foto), (Qt.Key_Z, self.vorige)):
            self.review_shortcuts.append(QShortcut(QKeySequence(key), w, activated=fn))
        split.addWidget(right)
        split.setSizes([385, 655])
        split.setStretchFactor(0, 2)
        split.setStretchFactor(1, 3)
        self.review_split = split
        lay.addWidget(split, 1)

        # Alles nagekeken: geen lege lijst en zwart vlak, maar de uitkomst en de volgende stap.
        self.klaar = QFrame()
        self.klaar.setObjectName("kaart")
        kl = QVBoxLayout(self.klaar)
        kl.setSpacing(8)
        kl.addStretch(2)
        vink = QLabel()
        vink.setPixmap(stijl.tekening("vink", stijl.GROEN, 52))
        self.klaar_sub = tekstlabel("", "uitleg")
        for deel in (vink, tekstlabel("Alles is gecontroleerd", "titel"), self.klaar_sub):
            deel.setAlignment(Qt.AlignCenter)
            kl.addWidget(deel)
        kl.addSpacing(12)
        self.klaar_tabel = QGridLayout()
        self.klaar_tabel.setHorizontalSpacing(32)
        self.klaar_tabel.setVerticalSpacing(7)
        midden = QHBoxLayout()
        midden.addStretch(1)
        midden.addLayout(self.klaar_tabel)
        midden.addStretch(1)
        kl.addLayout(midden)
        kl.addSpacing(18)
        knoppen = QHBoxLayout()
        knoppen.setSpacing(8)
        knoppen.addStretch(1)
        self.klaar_terug = QPushButton("Terug naar de lijst")
        self.klaar_terug.setToolTip("Laat de gecontroleerde tellingen nog eens zien, om er een te verbeteren.")
        self.klaar_terug.clicked.connect(lambda: self._toon_klaar(False))
        knoppen.addWidget(self.klaar_terug)
        self.klaar_alle = QPushButton("Alle tellingen bekijken")
        self.klaar_alle.clicked.connect(lambda: self.filter.setCurrentIndex(self.filter.findData("all")))
        self.klaar_excel = QPushButton("Exporteer naar Excel")
        self.klaar_excel.setObjectName("primary")
        self.klaar_excel.clicked.connect(self.do_export_excel)
        for b in (self.klaar_alle, self.klaar_excel):
            b.setMinimumHeight(22)
            knoppen.addWidget(b)
        knoppen.addStretch(1)
        kl.addLayout(knoppen)
        kl.addStretch(3)
        self.klaar.hide()
        lay.addWidget(self.klaar, 1)
        # Eerste ronde: een scherm vol foto's per soort. Wat klopt is in één toets goedgekeurd.
        self.galerij = Galerij()
        self.galerij.verplicht.setChecked(self._instelling("galerij_verplicht", True))
        self.galerij.verplicht.toggled.connect(lambda aan: self._instelling_zet("galerij_verplicht", aan))
        self.galerij.pagina_klaar.connect(self._galerij_goed)
        self.galerij.afgerond.connect(self._galerij_af)
        self.galerij.hide()
        lay.addWidget(self.galerij, 1)
        return w

    def _toon_klaar(self, klaar: bool):
        self.galerij.hide()
        self.review_split.setVisible(not klaar)
        self.klaar.setVisible(klaar)
        if not klaar:
            self.table.setFocus()
            return
        n = sum(1 for e in self.project.events if e.doubt and e.status not in ("auto", BESIDE))
        self.klaar_terug.setVisible(bool(self.visible_events))
        self.klaar_sub.setText(f"{n} {'twijfelgeval' if n == 1 else 'twijfelgevallen'} nagekeken. Je kunt nu exporteren."
                               if n else "Er waren geen twijfelgevallen. Je kunt nu exporteren.")
        while self.klaar_tabel.count():
            self.klaar_tabel.takeAt(0).widget().deleteLater()
        per = {}
        for e in self.project.events:
            if e.counted:
                per[e.category] = per.get(e.category, 0) + 1
        top = sorted(per.items(), key=lambda kv: -kv[1])
        regels = top[:6] + ([("Overig", sum(n for _, n in top[6:]))] if len(top) > 6 else [])
        for i, (naam, n) in enumerate(regels):
            aantal = tekstlabel(str(n), "vaknaam")
            aantal.setAlignment(Qt.AlignRight)
            self.klaar_tabel.addWidget(tekstlabel(naam, "uitleg"), i, 0)
            self.klaar_tabel.addWidget(aantal, i, 1)

    def load_review(self):
        self.player.open(self.project.video)
        # Valt er iets te controleren, dan begin je daar. Anders meteen alle tellingen.
        self._vul_filter("todo" if any(self._matches(e, "todo") for e in self.project.events) else "all")
        self.fill_table()
        self.start_galerij()

    GALERIJ_VANAF = 6                      # bij minder twijfelgevallen is één voor één net zo snel

    def galerij_tellingen(self) -> list:
        """Twijfelgevallen voor de galerij: alleen die waar de soort de vraag is en een foto genoeg zegt. Twijfel
        over de rijrichting en tellingen met een andere telling vlakbij (mogelijk dubbel) gaan één voor één, met
        het filmpje en de buren in beeld."""
        return [e for e in self.project.events
                if e.open_twijfel and e.snapshot and pipeline.WAY_HINT not in e.reasons and not self._buren(e)
                and (self.project.folder / e.snapshot).exists()]

    def start_galerij(self):
        ev = self.galerij_tellingen() if self.project and self.filter.currentData() == "todo" else []
        if len(ev) < self.GALERIJ_VANAF:
            return
        # Per soort, de soort die het meest voorkomt eerst: op een scherm vol dezelfde soort valt een afwijker op.
        per: dict = {}
        for e in ev:
            per.setdefault(e.category, []).append(e)
        self.review_split.hide()
        self.klaar.hide()
        self.galerij.show()
        QApplication.processEvents()       # eerst de maat van het vlak, dan pas de tegels verdelen
        self.galerij.zet(sorted(per.items(), key=lambda kv: -len(kv[1])), self.project.folder)
        self.setFocus()

    def _galerij_goed(self, goed: list):
        for e in goed:
            self._keur(e)
        try:
            self.project.save()
        except OSError:
            log_error()
        self.update_status()

    def _galerij_af(self):
        self.galerij.hide()
        self.fill_table()                  # wat overblijft komt één voor één

    def _vul_filter(self, kies: str):
        """Alleen keuzes die in deze video iets opleveren."""
        ev = self.project.events
        keuzes = [("Te controleren", "todo"), ("Alle tellingen", "all")]
        if kies == "changed" or any(self._matches(e, "changed") for e in ev):
            keuzes.append(("Aangepast", "changed"))
        if kies == "beside" or any(self._matches(e, "beside") for e in ev):
            keuzes.append(("Langs de tellijn", "beside"))
        if kies == "buiten" or any(self._matches(e, "buiten") for e in ev):
            keuzes.append(("Buiten je keuze", "buiten"))
        soorten = VEELGEBRUIKT + [c for c in CATEGORIES if c not in VEELGEBRUIKT]
        keuzes += [(c, c) for c in soorten if c == kies or any(self._matches(e, c) for e in ev)]
        if [self.filter.itemData(i) for i in range(self.filter.count())] != [k for _, k in keuzes] or self.filter.currentData() != kies:
            self.filter.blockSignals(True)
            self.filter.clear()
            for tekst, k in keuzes:
                self.filter.addItem(tekst, k)
            self.filter.setCurrentIndex(self.filter.findData(kies))
            self.filter.blockSignals(False)

    def _matches(self, e, mode):
        if mode == "todo":
            return e.open_twijfel
        if mode == "all":
            return True
        if mode == "changed":
            return e.status in ("gecorrigeerd", "verwijderd")
        if mode == "beside":
            return e.status == BESIDE
        if mode == "buiten":
            return bool(e.buiten)
        return e.category == mode and e.counted

    def fill_table(self, keep_row: int = 0):
        """Vult de lijst opnieuw. In 'Te controleren' blijft de lijst daarna staan zoals hij is: een beoordeelde
        telling krijgt een groen vinkje in plaats van te verdwijnen, zodat je ziet wat je gedaan hebt."""
        if not self.project:
            return
        mode = self.filter.currentData()
        self.visible_events = [e for e in self.project.events if self._matches(e, mode)]
        self.table.blockSignals(True)
        self.table.setUpdatesEnabled(False)
        self.table.setRowCount(len(self.visible_events))
        for r, e in enumerate(self.visible_events):
            self._fill_row(r, e)
        self.table.setUpdatesEnabled(True)
        self.table.blockSignals(False)
        # Kolommen die in deze lijst niets zeggen weglaten: geen snelheid gemeten, of overal dezelfde status.
        self.table.setColumnHidden(5, all(e.kmh is None for e in self.project.events))
        # De status staat ook als teken in de eerste kolom; de tekst alleen waar hij iets toevoegt (waarom iets niet
        # meetelt). Anders blijft er voor de stroom geen leesbare ruimte over.
        self.table.setColumnHidden(6, mode != "buiten")
        self.table.setColumnHidden(2, len({e.stream for e in self.project.events}) < 2)
        if getattr(self, "_cols_sized", None) != self.project.video and self.visible_events:
            self.table.resizeColumnsToContents()       # één keer per video; daarna houdt de gebruiker zijn eigen breedtes
            self._cols_sized = self.project.video
        self.table.setColumnWidth(0, 34)
        # De stroom (of, bij één stroom, de categorie) krijgt alle ruimte die over is.
        ruim = 3 if self.table.isColumnHidden(2) else 2
        for c in (2, 3):
            self.table.horizontalHeader().setSectionResizeMode(c, QHeaderView.Stretch if c == ruim else QHeaderView.Interactive)
        self.player.zet_lijnen(self.project.lines)
        self.update_status()
        self.setFocus() if mode == "todo" and not self.visible_events else self.table.setFocus()
        self._toon_klaar(mode == "todo" and not self.visible_events)
        if self.visible_events:
            self.table.selectRow(min(keep_row, len(self.visible_events) - 1))
            self.on_select()
        else:
            self.player.timer.stop()
            self.player.kop = ""
            self.player.setPixmap(QPixmap())
            self.player.setText("Geen tellingen in deze lijst")
            self.ev_info.setText("")
            self.ev_uitleg.hide()
            for b in self.cat_buttons:
                b.zet_gekozen(False)
        for b in self.cat_buttons + self.keur_knoppen:
            b.setEnabled(bool(self.visible_events))

    @staticmethod
    def status_tekst(e) -> str:
        if e.buiten:
            return e.buiten[:1].upper() + e.buiten[1:]
        if e.status == "auto":
            return "Twijfel" if e.doubt else ""        # alleen wat opvalt; al het andere is gewoon automatisch geteld
        return e.status[:1].upper() + e.status[1:]

    def _fill_row(self, r, e):
        clock = self.project.clock(e)
        kmh = f"{e.kmh:.0f}" if e.kmh is not None else ""
        # Eerste kolom: in één oogopslag of een telling nog open staat (stip), nagekeken is (vinkje), weg is (kruis) of
        # naast de tellijn reed (streepje).
        teken = "✕" if e.status == "verwijderd" else "–" if e.status == BESIDE else "✓" if e.status != "auto" else "●" if e.open_twijfel else ""
        vals = [teken, clock.split(" ")[-1], e.stream, e.category, f"{e.confidence * 100:.0f}%", kmh, self.status_tekst(e)]
        nagekeken = e.status in ("bevestigd", "gecorrigeerd")
        for c, v in enumerate(vals):
            it = QTableWidgetItem(v)
            it.setToolTip(clock if c == 1 else ", ".join(filter(None, [f"Nummer {e.id}", vals[6].lower()])) if c == 0 else v)
            if c == 0:
                it.setTextAlignment(Qt.AlignCenter)
                it.setForeground(QColor(stijl.ROOD if teken == "✕" else stijl.GROEN if teken == "✓" else stijl.ORANJE))
            elif not e.counted:
                it.setForeground(QColor("#97979d"))
            elif c in (4, 6) and e.open_twijfel:
                it.setForeground(QColor(stijl.ORANJE))        # ook bij de zekerheid: Status valt soms buiten beeld
            elif c == 6 and e.status == "auto":
                it.setForeground(QColor(stijl.TEKST_2))
            elif c == 6:
                it.setForeground(QColor(stijl.GROEN))
            if nagekeken:
                it.setBackground(QColor(stijl.GROEN_ZACHT))
            elif e.status == "verwijderd":
                it.setBackground(QColor(stijl.ROOD_ZACHT))
            self.table.setItem(r, c, it)

    def update_status(self):
        self.refresh_list()
        ev = self.project.events
        valid = sum(1 for e in ev if e.counted)
        todo = sum(1 for e in ev if e.open_twijfel)
        beside = sum(1 for e in ev if e.status == BESIDE)
        self.review_status.setText(f"{valid} geteld" + (f" in de eerste {self.project.proef_s / 60:.0f} minuten ({'gestopt' if self.project.gestopt else 'proef'})"
                                                        if self.project.proef_s else ""))
        buiten = sum(1 for e in ev if e.buiten)
        twijfel = sum(1 for e in ev if e.doubt and not e.buiten and e.status != BESIDE)
        self.voortgang.setVisible(twijfel > 0)
        self.voortgang.setRange(0, max(1, twijfel))
        self.voortgang.setValue(twijfel - todo)
        self.review_sub.setText((f"{twijfel - todo} van {twijfel} gecontroleerd" if todo else "Alles gecontroleerd")
                                + (f"   ·   {buiten} buiten je keuze" if buiten else ""))
        titel, uitleg = UITLEG["toetsen"]
        if beside:
            # Deze passages tellen niet mee. Zijn het er veel, dan is de tellijn te kort getekend.
            uitleg += (f"<br><br><b>Langs de tellijn: {beside}</b><br>Die reden net naast het uiteinde en tellen niet mee. "
                       "Zijn het er veel, maak de lijn dan langer en verwerk opnieuw.")
        self.review_info.zet(titel, uitleg)
        self.export_all.setVisible(sum(p.processed for p in self.projects.values()) > 1)
        # Klaar met controleren: exporteren is de volgende stap (op het eindscherm staat daar al een knop voor).
        naam = "" if todo or self.filter.currentData() == "todo" else "primary"
        if self.export_btn.objectName() != naam:
            self.export_btn.setObjectName(naam)
            stijl.knopicoon(self.export_btn, "export", "#ffffff" if naam else stijl.TEKST)
            self.export_btn.style().unpolish(self.export_btn)
            self.export_btn.style().polish(self.export_btn)
        self._vul_filter(self.filter.currentData() or "all")

    def current(self):
        if self.galerij.isVisible():       # in de galerij is er geen 'gekozen telling'; de sneltoetsen doen daar niets
            return None, None
        r = self.table.currentRow()
        return (r, self.visible_events[r]) if 0 <= r < len(self.visible_events) else (None, None)

    def on_select(self):
        r, e = self.current()
        if e is None:
            return
        self.player.show_event(e, self.project.fps, self._buren(e))
        self._toon_telling(e)

    BUUR_S = 3.0                           # tellingen binnen zoveel seconden op dezelfde lijn kunnen hetzelfde voertuig zijn

    def _buren(self, e) -> list:
        """Andere tellingen die meetellen, vlak voor of na deze en op dezelfde tellijn: (telling, tekst)."""
        lijn = e.stream[:-1].rsplit(" (", 1)[0] if e.omkeerbaar else None
        uit = []
        for b in self.project.events:
            if b is e or not b.counted or abs(b.time_s - e.time_s) > self.BUUR_S:
                continue
            if lijn is not None and not b.stream.startswith(lijn + " ("):
                continue
            verschil = b.time_s - e.time_s
            wanneer = "tegelijk" if abs(verschil) < 0.5 else f"{abs(verschil):.0f} s {'later' if verschil > 0 else 'eerder'}"
            uit.append((b, f"al geteld, {wanneer}"))
        return uit

    def _toon_telling(self, e):
        """Tekst en knoppen bij de gekozen telling; het beeld blijft doorlopen."""
        clock = self.project.clock(e)
        delen = [f"<b>{e.category}</b>", e.stream, clock.split(" ")[-1]] + ([f"{e.kmh:.0f} km/h"] if e.kmh is not None else [])
        reden = ""
        if e.open_twijfel and e.reasons:
            reden = f"<br><span style='color:{stijl.ORANJE}'>Twijfel: {e.reasons[0]}</span>"
            buren = self._buren(e)
            if buren:
                n = len(buren)
                reden += (f"<br><b>Let op:</b> vlak hierbij {'is' if n == 1 else 'zijn'} al {n} "
                          f"{'voertuig' if n == 1 else 'voertuigen'} geteld (blauw kader). Is dit hetzelfde voertuig? "
                          "Druk dan op X.")
        elif e.status == BESIDE:
            reden = "<br>Reed net naast de tellijn, telt niet mee"
        elif e.status == "verwijderd":
            reden = f"<br><span style='color:{stijl.ROOD}'>✕ Weggehaald, telt niet mee</span>"
        elif e.status != "auto":
            reden = f"<br><span style='color:{stijl.GROEN}'>✓ Gecontroleerd</span>"
        self.ev_info.setText("&nbsp;&nbsp;·&nbsp;&nbsp;".join(delen) + reden)
        meer = [f"Nummer {e.id}, {clock}", f"Het programma koos {e.category_auto}, {e.confidence * 100:.0f}% zeker"]
        if e.stroom_auto:
            meer.append(f"Het programma koos de stroom {e.stroom_auto}; jij hebt de richting omgedraaid")
        if e.kmh is not None:
            meer.append(f"Snelheid {e.kmh:.0f} km/h, marge {e.kmh_marge:.0f} km/h")
        if e.reasons:
            meer.append("Reden van twijfel: " + ", ".join(e.reasons))
        self.ev_uitleg.zet("Over deze telling", ".<br><br>".join(meer) + ".")
        self.ev_uitleg.show()
        if e.counted and e.category not in VEELGEBRUIKT:
            self.soorten_kop.setChecked(True)          # de gekozen soort altijd laten zien
        for b, c in zip(self.cat_buttons, CATEGORIES):
            b.zet_gekozen(c == e.category and e.counted)
        self.keer_knop.setEnabled(e.omkeerbaar)
        self.player.zet_stroom(e)

    def kies_wat_telt(self):
        """Venster om te kiezen welke stroken, routes, voertuigen en beelddelen meetellen."""
        p = self.project
        if not p or self.canvas.frame is None or self.bezig():
            return
        if not p.lines:
            melding(self, "Wat telt mee?", "Teken eerst een tellijn.")
            return
        self.store_setup()
        if TelkeuzeVenster(p, self.canvas.frame, self).exec():
            self._los(p.video)
            self.sync_followers()
            if p.processed:
                self.fill_table()
            self.refresh_list()

    def _apply(self, e, r, verder: bool = True):
        """Bewaart een beoordeling, kleurt de rij en gaat (meestal) naar de volgende telling."""
        telkeuze.toepassen(self.project)       # een andere categorie of richting kan binnen of buiten de telkeuze vallen
        # Opslaan kan mislukken (bestand in gebruik, map niet bereikbaar). Dat mag het controleren niet stilzetten.
        try:
            self.project.save()
        except OSError as exc:
            self.statusBar().showMessage(f"Opslaan lukte niet ({exc}). De beoordeling staat nog wel in het scherm; "
                                         "bij de volgende telling wordt het opnieuw geprobeerd.", 15000)
        self._fill_row(r, e)
        self.update_status()
        if not verder:
            self._toon_telling(e)
            return
        todo = self.filter.currentData() == "todo"
        if todo and not any(x.open_twijfel for x in self.visible_events):
            self._toon_klaar(True)             # de laatste is nagekeken: dat mag gezien worden
            self.setFocus()
            return
        doel = r + 1
        if todo:
            # Naar de eerstvolgende die nog open staat; onderaan de lijst verder zoeken vanaf het begin.
            n = len(self.visible_events)
            doel = next((k % n for k in range(r + 1, r + 1 + n) if self.visible_events[k % n].open_twijfel), r)
        if doel < len(self.visible_events) and doel != r:
            self.table.selectRow(doel)
        else:
            self._toon_telling(e)

    def _keur(self, e):
        e.status = "bevestigd" if e.category == e.category_auto and not e.stroom_auto else "gecorrigeerd"
        self._leer(e)

    def _leer(self, e):
        try:
            training.record(self.project, e)
        except Exception:  # noqa: BLE001 - het bijhouden van voorbeelden mag het controleren niet ophouden
            log_error()

    def set_category(self, c):
        r, e = self.current()
        if e is None or self.tabs.currentIndex() != 2:
            return
        e.category = c
        self._keur(e)
        self._apply(e, r)

    def confirm(self):
        if self.galerij.isVisible() and self.tabs.currentIndex() == 2:
            return self.galerij.volgende()
        r, e = self.current()
        if e is None or self.tabs.currentIndex() != 2:
            return
        if not e.counted and not e.buiten:
            e.category = e.category_auto
        self._keur(e)
        self._apply(e, r)

    def remove(self):
        r, e = self.current()
        if e is None or self.tabs.currentIndex() != 2:
            return
        e.status = "verwijderd"
        self._leer(e)
        self._apply(e, r)

    def volgende(self):
        if self.galerij.isVisible() and self.tabs.currentIndex() == 2:
            return self.galerij.volgende()
        self._volgende()

    def _volgende(self):
        """Pijl omlaag of rechts. In 'Te controleren' is verdergaan hetzelfde als goedkeuren; in de andere lijsten
        blader je alleen, anders zou bladeren door alle tellingen ze ongezien goedkeuren."""
        r, e = self.current()
        if e is None or self.tabs.currentIndex() != 2:
            return
        if self.filter.currentData() == "todo" and e.open_twijfel:
            self.confirm()
        elif self.filter.currentData() == "todo":
            self._apply(e, r)                  # al nagekeken: alleen door naar de volgende open telling
        elif r + 1 < len(self.visible_events):
            self.table.selectRow(r + 1)

    def vorige(self):
        r, e = self.current()
        if e is not None and r > 0 and self.tabs.currentIndex() == 2:
            self.table.selectRow(r - 1)

    def keer_om(self):
        """Het voertuig reed de andere kant op. De telling blijft staan tot je hem goedkeurt, zodat je het ziet."""
        r, e = self.current()
        if e is None or self.tabs.currentIndex() != 2 or not e.omkeerbaar:
            return
        e.keer_om()
        if e.status in ("bevestigd", "gecorrigeerd"):
            self._keur(e)
        self._apply(e, r, verder=False)

    def wissel_foto(self):
        self.player.zet_foto(not self.player.foto)
        self.foto_knop.setText("Film" if self.player.foto else "Foto")

    def _export(self, fn, suffix, flt):
        default = str(self.project.folder.parent / f"{Path(self.project.video).stem} telling{suffix}")
        path, _ = QFileDialog.getSaveFileName(self, "Exporteren", default, flt)
        if not path:
            return
        try:
            fn(self.project, path)
        except PermissionError:
            melding(self, "Het bestand is nog open", "Sluit het in Excel en probeer het opnieuw.")
            return
        todo = sum(1 for e in self.project.events if e.open_twijfel)
        extra = f"<br><br>Er {'staat' if todo == 1 else 'staan'} nog {todo} te controleren." if todo else ""
        self._opgeslagen(path, extra)

    def _opgeslagen(self, path: str, extra: str = ""):
        melding(self, "Opgeslagen", Path(path).name + extra, "Openen",
                lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(path)))

    def do_export_excel(self):
        self._export(export.export_excel, ".xlsx", "Excel (*.xlsx)")

    def do_export_csv(self):
        self._export(export.export_csv, ".csv", "CSV (*.csv)")

    def do_controlevideo(self):
        p = self.project
        if not p or not p.processed:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Controlevideo", str(controlevideo.standaardpad(p)), "Video (*.mp4)")
        if not path:
            return
        venster = QProgressDialog(f"Controlevideo maken van {Path(p.video).name}.\nJe kunt intussen verder werken.",
                                  "Stoppen", 0, 100, self)
        venster.setWindowTitle("Controlevideo")
        venster.setWindowModality(Qt.NonModal)
        venster.setMinimumDuration(0)
        venster.setAutoReset(False)
        venster.setAutoClose(False)
        draad = self._video_draad = VideoDraad(p, path)
        self.video_actie.setEnabled(False)

        def af():
            draad.wait()
            venster.close()
            venster.deleteLater()
            self.video_actie.setEnabled(True)

        def klaar(uit):
            af()
            if uit is not None:
                self._opgeslagen(str(uit.pad), self._video_uitleg(uit))

        def mislukt(waarom):
            af()
            melding(self, "De controlevideo is niet gelukt", waarom)

        def stoppen():
            draad.stop = True

        venster.canceled.connect(stoppen)
        draad.voortgang.connect(lambda f, n: draad.stop or venster.setValue(int(100 * f / max(1, n))))
        draad.klaar.connect(klaar)
        draad.mislukt.connect(mislukt)
        draad.start()

    @staticmethod
    def _video_uitleg(uit) -> str:
        """Waar de kijker het eerst moet kijken: de momenten waarop iets over de lijn ging zonder telling."""
        if not uit.met_sporen:
            return ("<br><br>Deze telling komt uit een oudere versie. Verwerk de video opnieuw om ook te zien wat over de "
                    "tellijn ging zonder geteld te zijn.")
        n = len(uit.niet_geteld)
        if not n:
            return "<br><br>Alles wat het programma over de tellijn zag gaan, is geteld. Let zelf op voertuigen zonder kader."
        tijden = ", ".join(f"{int(t) // 3600}:{int(t) // 60 % 60:02d}:{int(t) % 60:02d}" for t in uit.niet_geteld[:12])
        return (f"<br><br>{n} keer ging er iets over de tellijn zonder telling (rood in beeld). Kijk daar eerst, op:"
                f"<br>{tijden}{' …' if n > 12 else ''}")

    def do_export_all(self):
        done = [p for p in self.projects.values() if p.processed]
        if not done:
            return
        if not self._laad_alle(done, "Ruwe data van alle video's", "Tellingen ophalen"):
            return
        done = [p for p in done if p.processed]
        folder = self.project.folder.parent if self.project else Path(done[0].video).parent
        path, _ = QFileDialog.getSaveFileName(self, "Ruwe data van alle video's", str(folder / "Alle video's.xlsx"),
                                              "Excel (*.xlsx);;CSV (*.csv)")
        if not path:
            return
        try:
            export.export_raw_all(done, path)
        except PermissionError:
            melding(self, "Het bestand is nog open", "Sluit het in Excel en probeer het opnieuw.")
            return
        n = sum(len(p.events) for p in done)
        self._opgeslagen(path, f"<br><br>{n} passages uit {len(done)} video's.")

    def closeEvent(self, e):
        if self.worker and self.worker.isRunning() and not vraag(
                self, "Stoppen met verwerken?", "Wat tot nu toe is geteld, blijft bewaard. De rest van de video telt niet mee.",
                "Stoppen en sluiten", "Doorgaan", gevaar=True):
            e.ignore()
            return
        if self._proef_draad:
            self._proef_draad.stop = True
            self._proef_draad.wait(5000)
        if self._video_draad and self._video_draad.isRunning():
            self._video_draad.stop = True
            self._video_draad.wait(15000)
        self.store_setup()
        self.save_list()
        if self.worker and self.worker.isRunning():
            self.worker.stop = True
            if not self.worker.wait(15000):
                # De verwerking zit vast in een stap die niet af te breken is (bijvoorbeeld lezen van een
                # netwerkmap). Gewoon afsluiten zou Qt laten crashen op de nog lopende draad; alles wat klaar
                # is staat al op schijf, dus het proces direct beëindigen.
                self.player.close_video()
                os._exit(0)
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
        lines.append(f"versie: {versie()}")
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
        coder = controlevideo.codeerder()
        if coder is None:
            raise RuntimeError("ffmpeg voor de controlevideo ontbreekt of werkt niet (pakket imageio-ffmpeg)")
        with tempfile.TemporaryDirectory() as tmp:
            bron = str(Path(tmp) / "bron.mp4")
            w = cv2.VideoWriter(bron, cv2.VideoWriter_fourcc(*"mp4v"), 25, (640, 360))
            for _ in range(25):
                w.write(np.full((360, 640, 3), 90, np.uint8))
            w.release()
            uit = controlevideo.maak(Project(video=bron), Path(tmp) / "controle.mp4")
            lines.append(f"controlevideo: {coder[0]}, {uit.pad.stat().st_size} bytes")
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
    sys.excepthook = lambda *info: log_error(info)      # fout in een knop of tabblad: vastleggen en doorgaan
    app = QApplication(sys.argv)
    # Twee vensters tegelijk delen dezelfde videolijst en zouden dezelfde video's door elkaar verwerken.
    slot = QLockFile(str(models_dir().parent / "open.lock"))
    slot.setStaleLockTime(0)               # alleen vrijgeven als het andere programma echt niet meer draait
    if not slot.tryLock(100):
        QMessageBox.information(None, "Verkeerstelling", "Verkeerstelling staat al open. Kijk op de taakbalk; daar "
                                "staat het venster waarin je bezig bent.")
        sys.exit(0)
    win = MainWindow()
    win.show()
    QTimer.singleShot(1500, win.leren.controleer_model)     # koos een andere pc een ander model? Dan hier vragen
    for arg in sys.argv[1:]:
        if Path(arg).is_file():
            win.add_video(arg)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
