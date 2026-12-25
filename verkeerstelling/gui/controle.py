"""Onderdelen van het scherm Controleren: de tabel die op pijltjes reageert en het beeld van één telling.

Het beeld laat zien wát er gecontroleerd wordt: de tellijn, het kader om het voertuig, de stroom en een pijl in de
rijrichting. In de stand 'film' speelt het de paar seconden rond de telling versneld af en staat het even stil op het
moment van tellen; in de stand 'foto' is alleen dat moment te zien."""
from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QGridLayout, QHBoxLayout, QPushButton, QStyle, QStyledItemDelegate, QTableWidget, QVBoxLayout, QWidget,
)

from . import stijl
from .onderdelen import BeeldVlak, Schakelaar, tekstlabel


def _bgr(kleur: str) -> tuple:
    c = QColor(kleur)
    return c.blue(), c.green(), c.red()


def to_pixmap(frame: np.ndarray) -> QPixmap:
    h, w = frame.shape[:2]
    return QPixmap.fromImage(QImage(frame.data, w, h, 3 * w, QImage.Format_BGR888).copy())


class _Rij(QStyledItemDelegate):
    """Tekent de achtergrondkleur van een rij (groen = nagekeken); de opmaak van de tabel laat die anders weg."""

    def paint(self, p, optie, index):
        kleur = index.data(Qt.BackgroundRole)
        if kleur is not None and not optie.state & QStyle.State_Selected:
            p.fillRect(optie.rect, kleur)
        super().paint(p, optie, index)


class ControleTabel(QTableWidget):
    """Tabel waarin pijl omlaag of rechts 'volgende' betekent en pijl omhoog of links 'vorige'. Het hoofdvenster
    beslist wat daarbij hoort (in de lijst 'Te controleren' keurt verdergaan de telling goed)."""
    volgende = Signal()
    vorige = Signal()

    def __init__(self, *a):
        super().__init__(*a)
        self.setItemDelegate(_Rij(self))

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Down, Qt.Key_Right) and not e.modifiers() & ~Qt.KeypadModifier:
            self.volgende.emit()
        elif e.key() in (Qt.Key_Up, Qt.Key_Left) and not e.modifiers() & ~Qt.KeypadModifier:
            self.vorige.emit()
        else:
            super().keyPressEvent(e)


class ClipPlayer(BeeldVlak):
    """Toont één telling. Begint altijd met het moment van tellen (kader, tellijn, pijl in de rijrichting)."""
    STIL = 0.6                             # seconden stilstaan op het moment van de telling
    SNEL = 3.0                             # zoveel keer zo snel als de opname
    TIK_MS = 33                            # tijd tussen twee getoonde beelden

    def __init__(self):
        super().__init__("Kies een telling in de lijst")
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(320, 170)
        self.cap = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._klok)
        # De beelden van het fragment (JPEG), voor het herhalen. Terugspringen in de video kost elke ronde tijd, op
        # een netwerk- of cloudmap zelfs zoveel dat het hele programma even stilstaat.
        self.clip: list = []
        self.clip_vol = False
        self.range = (0, 0)
        self.pos = 0
        self.box = None
        self.cross = 0
        self.fps = 25.0
        self.wacht = 0                     # zoveel tikken blijft het beeld nog stilstaan
        self.eerst = False                 # het beeld waarmee een telling begint; daarna de lus vanaf het begin
        self.foto = False                  # alleen het moment van tellen, geen film
        self.lijnen: list = []             # (naam, p1, p2, kleur) van alle tellijnen
        self.lijn = None                   # de tellijn van deze telling, of None (kruispunt)
        self.richting = 0                  # +1 heen, -1 terug, 0 onbekend
        self.kop = ""                      # stroom, in gewone woorden
        self.status = ""                   # "", "goed" of "weg": vinkje of kruis in beeld
        self.buren: list = []              # (beeldnummer, kader, tekst) van andere tellingen vlak ervoor of erna

    def open(self, video: str):
        self.close_video()
        self.cap = cv2.VideoCapture(video)

    def close_video(self):
        self.timer.stop()
        if self.cap:
            self.cap.release()
            self.cap = None

    def zet_lijnen(self, lines):
        self.lijnen = [(l.name, tuple(l.p1), tuple(l.p2), stijl.LIJNKLEUREN[i % len(stijl.LIJNKLEUREN)])
                       for i, l in enumerate(lines)]

    def zet_foto(self, aan: bool):
        if aan != self.foto:
            self.foto = aan
            self._opnieuw()

    def show_event(self, ev, fps: float, buren=()):
        """`buren`: andere tellingen rond hetzelfde moment (telling, tekst). Hun kaders komen blauw in beeld, zodat
        te zien is of dit voertuig al een keer geteld is."""
        self.buren = [(b.frame, [int(v) for v in b.box], tekst) for b, tekst in buren if len(b.box) == 4]
        if not self.cap:
            return
        a = max(0, min(ev.frame_start, ev.frame) - int(0.3 * fps), ev.frame - int(2.5 * fps))
        b = min(max(ev.frame_end, ev.frame) + int(0.3 * fps), ev.frame + int(2.5 * fps))
        self.range, self.box, self.cross = (a, max(b, a + 2)), ev.box, max(0, ev.frame)
        self.fps = max(1.0, fps)
        self.zet_stroom(ev)
        self._opnieuw()

    def zet_stroom(self, ev):
        """Stroom, richting en status van de telling; ook na omdraaien of beoordelen aan te roepen."""
        self.lijn, self.richting = None, 0
        if ev.omkeerbaar:
            naam, weg = ev.stream[:-1].rsplit(" (", 1)
            self.lijn = next((l for l in self.lijnen if l[0] == naam), None)
            self.richting = 1 if weg == "heen" else -1
        self.kop = ev.stream
        self.status = "" if ev.status == "auto" else "weg" if ev.status == "verwijderd" else "goed"
        self.update()

    def _klok(self):
        if self.isVisible():               # een ander tabblad staat voor: niets afspelen
            self._tick()

    def _opnieuw(self):
        if not self.cap or self.range == (0, 0):
            return
        self.clip, self.clip_vol = [], False
        self.eerst = True
        self._seek(self.cross)
        self.wacht = 0
        self._tick()
        if self.foto:
            self.timer.stop()
        else:
            self.timer.start(self.TIK_MS)

    def resizeEvent(self, e):
        """Bij een andere maat het stilstaande beeld opnieuw uitsnijden; het hoort het vak precies te vullen."""
        super().resizeEvent(e)
        if self.cap and self.range != (0, 0) and (self.foto or self.timer.isActive()):
            self._opnieuw()                # de uitsnede hangt af van de maat van het vak

    def _seek(self, naar: int | None = None):
        self.pos = self.range[0] if naar is None else naar
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.pos)

    def _tick(self):
        if self.wacht:
            self.wacht -= 1
            return
        if self.clip_vol:
            self.pos = (self.pos + 1) % len(self.clip)
            jpg, op_de_lijn = self.clip[self.pos]
            if op_de_lijn:
                self.wacht = int(self.STIL * 1000 / self.TIK_MS)
            self.toon(to_pixmap(cv2.imdecode(jpg, cv2.IMREAD_COLOR)))
            return
        if self.eerst and self.pos > self.cross:
            self.eerst = False
            self._seek()
        if self.pos >= self.range[1]:
            if self.clip:
                self.clip_vol, self.pos = True, -1
                return
            self._seek()
        # Versneld: tussen twee getoonde beelden worden er een paar overgeslagen, maar nooit het moment van tellen.
        stap = max(1, round(self.SNEL * self.fps * self.TIK_MS / 1000))
        while stap > 1 and self.pos != self.cross and self.pos + 1 < self.range[1] and not self.eerst:
            if not self.cap.grab():
                break
            self.pos += 1
            stap -= 1
        ok, frame = self.cap.read()
        if not ok:
            if self.clip:
                self.clip_vol, self.pos = True, -1
            else:
                self.timer.stop()          # de video is niet te lezen: niet blijven proberen
                self.kop = ""
                self.setPixmap(QPixmap())
                self.setText("De video is niet te lezen")
            return
        op_de_lijn = self.pos == self.cross
        self.pos += 1
        self._teken(frame, op_de_lijn)
        if op_de_lijn:
            self.wacht = int(self.STIL * 1000 / self.TIK_MS)
        beeld = np.ascontiguousarray(self._uitsnede(frame))
        if not self.eerst and len(self.clip) < 400:
            ok, jpg = cv2.imencode(".jpg", beeld, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if ok:
                self.clip.append((jpg, op_de_lijn))
        self.toon(to_pixmap(beeld))

    def _teken(self, frame, op_de_lijn: bool):
        """Tellijnen altijd; kader en pijl in de rijrichting op het moment van tellen."""
        h, w = frame.shape[:2]
        dik = max(2, w // 500)
        for l in self.lijnen:
            _, a, b, kleur = l
            p1, p2 = (int(a[0]), int(a[1])), (int(b[0]), int(b[1]))
            eigen = self.lijn is None or l is self.lijn
            cv2.line(frame, p1, p2, (0, 0, 0), dik + 2, cv2.LINE_AA)
            cv2.line(frame, p1, p2, _bgr(kleur) if eigen else (190, 190, 190), dik, cv2.LINE_AA)
        # Andere tellingen: in de film op hun eigen moment, op het stilstaande beeld allemaal tegelijk.
        for beeld, (bx1, by1, bx2, by2), tekst in self.buren:
            if op_de_lijn or abs(self.pos - 1 - beeld) <= max(2, int(0.25 * self.fps)):
                cv2.rectangle(frame, (bx1, by1), (bx2, by2), (255, 160, 40), dik, cv2.LINE_AA)
                schaal = max(0.5, w / 1600)
                (tw, th), _ = cv2.getTextSize(tekst, cv2.FONT_HERSHEY_SIMPLEX, schaal, 1)
                cv2.rectangle(frame, (bx1, by2 + 2), (bx1 + tw + 8, by2 + th + 12), (255, 160, 40), -1)
                cv2.putText(frame, tekst, (bx1 + 4, by2 + th + 6), cv2.FONT_HERSHEY_SIMPLEX, schaal, (0, 0, 0), 1, cv2.LINE_AA)
        if not (self.box and op_de_lijn):
            return
        x1, y1, x2, y2 = (int(v) for v in self.box)
        m = max(4, (x2 - x1) // 20)          # iets ruimer, zodat het kader het voertuig niet afdekt
        cv2.rectangle(frame, (x1 - m, y1 - m), (x2 + m, y2 + m), (0, 214, 255), dik + 1, cv2.LINE_AA)
        if self.lijn is not None and self.richting:
            _, a, b, _ = self.lijn
            d = np.array([b[0] - a[0], b[1] - a[1]], float)
            n = np.array([-d[1], d[0]]) / max(1.0, float(np.hypot(*d))) * self.richting
            lang = max(60.0, 0.9 * max(x2 - x1, y2 - y1))
            mid = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
            van, naar = mid - n * lang * 0.5, mid + n * lang * 0.5
            for kleur, extra in (((0, 0, 0), 3), ((255, 255, 255), 0)):
                cv2.arrowedLine(frame, (int(van[0]), int(van[1])), (int(naar[0]), int(naar[1])), kleur,
                                dik + 1 + extra, cv2.LINE_AA, tipLength=0.28)

    def _uitsnede(self, frame):
        """Inzoomen op het gebied rond het voertuig, in de verhouding van dit vak."""
        if not self.box:
            return frame
        x1, y1, x2, y2 = (int(v) for v in self.box)
        h, w = frame.shape[:2]
        vorm = max(0.8, self.width() / max(1, self.height()))
        hoog = max(y2 - y1, (x2 - x1) / vorm) * 2.6 + 140
        ch = min(h, hoog, w / vorm)
        cw, ch = int(ch * vorm), int(ch)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        ax, ay = int(min(max(0, cx - cw // 2), w - cw)), int(min(max(0, cy - ch // 2), h - ch))
        return frame[ay:ay + ch, ax:ax + cw]

    def paintEvent(self, e):
        super().paintEvent(e)
        pm = self.pixmap()
        if pm is None or pm.isNull() or not self.kop:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        f = QFont(self.font())
        f.setPixelSize(15)
        f.setWeight(QFont.DemiBold)
        p.setFont(f)
        fm = QFontMetrics(f)
        m = pm.deviceIndependentSize()
        links, boven = (self.width() - m.width()) / 2 + 12, (self.height() - m.height()) / 2 + 12
        kleur = self.lijn[3] if self.lijn else "#ffffff"
        tekst = self.kop
        vak = QRectF(links, boven, fm.horizontalAdvance(tekst) + 40, 32)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(0, 0, 0, 170))
        p.drawRoundedRect(vak, 9, 9)
        p.setBrush(QColor(kleur))
        p.drawEllipse(QRectF(vak.x() + 11, vak.center().y() - 5, 10, 10))
        p.setPen(QColor("#ffffff"))
        p.drawText(vak.adjusted(29, 0, -8, 0), Qt.AlignVCenter | Qt.AlignLeft, tekst)
        if self.status:
            goed = self.status == "goed"
            rond = QRectF((self.width() + m.width()) / 2 - 56, boven, 44, 44)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(stijl.GROEN if goed else stijl.ROOD))
            p.drawEllipse(rond)
            p.drawPixmap(rond.adjusted(9, 9, -9, -9).toRect(), stijl.tekening("vink" if goed else "min", "#ffffff", 26))


class Tegel(QWidget):
    """Eén telling in de galerij: de foto van het moment van tellen. Eén klik = klopt (groen), nog een klik of de
    rechtermuisknop = klopt niet (rood)."""
    gewijzigd = Signal()

    def __init__(self, telling, beeld: QPixmap):
        super().__init__()
        self.telling, self.beeld = telling, beeld
        self.oordeel = ""                  # "", "goed" of "fout"
        self.setCursor(Qt.PointingHandCursor)
        self.setMinimumSize(120, 100)
        self.setToolTip("Klik: klopt. Nog een keer klikken of rechtsklikken: klopt niet (andere soort, geen voertuig "
                        "of dubbel).")

    @property
    def fout(self) -> bool:
        return self.oordeel == "fout"

    def mousePressEvent(self, e):
        self.oordeel = "fout" if e.button() == Qt.RightButton or self.oordeel == "goed" else "goed"
        self.update()
        self.gewijzigd.emit()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        vak = QRectF(self.rect()).adjusted(3, 3, -3, -3)
        if not self.beeld.isNull():        # de rand ligt om de foto zelf, zonder zwarte balken ernaast
            s = min(vak.width() / self.beeld.width(), vak.height() / self.beeld.height())
            w, h = self.beeld.width() * s, self.beeld.height() * s
            vak = QRectF(vak.center().x() - w / 2, vak.center().y() - h / 2, w, h)
        pad = QPainterPath()
        pad.addRoundedRect(vak, 10, 10)
        p.fillPath(pad, QColor(stijl.BEELD))
        if not self.beeld.isNull():
            p.setClipPath(pad)
            p.drawPixmap(vak, self.beeld, QRectF(self.beeld.rect()))
            p.setClipping(False)
        if self.oordeel == "goed":
            p.setPen(QPen(QColor("#30a14e"), 4))
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(vak, 10, 10)
            rond = QRectF(vak.right() - 38, vak.top() + 8, 30, 30)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor("#30a14e"))
            p.drawEllipse(rond)
            p.drawPixmap(rond.adjusted(6, 6, -6, -6).toRect(), stijl.tekening("vink", "#ffffff", 18))
        if self.fout:
            p.fillPath(pad, QColor(196, 35, 28, 70))
            p.setPen(QPen(QColor(stijl.ROOD), 4))
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(vak, 10, 10)
            rond = QRectF(vak.right() - 38, vak.top() + 8, 30, 30)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(stijl.ROOD))
            p.drawEllipse(rond)
            p.setPen(QPen(QColor("#ffffff"), 3, Qt.SolidLine, Qt.RoundCap))
            k = rond.adjusted(9, 9, -9, -9)
            p.drawLine(k.topLeft(), k.bottomRight())
            p.drawLine(k.topRight(), k.bottomLeft())


class Galerij(QWidget):
    """Eerste ronde van het controleren: per voertuigsoort een scherm vol foto's. Alles wat klopt keur je in één
    keer goed; wat niet klopt klik je aan en komt daarna één voor één terug. Foto's in plaats van filmpjes: die
    staan er meteen, ook als de video op een netwerkmap staat."""
    pagina_klaar = Signal(list)            # de tellingen van deze pagina die kloppen
    afgerond = Signal()
    TEGEL = (190, 165)                     # kleinste maat van een tegel

    def __init__(self):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)
        kop = QHBoxLayout()
        tekst = QVBoxLayout()
        tekst.setSpacing(2)
        self.vraag = tekstlabel("", "kop")
        self.sub = tekstlabel("", "uitleg")
        tekst.addWidget(self.vraag)
        tekst.addWidget(self.sub)
        kop.addLayout(tekst, 1)
        # Standaard klik je elke foto aan: dat dwingt je om echt te kijken. Wie dat niet wil, zet het uit; dan
        # geldt alles wat je niet aanklikt als goed.
        self.verplicht = Schakelaar("Elke foto aanklikken")
        self.verplicht.setChecked(True)
        self.verplicht.setToolTip("Aan: je klikt elke foto aan als goed (één klik) of fout (twee keer klikken of "
                                  "rechtsklikken); pas dan kun je verder.\nUit: je klikt alleen de fouten aan, de rest "
                                  "geldt als goed. Sneller, maar je kijkt minder goed.")
        self.verplicht.toggled.connect(lambda _: self._tekst())
        kop.addWidget(self.verplicht, 0, Qt.AlignVCenter)
        self.stuk_knop = QPushButton("Eén voor één nakijken")
        self.stuk_knop.setToolTip("Sla de galerij over en bekijk elke telling apart, met het filmpje erbij.")
        self.stuk_knop.clicked.connect(self.afgerond.emit)
        kop.addWidget(self.stuk_knop, 0, Qt.AlignVCenter)
        self.ok_knop = QPushButton()
        self.ok_knop.setObjectName("primary")
        self.ok_knop.setToolTip("Sneltoets: spatie, Enter of pijl omlaag.")
        self.ok_knop.clicked.connect(self.volgende)
        kop.addWidget(self.ok_knop, 0, Qt.AlignVCenter)
        lay.addLayout(kop)
        self.vlak = QWidget()
        self.rooster = QGridLayout(self.vlak)
        self.rooster.setContentsMargins(0, 0, 0, 0)
        self.rooster.setSpacing(6)
        lay.addWidget(self.vlak, 1)
        self.groepen: list = []            # (soort, [tellingen]) die nog niet getoond zijn
        self.tegels: list[Tegel] = []
        self.map = None
        self.gedaan = self.totaal = 0
        self.kolommen = 0

    def zet(self, groepen: list, map_):
        """`groepen`: (soort, tellingen) in de volgorde waarin ze langskomen; `map_`: de map van de telling."""
        self.groepen = [(soort, list(ev)) for soort, ev in groepen if ev]
        self.map = map_
        self.gedaan, self.totaal = 0, sum(len(ev) for _, ev in self.groepen)
        self._toon()

    def per_pagina(self) -> int:
        b, h = max(self.vlak.width(), 400), max(self.vlak.height(), 300)
        return max(2, b // self.TEGEL[0]) * max(1, h // self.TEGEL[1])

    def _kolommen(self, n: int) -> int:
        """Het aantal kolommen waarbij `n` foto's zo groot mogelijk in beeld staan."""
        b, h = max(self.vlak.width(), 400), max(self.vlak.height(), 300)
        return max(range(1, max(2, b // self.TEGEL[0]) + 1), key=lambda k: min(b / k, h / -(-n // k)))

    def _toon(self):
        for t in self.tegels:
            t.setParent(None)
            t.deleteLater()
        self.tegels = []
        if not self.groepen:
            return
        soort, ev = self.groepen[0]
        self.layout().activate()           # de maat van het vlak moet kloppen voordat de foto's verdeeld worden
        ev = ev[:self.per_pagina()]
        kolommen = self.kolommen = self._kolommen(len(ev))
        for i, e in enumerate(ev):
            t = Tegel(e, QPixmap(str(self.map / e.snapshot)) if e.snapshot else QPixmap())
            t.gewijzigd.connect(self._tekst)
            self.rooster.addWidget(t, i // kolommen, i % kolommen)
            self.tegels.append(t)
        for k in range(max(kolommen, self.rooster.columnCount())):
            self.rooster.setColumnStretch(k, int(k < kolommen))    # kolommen van een vorig scherm nemen geen ruimte in
        self.vraag.setText(f"Is dit allemaal: {soort}?")
        self._tekst()

    def _tekst(self):
        fout = sum(t.fout for t in self.tegels)
        n = len(self.tegels)
        open_ = sum(not t.oordeel for t in self.tegels) if self.verplicht.isChecked() else 0
        wat = ("Eén klik = klopt, twee keer klikken = klopt niet." if self.verplicht.isChecked()
               else "Klik alleen aan wat niet klopt.")
        self.sub.setText(f"{wat} {self.gedaan} van {self.totaal} gehad.")
        self.ok_knop.setEnabled(not open_)
        self.ok_knop.setText(f"Nog {open_} aanklikken" if open_ else "Alles klopt, volgende" if not fout else
                             f"{n - fout} {'klopt' if n - fout == 1 else 'kloppen'}, {fout} straks apart")

    def volgende(self):
        """Keurt de niet aangeklikte tegels goed en toont de volgende pagina."""
        if not self.tegels or not self.ok_knop.isEnabled():
            return
        goed = [t.telling for t in self.tegels if not t.fout]
        soort, ev = self.groepen[0]
        rest = ev[len(self.tegels):]
        self.gedaan += len(self.tegels)
        self.groepen = ([(soort, rest)] if rest else []) + self.groepen[1:]
        self.pagina_klaar.emit(goed)
        if self.groepen:
            self._toon()
        else:
            for t in self.tegels:
                t.setParent(None)
                t.deleteLater()
            self.tegels = []
            self.afgerond.emit()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if not self.tegels or any(t.oordeel for t in self.tegels):
            return
        self.layout().activate()
        n = min(self.per_pagina(), len(self.groepen[0][1]))
        if n != len(self.tegels) or self._kolommen(n) != self.kolommen:
            self._toon()                   # een groter of kleiner venster: meer, minder of anders verdeelde tegels
