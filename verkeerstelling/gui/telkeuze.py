"""Venster 'Wat telt mee?': stroken, routes, voertuigsoorten en vlakken kiezen, met direct de nieuwe telling erbij."""
from __future__ import annotations

from collections import Counter as Tally

import cv2
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QGroupBox, QHBoxLayout, QLabel, QPushButton, QScrollArea,
                               QSpinBox, QVBoxLayout, QWidget)

from ..categories import CATEGORIES
from ..telkeuze import Stroken, Telkeuze, plek_op_lijn, raakt_lijn, stel_stroken_voor, toepassen

MAX_STROKEN = 8


def _pixmap(frame) -> QPixmap:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    return QPixmap.fromImage(QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy())


class KeuzeBeeld(QWidget):
    """Het camerabeeld met tellijnen, strookgrenzen (versleepbaar) en uitgesloten vlakken."""
    gewijzigd = Signal()
    vlakKlaar = Signal()
    GREEP = 14

    def __init__(self, frame, lijnen, keuze: Telkeuze):
        super().__init__()
        self.pix, self.lijnen, self.keuze = _pixmap(frame), lijnen, keuze
        self.tekent: list | None = None        # hoekpunten van het vlak dat nu getekend wordt
        self._muis = None
        self._greep = None                     # (lijnnaam, nummer van de grens)
        self.setMinimumSize(560, 320)
        self.setMouseTracking(True)

    def _maat(self):
        s = min(self.width() / self.pix.width(), self.height() / self.pix.height())
        return s, (self.width() - self.pix.width() * s) / 2, (self.height() - self.pix.height() * s) / 2

    def naar_beeld(self, pos):
        s, ox, oy = self._maat()
        return (round(min(max((pos.x() - ox) / s, 0), self.pix.width()), 1),
                round(min(max((pos.y() - oy) / s, 0), self.pix.height()), 1))

    def naar_scherm(self, p) -> QPointF:
        s, ox, oy = self._maat()
        return QPointF(ox + p[0] * s, oy + p[1] * s)

    @staticmethod
    def _punt(lijn, t):
        return (lijn.p1[0] + t * (lijn.p2[0] - lijn.p1[0]), lijn.p1[1] + t * (lijn.p2[1] - lijn.p1[1]))

    def _zoek_greep(self, pos):
        best = None
        for l in self.lijnen:
            for i, t in enumerate(self.keuze.stroken.get(l.name, Stroken()).grenzen):
                d = self.naar_scherm(self._punt(l, t)) - pos
                afstand = (d.x() ** 2 + d.y() ** 2) ** 0.5
                if afstand <= self.GREEP and (best is None or afstand < best[0]):
                    best = (afstand, (l.name, i))
        return best and best[1]

    def begin_vlak(self):
        self.tekent = []
        self.setCursor(Qt.CrossCursor)
        self.update()

    def rond_vlak_af(self):
        if self.tekent is not None and len(self.tekent) >= 3:
            self.keuze.vlakken.append(self.tekent)
        self.tekent = None
        self.unsetCursor()
        self.vlakKlaar.emit()
        self.gewijzigd.emit()
        self.update()

    def mousePressEvent(self, e):
        if self.tekent is not None:
            if e.button() == Qt.RightButton:
                self.rond_vlak_af()
                return
            eerste = self.naar_scherm(self.tekent[0]) - e.position() if self.tekent else None
            if eerste is not None and len(self.tekent) >= 3 and (eerste.x() ** 2 + eerste.y() ** 2) ** 0.5 <= self.GREEP:
                self.rond_vlak_af()
            else:
                self.tekent.append(self.naar_beeld(e.position()))
                self.update()
        elif e.button() == Qt.LeftButton:
            self._greep = self._zoek_greep(e.position())

    def mouseMoveEvent(self, e):
        self._muis = e.position()
        if self.tekent is not None:
            self.update()
        elif self._greep:
            naam, i = self._greep
            lijn = next(l for l in self.lijnen if l.name == naam)
            g = self.keuze.stroken[naam].grenzen
            laag, hoog = (g[i - 1] if i else 0.0) + 0.01, (g[i + 1] if i + 1 < len(g) else 1.0) - 0.01
            g[i] = round(min(max(plek_op_lijn(lijn, self.naar_beeld(e.position())), laag), hoog), 3)
            self.gewijzigd.emit()
            self.update()
        else:
            self.setCursor(Qt.SizeAllCursor if self._zoek_greep(e.position()) else Qt.ArrowCursor)

    def mouseReleaseEvent(self, _):
        self._greep = None

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        s, ox, oy = self._maat()
        p.drawPixmap(int(ox), int(oy), int(self.pix.width() * s), int(self.pix.height() * s), self.pix)
        rood = QColor("#d92d20")
        for v in self.keuze.vlakken:
            p.setPen(QPen(rood, 2))
            p.setBrush(QColor(217, 45, 32, 90))
            p.drawPolygon(QPolygonF([self.naar_scherm(q) for q in v]))
        p.setBrush(Qt.NoBrush)
        for l in self.lijnen:
            st = self.keuze.stroken.get(l.name, Stroken())
            randen = [0.0] + list(st.grenzen) + [1.0]
            for n, (a, b) in enumerate(zip(randen, randen[1:]), 1):
                A, B = self.naar_scherm(self._punt(l, a)), self.naar_scherm(self._punt(l, b))
                uit = n in st.uit
                p.setPen(QPen(rood if uit else QColor("#12b76a"), 4, Qt.DotLine if uit else Qt.SolidLine))
                p.drawLine(A, B)
                if st.grenzen:
                    self._tekst(p, (A + B) / 2 + QPointF(-4, -10), str(n))
            for t in st.grenzen:
                c = self.naar_scherm(self._punt(l, t))
                p.setPen(QPen(QColor("black"), 1))
                p.setBrush(QColor("white"))
                p.drawEllipse(c, 7, 7)
                p.setBrush(Qt.NoBrush)
            self._tekst(p, self.naar_scherm(l.p1) + QPointF(4, 20), l.name)
        if self.tekent is not None:
            p.setPen(QPen(rood, 2, Qt.DashLine))
            punten = [self.naar_scherm(q) for q in self.tekent] + ([self._muis] if self._muis else [])
            p.drawPolyline(QPolygonF(punten))
            p.setBrush(QColor("white"))
            for q in punten[:len(self.tekent)]:
                p.drawEllipse(q, 5, 5)

    @staticmethod
    def _tekst(p, waar, tekst):
        f = p.font()
        f.setBold(True)
        p.setFont(f)
        p.setPen(QColor("black"))
        p.drawText(waar + QPointF(1, 1), tekst)
        p.setPen(QColor("white"))
        p.drawText(waar, tekst)


class TelkeuzeVenster(QDialog):
    def __init__(self, project, frame, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Wat telt mee?")
        self.resize(1180, 720)
        self.project = project
        self.keuze = Telkeuze.from_dict(project.telkeuze.to_dict())     # pas bij Bewaren overgenomen
        lay = QVBoxLayout(self)
        self.uitkomst = QLabel("")
        f = self.uitkomst.font()
        f.setPointSizeF(f.pointSizeF() * 1.25)
        f.setBold(True)
        self.uitkomst.setFont(f)
        lay.addWidget(self.uitkomst)
        uitleg = QLabel("Het programma telt altijd alles. Hier kies je wat meetelt in de uitkomst. Wat buiten je keuze valt "
                        "blijft bewaard, dus je kunt dit altijd terugdraaien zonder opnieuw te verwerken.")
        uitleg.setWordWrap(True)
        lay.addWidget(uitleg)
        midden = QHBoxLayout()
        self.beeld = KeuzeBeeld(frame, project.lines, self.keuze)
        self.beeld.gewijzigd.connect(self.ververs)
        self.beeld.vlakKlaar.connect(self._vlak_klaar)
        midden.addWidget(self.beeld, 1)
        kolom = QWidget()
        self.kolom = QVBoxLayout(kolom)
        rol = QScrollArea()
        rol.setWidget(kolom)
        rol.setWidgetResizable(True)
        rol.setFixedWidth(370)
        midden.addWidget(rol)
        lay.addLayout(midden, 1)
        self.strook_vakjes: dict[str, QHBoxLayout] = {}
        self.strook_aantal: dict[str, QSpinBox] = {}
        self.route_vakjes: dict[str, QCheckBox] = {}
        self.klasse_vakjes: dict[str, QCheckBox] = {}
        self._bouw_stroken()
        self._bouw_routes()
        self._bouw_klassen()
        self._bouw_vlakken()
        self.kolom.addStretch(1)
        knoppen = QDialogButtonBox()
        knoppen.addButton("Bewaren", QDialogButtonBox.AcceptRole)
        knoppen.addButton("Annuleren", QDialogButtonBox.RejectRole)
        alles = knoppen.addButton("Alles weer meetellen", QDialogButtonBox.ResetRole)
        alles.clicked.connect(self.alles_mee)
        knoppen.accepted.connect(self.accept)
        knoppen.rejected.connect(self.reject)
        lay.addWidget(knoppen)
        self.ververs()

    # Stroken

    def _bouw_stroken(self):
        vak = QGroupBox("Stroken")
        v = QVBoxLayout(vak)
        for l in self.project.lines:
            rij = QHBoxLayout()
            rij.addWidget(QLabel(f"Tellijn {l.name}"))
            n = QSpinBox()
            n.setRange(1, MAX_STROKEN)
            n.setValue(self.keuze.stroken.get(l.name, Stroken()).aantal)
            n.setSuffix(" strook" if n.value() == 1 else " stroken")
            n.valueChanged.connect(lambda aantal, n=n: n.setSuffix(" strook" if aantal == 1 else " stroken"))
            n.valueChanged.connect(lambda aantal, l=l: self.zet_aantal(l, aantal))
            rij.addWidget(n, 1)
            knop = QPushButton("Zelf zoeken")
            knop.setToolTip("Zoekt de stroken uit de plek waar de voertuigen over de tellijn reden.")
            knop.setEnabled(bool(self._plekken(l)))
            knop.clicked.connect(lambda _=False, l=l: self.zoek_stroken(l))
            rij.addWidget(knop)
            v.addLayout(rij)
            vakjes = QHBoxLayout()
            v.addLayout(vakjes)
            self.strook_aantal[l.name], self.strook_vakjes[l.name] = n, vakjes
            self._vul_vakjes(l.name)
        hint = QLabel("Sleep de witte bolletjes op de tellijn naar de strepen op de weg.")
        hint.setWordWrap(True)
        v.addWidget(hint)
        self.kolom.addWidget(vak)

    def _plekken(self, lijn) -> list[float]:
        return [e.plek[lijn.name] for e in self.project.events if lijn.name in e.plek and e.status != "verwijderd"]

    def _vul_vakjes(self, naam):
        rij = self.strook_vakjes[naam]
        while rij.count():
            w = rij.takeAt(0).widget()
            if w:
                w.setParent(None)
        st = self.keuze.stroken.get(naam, Stroken())
        if not st.grenzen:
            return
        for n in range(1, st.aantal + 1):
            c = QCheckBox(str(n))
            c.setChecked(n not in st.uit)
            c.toggled.connect(lambda aan, n=n: self._strook(naam, n, aan))
            rij.addWidget(c)
        rij.addStretch(1)

    def _strook(self, naam, n, aan):
        uit = self.keuze.stroken[naam].uit
        if aan and n in uit:
            uit.remove(n)
        elif not aan and n not in uit:
            uit.append(n)
        self.ververs()

    def zet_aantal(self, lijn, aantal, grenzen=None):
        if grenzen is None:
            grenzen = stel_stroken_voor(self._plekken(lijn), aantal) or [round(i / aantal, 3) for i in range(1, aantal)]
        if grenzen:
            self.keuze.stroken[lijn.name] = Stroken(grenzen)
        else:
            self.keuze.stroken.pop(lijn.name, None)
        self._vul_vakjes(lijn.name)
        self.ververs()

    def zoek_stroken(self, lijn):
        grenzen = stel_stroken_voor(self._plekken(lijn))
        n = self.strook_aantal[lijn.name]
        n.blockSignals(True)
        n.setValue(len(grenzen) + 1)
        n.blockSignals(False)
        self.zet_aantal(lijn, len(grenzen) + 1, grenzen)

    # Routes en voertuigen

    def _bouw_keuzes(self, titel, namen, uit, vakjes, leeg):
        vak = QGroupBox(titel)
        v = QVBoxLayout(vak)
        for naam, n in namen:
            c = QCheckBox(f"{naam}  ({n})")
            c.setChecked(naam not in uit)
            c.toggled.connect(lambda aan, naam=naam: self._wissel(uit, naam, aan))
            v.addWidget(c)
            vakjes[naam] = c
        if not namen:
            t = QLabel(leeg)
            t.setWordWrap(True)
            v.addWidget(t)
        self.kolom.addWidget(vak)

    def _wissel(self, uit, naam, aan):
        if aan and naam in uit:
            uit.remove(naam)
        elif not aan and naam not in uit:
            uit.append(naam)
        self.ververs()

    def _bouw_routes(self):
        n = Tally(e.stream for e in self.project.events if e.status != "verwijderd")
        namen = [(k, n[k]) for k in sorted(set(n) | set(self.keuze.routes_uit))]
        self._bouw_keuzes("Routes", namen, self.keuze.routes_uit, self.route_vakjes, "De routes verschijnen hier na het verwerken.")

    def _bouw_klassen(self):
        n = Tally(e.category for e in self.project.events if e.status != "verwijderd")
        # Voor het verwerken staan alle soorten er, zodat je vooraf kunt kiezen.
        namen = [(c, n[c]) for c in CATEGORIES if n[c] or c in self.keuze.klassen_uit or not n]
        self._bouw_keuzes("Voertuigen", namen, self.keuze.klassen_uit, self.klasse_vakjes, "")

    # Vlakken

    def _bouw_vlakken(self):
        vak = QGroupBox("Stuk van het beeld niet tellen")
        v = QVBoxLayout(vak)
        self.vlak_knop = QPushButton("Vlak tekenen")
        self.vlak_knop.clicked.connect(self._teken_vlak)
        self.wis_knop = QPushButton("Laatste vlak wissen")
        self.wis_knop.clicked.connect(self._wis_vlak)
        v.addWidget(self.vlak_knop)
        v.addWidget(self.wis_knop)
        self.vlak_uitleg = QLabel("")
        self.vlak_uitleg.setWordWrap(True)
        v.addWidget(self.vlak_uitleg)
        self.kolom.addWidget(vak)

    def _teken_vlak(self):
        if self.beeld.tekent is not None:
            self.beeld.rond_vlak_af()
        else:
            self.vlak_knop.setText("Vlak afronden")
            self.beeld.begin_vlak()
            self.ververs()

    def _vlak_klaar(self):
        self.vlak_knop.setText("Vlak tekenen")

    def _wis_vlak(self):
        if self.keuze.vlakken:
            self.keuze.vlakken.pop()
            self.ververs()

    # Uitkomst

    def alles_mee(self):
        """Zet elke uitsluiting uit. De strookverdeling zelf blijft staan: die sluit niets uit."""
        self.keuze.vlakken.clear()
        for s in self.keuze.stroken.values():
            s.uit.clear()
        for c in [*self.route_vakjes.values(), *self.klasse_vakjes.values()]:
            c.setChecked(True)
        for naam in self.strook_vakjes:
            self._vul_vakjes(naam)
        self.ververs()

    def _tel(self, keuze) -> int:
        """Aantal getelde passages met deze keuze, zonder het project te veranderen."""
        oud, self.project.telkeuze = self.project.telkeuze, keuze
        try:
            toepassen(self.project)
            return sum(e.counted for e in self.project.events)
        finally:
            self.project.telkeuze = oud
            toepassen(self.project)

    def ververs(self):
        self.wis_knop.setEnabled(bool(self.keuze.vlakken))
        los = [i for i, v in enumerate(self.keuze.vlakken, 1) if not any(raakt_lijn(v, l) for l in self.project.lines)]
        if self.beeld.tekent is not None:
            tekst = "Klik de hoekpunten aan. Klik op het eerste punt om het vlak te sluiten."
        elif los:
            tekst = ("Let op: " + ("vlak " if len(los) == 1 else "vlakken ") + ", ".join(map(str, los)) +
                     " raakt geen tellijn. Daar wordt nu al niets geteld.")
        else:
            tekst = "Voertuigen die binnen het vlak over de tellijn rijden tellen niet mee."
        self.vlak_uitleg.setText(tekst)
        if self.project.events:
            alles, nu = self._tel(Telkeuze()), self._tel(self.keuze)
            self.uitkomst.setText(f"{nu} van {alles} voertuigen tellen mee")
        else:
            self.uitkomst.setText("Kies wat meetelt na het verwerken")
        self.beeld.update()

    def accept(self):
        if self.beeld.tekent is not None:
            self.beeld.rond_vlak_af()
        self.project.telkeuze = self.keuze
        toepassen(self.project)
        self.project.save()
        super().accept()
