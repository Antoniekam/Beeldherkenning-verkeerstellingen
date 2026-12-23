"""Eigen bedieningselementen in de stijl van het programma (zie stijl.py). Hier zit alleen uiterlijk, geen logica."""
from __future__ import annotations

from PySide6.QtCore import Property, QEasingCurve, QPropertyAnimation, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QLabel, QListView, QPushButton, QSizePolicy, QStyle, QStyledItemDelegate, QTabBar,
)

from . import stijl

KLEUR_ROL = Qt.UserRole + 1


def _letter(basis: QFont, px: int, gewicht=QFont.Normal) -> QFont:
    f = QFont(basis)
    f.setPixelSize(px)
    f.setWeight(gewicht)
    return f


class Stappenbalk(QTabBar):
    """Tabbladen als één afgeronde balk waarin het gekozen blad een wit vlakje is."""
    HOOGTE, MARGE = 32, 14

    def __init__(self):
        super().__init__()
        self._vlak = QRectF()
        self._anim = QPropertyAnimation(self, b"vlak", self)
        self._anim.setDuration(180)
        self._anim.setEasingCurve(QEasingCurve.OutCubic)
        self.setDrawBase(False)
        self.setExpanding(False)
        self.setUsesScrollButtons(False)
        self.setCursor(Qt.PointingHandCursor)
        self.currentChanged.connect(self._schuif)

    def _get(self):
        return self._vlak

    def _set(self, r):
        self._vlak = r
        self.update()

    vlak = Property(QRectF, _get, _set)

    def _doel(self, i=None) -> QRectF:
        r = QRectF(self.tabRect(self.currentIndex() if i is None else i))
        return QRectF(r.x() + 3, self.MARGE + 3, r.width() - 6, self.HOOGTE - 6)

    def _schuif(self, i):
        self._anim.stop()
        if self._vlak.isEmpty() or not self.isVisible():
            self._set(self._doel(i))
            return
        self._anim.setStartValue(self._vlak)
        self._anim.setEndValue(self._doel(i))
        self._anim.start()

    def tabLayoutChange(self):
        super().tabLayoutChange()
        self._anim.stop()
        self._set(self._doel())

    def tabSizeHint(self, i):
        fm = QFontMetrics(_letter(self.font(), 13, QFont.DemiBold))
        return QSize(max(112, fm.horizontalAdvance(self.tabText(i)) + 40), self.HOOGTE + 2 * self.MARGE)

    def minimumTabSizeHint(self, i):
        return self.tabSizeHint(i)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        breed = self.tabRect(self.count() - 1).right() + 1 if self.count() else 0
        p.setBrush(QColor("#e4e4e9"))
        p.drawRoundedRect(QRectF(0, self.MARGE, breed, self.HOOGTE), 9, 9)
        p.setBrush(QColor(0, 0, 0, 22))
        p.drawRoundedRect(self._vlak.translated(0, 1), 7, 7)
        p.setBrush(QColor(stijl.KAART))
        p.drawRoundedRect(self._vlak, 7, 7)
        for i in range(self.count()):
            gekozen = i == self.currentIndex()
            p.setFont(_letter(self.font(), 13, QFont.DemiBold if gekozen else QFont.Medium))
            p.setPen(QColor(stijl.TEKST if self.isTabEnabled(i) else stijl.TEKST_UIT))
            p.drawText(self._doel(i), Qt.AlignCenter, self.tabText(i))
        if self.hasFocus():
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor(stijl.ACCENT), 1.5))
            p.drawRoundedRect(self._vlak, 7, 7)


class Schakelaar(QCheckBox):
    """Aan/uit-schakelaar met de tekst links en eventueel een kleine toelichting eronder."""
    BREED, HOOG = 38, 22

    def __init__(self, tekst: str, toelichting: str = ""):
        super().__init__(tekst)
        self.toelichting = toelichting
        self._stand = 0.0
        self.setCursor(Qt.PointingHandCursor)
        self._anim = QPropertyAnimation(self, b"stand", self)
        self._anim.setDuration(140)
        self.toggled.connect(self._zet)

    def _get(self):
        return self._stand

    def _set(self, v):
        self._stand = v
        self.update()

    stand = Property(float, _get, _set)

    def _zet(self, aan):
        self._anim.stop()
        if not self.isVisible():
            self._set(float(aan))
            return
        self._anim.setStartValue(self._stand)
        self._anim.setEndValue(float(aan))
        self._anim.start()

    def sizeHint(self):
        breed = QFontMetrics(_letter(self.font(), 13, QFont.Medium)).horizontalAdvance(self.text())
        if self.toelichting:
            breed = max(breed, QFontMetrics(_letter(self.font(), 12)).horizontalAdvance(self.toelichting))
        return QSize(breed + 14 + self.BREED, 40 if self.toelichting else 28)

    minimumSizeHint = sizeHint

    def hitButton(self, pos):
        return self.rect().contains(pos)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        tekst = QRectF(0, 0, self.width() - self.BREED - 8, self.height())
        p.setFont(_letter(self.font(), 13, QFont.Medium))
        p.setPen(QColor(stijl.TEKST if self.isEnabled() else stijl.TEKST_UIT))
        if self.toelichting:
            p.drawText(tekst.adjusted(0, 2, 0, -20), Qt.AlignLeft | Qt.AlignVCenter, self.text())
            p.setFont(_letter(self.font(), 12))
            p.setPen(QColor(stijl.TEKST_2 if self.isEnabled() else stijl.TEKST_UIT))
            p.drawText(tekst.adjusted(0, 20, 0, -2), Qt.AlignLeft | Qt.AlignVCenter, self.toelichting)
        else:
            p.drawText(tekst, Qt.AlignLeft | Qt.AlignVCenter, self.text())
        baan = QRectF(self.width() - self.BREED - 1, (self.height() - self.HOOG) / 2, self.BREED, self.HOOG)
        uit, aan = QColor("#c9c9cf"), QColor(stijl.ACCENT)
        s = self._stand
        p.setBrush(QColor(*(int(a + (b - a) * s) for a, b in zip(uit.getRgb()[:3], aan.getRgb()[:3]))))
        p.setPen(QPen(QColor(stijl.ACCENT_IN), 1.5) if self.hasFocus() else Qt.NoPen)
        p.drawRoundedRect(baan, self.HOOG / 2, self.HOOG / 2)
        d = self.HOOG - 4
        x = baan.x() + 2 + s * (self.BREED - self.HOOG)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(0, 0, 0, 30))
        p.drawEllipse(QRectF(x, baan.y() + 2.8, d, d))
        p.setBrush(QColor("white"))
        p.drawEllipse(QRectF(x, baan.y() + 2, d, d))


class ToetsKnop(QPushButton):
    """Knop met links de naam en rechts de sneltoets. Met 'gekozen' (of aangevinkt) wordt hij in accentkleur gevuld."""

    def __init__(self, tekst: str, toets: str, gevaar: bool = False, midden: bool = False):
        super().__init__(tekst)
        self.toets, self.gevaar, self.midden, self.gekozen = toets, gevaar, midden, False
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setCursor(Qt.PointingHandCursor)

    def zet_gekozen(self, aan: bool):
        if aan != self.gekozen:
            self.gekozen = aan
            self.update()

    def _toetsbreedte(self):
        return max(20, QFontMetrics(_letter(self.font(), 11, QFont.Medium)).horizontalAdvance(self.toets) + 12)

    def sizeHint(self):
        fm = QFontMetrics(_letter(self.font(), 13, QFont.DemiBold))
        return QSize(fm.horizontalAdvance(self.text()) + self._toetsbreedte() + 30, 32)

    def minimumSizeHint(self):
        return QSize(self._toetsbreedte() + 60, 32)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        vol = self.gekozen or self.isChecked()
        over, diep = self.underMouse() and self.isEnabled(), self.isDown()
        if vol:
            vlak, tekst = (stijl.ACCENT_IN if diep else stijl.ACCENT_OVER if over else stijl.ACCENT), "#ffffff"
        elif self.gevaar:
            vlak, tekst = ("#f3d3d1" if diep else "#f7dedc" if over else stijl.ROOD_ZACHT), stijl.ROOD
        else:
            vlak, tekst = (stijl.VLAK_IN if diep else stijl.VLAK_OVER if over else stijl.VLAK), stijl.TEKST
        r = QRectF(self.rect()).adjusted(0.75, 0.75, -0.75, -0.75)
        p.setPen(QPen(QColor(stijl.ACCENT_IN), 1.5) if self.hasFocus() else Qt.NoPen)
        p.setBrush(QColor(vlak))
        p.drawRoundedRect(r, 8, 8)
        b = self._toetsbreedte()
        kap = QRectF(self.width() - b - 7, (self.height() - 20) / 2, b, 20)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(255, 255, 255, 50 if vol else 215))
        p.drawRoundedRect(kap, 5, 5)
        p.setPen(QColor("#ffffff" if vol else stijl.TEKST_2))
        p.setFont(_letter(self.font(), 11, QFont.Medium))
        p.drawText(kap, Qt.AlignCenter, self.toets)
        f = _letter(self.font(), 13, QFont.DemiBold if vol else QFont.Medium)
        vak = QRectF(11, 0, self.width() - b - 21, self.height())
        if QFontMetrics(f).horizontalAdvance(self.text()) > vak.width():       # smal venster: iets kleinere letter
            f.setPixelSize(12)
        p.setFont(f)
        p.setPen(QColor(tekst))
        naam = QFontMetrics(f).elidedText(self.text(), Qt.ElideRight, int(vak.width()))
        p.drawText(vak, (Qt.AlignHCenter if self.midden else Qt.AlignLeft) | Qt.AlignVCenter, naam)


class BeeldVlak(QLabel):
    """Vlak met ronde hoeken voor videobeeld; toont tekst zolang er geen beeld is. Met `omlijst` staat het beeld op
    een donker vlak van vaste maat, zonder `omlijst` is alleen het beeld zelf te zien."""

    def __init__(self, tekst: str = "", omlijst: bool = True):
        super().__init__(tekst)
        self.omlijst = omlijst

    def toon(self, beeld: QPixmap):
        """Zet het beeld passend in het vlak, scherp op schermen met schaling."""
        d = self.devicePixelRatioF()
        pm = beeld.scaled(self.size() * d, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        pm.setDevicePixelRatio(d)
        self.setPixmap(pm)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        pm = self.pixmap()
        beeld = None
        if pm is not None and not pm.isNull():
            m = pm.deviceIndependentSize()
            boven = (self.height() - m.height()) / 2 if self.omlijst else 0
            beeld = QRectF((self.width() - m.width()) / 2, boven, m.width(), m.height())
        pad = QPainterPath()
        pad.addRoundedRect(QRectF(self.rect()) if self.omlijst or beeld is None else beeld, 12, 12)
        p.fillPath(pad, QColor(stijl.BEELD))
        if beeld is not None:
            p.setClipPath(pad)
            p.drawPixmap(beeld, pm, QRectF(pm.rect()))
        elif self.text():
            p.setPen(QColor("#b9b9bf"))
            p.setFont(_letter(self.font(), 14))
            p.drawText(self.rect().adjusted(24, 24, -24, -24), Qt.AlignCenter | Qt.TextWordWrap, self.text())


class VideoRegel(QStyledItemDelegate):
    """Regel in de videolijst: naam, met daaronder een gekleurd stipje en de status."""

    def sizeHint(self, option, index):
        return QSize(120, 56)

    def paint(self, p, option, index):
        naam, _, status = (index.data(Qt.DisplayRole) or "").partition("\n")
        aan = bool(option.state & QStyle.State_Enabled)
        r = QRectF(option.rect).adjusted(0, 1, 0, -3)
        p.save()
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        if option.state & QStyle.State_Selected:
            p.setBrush(QColor(stijl.KAART))
            p.drawRoundedRect(r, 9, 9)
        elif option.state & QStyle.State_MouseOver and aan:
            p.setBrush(QColor(255, 255, 255, 110))
            p.drawRoundedRect(r, 9, 9)
        f = _letter(option.font, 13, QFont.DemiBold)
        p.setFont(f)
        p.setPen(QColor(stijl.TEKST if aan else stijl.TEKST_2))
        breed = int(r.width() - 24)
        p.drawText(QRectF(r.x() + 12, r.y() + 7, breed, 18), Qt.AlignLeft | Qt.AlignVCenter,
                   QFontMetrics(f).elidedText(naam, Qt.ElideMiddle, breed))
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(index.data(KLEUR_ROL) or stijl.TEKST_2))
        p.drawEllipse(QRectF(r.x() + 12, r.y() + 33, 7, 7))
        f = _letter(option.font, 12)
        p.setFont(f)
        p.setPen(QColor(stijl.TEKST_2))
        p.drawText(QRectF(r.x() + 25, r.y() + 27, breed - 13, 18), Qt.AlignLeft | Qt.AlignVCenter,
                   QFontMetrics(f).elidedText(status, Qt.ElideRight, breed - 13))
        p.restore()


def keuzelijst() -> QComboBox:
    """Keuzelijst waarvan de uitklaplijst dezelfde opmaak krijgt als de rest."""
    c = QComboBox()
    c.setView(QListView())
    c.setItemDelegate(QStyledItemDelegate(c))
    return c


def tekstlabel(tekst: str, soort: str) -> QLabel:
    lb = QLabel(tekst)
    lb.setObjectName(soort)
    return lb
