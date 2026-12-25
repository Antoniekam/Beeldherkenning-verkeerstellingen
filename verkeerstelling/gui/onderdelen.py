"""Eigen bedieningselementen in de stijl van het programma (zie stijl.py). Hier zit alleen uiterlijk, geen logica."""
from __future__ import annotations

import html

from PySide6.QtCore import Property, QEasingCurve, QPoint, QPointF, QPropertyAnimation, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractButton, QCheckBox, QComboBox, QFrame, QHBoxLayout, QLabel, QListView, QMessageBox, QPushButton, QSizePolicy, QStyle,
    QStyledItemDelegate, QTabBar, QVBoxLayout, QWidget,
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

    def __init__(self, tekst: str, toets: str, gevaar: bool = False, midden: bool = False, groot: bool = False):
        super().__init__(tekst)
        self.toets, self.gevaar, self.midden, self.gekozen = toets, gevaar, midden, False
        self.hoog, self.letter = (50, 15) if groot else (32, 13)       # grote tegel voor de soorten die het meest voorkomen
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
        return QSize(fm.horizontalAdvance(self.text()) + self._toetsbreedte() + 30, self.hoog)

    def minimumSizeHint(self):
        return QSize(self._toetsbreedte() + 60, self.hoog)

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
        f = _letter(self.font(), self.letter, QFont.DemiBold if vol else QFont.Medium)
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


class Kaartje(QFrame):
    """Zwevend kaartje met uitleg. Sluit zodra je ernaast klikt of op Escape drukt."""

    def __init__(self, ouder, titel: str, tekst: str):
        super().__init__(ouder, Qt.Popup | Qt.FramelessWindowHint | Qt.NoDropShadowWindowHint)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_DeleteOnClose)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(26, 22, 26, 26)
        lay.setSpacing(6)
        if titel:
            lay.addWidget(tekstlabel(titel, "kop"))
        t = tekstlabel(tekst, "kaarttekst")
        t.setTextFormat(Qt.RichText)
        t.setWordWrap(True)
        t.setFixedWidth(300)
        lay.addWidget(t)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(10, 8, -10, -12)
        p.setPen(Qt.NoPen)
        for i in range(8):                 # zachte schaduw
            p.setBrush(QColor(0, 0, 0, 5))
            p.drawRoundedRect(r.adjusted(-i, -i + 3, i, i + 3), 12 + i, 12 + i)
        p.setPen(QPen(QColor("#d9d9de"), 1))
        p.setBrush(QColor(stijl.KAART))
        p.drawRoundedRect(r, 12, 12)

    def toon_bij(self, knop):
        """Onder de knop, of erboven als daar geen ruimte is; altijd binnen het scherm."""
        self.adjustSize()
        scherm = knop.screen().availableGeometry()
        onder = knop.mapToGlobal(QPoint(knop.width() // 2, knop.height()))
        x = max(scherm.left(), min(onder.x() - self.width() // 2, scherm.right() - self.width()))
        y = onder.y() - 4
        if y + self.height() > scherm.bottom():
            y = knop.mapToGlobal(QPoint(0, 0)).y() - self.height() + 6
        self.move(x, max(scherm.top(), y))
        self.show()


class InfoKnop(QAbstractButton):
    """Kleine i: de uitleg staat erachter en is er alleen voor wie hem opzoekt."""

    def __init__(self, titel: str = "", tekst: str = ""):
        super().__init__()
        self.titel, self.tekst = titel, tekst
        self.setFixedSize(22, 22)
        self.setFocusPolicy(Qt.TabFocus)       # na een klik niet blauw blijven
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip("Meer uitleg")
        self.setAccessibleName(f"Uitleg: {titel}")
        self.clicked.connect(self._open)

    def zet(self, titel: str, tekst: str):
        self.titel, self.tekst = titel, tekst
        self.setAccessibleName(f"Uitleg: {titel}")

    def _open(self):
        Kaartje(self, self.titel, self.tekst).toon_bij(self)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        kleur = QColor(stijl.ACCENT if self.underMouse() or self.hasFocus() else "#8e8e95")
        p.setPen(QPen(kleur, 1.3))
        p.drawEllipse(QRectF(4, 4, 14, 14))
        p.setPen(QPen(kleur, 1.6, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(QPointF(11, 10.4), QPointF(11, 14))
        p.setBrush(kleur)
        p.setPen(Qt.NoPen)
        p.drawEllipse(QPointF(11, 7.9), 1, 1)

    def enterEvent(self, e):
        super().enterEvent(e)
        self.update()

    def leaveEvent(self, e):
        super().leaveEvent(e)
        self.update()


def met_info(widget: QWidget, titel: str, tekst: str) -> QHBoxLayout:
    """Zet een info-knop achter een onderdeel."""
    rij = QHBoxLayout()
    rij.setContentsMargins(0, 0, 0, 0)
    rij.setSpacing(6)
    rij.addWidget(widget, 1)
    rij.addWidget(InfoKnop(titel, tekst), 0, Qt.AlignVCenter)
    return rij


def rij_met_info(widget: QWidget, titel: str, tekst: str) -> QWidget:
    """Hetzelfde voor in een formulier: als onderdeel, zodat het label netjes in het midden ervoor staat."""
    w = QWidget()
    w.setLayout(met_info(widget, titel, tekst))
    return w


class UitklapKop(QAbstractButton):
    """Regel met een pijltje die het onderdeel eronder open- en dichtklapt."""

    def __init__(self, tekst: str, inhoud: QWidget):
        super().__init__()
        self.setText(tekst)
        self.setCheckable(True)
        self.setFocusPolicy(Qt.TabFocus)
        self.setCursor(Qt.PointingHandCursor)
        self.inhoud = inhoud
        inhoud.hide()
        self.toggled.connect(self._klap)

    def _klap(self, open_):
        self.inhoud.setVisible(open_)
        self.update()

    def sizeHint(self):
        return QSize(QFontMetrics(_letter(self.font(), 13, QFont.DemiBold)).horizontalAdvance(self.text()) + 30, 32)

    minimumSizeHint = sizeHint

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        kleur = QColor(stijl.ACCENT if self.underMouse() or self.hasFocus() else stijl.TEKST)
        p.setPen(QPen(kleur, 1.6, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        y = self.height() / 2
        p.drawPolyline([QPointF(5, y - 2), QPointF(9, y + 2), QPointF(13, y - 2)] if self.isChecked()
                       else [QPointF(7, y - 4), QPointF(11, y), QPointF(7, y + 4)])
        p.setFont(_letter(self.font(), 13, QFont.DemiBold))
        p.drawText(QRectF(22, 0, self.width() - 22, self.height()), Qt.AlignLeft | Qt.AlignVCenter, self.text())

    def enterEvent(self, e):
        super().enterEvent(e)
        self.update()

    def leaveEvent(self, e):
        super().leaveEvent(e)
        self.update()


def _dialoog(ouder, kop: str, tekst: str) -> QMessageBox:
    d = QMessageBox(ouder)
    d.setWindowTitle("Verkeerstelling")
    d.setText(f"<b>{html.escape(kop)}</b>")
    d.setInformativeText(tekst)
    return d


def _naam(knop, naam: str):
    """Opmaaknaam zetten en meteen toepassen; de knop heeft zijn opmaak op dat moment al gekregen."""
    knop.setObjectName(naam)
    knop.style().unpolish(knop)
    knop.style().polish(knop)


def vraag(ouder, kop: str, tekst: str, ja: str, nee: str = "Annuleren", gevaar: bool = False) -> bool:
    """Korte vraag met knoppen die zeggen wat er gebeurt, in plaats van Ja en Nee. Escape is altijd `nee`. Met
    `gevaar` is `nee` de aangeraden knop: `ja` gooit iets weg of slaat een waarschuwing over."""
    d = _dialoog(ouder, kop, tekst)
    k = d.addButton(ja, QMessageBox.AcceptRole)
    n = d.addButton(nee, QMessageBox.RejectRole)
    _naam(n if gevaar else k, "primary")
    d.setDefaultButton(n if gevaar else k)
    d.setEscapeButton(n)
    d.exec()
    return d.clickedButton() is k


def keuze(ouder, kop: str, tekst: str, knoppen: list, nee: str = "Annuleren") -> int | None:
    """Vraag met meer dan één antwoord. Geeft het nummer van de gekozen knop (de eerste is de aangeraden), of None
    bij annuleren of Escape."""
    d = _dialoog(ouder, kop, tekst)
    ks = [d.addButton(t, QMessageBox.AcceptRole) for t in knoppen]
    n = d.addButton(nee, QMessageBox.RejectRole)
    _naam(ks[0], "primary")
    d.setDefaultButton(ks[0])
    d.setEscapeButton(n)
    d.exec()
    return ks.index(d.clickedButton()) if d.clickedButton() in ks else None


def melding(ouder, kop: str, tekst: str = "", knop: str = "", actie=None):
    """Korte melding, met eventueel één knop om er meteen iets mee te doen."""
    d = _dialoog(ouder, kop, tekst)
    k = d.addButton(knop, QMessageBox.ActionRole) if knop else None
    ok = d.addButton("Gereed" if knop else "OK", QMessageBox.AcceptRole)
    _naam(ok, "primary")
    d.setDefaultButton(ok)
    d.setEscapeButton(ok)
    d.exec()
    if k is not None and d.clickedButton() is k:
        actie()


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
