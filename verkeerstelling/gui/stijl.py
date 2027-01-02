"""Uiterlijk van het programma op één plek: kleuren, lettertype, opmaak (QSS), iconen en het programma-icoon.

Uitgangspunten: rustige lichte achtergrond, witte kaarten, veel witruimte, één accentkleur en per scherm één
hoofdknop. Het lettertype is Inter (SIL Open Font License 1.1, zie middelen/Inter-LICENSE.txt). Alle iconen worden
hier getekend, zodat er geen beeldmateriaal van anderen in het programma zit.
"""
from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import QLibraryInfo, QPointF, QRectF, QSize, Qt, QTranslator
from PySide6.QtGui import (
    QColor, QFont, QFontDatabase, QIcon, QLinearGradient, QPainter, QPainterPath, QPalette, QPen, QPixmap,
)
from PySide6.QtWidgets import QApplication

MIDDELEN = Path(__file__).resolve().parent / "middelen"
LETTERS = ("Inter-Regular.ttf", "Inter-Medium.ttf", "Inter-SemiBold.ttf", "Inter-Bold.ttf", "InterDisplay-SemiBold.ttf")
PIJLTJES = ("pijltje.png", "pijltje@2x.png")

ACHTERGROND = "#f5f5f7"
ZIJBALK = "#ececf0"
KAART = "#ffffff"
RAND = "#e3e3e8"
VLAK = "#e9e9ed"              # vulling van gewone knoppen en de tabbalk
VLAK_OVER = "#dfdfe4"
VLAK_IN = "#d3d3d9"
TEKST = "#1d1d1f"
TEKST_2 = "#66666c"           # leesbaar op ACHTERGROND en KAART (contrast ruim 5)
TEKST_UIT = "#a9a9af"
ACCENT = "#0a68de"
ACCENT_OVER = "#0a5fca"
ACCENT_IN = "#0953b0"
ACCENT_ZACHT = "#e4effd"
GROEN = "#1c7c37"
ORANJE = "#a35a00"
ROOD = "#c4231c"
ROOD_ZACHT = "#fbe9e8"
GROEN_ZACHT = "#e6f5ea"         # rij van een telling die is nagekeken
BEELD = "#1c1c1e"             # achtergrond van videobeeld

# Lijnkleuren op het videobeeld: helder genoeg voor zwart-wit- en nachtbeelden.
LIJNKLEUREN = ["#ff453a", "#30d158", "#409cff", "#ff9f0a", "#bf5af2", "#5ac8d8", "#ff6fa5", "#d8c400"]

QSS = f"""
QMainWindow, QDialog, QMessageBox {{ background: {ACHTERGROND}; }}
QWidget {{ color: {TEKST}; font-size: 13px; }}
QToolTip {{ background: {KAART}; color: {TEKST}; border: 1px solid {RAND}; padding: 6px 8px; font-size: 12px; }}

QLabel#titel {{ font-family: "Inter Display", "Inter"; font-size: 22px; font-weight: 600; }}
QLabel#kop {{ font-size: 15px; font-weight: 600; }}
QLabel#hint {{ color: {TEKST_2}; font-size: 12px; }}
QLabel#uitleg {{ color: {TEKST_2}; }}
QLabel#kaarttekst {{ color: #3a3a3e; }}
QLabel#vaknaam {{ font-weight: 600; }}

QWidget#zijbalk {{ background: {ZIJBALK}; border-right: 1px solid {RAND}; }}
QFrame#kaart {{ background: {KAART}; border: 1px solid {RAND}; border-radius: 12px; }}
QGroupBox {{ background: {KAART}; border: 1px solid {RAND}; border-radius: 12px; margin-top: 28px; padding: 4px;
             font-weight: 600; }}
QGroupBox::title {{ subcontrol-origin: margin; subcontrol-position: top left; left: 4px; top: 5px; }}
QSplitter::handle {{ background: transparent; }}
QTabWidget::pane {{ border: 0; }}
QTabWidget::tab-bar {{ alignment: center; }}
QScrollArea, QScrollArea > QWidget > QWidget#doorzichtig {{ background: transparent; border: 0; }}

QPushButton {{ background: {VLAK}; border: 1px solid transparent; border-radius: 8px; padding: 6px 13px;
               min-height: 18px; font-weight: 500; }}
QPushButton:hover {{ background: {VLAK_OVER}; }}
QPushButton:pressed {{ background: {VLAK_IN}; }}
QPushButton:checked {{ background: {ACCENT_ZACHT}; color: {ACCENT_IN}; border-color: {ACCENT}; }}
QPushButton:disabled {{ color: {TEKST_UIT}; background: {VLAK}; }}
QPushButton:focus {{ border-color: {ACCENT}; }}
QPushButton#primary {{ background: {ACCENT}; color: white; font-weight: 600; padding: 8px 18px; border-radius: 9px; }}
QPushButton#primary:hover {{ background: {ACCENT_OVER}; }}
QPushButton#primary:pressed {{ background: {ACCENT_IN}; }}
QPushButton#primary:focus {{ border-color: {ACCENT_IN}; }}
QPushButton#primary:disabled {{ background: #dcdce1; color: #97979d; }}
QPushButton#danger {{ color: {ROOD}; }}
QPushButton#danger:hover {{ background: {ROOD_ZACHT}; }}
QPushButton#danger:disabled {{ color: {TEKST_UIT}; background: {VLAK}; }}
QPushButton#smal {{ padding: 6px 4px; }}
QWidget#zijbalk QPushButton:!pressed {{ background: #dfdfe5; }}
QWidget#zijbalk QPushButton:hover {{ background: #d5d5dc; }}
QWidget#zijbalk QPushButton:disabled {{ background: #e5e5ea; }}
QWidget#zijbalk QPushButton#primary {{ background: {ACCENT}; }}
QWidget#zijbalk QPushButton#primary:hover {{ background: {ACCENT_OVER}; }}
QWidget#zijbalk QPushButton#primary:pressed {{ background: {ACCENT_IN}; }}
QWidget#zijbalk QPushButton#projectknop {{ text-align: left; font-size: 15px; font-weight: 600; padding: 8px 12px; }}
QMessageBox QPushButton, QDialog QPushButton {{ min-width: 72px; }}
QMessageBox QLabel#qt_msgbox_label {{ font-size: 15px; min-width: 300px; }}
QMessageBox QLabel#qt_msgbox_informativelabel {{ color: {TEKST_2}; min-width: 300px; }}
QPushButton::menu-indicator {{ image: none; width: 0; }}
QListWidget QLineEdit {{ padding: 2px 6px; min-height: 20px; border-radius: 6px; }}

QComboBox, QDateTimeEdit, QLineEdit, QDoubleSpinBox, QSpinBox {{
    background: {KAART}; border: 1px solid #d4d4da; border-radius: 8px; padding: 5px 10px; min-height: 18px;
    selection-background-color: {ACCENT}; selection-color: white; }}
QComboBox:hover, QDateTimeEdit:hover {{ border-color: #bcbcc4; }}
QComboBox:focus, QDateTimeEdit:focus, QLineEdit:focus, QDoubleSpinBox:focus {{ border-color: {ACCENT}; }}
QComboBox:disabled, QDateTimeEdit:disabled {{ color: {TEKST_UIT}; }}
QComboBox::drop-down, QDateTimeEdit::drop-down {{ subcontrol-origin: padding; subcontrol-position: center right;
    width: 24px; border: 0; }}
QComboBox::down-arrow, QDateTimeEdit::down-arrow {{ image: url("@PIJLTJE@"); width: 10px; height: 10px; }}
QComboBox QAbstractItemView {{ background: {KAART}; border: 1px solid #d4d4da; padding: 4px; outline: 0; }}
QComboBox QAbstractItemView::item {{ min-height: 26px; padding: 0 8px; border-radius: 6px; }}
QComboBox QAbstractItemView::item:selected {{ background: {ACCENT}; color: white; }}
QMenu {{ background: {KAART}; border: 1px solid #d4d4da; padding: 5px; }}
QMenu::item {{ min-width: 90px; padding: 7px 18px 7px 12px; border-radius: 6px; }}
QMenu::item:selected {{ background: {ACCENT}; color: white; }}
QMenu::item:disabled {{ color: {TEKST_UIT}; }}

QCalendarWidget QWidget#qt_calendar_navigationbar {{ background: {KAART}; border-bottom: 1px solid {RAND}; }}
QCalendarWidget QToolButton {{ background: transparent; border: 0; border-radius: 6px; padding: 5px 8px; font-weight: 600; }}
QCalendarWidget QToolButton:hover {{ background: {VLAK}; }}
QCalendarWidget QToolButton::menu-indicator {{ image: none; }}
QCalendarWidget QAbstractItemView {{ selection-background-color: {ACCENT}; selection-color: white; outline: 0; }}

QListWidget, QPlainTextEdit {{ background: {KAART}; border: 1px solid {RAND}; border-radius: 10px; padding: 4px; outline: 0; }}
QListWidget::item {{ padding: 6px 8px; border-radius: 6px; }}
QListWidget::item:selected {{ background: {ACCENT_ZACHT}; color: {TEKST}; }}
QListWidget#kaal {{ background: transparent; border: 0; padding: 0; }}
QListWidget#kaal::item {{ padding: 6px 4px; }}
QPlainTextEdit {{ padding: 8px; font-size: 12px; }}

QTableWidget {{ background: {KAART}; border: 1px solid {RAND}; border-radius: 12px; outline: 0; padding: 4px;
                gridline-color: transparent; selection-background-color: {ACCENT_ZACHT}; selection-color: {TEKST}; }}
QTableWidget::item {{ border: 0; border-bottom: 1px solid #f0f0f3; padding: 0 6px; }}
QTableWidget::item:selected {{ background: {ACCENT_ZACHT}; }}
QHeaderView {{ background: transparent; border: 0; }}
QHeaderView::section {{ background: {KAART}; color: {TEKST_2}; border: 0; border-bottom: 1px solid {RAND};
                        padding: 8px 9px; font-size: 12px; font-weight: 500; }}

QProgressBar {{ background: #e1e1e6; border: 0; border-radius: 3px; min-height: 6px; max-height: 6px; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 3px; }}
QProgressBar#groen::chunk {{ background: {GROEN}; }}
QSlider {{ min-height: 24px; }}
QSlider::groove:horizontal {{ background: #dcdce1; height: 4px; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: white; border: 1px solid #c4c4cb; width: 16px; height: 16px; margin: -7px 0;
                              border-radius: 9px; }}
QSlider::handle:horizontal:focus {{ border-color: {ACCENT}; }}

QAbstractScrollArea::corner {{ background: transparent; border: 0; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle {{ background: #c6c6cc; border-radius: 3px; }}
QScrollBar::handle:vertical {{ min-height: 32px; }}
QScrollBar::handle:horizontal {{ min-width: 32px; }}
QScrollBar::handle:hover {{ background: #a3a3aa; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
"""


def pas_toe(app: QApplication):
    """Zet lettertype, kleuren en opmaak voor het hele programma, ook voor meldingen en keuzelijsten."""
    if app.property("stijl"):
        return
    app.setProperty("stijl", True)
    app.setStyle("Fusion")                 # op elke Windows-versie hetzelfde, los van het donkere thema
    try:
        app.styleHints().setColorScheme(Qt.ColorScheme.Light)
    except AttributeError:                 # Qt ouder dan 6.8
        pass
    for naam in LETTERS:
        QFontDatabase.addApplicationFont(str(MIDDELEN / naam))
    f = QFont("Inter")
    f.setPixelSize(13)
    f.setHintingPreference(QFont.PreferNoHinting)
    app.setFont(f)
    pal = QPalette()
    for rol, kleur in ((QPalette.Window, ACHTERGROND), (QPalette.Base, KAART), (QPalette.AlternateBase, ACHTERGROND),
                       (QPalette.Button, VLAK), (QPalette.WindowText, TEKST), (QPalette.Text, TEKST),
                       (QPalette.ButtonText, TEKST), (QPalette.ToolTipBase, KAART), (QPalette.ToolTipText, TEKST),
                       (QPalette.Highlight, ACCENT), (QPalette.HighlightedText, "#ffffff"), (QPalette.Link, ACCENT),
                       (QPalette.PlaceholderText, TEKST_2)):
        pal.setColor(rol, QColor(kleur))
    for rol in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        pal.setColor(QPalette.Disabled, rol, QColor(TEKST_UIT))
    app.setPalette(pal)
    app.setStyleSheet(QSS.replace("@PIJLTJE@", (MIDDELEN / PIJLTJES[0]).as_posix()))
    vertaling = QTranslator(app)           # Ja/Nee/Annuleren in plaats van Yes/No/Cancel
    if vertaling.load("qtbase_nl", QLibraryInfo.path(QLibraryInfo.TranslationsPath)):
        app.installTranslator(vertaling)
    app.setWindowIcon(QIcon(programma_icoon(256)))


def cijfers(font: QFont) -> QFont:
    """Zelfde lettertype met even brede cijfers, zodat getallen in kolommen recht onder elkaar staan."""
    f = QFont(font)
    try:
        f.setFeature(QFont.Tag("tnum"), 1)
    except (AttributeError, TypeError):    # Qt ouder dan 6.7
        pass
    return f


def titelbalk(venster):
    """Geeft de titelbalk van Windows 11 dezelfde kleur als het venster. Elders gebeurt er niets."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        for kenmerk, kleur in ((35, ACHTERGROND), (36, TEKST)):       # DWMWA_CAPTION_COLOR, DWMWA_TEXT_COLOR
            c = QColor(kleur)
            waarde = ctypes.c_int(c.red() | c.green() << 8 | c.blue() << 16)
            ctypes.windll.dwmapi.DwmSetWindowAttribute(ctypes.c_void_p(int(venster.winId())), kenmerk,
                                                       ctypes.byref(waarde), 4)
    except Exception:  # noqa: BLE001 - alleen versiering; Windows 10 kent deze kenmerken niet
        pass


# ---------------------------------------------------------------- Getekende iconen
def _pen(p: QPainter, kleur, dikte=1.6):
    p.setPen(QPen(QColor(kleur), dikte, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))


def _teken(p: QPainter, naam: str):
    """Lijntekening in een vak van 16 bij 16."""
    lijn = lambda *xy: p.drawPolyline([QPointF(xy[i], xy[i + 1]) for i in range(0, len(xy), 2)])
    if naam == "plus":
        lijn(8, 3, 8, 13), lijn(3, 8, 13, 8)
    elif naam == "min":
        lijn(3, 8, 13, 8)
    elif naam == "omlaag":
        lijn(4.2, 6.2, 8, 10, 11.8, 6.2)
    elif naam == "meer":
        p.setBrush(p.pen().color())
        for x in (3.2, 8, 12.8):
            p.drawEllipse(QPointF(x, 8), 0.9, 0.9)
    elif naam == "start":
        pad = QPainterPath(QPointF(5, 3.2))
        pad.lineTo(12.6, 8), pad.lineTo(5, 12.8), pad.closeSubpath()
        p.setBrush(p.pen().color())
        p.drawPath(pad)
    elif naam == "export":
        lijn(8, 10, 8, 2.5), lijn(5, 5.3, 8, 2.3, 11, 5.3), lijn(3, 8.5, 3, 13.5, 13, 13.5, 13, 8.5)
    elif naam == "map":
        lijn(2, 12.8, 2, 3.6, 6.2, 3.6, 7.8, 5.4, 14, 5.4, 14, 12.8, 2, 12.8)
    elif naam == "vink":
        lijn(3.2, 8.4, 6.6, 11.8, 12.8, 4.6)
    elif naam == "film":
        p.drawRoundedRect(QRectF(1.8, 3.4, 12.4, 9.2), 2, 2)
        pad = QPainterPath(QPointF(6.7, 5.9))
        pad.lineTo(10.1, 8), pad.lineTo(6.7, 10.1), pad.closeSubpath()
        p.setBrush(p.pen().color())
        p.drawPath(pad)
    else:
        raise ValueError(naam)


def tekening(naam: str, kleur: str = TEKST, maat: int = 16, schaal: float = 2.0) -> QPixmap:
    pm = QPixmap(int(maat * schaal), int(maat * schaal))
    pm.setDevicePixelRatio(schaal)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.scale(maat / 16, maat / 16)
    _pen(p, kleur, 1.6 if maat <= 24 else 1.0)
    _teken(p, naam)
    p.end()
    return pm


def knopicoon(knop, naam: str, kleur: str = TEKST):
    """Zet een icoon in een knop, met wat lucht tussen het icoon en de tekst."""
    ic = QIcon()
    for stand, k in ((QIcon.Normal, kleur), (QIcon.Disabled, TEKST_UIT)):
        pm = QPixmap(44, 32)
        pm.setDevicePixelRatio(2)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.drawPixmap(0, 0, tekening(naam, k))
        p.end()
        ic.addPixmap(pm, stand)
    knop.setIcon(ic)
    knop.setIconSize(QSize(22, 16))


def stip(kleur: str) -> QIcon:
    pm = QPixmap(32, 32)
    pm.setDevicePixelRatio(2)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(kleur))
    p.drawEllipse(QPointF(8, 8), 4.5, 4.5)
    p.end()
    ic = QIcon()
    for stand in (QIcon.Normal, QIcon.Selected):
        ic.addPixmap(pm, stand)
    return ic


def programma_icoon(maat: int) -> QPixmap:
    """Eigen icoon: een weg in perspectief met een tellijn erover."""
    pm = QPixmap(maat, maat)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.scale(maat / 100, maat / 100)
    g = QLinearGradient(0, 0, 0, 100)
    g.setColorAt(0, QColor("#3f8ff5"))
    g.setColorAt(1, QColor("#0a4fb4"))
    p.setPen(Qt.NoPen)
    p.setBrush(g)
    p.drawRoundedRect(QRectF(4, 4, 92, 92), 21, 21)
    weg = QPainterPath(QPointF(42, 20))
    weg.lineTo(58, 20), weg.lineTo(80, 82), weg.lineTo(20, 82), weg.closeSubpath()
    p.setBrush(QColor(255, 255, 255, 240))
    p.drawPath(weg)
    p.setPen(QPen(QColor("#0a5cc8"), 4, Qt.SolidLine, Qt.RoundCap))
    p.drawLine(QPointF(50, 27), QPointF(50, 34))
    p.drawLine(QPointF(50, 42), QPointF(50, 49))
    p.drawLine(QPointF(50, 70), QPointF(50, 77))
    p.setPen(QPen(QColor("#ff9f0a"), 7, Qt.SolidLine, Qt.RoundCap))
    p.drawLine(QPointF(18, 60), QPointF(82, 60))
    p.end()
    return pm


def ontbrekend() -> list[str]:
    """Opmaakbestanden die niet zijn meegeleverd (voor de zelftest van de installer)."""
    return [n for n in LETTERS + PIJLTJES if not (MIDDELEN / n).exists()]
