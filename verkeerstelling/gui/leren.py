"""Tabblad 4. Leren: het labelvel van de trainingsbibliotheek en het beheer van de modelversies.

Een mens kijkt alleen waar het iets toevoegt: de twijfelgevallen van het model en een kleine steekproef van wat
het model zeker noemt. Labelen gaat per vel van dertig uitsnedes: kies rechts een klasse (knop of sneltoets) en
klik de uitsnedes aan die zo heten. Bij twijfelgevallen van trainingscamera's staat het voorstel van het model
erbij en kan de rest van het vel in één keer bevestigd worden. Bij de steekproef en bij blinde camera's staat er
bewust geen voorstel: die labels dienen om het model te controleren en mogen er dus niet door gestuurd zijn.
"""
from __future__ import annotations

import html
import os
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QCoreApplication, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QKeySequence, QPainter, QPen, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QFileDialog, QGridLayout, QHBoxLayout, QLabel, QListWidget, QPlainTextEdit, QProgressDialog, QPushButton,
    QScrollArea, QSplitter, QVBoxLayout, QWidget,
)

from .. import bibliotheek as B
from ..categories import DESCRIPTIONS, FINE, SHORTCUTS
from . import stijl
from .onderdelen import InfoKnop, ToetsKnop, UitklapKop, keuze, keuzelijst, melding, met_info, tekstlabel, vraag

RIJEN, KOLOMMEN = 5, 6
PER_VEL = RIJEN * KOLOMMEN
TEGEL = 150
SNELTOETS = dict(zip(FINE, SHORTCUTS)) | {B.ONBEPAALD: "X", B.GEEN: "Delete"}


def zonder_voorstel(item: dict) -> bool:
    """Geen voorstel tonen als het label het model moet controleren (blinde camera, controlestuk, steekproef)."""
    return item["rol"] in B.MEETROLLEN or item["reden"] == B.STEEKPROEF or not item["model_klasse"]


def duizend(n: int) -> str:
    """Getal met een punt per duizend, zoals in het Nederlands."""
    return f"{n:,}".replace(",", ".")


MAANDEN = "jan feb mrt apr mei jun jul aug sep okt nov dec".split()


def wanneer_kort(wanneer: str) -> str:
    """Tijdstip uit de lijsten als 'vandaag 14:02', 'gisteren 09:15' of '3 dec'."""
    try:
        t = datetime.strptime(wanneer[:16], "%Y-%m-%d %H:%M")
    except ValueError:
        return ""
    dagen = (datetime.now().date() - t.date()).days
    if dagen in (0, 1):
        return f"{'vandaag' if dagen == 0 else 'gisteren'} {t:%H:%M}"
    return f"{t.day} {MAANDEN[t.month - 1]}" + (f" {t.year}" if t.year != datetime.now().year else "")


def wie_en_waar(label: dict) -> str:
    """'jan op KANTOOR, vandaag 14:02': wie een label gaf, op welke pc en wanneer."""
    waar = f" op {label['pc']}" if label.get("pc") else ""
    return ", ".join(x for x in (f"{label.get('door', '')}{waar}".strip(), wanneer_kort(label.get("wanneer", ""))) if x)


class Tegel(QLabel):
    geklikt = Signal(int, bool)

    def __init__(self, nr: int):
        super().__init__()
        self.nr = nr
        self.setFixedSize(TEGEL + 16, TEGEL + 44)
        self.setCursor(Qt.PointingHandCursor)
        self.item, self.keuze, self.pix = None, "", None
        self.huidig, self.tekst, self.kleur, self.wie = "", "", stijl.TEKST_2, ""

    def toon(self, item, pad: Path | None, huidig: str = "", wie: str = ""):
        """huidig: het label dat er al is (bij nakijken); wie: door wie en op welke pc, voor wie het opzoekt."""
        self.item, self.keuze = item, ""
        self.huidig, self.wie = huidig, wie
        self.pix = None
        if item is not None and pad is not None and pad.exists():
            p = QPixmap(str(pad))
            if not p.isNull():
                d = self.devicePixelRatioF()
                self.pix = p.scaled(int(TEGEL * d), int(TEGEL * d), Qt.KeepAspectRatio, Qt.SmoothTransformation)
                self.pix.setDevicePixelRatio(d)
        self.teken()

    def teken(self):
        self.setToolTip(self.wie if self.item is not None else "")
        if self.item is None:
            self.tekst, self.kleur = "", stijl.TEKST_2
        elif self.keuze:
            self.tekst, self.kleur = self.keuze, stijl.ACCENT_IN
        elif self.huidig:
            self.tekst, self.kleur = self.huidig, stijl.TEKST
        elif zonder_voorstel(self.item):
            self.tekst, self.kleur = "Geen voorstel", stijl.TEKST_2
        else:
            z = self.item["model_zekerheid"]
            self.setToolTip(f"Voorstel van het model, {round(float(z) * 100)}% zeker" if z else "Voorstel van het model")
            self.tekst, self.kleur = f"{self.item['model_klasse']}?", stijl.TEKST_2
        self.setEnabled(self.item is not None)
        self.update()

    def paintEvent(self, _):
        """Witte kaart met de uitsnede boven en de klasse eronder; een gekozen kaart krijgt een blauwe rand met vinkje."""
        if self.item is None:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(QColor(stijl.ACCENT), 2.5) if self.keuze else QPen(QColor(stijl.RAND), 1))
        p.setBrush(QColor(stijl.ACCENT_ZACHT if self.keuze else stijl.KAART))
        p.drawRoundedRect(QRectF(self.rect()).adjusted(1.5, 1.5, -1.5, -1.5), 10, 10)
        if self.pix is not None:
            m = self.pix.deviceIndependentSize()
            p.drawPixmap(QPointF((self.width() - m.width()) / 2, 8 + (TEGEL - m.height()) / 2), self.pix)
        f = QFont(self.font())
        f.setPixelSize(12)
        f.setWeight(QFont.DemiBold if self.keuze else QFont.Normal)
        p.setFont(f)
        p.setPen(QColor(self.kleur))
        p.drawText(QRectF(6, TEGEL + 10, self.width() - 12, 30), Qt.AlignCenter | Qt.TextWordWrap, self.tekst)
        if self.keuze:
            p.setPen(QPen(QColor("white"), 1.5))
            p.setBrush(QColor(stijl.ACCENT))
            p.drawEllipse(QPointF(self.width() - 17, 17), 9, 9)
            p.drawPixmap(QPointF(self.width() - 23, 11), stijl.tekening("vink", "#ffffff", 12))

    def mousePressEvent(self, e):
        if self.item is not None:
            self.geklikt.emit(self.nr, e.button() == Qt.RightButton)


class VelRol(QScrollArea):
    """Schuifgebied dat doorgeeft hoe breed het is, zodat het vel zich aan het venster aanpast."""

    def __init__(self, bij_breedte):
        super().__init__()
        self.bij_breedte = bij_breedte

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.bij_breedte(self.viewport().width())


class LerenTab(QWidget):
    def __init__(self):
        super().__init__()
        self.bib: B.Bibliotheek | None = None
        self.kwast = ""
        self.overgeslagen: set = set()
        self._reserve_gestart: set = set()
        self._reserve_gevraagd: set = set()
        self.sneltoetsen: list = []          # delen toetsen met het controlescherm; het hoofdvenster zet ze aan en uit
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 4, 24, 20)
        lay.setSpacing(14)

        kop = QHBoxLayout()
        tekst = QVBoxLayout()
        tekst.setSpacing(2)
        self.titel = tekstlabel("Leren", "titel")
        self.stand = tekstlabel("", "uitleg")
        tekst.addWidget(self.titel)
        regel = QHBoxLayout()
        regel.setSpacing(4)
        self.stand_info = InfoKnop()
        regel.addWidget(self.stand)
        regel.addWidget(self.stand_info)
        regel.addStretch(1)
        tekst.addLayout(regel)
        kop.addLayout(tekst, 1)

        self.toon = keuzelijst()
        self.toon.setMaxVisibleItems(24)
        self.toon.addItem("Wachtrij", "wachtrij")
        self.toon.addItem("Wachtrij, alleen de steekproef", B.STEEKPROEF)
        self.toon.addItem("Verschillend gelabeld", "verschil")
        for c in B.KEUZES:
            self.toon.addItem(f"Nakijken: {c}", "label:" + c)
        self.toon.currentIndexChanged.connect(lambda _: self.nieuw_vel(True))
        self.toon.setMinimumWidth(240)
        kop.addWidget(self.toon, 0, Qt.AlignVCenter)
        lay.addLayout(kop)
        self.vel_info = tekstlabel("", "hint")

        split = QSplitter()
        split.setHandleWidth(20)
        split.setChildrenCollapsible(False)
        links = QWidget()
        links.setObjectName("doorzichtig")
        grid = self.grid = QGridLayout(links)
        grid.setSpacing(8)
        grid.setContentsMargins(0, 0, 6, 0)
        grid.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.tegels = []
        for i in range(PER_VEL):
            t = Tegel(i)
            t.geklikt.connect(self.klik)
            self.tegels.append(t)
        self.kolommen = 0
        self.leeg = tekstlabel("De wachtrij is leeg. Na elke verwerkte video komen hier nieuwe beelden bij.", "uitleg")
        self.leeg.setAlignment(Qt.AlignCenter)
        self.leeg.setWordWrap(True)
        self.leeg.hide()
        rol = self.rol = VelRol(self.herschik)                  # op een klein scherm past het vel niet in de hoogte
        rol.setWidget(links)
        rol.setWidgetResizable(True)
        rol.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        rol.setMinimumWidth(2 * (TEGEL + 24) + 20)
        split.addWidget(self.leeg)
        split.addWidget(rol)

        rechts = QWidget()
        rl = QVBoxLayout(rechts)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(8)
        rl.addLayout(met_info(
            tekstlabel("Kies een soort en klik de beelden aan", "vaknaam"), "Zo leert het programma",
            "Je kijkt alleen waar het iets toevoegt: naar beelden waarover het programma twijfelt, en een kleine steekproef "
            "ter controle.<br><br>Staat er een voorstel onder, dan kun je dat voor de rest in één keer goedkeuren. Bij de "
            "steekproef staat er bewust geen voorstel, zodat jouw oordeel eerlijk blijft.<br><br>Nog eens klikken wist een "
            "keuze. Enter bewaart het vel."))
        kg = QGridLayout()
        kg.setSpacing(6)
        self.knoppen = {}
        for i, c in enumerate(B.KEUZES):
            k = ToetsKnop(c[:1].upper() + c[1:], "Del" if SNELTOETS[c] == "Delete" else SNELTOETS[c])
            k.setCheckable(True)
            k.setToolTip(DESCRIPTIONS.get(c, "Uit dit beeld niet vast te stellen" if c == B.ONBEPAALD else "Geen voertuig, of een dubbele"))
            k.clicked.connect(lambda _, c=c: self.kies_kwast(c))
            kg.addWidget(k, i // 2, i % 2)
            self.knoppen[c] = k
            self.sneltoetsen.append(QShortcut(QKeySequence(SNELTOETS[c]), self, activated=lambda c=c: self.kies_kwast(c)))
        rl.addLayout(kg)
        self.rest = QPushButton("De rest klopt")
        self.rest.setToolTip("Alle beelden die je niet hebt aangeklikt krijgen hun voorstel. Zonder voorstel blijven ze open.")
        self.rest.clicked.connect(self.rest_klopt)
        op = QPushButton("Opslaan en verder")
        op.setObjectName("primary")
        op.setToolTip("Sneltoets: Enter")
        op.clicked.connect(self.opslaan)
        self.sneltoetsen.append(QShortcut(QKeySequence(Qt.Key_Return), self, activated=self.opslaan))
        knoprij = QHBoxLayout()
        knoprij.setSpacing(6)
        knoprij.addWidget(self.rest, 1)
        knoprij.addWidget(op, 1)
        rl.addSpacing(4)
        rl.addLayout(knoprij)
        rl.addWidget(self.vel_info)
        rl.addStretch(1)

        # Beheer: alleen nodig als je een nieuw model wilt trainen of kiezen.
        beheer = QWidget()
        buiten, rl = rl, QVBoxLayout(beheer)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(8)
        self.versies = QListWidget()
        self.versies.setMinimumHeight(110)
        self.versies.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.versies.currentRowChanged.connect(self.toon_kaart)
        rl.addWidget(self.versies, 1)
        self.kaart = QPlainTextEdit()
        self.kaart.setReadOnly(True)
        self.kaart.setMinimumHeight(110)
        rl.addWidget(self.kaart, 2)
        mr = QHBoxLayout()
        mr.setSpacing(6)
        for tekst, fn in (("Bijtrainen starten", self.bijtrainen), ("Neem in gebruik", self.neem_over),
                          ("Meegeleverd model", self.terug)):
            k = QPushButton(tekst)
            k.setObjectName("smal")
            k.clicked.connect(fn)
            mr.addWidget(k)
        rl.addLayout(mr)
        rl = buiten
        self.beheer_kop = UitklapKop("Model en bijtrainen", beheer)
        self.beheer_kop.toggled.connect(
            lambda aan: aan and QTimer.singleShot(30, lambda: schuif.ensureWidgetVisible(k, 0, 8)))
        rl.addWidget(self.beheer_kop)
        rl.addWidget(beheer)

        # Samen werken: waar de bibliotheek staat en welke pc wat deed.
        samen = QWidget()
        sl = QVBoxLayout(samen)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.setSpacing(8)
        self.map_tekst = tekstlabel("", "hint")
        self.map_tekst.setWordWrap(True)
        self.map_tekst.setTextInteractionFlags(Qt.TextSelectableByMouse)
        sl.addLayout(met_info(
            self.map_tekst, "Eén bibliotheek voor alle pc's",
            "Zet de bibliotheek in een map op de gedeelde schijf en kies op elke pc dezelfde map. Iedereen ziet dan "
            "dezelfde beelden, labels en modellen.<br><br>Elke pc bewaart zijn werk in een eigen bestand. Tegelijk werken "
            "kan dus altijd: niemand overschrijft een ander.<br><br>Geven twee mensen hetzelfde beeld een ander label, "
            "dan komt het bij <b>Verschillend gelabeld</b> te staan.<br><br>Elke pc houdt zelf een reservekopie bij van "
            "alle beelden en labels."))
        self.pc_lijst = QListWidget()
        self.pc_lijst.setSelectionMode(QListWidget.NoSelection)
        self.pc_lijst.setFocusPolicy(Qt.NoFocus)
        self.pc_lijst.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        sl.addWidget(self.pc_lijst)
        self.reserve_tekst = tekstlabel("", "hint")
        self.reserve_tekst.setWordWrap(True)
        sl.addWidget(self.reserve_tekst)
        b = QPushButton("Andere map kiezen…")
        stijl.knopicoon(b, "map")
        b.clicked.connect(self.kies_map)
        sl.addWidget(b)
        self.samen_kop = UitklapKop("Gedeelde map en pc's", samen)
        self.samen_kop.toggled.connect(
            lambda aan: aan and QTimer.singleShot(30, lambda: schuif.ensureWidgetVisible(b, 0, 8)))
        rl.addWidget(self.samen_kop)
        rl.addWidget(samen)
        rechts.setObjectName("doorzichtig")
        rl.setContentsMargins(0, 0, 10, 0)
        schuif = QScrollArea()                # laag scherm: de rechterkolom schuift mee
        schuif.setWidgetResizable(True)
        schuif.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        schuif.setMinimumWidth(440)
        schuif.setWidget(rechts)
        split.addWidget(schuif)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 1)
        split.setStretchFactor(2, 0)
        split.setSizes([KOLOMMEN * (TEGEL + 24), KOLOMMEN * (TEGEL + 24), 440])
        lay.addWidget(split, 1)

    def herschik(self, breed: int):
        """Zoveel kolommen als er naast elkaar passen, zodat je nooit opzij hoeft te schuiven."""
        n = max(2, min(KOLOMMEN + 4, (breed - 6) // (TEGEL + 24)))
        if n != self.kolommen:
            self.kolommen = n
            for i, t in enumerate(self.tegels):
                self.grid.addWidget(t, i // n, i % n)

    # ------------------------------------------------------------------ bibliotheek
    def laad(self):
        """Opent de bibliotheek (opnieuw) en toont de stand; aanroepen als het tabblad zichtbaar wordt."""
        try:
            self.bib = B.Bibliotheek()
        except Exception as e:
            self.bib = None
            self.stand_info.zet("Bibliotheek niet te openen", str(e))
            self.stand.setText("De bibliotheek is niet te openen. Kies een map onder Model en bijtrainen.")
            return
        if not self.bib.items and self._bied_reserve_aan():
            return
        self.toon_stand()
        self.toon_versies()
        self.nieuw_vel(True)
        if str(self.bib.root) not in self._reserve_gestart:      # eens per keer dat het programma draait, op de achtergrond
            self._reserve_gestart.add(str(self.bib.root))
            threading.Thread(target=B.reservekopie_als_nodig, args=(self.bib.root,), daemon=True).start()

    def toon_stand(self):
        s = self.bib.stand()
        per = s["per_rol"]
        n = s["wachtrij_twijfel"] + s["wachtrij_steekproef"]
        tekst = f"{n} {'beeld wacht' if n == 1 else 'beelden wachten'} op jouw oordeel" if n else "Je bent helemaal bij"
        if s["verschil"]:
            tekst += f"  ·  {s['verschil']} verschillend gelabeld"
        self.stand.setText(tekst)
        self.toon_samen()
        self.stand_info.zet(
            "De trainingsbibliotheek",
            f"{duizend(s['uitsnedes'])} beelden van {s['cameras']} camera's. {s['blinde_cameras']} daarvan zijn blind: die meten hoe goed "
            f"het model is en worden nooit gebruikt om te trainen.<br><br>"
            f"<b>Labels</b><br>{duizend(sum(per[B.TRAINING].values()))} voor training, {duizend(sum(per[B.BLIND].values()))} blind, "
            f"{duizend(sum(per[B.CONTROLE].values()))} ter controle.<br><br>"
            f"<b>Wachtrij</b><br>{s['wachtrij_twijfel']} keer twijfel, {s['wachtrij_steekproef']} keer steekproef.<br><br>"
            f"<b>Map</b><br>{html.escape(str(self.bib.root))}")

    def toon_samen(self):
        """De map, per pc wat hij deed, en de reservekopie op deze pc."""
        self.map_tekst.setText(str(self.bib.root))
        self.pc_lijst.clear()
        for r in self.bib.overzicht():
            delen = [", ".join(r["wie"]),
                     f"{duizend(r['labels'])} {'label' if r['labels'] == 1 else 'labels'}" if r["labels"] else "",
                     f"{duizend(r['uitsnedes'])} {'beeld' if r['uitsnedes'] == 1 else 'beelden'} erbij" if r["uitsnedes"] else "",
                     wanneer_kort(r["laatst"]) if r["laatst"] else "nog niets gedaan"]
            self.pc_lijst.addItem(r["pc"] + (" (deze pc)" if r["deze"] else "") + "\n" + "  ·  ".join(d for d in delen if d))
        oud = sum(1 for i in self.bib.items if i not in self.bib.herkomst)
        if oud:
            self.pc_lijst.addItem(f"Van voor het delen\n{duizend(oud)} beelden")
        self.pc_lijst.setFixedHeight(min(self.pc_lijst.count(), 4) * 50 + 12)
        r = B.reserve_stand(self.bib.root)
        self.reserve_tekst.setText(
            f"Reservekopie op deze pc: {wanneer_kort(r['wanneer'])}, {duizend(r['uitsnedes'])} beelden" if r else
            "Reservekopie op deze pc: wordt nu gemaakt" if self.bib.items else "")
        self.reserve_tekst.setToolTip(r["map"] if r else "")

    def _met_voortgang(self, kop: str, werk) -> bool:
        """Voert werk(voortgang) uit met een balk erbij. Geeft False als de gebruiker stopte of het mislukte."""
        d = QProgressDialog(kop, "Stoppen", 0, 100, self)
        d.setWindowTitle("Verkeerstelling")
        d.setWindowModality(Qt.WindowModal)
        d.setMinimumDuration(0)
        d.setValue(0)

        def voortgang(gedaan, totaal):
            d.setMaximum(max(totaal, 1))
            d.setValue(gedaan)
            QCoreApplication.processEvents()
            return not d.wasCanceled()

        try:
            werk(voortgang)
        except OSError as e:
            d.close()
            melding(self, "Dat lukte niet", html.escape(str(e)))
            return False
        gestopt = d.wasCanceled()
        d.close()
        return not gestopt

    def _bied_reserve_aan(self) -> bool:
        """De bibliotheek is leeg terwijl deze pc een reservekopie heeft: vraag één keer of die terug moet."""
        kopie = next((r for r in B.reservekopieen() if r.get("uitsnedes")), None)
        if kopie is None or str(self.bib.root) in self._reserve_gevraagd:
            return False
        self._reserve_gevraagd.add(str(self.bib.root))
        if not vraag(self, "De bibliotheek is leeg", f"In {html.escape(str(self.bib.root))} staat niets meer. Op deze pc staat een "
                     f"reservekopie van {wanneer_kort(kopie['wanneer'])} met {duizend(kopie['uitsnedes'])} beelden en "
                     f"{duizend(kopie.get('labels', 0))} labels.", "Reservekopie terugzetten", "Leeg laten"):
            return False
        doel = self.bib.root
        if self._met_voortgang("Reservekopie terugzetten…", lambda v: B.zet_reserve_terug(doel, kopie["bron"], v)):
            self.laad()
            return True
        return False

    def kies_map(self):
        d = QFileDialog.getExistingDirectory(self, "Map van de trainingsbibliotheek", str(B.standaard_map()))
        if d:
            self.gebruik_map(Path(d))

    def gebruik_map(self, doel: Path):
        """Stapt over op een andere map: een bestaande bibliotheek gebruiken, of de huidige naar een lege map kopiëren."""
        info = B.inhoud(doel)
        if info["anders"]:                                   # een map met andere dingen erin: de bibliotheek krijgt een eigen submap
            doel = doel / "Trainingsbibliotheek"
            info = B.inhoud(doel)
        huidig = self.bib
        if huidig is not None and doel.resolve() == huidig.root.resolve():
            return
        if info["uitsnedes"]:
            pcs = [p for p in info["pcs"] if p != B.pc_naam()]
            wie = f", ook in gebruik op {' en '.join(pcs)}" if pcs else ""
            if not vraag(self, "Deze bibliotheek gebruiken?", f"{duizend(info['uitsnedes'])} beelden{html.escape(wie)}.<br><br>Wat je hier "
                         f"labelt komt op naam van deze pc ({html.escape(B.pc_naam())}).", "Gebruiken"):
                return
        elif huidig is not None and huidig.items:
            k = keuze(self, "Deze map is nog leeg", f"Je huidige bibliotheek ({duizend(len(huidig.items))} beelden) hierheen kopiëren? "
                      "Kies daarna op de andere pc's dezelfde map.", ["Kopiëren", "Leeg beginnen"])
            if k is None:
                return
            if k == 0:
                if not self._met_voortgang("Bibliotheek kopiëren…", lambda v: B.kopieer_bibliotheek(huidig.root, doel, v)):
                    return
                melding(self, "De bibliotheek staat nu in de nieuwe map",
                        f"De oude map blijft staan als extra kopie:<br>{html.escape(str(huidig.root))}")
        B.kies_map(doel)
        self.laad()

    def controleer_model(self) -> None:
        """Is er op een andere pc een ander model gekozen? Vraag dan of deze pc het ook gaat gebruiken."""
        try:
            g = B.model_loopt_achter()
        except Exception:
            return
        if not g:
            return
        wie = " ".join(x for x in (f"door {g['door']}" if g.get("door") else "", f"op {g['pc']}" if g.get("pc") else "",
                                   wanneer_kort(g.get("wanneer", ""))) if x)
        naam = f"modelversie {g['versie']}" if g["versie"] else "het meegeleverde model"
        if not vraag(self, "Er is een ander model gekozen", f"Gekozen is {html.escape(naam)}{', ' + html.escape(wie) if wie else ''}. "
                     "Gebruik op alle pc's hetzelfde model, dan tellen ze hetzelfde.", "Nu overnemen", "Later"):
            return
        try:
            B.Bibliotheek().haal_model(g["versie"])
        except (OSError, FileNotFoundError):
            melding(self, "Het model is nog niet binnen", "De gedeelde schijf heeft het nog niet opgehaald. Probeer het straks opnieuw.")
            return
        if self.bib is not None:
            self.laad()

    # ------------------------------------------------------------------ labelvel
    def kies_kwast(self, c: str):
        if not self.isVisible():
            return
        self.kwast = c
        for naam, k in self.knoppen.items():
            k.setChecked(naam == c)

    def nieuw_vel(self, opnieuw: bool = False):
        if self.bib is None:
            return
        if opnieuw:
            self.overgeslagen = set()
        mode = self.toon.currentData()
        self.nakijken = mode.startswith("label:") or mode == "verschil"
        wie = {}
        if mode == "verschil":
            ids = [i for i in self.bib.verschil if i not in self.overgeslagen]
            items = [self.bib.items[i] for i in ids[:PER_VEL]]
            for i in ids[:PER_VEL]:
                een, twee = self.bib.verschil[i]
                wie[i] = (f"{een['klasse']} of {twee['klasse']}?",
                          f"{een['klasse']}: {wie_en_waar(een)}\n{twee['klasse']}: {wie_en_waar(twee)}")
            self.vel_info.setText(f"{len(ids)} {'beeld kreeg' if len(ids) == 1 else 'beelden kregen'} op twee pc's een ander label. "
                                  "Klik aan wat klopt." if ids else "Geen beelden met twee verschillende labels.")
        elif self.nakijken:
            klasse = mode[6:]
            ids = [i for i, lab in self.bib.labels.items() if lab["klasse"] == klasse and i in self.bib.items
                   and i not in self.overgeslagen]
            ids.sort(key=lambda i: self.bib.labels[i]["wanneer"], reverse=True)
            items = [self.bib.items[i] for i in ids[:PER_VEL]]
            wie = {i: (self.bib.klasse(i), wie_en_waar(self.bib.labels[i])) for i in ids[:PER_VEL]}
            self.vel_info.setText(f"{len(ids)} beelden met dit label. Klik er een aan om het te wijzigen.")
        else:
            soort = B.STEEKPROEF if mode == B.STEEKPROEF else ""
            alle = [it for it in self.bib.wachtrij(PER_VEL + len(self.overgeslagen), soort) if it["id"] not in self.overgeslagen]
            items = alle[:PER_VEL]
            self.vel_info.setText("")
        self.leeg.setVisible(not items and not self.nakijken)
        self.rol.setVisible(bool(items) or self.nakijken)
        self.rest.setEnabled(not self.nakijken and any(not zonder_voorstel(it) for it in items))
        for i, t in enumerate(self.tegels):
            it = items[i] if i < len(items) else None
            t.toon(it, self.bib.root / it["bestand"] if it else None, *wie.get(it["id"], ("", "")) if it else ("", ""))

    def klik(self, nr: int, wis: bool):
        t = self.tegels[nr]
        if wis:
            t.keuze = ""
        elif not self.kwast:
            self.vel_info.setText("Kies eerst hierboven een soort.")
            return
        else:
            t.keuze = "" if t.keuze == self.kwast else self.kwast
        t.teken()

    def rest_klopt(self):
        for t in self.tegels:
            if t.item is not None and not t.keuze and not zonder_voorstel(t.item):
                t.keuze = t.item["model_klasse"]
                t.teken()

    def opslaan(self):
        if self.bib is None or not self.isVisible():
            return
        n = 0
        for t in self.tegels:
            if t.item is None:
                continue
            if t.keuze:
                n += self.bib.zet_label(t.item["id"], t.keuze, opmerking="labelvel")
            self.overgeslagen.add(t.item["id"])           # niet aangeklikt: blijft open, maar niet opnieuw in deze ronde
        self.bib.bewaar()
        self.toon_stand()
        self.nieuw_vel()
        if n:
            self.vel_info.setText(f"{n} {'label' if n == 1 else 'labels'} opgeslagen. " + self.vel_info.text())

    # ------------------------------------------------------------------ modelversies
    def toon_versies(self):
        self.versies.clear()
        actief = self.bib.actief()
        self._versies = list(reversed(self.bib.versies()))
        for k in self._versies:
            b = k.get("meting", {}).get(B.BLIND)
            uit = f"blind {b['procent']:.1f}%".replace(".", ",") if b else "geen blinde meting"
            vlag = "   ·   in gebruik" if k["versie"] == actief else ""
            if k["versie"] == actief and B.model_op_deze_pc() != actief:
                vlag = "   ·   gekozen, nog niet op deze pc"
            self.versies.addItem(f"{k['versie']}\n{uit}  ·  advies: {k.get('advies', '-')}{vlag.replace('   ', '  ')}")
        if not actief:
            self.versies.addItem("Meegeleverd model   ·   in gebruik")
        self.versies.setCurrentRow(0)

    def _gekozen(self):
        r = self.versies.currentRow()
        return self._versies[r] if 0 <= r < len(self._versies) else None

    def toon_kaart(self, _=None):
        k = self._gekozen()
        self.kaart.setPlainText(B.kaart_tekst(k) if k else "Het model dat met de installatie is meegeleverd. "
                                "De meting ervan staat in docs/klassen.md en op de kaart van elke latere versie als 'vorige versie'.")

    def neem_over(self):
        k = self._gekozen()
        if not k:
            return
        if not (self.bib.root / "modellen" / k["versie"] / "clip_vision.onnx").exists():
            melding(self, "Deze versie is er niet meer", "Alleen de meting is bewaard, niet het model zelf.")
            return
        goed = k.get("advies") == "overnemen"
        if not vraag(self, f"Versie {k['versie']} gebruiken?", "Alle volgende tellingen gebruiken dan dit model, op alle pc's met deze bibliotheek. Terugzetten kan altijd."
                     if goed else "Het advies bij deze versie is: niet overnemen. Terugzetten kan altijd.", "Gebruiken"):
            return
        self.bib.neem_over(k["versie"], "; ".join(k.get("advies_redenen", [])[:1]) or "handmatig gekozen")
        self.toon_versies()
        melding(self, "Dit model is nu gekozen", "Het geldt vanaf de volgende telling. Andere pc's met deze bibliotheek "
                "krijgen bij het starten de vraag om het over te nemen.")

    def terug(self):
        if not vraag(self, "Terug naar het meegeleverde model?", "Je andere versies blijven bewaard. Dit geldt voor alle pc's "
                     "met deze bibliotheek.", "Terugzetten"):
            return
        self.bib.neem_over("", "teruggezet naar meegeleverd model")
        self.toon_versies()

    def bijtrainen(self):
        """Start het bijtrainen in een eigen venster. Dat draait buiten het programma, want het heeft de
        trainingssoftware (PyTorch) nodig die niet in de installatie zit; Bijtrainen.bat haalt die de eerste keer op."""
        bat = None
        for base in (getattr(sys, "_MEIPASS", None), Path(sys.executable).parent,
                     Path(__file__).resolve().parents[2] / "tools"):
            if base and (Path(base) / "leerkring" / "Bijtrainen.bat").exists():
                bat = Path(base) / "leerkring" / "Bijtrainen.bat"
                break
        if bat is None or os.name != "nt":
            melding(self, "Bijtrainen kan hier niet", "Bijtrainen.bat is niet gevonden. Zie docs/leerkringloop.md.")
            return
        per = self.bib.stand()["per_rol"]
        if not vraag(self, "Nu bijtrainen?", f"Het model leert van {sum(per[B.TRAINING].values())} labels en wordt daarna blind gemeten. "
                     "Met een videokaart duurt dat enkele minuten. De eerste keer wordt eerst ongeveer 5 GB opgehaald.<br><br>"
                     "Jij beslist daarna of de nieuwe versie in gebruik gaat.", "Bijtrainen"):
            return
        subprocess.Popen(["cmd", "/c", "start", "Bijtrainen", "cmd", "/k", str(bat), str(self.bib.root)])
