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
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QKeySequence, QPainter, QPen, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QFileDialog, QGridLayout, QHBoxLayout, QLabel, QListWidget, QPlainTextEdit, QPushButton, QScrollArea,
    QSplitter, QVBoxLayout, QWidget,
)

from .. import bibliotheek as B
from ..categories import DESCRIPTIONS, FINE, SHORTCUTS
from . import stijl
from .onderdelen import InfoKnop, ToetsKnop, UitklapKop, keuzelijst, melding, met_info, tekstlabel, vraag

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


class Tegel(QLabel):
    geklikt = Signal(int, bool)

    def __init__(self, nr: int):
        super().__init__()
        self.nr = nr
        self.setFixedSize(TEGEL + 16, TEGEL + 44)
        self.setCursor(Qt.PointingHandCursor)
        self.item, self.keuze, self.pix = None, "", None
        self.huidig, self.tekst, self.kleur = "", "", stijl.TEKST_2

    def toon(self, item, pad: Path | None, huidig: str = ""):
        self.item, self.keuze = item, ""
        self.huidig = huidig
        self.pix = None
        if item is not None and pad is not None and pad.exists():
            p = QPixmap(str(pad))
            if not p.isNull():
                d = self.devicePixelRatioF()
                self.pix = p.scaled(int(TEGEL * d), int(TEGEL * d), Qt.KeepAspectRatio, Qt.SmoothTransformation)
                self.pix.setDevicePixelRatio(d)
        self.teken()

    def teken(self):
        self.setToolTip("")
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
        self.versies.setMinimumHeight(80)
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
        b = QPushButton("Map van de bibliotheek kiezen…")
        stijl.knopicoon(b, "map")
        b.clicked.connect(self.kies_map)
        rl.addWidget(b)
        rl = buiten
        self.beheer_kop = UitklapKop("Model en bijtrainen", beheer)
        self.beheer_kop.toggled.connect(
            lambda aan: aan and QTimer.singleShot(30, lambda: schuif.ensureWidgetVisible(b, 0, 8)))
        rl.addWidget(self.beheer_kop)
        rl.addWidget(beheer)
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
        self.toon_stand()
        self.toon_versies()
        self.nieuw_vel(True)

    def toon_stand(self):
        s = self.bib.stand()
        per = s["per_rol"]
        n = s["wachtrij_twijfel"] + s["wachtrij_steekproef"]
        self.stand.setText(f"{n} {'beeld wacht' if n == 1 else 'beelden wachten'} op jouw oordeel" if n else "Je bent helemaal bij")
        self.stand_info.zet(
            "De trainingsbibliotheek",
            f"{duizend(s['uitsnedes'])} beelden van {s['cameras']} camera's. {s['blinde_cameras']} daarvan zijn blind: die meten hoe goed "
            f"het model is en worden nooit gebruikt om te trainen.<br><br>"
            f"<b>Labels</b><br>{duizend(sum(per[B.TRAINING].values()))} voor training, {duizend(sum(per[B.BLIND].values()))} blind, "
            f"{duizend(sum(per[B.CONTROLE].values()))} ter controle.<br><br>"
            f"<b>Wachtrij</b><br>{s['wachtrij_twijfel']} keer twijfel, {s['wachtrij_steekproef']} keer steekproef.<br><br>"
            f"<b>Map</b><br>{html.escape(str(self.bib.root))}")

    def kies_map(self):
        d = QFileDialog.getExistingDirectory(self, "Map van de trainingsbibliotheek", str(B.standaard_map()))
        if d:
            B.kies_map(d)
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
        self.nakijken = mode.startswith("label:")
        if self.nakijken:
            klasse = mode[6:]
            ids = [i for i, lab in self.bib.labels.items() if lab["klasse"] == klasse and i in self.bib.items
                   and i not in self.overgeslagen]
            ids.sort(key=lambda i: self.bib.labels[i]["wanneer"], reverse=True)
            items = [self.bib.items[i] for i in ids[:PER_VEL]]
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
            t.toon(it, self.bib.root / it["bestand"] if it else None, self.bib.klasse(it["id"]) if it and self.nakijken else "")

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
            self.versies.addItem(f"{k['versie']}   ·   {uit}   ·   advies: {k.get('advies', '-')}{vlag}")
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
        if not vraag(self, f"Versie {k['versie']} gebruiken?", "Alle volgende tellingen gebruiken dan dit model. Terugzetten kan altijd."
                     if goed else "Het advies bij deze versie is: niet overnemen. Terugzetten kan altijd.", "Gebruiken"):
            return
        self.bib.neem_over(k["versie"], "; ".join(k.get("advies_redenen", [])[:1]) or "handmatig gekozen")
        self.toon_versies()
        melding(self, "Bijna klaar", "Start het programma opnieuw om het nieuwe model te laden.")

    def terug(self):
        if not vraag(self, "Terug naar het meegeleverde model?", "Je andere versies blijven bewaard.", "Terugzetten"):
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
