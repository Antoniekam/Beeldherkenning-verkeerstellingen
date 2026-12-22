"""Tabblad 4. Leren: het labelvel van de trainingsbibliotheek en het beheer van de modelversies.

Een mens kijkt alleen waar het iets toevoegt: de twijfelgevallen van het model en een kleine steekproef van wat
het model zeker noemt. Labelen gaat per vel van dertig uitsnedes: kies rechts een klasse (knop of sneltoets) en
klik de uitsnedes aan die zo heten. Bij twijfelgevallen van trainingscamera's staat het voorstel van het model
erbij en kan de rest van het vel in één keer bevestigd worden. Bij de steekproef en bij blinde camera's staat er
bewust geen voorstel: die labels dienen om het model te controleren en mogen er dus niet door gestuurd zijn.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont, QKeySequence, QPainter, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QGridLayout, QHBoxLayout, QLabel, QListWidget, QMessageBox, QPlainTextEdit, QPushButton,
    QScrollArea, QSplitter, QVBoxLayout, QWidget,
)

from .. import bibliotheek as B
from ..categories import DESCRIPTIONS, FINE, SHORTCUTS

RIJEN, KOLOMMEN = 5, 6
PER_VEL = RIJEN * KOLOMMEN
TEGEL = 178
SNELTOETS = dict(zip(FINE, SHORTCUTS)) | {B.ONBEPAALD: "X", B.GEEN: "Delete"}


def zonder_voorstel(item: dict) -> bool:
    """Geen voorstel tonen als het label het model moet controleren (blinde camera, controlestuk, steekproef)."""
    return item["rol"] in B.MEETROLLEN or item["reden"] == B.STEEKPROEF or not item["model_klasse"]


class Tegel(QLabel):
    geklikt = Signal(int, bool)

    def __init__(self, nr: int):
        super().__init__()
        self.nr = nr
        self.setFixedSize(TEGEL + 8, TEGEL + 44)
        self.setAlignment(Qt.AlignHCenter | Qt.AlignTop)
        self.setWordWrap(True)
        self.item, self.keuze, self.pix = None, "", None

    def toon(self, item, pad: Path | None, huidig: str = ""):
        self.item, self.keuze = item, ""
        self.huidig = huidig
        self.pix = None
        if item is not None and pad is not None and pad.exists():
            p = QPixmap(str(pad))
            if not p.isNull():
                self.pix = p.scaled(TEGEL, TEGEL, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.teken()

    def teken(self):
        if self.item is None:
            self.clear()
            self.setStyleSheet("")
            return
        if self.keuze:
            tekst, kleur = self.keuze, "#1a7f37"
        elif self.huidig:
            tekst, kleur = self.huidig, "#333"
        elif zonder_voorstel(self.item):
            tekst, kleur = "zonder voorstel", "#888"
        else:
            z = self.item["model_zekerheid"]
            pct = f" {round(float(z) * 100)}%" if z else ""
            tekst, kleur = f"voorstel: {self.item['model_klasse']}{pct}", "#555"
        rand = "3px solid #1a7f37" if self.keuze else "1px solid #ccc"
        self.setStyleSheet(f"border: {rand}; color: {kleur}; background: white; font-size: 9pt;")
        if self.pix is not None:
            vel = QPixmap(TEGEL + 4, TEGEL + 40)          # beeld boven, tekst eronder
            vel.fill(Qt.white)
            p = QPainter(vel)
            p.drawPixmap((TEGEL + 4 - self.pix.width()) // 2, 2 + (TEGEL - self.pix.height()) // 2, self.pix)
            p.setPen(QColor(kleur))
            f = QFont(self.font())
            f.setPointSizeF(8.5)
            f.setBold(bool(self.keuze))
            p.setFont(f)
            p.drawText(2, TEGEL + 4, TEGEL, 34, Qt.AlignHCenter | Qt.AlignTop | Qt.TextWordWrap, tekst)
            p.end()
            self.setPixmap(vel)
        else:
            self.setText(tekst)

    def mousePressEvent(self, e):
        if self.item is not None:
            self.geklikt.emit(self.nr, e.button() == Qt.RightButton)


class LerenTab(QWidget):
    def __init__(self):
        super().__init__()
        self.bib: B.Bibliotheek | None = None
        self.kwast = ""
        self.overgeslagen: set = set()
        self.sneltoetsen: list = []          # delen toetsen met het controlescherm; het hoofdvenster zet ze aan en uit
        lay = QVBoxLayout(self)

        kop = QHBoxLayout()
        self.stand = QLabel("")
        self.stand.setWordWrap(True)
        kop.addWidget(self.stand, 1)
        b = QPushButton("Map van de bibliotheek kiezen")
        b.clicked.connect(self.kies_map)
        kop.addWidget(b)
        lay.addLayout(kop)

        rij = QHBoxLayout()
        self.toon = QComboBox()
        self.toon.addItem("Wachtrij: twijfelgevallen en steekproef", "wachtrij")
        self.toon.addItem("Wachtrij: alleen de steekproef (controle van het model)", B.STEEKPROEF)
        for c in B.KEUZES:
            self.toon.addItem(f"Labels nakijken: {c}", "label:" + c)
        self.toon.currentIndexChanged.connect(lambda _: self.nieuw_vel(True))
        rij.addWidget(QLabel("Toon:"))
        rij.addWidget(self.toon, 1)
        self.vel_info = QLabel("")
        self.vel_info.setObjectName("hint")
        rij.addWidget(self.vel_info, 2)
        lay.addLayout(rij)

        split = QSplitter()
        links = QWidget()
        grid = QGridLayout(links)
        grid.setSpacing(4)
        self.tegels = []
        for i in range(PER_VEL):
            t = Tegel(i)
            t.geklikt.connect(self.klik)
            grid.addWidget(t, i // KOLOMMEN, i % KOLOMMEN)
            self.tegels.append(t)
        rol = QScrollArea()                   # op een klein scherm past het vel niet in de hoogte
        rol.setWidget(links)
        rol.setWidgetResizable(True)
        split.addWidget(rol)

        rechts = QWidget()
        rl = QVBoxLayout(rechts)
        rl.addWidget(QLabel("1. Kies een klasse, 2. klik de uitsnedes aan die zo heten (rechtsklik = wissen)"))
        kg = QGridLayout()
        self.knoppen = {}
        for i, c in enumerate(B.KEUZES):
            k = QPushButton(f"{SNELTOETS[c]}  {c}")
            k.setCheckable(True)
            k.setToolTip(DESCRIPTIONS.get(c, "Uit dit beeld niet vast te stellen" if c == B.ONBEPAALD else "Geen voertuig, of een dubbele"))
            k.clicked.connect(lambda _, c=c: self.kies_kwast(c))
            kg.addWidget(k, i // 2, i % 2)
            self.knoppen[c] = k
            self.sneltoetsen.append(QShortcut(QKeySequence(SNELTOETS[c]), self, activated=lambda c=c: self.kies_kwast(c)))
        rl.addLayout(kg)
        self.rest = QPushButton("Voorstel klopt voor de rest van het vel")
        self.rest.setToolTip("Geeft elke uitsnede die je niet hebt aangeklikt het voorstel van het model. Uitsnedes zonder voorstel blijven open.")
        self.rest.clicked.connect(self.rest_klopt)
        rl.addWidget(self.rest)
        op = QPushButton("Vel opslaan en volgende  (Enter)")
        op.setObjectName("primary")
        op.clicked.connect(self.opslaan)
        self.sneltoetsen.append(QShortcut(QKeySequence(Qt.Key_Return), self, activated=self.opslaan))
        rl.addWidget(op)

        rl.addSpacing(12)
        rl.addWidget(QLabel("Modelversies"))
        self.versies = QListWidget()
        self.versies.currentRowChanged.connect(self.toon_kaart)
        rl.addWidget(self.versies, 1)
        self.kaart = QPlainTextEdit()
        self.kaart.setReadOnly(True)
        rl.addWidget(self.kaart, 2)
        mr = QHBoxLayout()
        for tekst, fn in (("Bijtrainen starten", self.bijtrainen), ("Neem in gebruik", self.neem_over),
                          ("Terug naar meegeleverd model", self.terug)):
            k = QPushButton(tekst)
            k.clicked.connect(fn)
            mr.addWidget(k)
        rl.addLayout(mr)
        split.addWidget(rechts)
        split.setSizes([KOLOMMEN * (TEGEL + 14), 420])
        lay.addWidget(split, 1)

    # ------------------------------------------------------------------ bibliotheek
    def laad(self):
        """Opent de bibliotheek (opnieuw) en toont de stand; aanroepen als het tabblad zichtbaar wordt."""
        try:
            self.bib = B.Bibliotheek()
        except Exception as e:
            self.bib = None
            self.stand.setText(f"De trainingsbibliotheek is niet te openen ({e}). Kies een map.")
            return
        self.toon_stand()
        self.toon_versies()
        self.nieuw_vel(True)

    def toon_stand(self):
        s = self.bib.stand()
        per = s["per_rol"]
        self.stand.setText(
            f"Bibliotheek: {self.bib.root}\n"
            f"{s['uitsnedes']} uitsnedes van {s['cameras']} camera's ({s['blinde_cameras']} blind). "
            f"Labels: {sum(per[B.TRAINING].values())} training, {sum(per[B.BLIND].values())} blind, "
            f"{sum(per[B.CONTROLE].values())} controle. "
            f"Wachtrij: {s['wachtrij_twijfel']} twijfel, {s['wachtrij_steekproef']} steekproef.")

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
            self.vel_info.setText(f"{len(ids)} uitsnedes met dit label. Klik een uitsnede aan om het label te wijzigen.")
        else:
            soort = B.STEEKPROEF if mode == B.STEEKPROEF else ""
            alle = [it for it in self.bib.wachtrij(PER_VEL + len(self.overgeslagen), soort) if it["id"] not in self.overgeslagen]
            items = alle[:PER_VEL]
            self.vel_info.setText("" if items else "De wachtrij is leeg. Na elke verwerkte video komen hier nieuwe uitsnedes bij.")
        self.rest.setEnabled(not self.nakijken and any(not zonder_voorstel(it) for it in items))
        for i, t in enumerate(self.tegels):
            it = items[i] if i < len(items) else None
            t.toon(it, self.bib.root / it["bestand"] if it else None, self.bib.klasse(it["id"]) if it and self.nakijken else "")

    def klik(self, nr: int, wis: bool):
        t = self.tegels[nr]
        if wis:
            t.keuze = ""
        elif not self.kwast:
            self.vel_info.setText("Kies eerst rechts een klasse.")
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
            self.vel_info.setText(f"{n} labels opgeslagen. " + self.vel_info.text())

    # ------------------------------------------------------------------ modelversies
    def toon_versies(self):
        self.versies.clear()
        actief = self.bib.actief()
        self._versies = list(reversed(self.bib.versies()))
        for k in self._versies:
            b = k.get("meting", {}).get(B.BLIND)
            uit = f"blind {b['procent']:.1f}%".replace(".", ",") if b else "geen blinde meting"
            vlag = "  IN GEBRUIK" if k["versie"] == actief else ""
            self.versies.addItem(f"{k['versie']}  |  {uit}  |  advies: {k.get('advies', '-')}{vlag}")
        if not actief:
            self.versies.addItem("meegeleverd model (van de installatie)  IN GEBRUIK")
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
            QMessageBox.information(self, "Modelversie", "Van deze versie zijn geen modelbestanden bewaard.")
            return
        waarschuwing = "" if k.get("advies") == "overnemen" else "\n\nLet op: het advies bij deze versie is NIET overnemen."
        if QMessageBox.question(self, "Modelversie in gebruik nemen",
                                f"Versie {k['versie']} in gebruik nemen voor alle volgende tellingen?{waarschuwing}\n\n"
                                "De vorige versie blijft bewaard; terugzetten kan altijd.") != QMessageBox.Yes:
            return
        self.bib.neem_over(k["versie"], "; ".join(k.get("advies_redenen", [])[:1]) or "handmatig gekozen")
        self.toon_versies()
        QMessageBox.information(self, "Modelversie", "De versie is in gebruik. Start het programma opnieuw om hem te laden.")

    def terug(self):
        if QMessageBox.question(self, "Meegeleverd model", "Terug naar het model van de installatie?") != QMessageBox.Yes:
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
            QMessageBox.information(self, "Bijtrainen", "Bijtrainen.bat is niet gevonden. Zie docs/leerkringloop.md.")
            return
        per = self.bib.stand()["per_rol"]
        if QMessageBox.question(self, "Bijtrainen",
                                f"Bijtrainen op {sum(per[B.TRAINING].values())} trainlabels en daarna blind meten?\n\n"
                                "Er opent een venster met de voortgang. Met een videokaart duurt het enkele minuten "
                                "(de eerste keer langer: dan wordt de trainingssoftware opgehaald, ca. 5 GB). "
                                "Het model wordt niet vanzelf in gebruik genomen: daarna staat de nieuwe versie met "
                                "zijn meting en advies in deze lijst.") != QMessageBox.Yes:
            return
        subprocess.Popen(["cmd", "/c", "start", "Bijtrainen", "cmd", "/k", str(bat), str(self.bib.root)])
