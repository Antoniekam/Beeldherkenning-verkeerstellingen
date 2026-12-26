"""De telcategorieën: 17 fijne klassen op wat een camera kan zien, met vaste koppelingen om te bundelen.

Uitgangspunt: fijn tellen en achteraf bundelen. Elke klasse is gedefinieerd op uiterlijk (carrosserievorm,
aantal delen, lengte), niet op gewicht of kentekenbewijs. Per klasse ligt vast onder welke RDW-categorieën
de voertuigen kunnen vallen, in welke NDW-lengteklasse ze thuishoren en in welke groep van de driedeling.
De volledige definities met grensgevallen staan in docs/klassen.md.
"""
from __future__ import annotations

VOETGANGER = "Voetganger"
FIETS = "Fiets"
BAKFIETS = "Bakfiets"
BROMFIETS = "Brom-/snorfiets"
MOTOR = "Motor"
BROMMOBIEL = "Brommobiel/driewieler"
PERSONENAUTO = "Personenauto"
BESTEL = "Bestelauto"
AUTO_AANHANGER = "Auto met aanhanger"
VRACHT = "Vrachtwagen"
TREKKER = "Losse trekker"
OPLEGGER = "Trekker met oplegger"
VRACHT_AANHANGER = "Vrachtwagen met aanhanger"
LZV = "LZV"
BUS = "Bus"
GELEDE_BUS = "Gelede bus"
LANDBOUW = "Landbouw-/werkvoertuig"
# Geen fijne klasse: een licht voertuig waarvan de soort niet te zien is (in het donker alleen koplampen).
LICHT = "Licht (soort onbekend)"

# De klassen waaruit het categoriemodel kiest. De volgorde bepaalt de kolommen in Excel.
FINE = [VOETGANGER, FIETS, BAKFIETS, BROMFIETS, MOTOR, BROMMOBIEL, PERSONENAUTO, BESTEL, AUTO_AANHANGER,
        VRACHT, TREKKER, OPLEGGER, VRACHT_AANHANGER, LZV, BUS, GELEDE_BUS, LANDBOUW]
# Alles wat een telling als categorie kan hebben (knoppen in het controlescherm, kolommen in de export).
CATEGORIES = FINE + [LICHT]

DESCRIPTIONS = {
    VOETGANGER: "Lopend persoon, ook met kinderwagen, rollator of hond",
    FIETS: "Fiets met berijder, ook e-bike, fatbike, racefiets, ligfiets, step en speed-pedelec",
    BAKFIETS: "Fiets met een bak of lange laadruimte voor of achter de berijder",
    BROMFIETS: "Scooter of brommer: kleine wielen, voeten op een plank of smal frame",
    MOTOR: "Motorfiets, ook met zijspan",
    BROMMOBIEL: "Brommobiel (klein overdekt 45 km-autootje), trike, quad of scootmobiel",
    PERSONENAUTO: "Personenauto, ook SUV, stationwagen, MPV en personenbusje met ruiten rondom",
    BESTEL: "Bestelauto: dichte laadruimte zonder zijruiten achter, bestelbus (ook met bakopbouw), pick-up, kampeerauto",
    AUTO_AANHANGER: "Personen- of bestelauto met aanhanger, caravan of paardentrailer",
    VRACHT: "Vrachtwagen uit één stuk: bakwagen, kipper, vuilniswagen, betonmixer, takelwagen",
    TREKKER: "Trekker zonder oplegger",
    OPLEGGER: "Trekker met oplegger",
    VRACHT_AANHANGER: "Vrachtwagen (bakwagen) met aanhanger",
    LZV: "Lange zware vrachtwagen: combinatie van ruim 25 meter met twee knikpunten",
    BUS: "Autobus of touringcar uit één stuk",
    GELEDE_BUS: "Bus met harmonica",
    LANDBOUW: "Landbouwtrekker, shovel, kraan of andere werkmachine, met of zonder aanhanger",
    LICHT: "Licht voertuig waarvan de soort niet te zien is, bijvoorbeeld alleen koplampen in het donker",
}

# Deze staan in het controlescherm altijd klaar, als grote tegels; de andere klassen zitten achter "Meer
# voertuigsoorten". De volgorde is van meest naar minst voorkomend: de cijfers 1 tot en met 9 zijn hun sneltoetsen.
VEELGEBRUIKT = [PERSONENAUTO, BESTEL, VRACHT, OPLEGGER, BUS, MOTOR, FIETS, BROMFIETS, VOETGANGER]

# Sneltoetsen in het controlescherm, in de volgorde van CATEGORIES: een cijfer voor de veelgebruikte soorten, voor
# de rest een letter uit de naam. R, F, X en Z blijven vrij voor richting omdraaien, foto/film, weghalen en terug.
_LETTERS = {BAKFIETS: "K", BROMMOBIEL: "D", AUTO_AANHANGER: "A", TREKKER: "T", VRACHT_AANHANGER: "W", LZV: "L",
            GELEDE_BUS: "G", LANDBOUW: "B", LICHT: "O"}
SHORTCUTS = [str(VEELGEBRUIKT.index(c) + 1) if c in VEELGEBRUIKT else _LETTERS[c] for c in CATEGORIES]

# Hing er een aanhanger achter die als los kader is gezien (Event.aanhanger), dan is op de uitsnede alleen het
# trekkende voertuig te zien. Een licht voertuig hoort dan in de klasse met aanhanger. Zware voertuigen blijven wat
# het categoriemodel ervan maakt: bakwagen met aanhanger of trekker met oplegger is daar niet uit af te leiden.
MET_AANHANGER = {PERSONENAUTO: AUTO_AANHANGER, BESTEL: AUTO_AANHANGER}

# Groep waarin een klasse valt. Verwarring binnen een groep is minder erg dan tussen groepen.
GROUPS = ["Langzaam verkeer", "Tweewielers met motor", "Licht", "Vracht", "Bus", "Overig"]
GROUP = {
    VOETGANGER: "Langzaam verkeer", FIETS: "Langzaam verkeer", BAKFIETS: "Langzaam verkeer",
    BROMFIETS: "Tweewielers met motor", MOTOR: "Tweewielers met motor",
    BROMMOBIEL: "Licht", PERSONENAUTO: "Licht", BESTEL: "Licht", AUTO_AANHANGER: "Licht", LICHT: "Licht",
    VRACHT: "Vracht", TREKKER: "Vracht", OPLEGGER: "Vracht", VRACHT_AANHANGER: "Vracht", LZV: "Vracht",
    BUS: "Bus", GELEDE_BUS: "Bus",
    LANDBOUW: "Overig",
}

# RDW-voertuigcategorieën (Regeling voertuigen, hoofdstuk 1) die in de klasse kunnen vallen.
RDW = {
    VOETGANGER: "", FIETS: "geen (speed-pedelec: L1e)", BAKFIETS: "",
    BROMFIETS: "L1e", MOTOR: "L3e, L4e", BROMMOBIEL: "L2e, L5e, L6e, L7e",
    PERSONENAUTO: "M1", BESTEL: "N1 (zelfde uiterlijk: kampeerbus M1, minibus M2)",
    AUTO_AANHANGER: "M1 of N1 met O1 of O2",
    VRACHT: "N2, N3", TREKKER: "N3", OPLEGGER: "N3 met O4", VRACHT_AANHANGER: "N2 of N3 met O3 of O4",
    LZV: "N3 met O3 en O4", BUS: "M2, M3", GELEDE_BUS: "M3", LANDBOUW: "T, C, R, S, U", LICHT: "M1 of N1",
}

# NDW-lengteklassen, met de grenzen uit de lijst met meetlocaties van het NDW (opendata.ndw.nu, measurement.xml.gz,
# 26 december 2026) en de namen uit de NDW-memo Voertuigcategorieën (20 september 2016). Een deel van de meetlussen telt vijf klassen, een deel drie, de rest alleen het totaal.
# Toegekend op de lengte die bij de klasse hoort, zoals een meetlus hem zou indelen. Langzaam verkeer valt erbuiten.
NDW_NAMES = ["Langzaam verkeer (geen NDW-klasse)", "Motor/scooter (1,85-2,40 m)", "Personen-/bestelauto (2,40-5,60 m)",
             "Ongelede vrachtauto (5,60-11,50 m)", "Ongelede autobus (11,50-12,20 m)",
             "Gelede vrachtauto (>12,20 m)"]
NDW = {
    VOETGANGER: 0, FIETS: 0, BAKFIETS: 0,
    BROMFIETS: 1, MOTOR: 1, BROMMOBIEL: 2,
    PERSONENAUTO: 2, BESTEL: 2, LICHT: 2, AUTO_AANHANGER: 3,
    VRACHT: 3, TREKKER: 3, LANDBOUW: 3, BUS: 4,
    OPLEGGER: 5, VRACHT_AANHANGER: 5, LZV: 5, GELEDE_BUS: 5,
}

# Driedeling voor onder meer geluidsberekeningen: licht = NDW 1 en 2, middelzwaar = 3 en 4, zwaar = 5.
THREE_NAMES = ["Langzaam verkeer", "Licht", "Middelzwaar", "Zwaar"]
THREE = {c: (0 if n == 0 else 1 if n <= 2 else 2 if n <= 4 else 3) for c, n in NDW.items()}

# De drie lengteklassen van NDW-lussen die er geen vijf tellen. Die vallen samen met de driedeling: licht = 1 en 2 van
# de vijf, middelzwaar = 3 en 4, zwaar = 5. Zo vertaalt het NDW ze zelf (dezelfde memo).
NDW3_NAMES = [NDW_NAMES[0], "Licht (<5,6 m)", "Middelzwaar (5,6-12,2 m)", "Zwaar (>12,2 m)"]
NDW3 = THREE

# De negen categorieën van versie 1.x van dit programma, om oude en nieuwe tellingen te kunnen vergelijken.
OLD_NAMES = ["Licht", "Middelzwaar", "Zwaar", "Bus", "Motor", "Brom-/snorfiets", "Fiets", "Voetganger",
             "Landbouwvoertuig"]
OLD = {
    VOETGANGER: "Voetganger", FIETS: "Fiets", BAKFIETS: "Fiets", BROMFIETS: "Brom-/snorfiets", MOTOR: "Motor",
    BROMMOBIEL: "Licht", PERSONENAUTO: "Licht", BESTEL: "Licht", LICHT: "Licht", AUTO_AANHANGER: "Middelzwaar",
    VRACHT: "Middelzwaar", TREKKER: "Middelzwaar", OPLEGGER: "Zwaar", VRACHT_AANHANGER: "Zwaar", LZV: "Zwaar",
    BUS: "Bus", GELEDE_BUS: "Bus", LANDBOUW: "Landbouwvoertuig",
}

# Tellingen en voorbeelden die met versie 1.x zijn gemaakt: de oude naam omgezet naar de nieuwe klasse.
# Licht, Middelzwaar en Zwaar zijn niet één op één om te zetten: een telling krijgt de meest voorkomende
# klasse, een trainingsvoorbeeld met zo'n grove naam wordt niet meer gebruikt (zie classifier.set_examples).
LEGACY = {"Licht": PERSONENAUTO, "Middelzwaar": VRACHT, "Zwaar": OPLEGGER, "Landbouwvoertuig": LANDBOUW}
LEGACY_EXACT = {"Landbouwvoertuig": LANDBOUW}


def modern(name: str) -> str:
    """De huidige klassenaam voor een categorie uit een oudere telling."""
    return name if name in CATEGORIES else LEGACY.get(name, name)


_FROM_LABEL = {c.replace("/", "-"): c for c in CATEGORIES} | {c: c for c in CATEGORIES} | LEGACY_EXACT


def from_label(label: str) -> str:
    """De klasse bij een opgeslagen trainingslabel (daarin is '/' vervangen omdat het een mapnaam is)."""
    return _FROM_LABEL.get(label, label)


# COCO-klassen (index in de 80 klassen) die het basismodel kent.
COCO_PERSON, COCO_BICYCLE, COCO_CAR, COCO_MOTORCYCLE, COCO_BUS, COCO_TRUCK = 0, 1, 2, 3, 5, 7
COCO_VEHICLES = {COCO_CAR, COCO_BUS, COCO_TRUCK}      # hierin kan een bestuurder te zien zijn
COCO_TWO_WHEELERS = {COCO_BICYCLE, COCO_MOTORCYCLE}      # hierop zit een berijder die ook los herkend wordt
COCO_RELEVANT = {COCO_PERSON, COCO_BICYCLE, COCO_CAR, COCO_MOTORCYCLE, COCO_BUS, COCO_TRUCK}

# Eerste indeling op wat het detectiemodel zag; het categoriemodel bepaalt daarna de fijne klasse.
COCO_TO_CATEGORY = {
    COCO_PERSON: VOETGANGER,
    COCO_BICYCLE: FIETS,
    COCO_CAR: PERSONENAUTO,
    COCO_MOTORCYCLE: MOTOR,
    COCO_BUS: BUS,
    COCO_TRUCK: VRACHT,  # ongeleed of combinatie wordt daarna op grootte gesplitst
}
