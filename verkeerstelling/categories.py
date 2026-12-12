"""De 9 telcategorieën en de vertaling vanaf de klassen van het detectiemodel."""
from __future__ import annotations

LICHT = "Licht"
MIDDELZWAAR = "Middelzwaar"
ZWAAR = "Zwaar"
BUS = "Bus"
MOTOR = "Motor"
BROMFIETS = "Brom-/snorfiets"
FIETS = "Fiets"
VOETGANGER = "Voetganger"
LANDBOUW = "Landbouwvoertuig"

# Volgorde bepaalt de sneltoetsen 1 t/m 9 in het review-scherm en de kolommen in Excel.
CATEGORIES = [LICHT, MIDDELZWAAR, ZWAAR, BUS, MOTOR, BROMFIETS, FIETS, VOETGANGER, LANDBOUW]

DESCRIPTIONS = {
    LICHT: "Auto's en bestelwagens",
    MIDDELZWAAR: "Middelzware vrachtwagens, ook auto/busje met aanhanger",
    ZWAAR: "Zware vrachtwagens",
    BUS: "Bus",
    MOTOR: "Motor",
    BROMFIETS: "Brom-/snorfiets",
    FIETS: "Fiets",
    VOETGANGER: "Voetganger",
    LANDBOUW: "Landbouwvoertuig",
}

# COCO-klassen (index in de 80 klassen) die het basismodel kent.
COCO_PERSON, COCO_BICYCLE, COCO_CAR, COCO_MOTORCYCLE, COCO_BUS, COCO_TRUCK = 0, 1, 2, 3, 5, 7
COCO_RELEVANT = {COCO_PERSON, COCO_BICYCLE, COCO_CAR, COCO_MOTORCYCLE, COCO_BUS, COCO_TRUCK}

COCO_TO_CATEGORY = {
    COCO_PERSON: VOETGANGER,
    COCO_BICYCLE: FIETS,
    COCO_CAR: LICHT,
    COCO_MOTORCYCLE: MOTOR,
    COCO_BUS: BUS,
    COCO_TRUCK: MIDDELZWAAR,  # middelzwaar/zwaar wordt daarna op grootte gesplitst
}
