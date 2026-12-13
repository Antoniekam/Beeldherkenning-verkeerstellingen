# Telnauwkeurigheid meten

Hiermee is gemeten hoeveel voertuigen het programma telt ten opzichte van een handtelling.
De handtellingen staan in `handtelling/GT_<fragment>.json` (per voertuig: tellijn, beeldnummer, plek op de lijn, rijrichting).

## Uitkomst (13 december 2026, standaardinstelling, model YOLOX-S)

| Beelden | Voertuigen | Geteld | Gemist | Dubbel | Vals |
|---|---|---|---|---|---|
| Ontwikkelbeelden (4 fragmenten, hierop afgesteld) | 936 | 934 (99,8%) | 2 | 24 | 0 |
| Nieuwe beelden (5 fragmenten, niet gebruikt bij het afstellen) | 571 | 569 (99,6%) | 2 | 9 | 0 |
| Nacht, model YOLOX-M | 54 | 54 (100%) | 0 | 22 | 1 |
| Nacht, model YOLOX-X | 54 | 54 (100%) | 0 | 22 | 2 |
| Nacht, model YOLOX-S | 54 | 52 (96,3%) | 1 (+1 verkeerde richting) | 42 | 1 |

Controle met de echte verwerking (`pipeline.run`, zoals de app het doet) op het nachtfragment: met model YOLOX-M 54 van 54,
precies gelijk aan de meting hierboven (22 dubbel, 1 vals). Omdat YOLOX-S in het donker voertuigen mist, schakelt het
programma bij nachtbeeld nu zelf over op minstens YOLOX-M; met de standaardinstelling telt het nachtfragment daardoor
ook 54 van 54. Op alle dagbeelden verandert er niets (geen enkel daglichtfragment wordt als nacht herkend).

Per stroom (tellijn en richting) ligt het aandeel getelde voertuigen overdag op 99,4% of hoger, met één uitzondering:
op het nieuwe fragment van de drukke snelweg (`h6mm`, lijn A) zijn 64 van de 66 geteld (97,0%). De twee gemiste
voertuigen rijden op de uitvoegstrook en zijn bij de tellijn grotendeels verborgen achter de berm en een oplegger.
Over beide fragmenten van die camera samen is het 207 van 209 (99,0%).

De nieuwe beelden komen voor vier van de vijf fragmenten uit dezelfde opnamen als de ontwikkelbeelden, maar uit een
ander tijdvak; `s76` is een andere camera. Categorieën: 818 getelde voertuigen nagelopen, 10 in de verkeerde categorie.

Bekende zwakke plek: in het donker geven koplampen van tegemoetkomend verkeer geregeld een tweede telling. De teller
haalt een deel daarvan weg en geeft de rest de reden "mogelijk dubbel geteld" in het controlescherm.

## Regels van de handtelling

- Een combinatie (trekker met oplegger, auto met aanhanger) is één voertuig.
- Voertuigen in de eerste en laatste 15 beelden van een fragment tellen niet mee.
- Een telling hoort bij een voertuig als hij op dezelfde lijn ligt, hooguit 25 beelden ervan af en dicht bij dezelfde plek.

## Fragmenten

Uitgeknipt met `ffmpeg -ss <start> -t <duur> -i <clip> -c copy <werkmap>/frag/<naam>.mp4`.

| Naam | Clip | Start (s) | Duur (s) |
|---|---|---|---|
| s61 | 61-0318164259-870 | 600 | 120 |
| s27d | 27-1110074805-152 | 300 | 120 |
| s6mm | 6mm_aquaduct_test | 60 | 113 |
| s28 | 28-0318172239-285 | 900 | 120 |
| s27n | 27-1109175557-148 | 60 | 120 |
| s76 | 76-0720140505-64 | 1200 | 300 |
| h61 | 61-0318164259-870 | 60 | 90 |
| h28 | 28-0318172239-285 | 300 | 90 |
| h27 | 27-1110074805-152 | 60 | 120 |
| h6mm | 6mm_aquaduct_test | 0 | 55 |

De tellijnen per fragment staan in `common.py`.

## Zo meet je opnieuw

    set METEN_WERKMAP=D:\meetwerk          (map met frag\, cache\ en gt\)
    python slit.py s61                     tijd-plak-beeld per tellijn (nodig voor de lengte van het fragment)
    python detcache.py s61 yolox_s         detecties per beeld opslaan (duurt het langst)
    python eindmeting.py                   tabel met geteld, gemist, dubbel en vals per stroom

Omdat de detecties zijn opgeslagen, meet je een wijziging aan de tracker of de teller daarna in seconden opnieuw.

## Een handtelling maken voor nieuw beeld

1. Voeg het fragment en zijn tellijnen toe aan `common.py`, draai `slit.py` en `detcache.py`.
2. `python gtprep.py <fragment>` zet de tellingen van drie varianten (elk beeld, elk 2e, elk 3e) als stippen op het
   tijd-plak-beeld. Elk voertuig is daarin een vlek; een vlek zonder stip (rood kader) is door geen variant geteld.
3. Bekijk twijfelgevallen met `look.py` (videobeelden met spoorkaders) en leg de beslissing vast met `gtstore.decide`.
