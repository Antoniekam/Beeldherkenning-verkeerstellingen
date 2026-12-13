# Telnauwkeurigheid meten

Hiermee is gemeten hoeveel voertuigen het programma telt ten opzichte van een handtelling.
De handtellingen staan in `handtelling/GT_<fragment>.json` (per voertuig: tellijn, beeldnummer, plek op de lijn, rijrichting).

## Uitkomst (13 december 2026, standaardinstelling, model YOLOX-S)

| Beelden | Voertuigen | Geteld | Gemist | Dubbel | Vals |
|---|---|---|---|---|---|
| Ontwikkelbeelden (4 fragmenten, hierop afgesteld) | 937 | 936 (99,9%) | 1 | 7 (was 24) | 0 |
| Nieuwe beelden (5 fragmenten, niet gebruikt bij het afstellen van de teller) | 568 | 566 (99,6%) | 2 | 4 (was 10) | 0 |
| Nacht, model YOLOX-M (kiest de app zelf bij nachtbeeld) | 54 | 54 (100%) | 0 | 4 (was 22) | 1 |
| Nacht, model YOLOX-X | 54 | 54 (100%) | 0 | 11 (was 22) | 2 |
| Nacht, model YOLOX-S | 54 | 52 (96,3%) | 1 (+1 verkeerde richting) | 18 (was 42) | 1 |

De aantallen voertuigen wijken iets af van versie 1.1.0 omdat de handtelling is nagelopen: op drie plekken stond één
voertuig er twee keer in (een vrachtwagen met twee sporen, een busje met aanhanger) en één voertuig ontbrak.

### Dubbeltellingen

Het detectiemodel knipt lange voertuigen soms in stukken (trekker en oplegger, auto en aanhanger, cabine naast de hele
vrachtwagen, een extra kader om twee auto's). Sinds versie 1.2.0 voegt de teller zulke stukken samen:

- Overdag beslist een klein model (`verkeerstelling/zelfde.py`, getraind met `train_zelfde.py` op deze handtellingen)
  of twee sporen één voertuig zijn. Het kijkt naar plaats en beweging van de twee sporen ten opzichte van elkaar. Het
  voegt alleen samen bij een kans van 97% of hoger, en nooit twee personenauto's die alleen achter elkaar rijden. Bij
  een kans tussen 50% en 97% blijft de telling staan met de reden "mogelijk dubbel geteld (deel van het voertuig
  ervoor)" in het controlescherm.
- In het donker: een kader om de koplampgloed vlak vóór de auto raakt het kader van de auto en kruist de lijn binnen
  een halve seconde ervoor (of binnen 0,8 s als de kaders grotendeels over elkaar liggen).
- Een spoor dat precies op de tellijn breekt (het ene stuk eindigt, het andere begint op dezelfde plek) telt één keer.

Overdag: van 34 naar 11 dubbel op 1.505 voertuigen (0,7%), zonder één extra gemist voertuig. Per stroom ligt het aandeel
dubbel op hooguit 2%, behalve: `s61` lijn R 4 op 155 (2,6%), `h6mm` lijn B 2 op 93 (2,2%), `s28` NW 1 op 46 en `h28` AF
1 op 21 (bij zulke kleine stromen is één dubbeltelling al meer dan 2%). Nacht: 5 extra tellingen op 54 voertuigen
(was 23); wat overblijft is koplampgloed in een langzaam rijdende rij, waar de gloed seconden vóór de auto de lijn kruist.

Hoe eerlijk is dat cijfer? Het model is getraind op dezelfde fragmenten als waarop hierboven gemeten is. Daarom ook:

- Per camera buiten de training gehouden en daarop gemeten: van 34 naar 22 dubbel, nog steeds geen extra gemist.
  Reken op een nieuwe camera dus op ruwweg een derde minder dubbeltellingen, niet op twee derde.
- Drie verse fragmenten zonder handtelling (`x61` snelweg, `x27n` en `y27n` nacht): elke samenvoeging met het oog
  nagekeken (`mergeview.py`). Daarbij kwamen twee foute samenvoegingen boven (twee auto's 0,8 s na elkaar in het donker,
  en twee auto's bumper aan bumper overdag). Beide zijn met een extra regel uitgesloten; daarna waren alle 14
  samenvoegingen op die fragmenten terecht.
- Een ruimere nachtregel (ook voor de langzame rij) haalde 2 dubbel op 54, maar kostte bij zwakkere detecties echte
  voertuigen en is daarom niet ingebouwd. Een zwaarder detectiemodel helpt niet tegen dubbeltellingen: YOLOX-M knipt
  voertuigen overdag net zo vaak in stukken als YOLOX-S.

### Gemist

Per stroom (tellijn en richting) ligt het aandeel getelde voertuigen overdag op 99,4% of hoger, met één uitzondering:
op het nieuwe fragment van de drukke snelweg (`h6mm`, lijn A) zijn 64 van de 66 geteld (97,0%). De twee gemiste
voertuigen rijden op de uitvoegstrook en zijn bij de tellijn grotendeels verborgen achter de berm en een oplegger.
Over beide fragmenten van die camera samen is het 207 van 209 (99,0%).

De nieuwe beelden komen voor vier van de vijf fragmenten uit dezelfde opnamen als de ontwikkelbeelden, maar uit een
ander tijdvak; `s76` is een andere camera. Categorieën: 818 getelde voertuigen nagelopen, 10 in de verkeerde categorie.
De categorie wordt per voertuig één keer bepaald, op de scherpste beelden van het hele spoor; ze verspringt dus niet.

Omdat YOLOX-S in het donker voertuigen mist, schakelt het programma bij nachtbeeld zelf over op minstens YOLOX-M.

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
    python mergeview.py s61                plaatjes van elke samenvoeging (geel = weggevallen, groen = gebleven)
    python train_zelfde.py                 samenvoegmodel opnieuw trainen en per camera toetsen (vraagt scikit-learn)

Omdat de detecties zijn opgeslagen, meet je een wijziging aan de tracker of de teller daarna in seconden opnieuw.

## Een handtelling maken voor nieuw beeld

1. Voeg het fragment en zijn tellijnen toe aan `common.py`, draai `slit.py` en `detcache.py`.
2. `python gtprep.py <fragment>` zet de tellingen van drie varianten (elk beeld, elk 2e, elk 3e) als stippen op het
   tijd-plak-beeld. Elk voertuig is daarin een vlek; een vlek zonder stip (rood kader) is door geen variant geteld.
3. Bekijk twijfelgevallen met `look.py` (videobeelden met spoorkaders) en leg de beslissing vast met `gtstore.decide`.
