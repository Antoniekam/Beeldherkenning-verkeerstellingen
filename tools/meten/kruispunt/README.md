# Meting afslagbewegingen (kruispunt)

Meet of de kruispuntstand elk voertuig één keer telt, met de juiste beweging (van arm naar arm).

## Werkwijze

1. Fragment knippen en detecties opslaan (zie `../telling/README.md`): `python ../telling/detcache.py k28d yolox_s`.
2. `python meet.py k28d` draait de kruispunttelling op de opgeslagen detecties, in dezelfde volgorde van
   aanroepen als de app (`Counter.settle` elke 2 seconden), en maakt:
   - een vergelijking per armlijn met de gewone tellijn-telling (die per lijn tegen een handtelling is gemeten,
     zie `../telling`). Een passage die alleen de gewone telling ziet is een kandidaat-gemist voertuig; een passage
     die alleen het kruispunt ziet een kandidaat-dubbel;
   - nakijkbladen: per telling vier uitsnedes langs de rit en een kaartje met de rijlijn en de armlijnen.
     Oranje = de tool twijfelt zelf (eind geschat, stukken gekoppeld).
3. Elke telling op de nakijkbladen bekijken; twijfel uitzoeken met `kijk.py` (beelden met spoornummers).

Lijnen per fragment staan in `kbasis.py`. Werkmap via `METEN_WERKMAP`, net als bij `../telling`.

## Beelden

Camera 28 (`28-0318172239-285.m4v`, 1280x720, 30 beelden/s) is het enige drukke kruispunt in de testbeelden.
Gemeten is het voorste kruispunt met vijf armen (NW, W, ZW, ZO, NO). De weg erachter (achter de palen, met de
afrit rechts) is niet meegenomen: daar zijn kleine auto's achter de palen niet te volgen.

| fragment | tijd in de clip | gebruikt voor |
|---|---|---|
| k28a | 0-240 s | ontwikkelen |
| k28b | 1080-1320 s | controle, daarna voor herstel gebruikt |
| k28c | 480-720 s | eerste blinde meting, daarna voor herstel gebruikt |
| k28d | 240-480 s | tweede blinde meting (na het herstel, niets meer aangepast) |

Er is geen rotonde in de testbeelden en geen tweede druk kruispunt. De T-splitsing (0201) heeft ongeveer vijf
voertuigen per tien minuten.

## Uitkomst

Eerste blinde meting, k28c (14 december 2026, vóór herstel):

| | aantal |
|---|---|
| voertuigen | 108 |
| geteld met de juiste beweging | 105 (97,2%) |
| gemist | 1 (twee auto's naast elkaar telden als één) |
| verkeerde beweging | 2 |
| te veel geteld | 5 (2 hangend kader op de NW-lijn, 1 aanhanger, 1 tweede kader, 1 vrachtwagen op de weg erachter) |

Daarna hersteld: kader dat na vertrek over dezelfde arm terugspringt, losse kaders die een volledig gevolgde rit
verdrongen, ritten die alleen langs een lijneinde gingen, eind van een rit vlak achter een armlijn.

Tweede blinde meting, k28d (na herstel):

| beweging | voertuigen | juist geteld | gemist | verkeerde beweging | dubbel |
|---|---|---|---|---|---|
| ZO → NW | 89 | 89 | 0 | 0 | 1 (aanhanger apart geteld, door de tool gemarkeerd) |
| NO → W | 12 | 11 | 0 | 0 (1 niet na te gaan) | 0 |
| NO → ZW | 10 | 10 | 0 | 0 | 0 |
| W → NW | 4 | 4 | 0 | 0 | 0 |
| ZW → NO | 3 | 3 | 0 | 0 | 0 |
| W → NO | 2 | 2 | 0 | 0 | 0 |
| totaal | 120 | 119 | 0 | 0 | 1 |

De ene 'niet na te gaan': een auto die vlak achter een vrachtwagen het kruispunt op rijdt en volledig achter de
oplegger verdwijnt; de bestemming (W) is geschat en op beeld niet te controleren.

## Wat dit wel en niet aantoont

- 'Gemist' is gezocht door per armlijn te vergelijken met de gewone tellijn-telling. Een voertuig dat het
  detectiemodel nergens ziet, vindt deze vergelijking niet. De gewone telling is per lijn op deze camera eerder
  tegen een onafhankelijke handtelling gemeten (fragment s28).
- Bijna al het verkeer rijdt ZO → NW. De andere bewegingen zijn 2 tot 12 voertuigen per fragment: daarmee is 98%
  per beweging niet statistisch aan te tonen. Daarvoor zijn langere of drukkere beelden nodig.
- Rotondes zijn niet gemeten.

## Voorwaarden voor de lijnen

- Elke plek waar verkeer het kruispunt op of af rijdt heeft een armlijn nodig.
- Lijnen van armen die naast elkaar liggen sluiten op elkaar aan; door een gat kan een voertuig ongezien afslaan.
- Een weg die vlak langs een armlijn loopt maar niet bij het kruispunt hoort, kan valse tellingen geven.
