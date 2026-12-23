# Lastig beeld: voertuigen achter een reling, in overbelicht beeld of ver weg

December 2026. In de voorbeeldvideo van versie 1.6.0 reden een witte bestelbus en een blauwe vrachtwagen ongeteld
voorbij, achter een reling in overbelicht regenbeeld. Dit stuk beschrijft wat er aan de hand was, wat de tool nu
anders doet en hoe dat gemeten is.

## Wat er aan de hand was

Het detectiemodel krijgt elk beeld verkleind tot 640 beeldpunten. Van een voertuig achter de spijlen van een reling,
achter een vangrail of ver weg blijft dan te weinig over. Het snelle model (YOLOX-S) gaf de bestelbus een score van
0,1 (de drempel is 0,3); op een uitsnede rond de weg, zonder verkleining, 0,4 tot 0,9. Meer contrast of een andere
belichting van het beeld hielp niet.

Twee nieuwe handtellingen, gemaakt uit het tijd-plak-beeld van de tellijn (elk voertuig is daar een vlek, wat het
model ook zag), laten zien hoe groot het probleem was:

| stuk | voertuigen | 1.6.0 telde |
|---|---|---|
| f01_b: weg achter een reling, regen, overbelicht | 51 | 41 (80%) |
| c54o: snelweg, verre rijbaan achter de vangrail, vrachtwagens rijden ervoor langs | 111 | 92 (83%) |

De handtelling van f01_a (zelfde camera) bleek twee voertuigen te missen. Die handtelling was gebouwd op de tellingen
van het model, en wat alle instellingen van het model misten stond er dus niet in. Ze zijn toegevoegd.

## Wat de tool nu doet

1. **Vangnet overdag** (`verkeerstelling/vangnet.py`). Wat het model ook ziet, een voertuig dat de tellijn passeert
   verandert de beeldpunten onder die lijn. De tool volgt die beeldpunten, haalt de achtergrond eraf en trekt af wat
   onder een gevolgd kader lag. Wat overblijft en zo breed is als een voertuig op die lijn, is een gemist voertuig.
   Het komt erbij als telling met de twijfelreden "alleen beweging over de tellijn gezien, niet door het model
   herkend", met een plaatje, zodat iemand het in het controlescherm kan nakijken. De rijrichting komt uit twee
   lijntjes vlak voor en achter de tellijn (welke licht het eerst op). Het vangnet leert per opname zelf hoe breed een
   voertuig is; er is niets in te stellen. Het is de tegenhanger van de lampenteller voor de nacht.
   Wat het bewust niet telt: weerschijn van remlichten op nat wegdek vlak achter een geteld voertuig, plekken op de
   lijn waar het beeld van zichzelf onrustig is (grof beton, struiken), en belichtingssprongen van de camera.
2. **Het zwaardere model waar het nodig is.** Op lastig beeld ziet YOLOX-M wat YOLOX-S mist. Op gewoon beeld telt
   YOLOX-S juist beter (minder dubbel, zie de tabel). De tool meet daarom vooraf: beide modellen bekijken 60 beelden
   uit de opname, en als het snelle model bij de tellijnen 15% of meer mist van wat het zwaardere ziet, draait de
   opname overdag op het zwaardere model. Dat kost op een processor ongeveer twee keer zoveel rekentijd voor die
   opname; op een videokaart is het verschil klein. Wie zelf een zwaarder model kiest, houdt dat model.
3. **Inzittenden.** Het model zag bestuurders achter de voorruit en stukken voertuig tussen de spijlen als "persoon"
   en telde ze als voetganger. Een persoon die de hele tijd binnen het kader van een auto, bus of vrachtwagen
   meerijdt, telt niet meer.

Er is ook een **kijkvenster** gebouwd: het model kijkt dan naast het hele beeld naar een uitsnede rond elke tellijn.
Dat hielp het snelle model (80% naar 96%), maar het zwaardere model zonder venster doet het beter en sneller, en
met venster wordt het niet beter. Het venster staat daarom uit (`line_zoom` in de instellingen van een project).

## Uitkomst

Gemeten uit opgeslagen detecties met dezelfde tracker en teller als de tool (`lastig.py`, `net.py`, `regressie.py`).

| stuk | voertuigen | 1.6.0 | nu | dubbel of vals: 1.6.0 | nu |
|---|---|---|---|---|---|
| f01_b (reling, regen) | 51 | 41 | 51 | 6 | 5 |
| c54o verre rijbaan (vangrail) | 111 | 92 | 109 | 2 | 3 |
| f01_a (zelfde camera als f01_b, droog) | 66 | 64 | 66 | 3 | 3 |
| c10a (A1) | 300 | 300 | 300 | 2 | 2 |
| c10b (A1) | 270 | 269 | 269 | 2 | 1 |
| dcca (A15) | 484 | 483 | 483 | 6 | 6 |
| dccb (A15) | 391 | 390 | 390 | 2 | 1 |
| d26a (camera 26) | 153 | 152 | 152 | 5 | 4 |
| d26b (camera 26) | 116 | 116 | 116 | 2 | 2 |
| s6mm (aquaduct) | 328 | 328 | 328 | 6 | 7 |
| h6mm (aquaduct) | 159 | 157 | 157 | 3 | 3 |
| s61 (camera 61) | 448 | 447 | 447 | 10 | 10 |
| h61 (camera 61) | 264 | 264 | 264 | 2 | 2 |
| s28 (camera 28) | 117 | 116 | 116 | 1 | 1 |
| h28 (camera 28) | 82 | 82 | 82 | 3 | 3 |
| s27d (camera 27) | 44 | 44 | 44 | 0 | 0 |
| h27 (camera 27) | 40 | 40 | 40 | 1 | 1 |
| s76 (camera 76) | 23 | 23 | 23 | 0 | 0 |

De rijen f01_b en c54o zijn ook met de echte verwerking van begin tot eind gemeten (`echt2.py`): f01_b 51 van 51 met
4 dubbel en 1 vals, c54o 109 van 111 met 3 dubbel. Op s6mm telt het vangnet de witte oplegger van een langzaam
rijdende vrachtwagen een keer extra (met twijfelvlag). In de oude handtellingen stonden drie regels die geen voertuig
waren en die de inzittendenregel aan het licht bracht (c10b lading, dccb schildering op een oplegger, d26a de
bestuurder van een lijnbus); die zijn geschrapt.

De proef vooraf koos het zwaardere model op f01_b (het snelle model mist 47%) en c54o (22%). Op de andere stukken
bleef het snelle model staan (2% tot 11%).

Wat de andere keuzes zouden hebben gedaan:

| stuk | snel + vangnet | zwaarder + vangnet | snel + kijkvenster | zwaarder + kijkvenster |
|---|---|---|---|---|
| f01_b | 50 van 51 | 51 van 51 | 49 van 51, 11 te veel | niet gemeten |
| c54o | 92 van 111 | 109 van 111 | 107 van 111, 8 te veel | 109 van 111, 9 te veel |
| f01_a | 66 van 66 | 65 van 66 (fietser gemist) | | |
| c10b (A1) | 269 van 270, 1 dubbel | 268 van 270, 8 dubbel | | |
| h6mm | 157 van 159, 3 dubbel | 156 van 159, 8 dubbel | | |

## Wat nog niet goed is

- De twee die op c54o gemist blijven, rijden pal achter een ander voertuig of achter een vrachtwagen op de voorste
  rijbaan. Vanuit dit camerastandpunt is er te weinig van te zien.
- Dubbeltellingen in stilstaand verkeer achter de reling (f01_b: 4 op 51). Ze hebben wel een twijfelvlag.
- Het vangnet vangt niets op de verre rijbaan van c54o: de gemiste auto's rijden daar tegen gevolgde auto's op de
  andere stroken aan en vallen onder hun kader. Daar doet het zwaardere model het werk.
- De soort van een voertuig uit het vangnet bepaalt het categoriemodel op een ruwe uitsnede rond de tellijn. Die soort
  is onzeker en staat altijd op twijfel.
- De drempels van het vangnet en de proef vooraf zijn afgesteld op f01_b en c54o zelf. De andere stukken zijn de
  controle dat er elders niets verandert; een derde lastige camera als blinde proef is er nog niet.

## Zo meet je opnieuw

```
cd tools/meten/telling
python detcache.py f01b yolox_s 1          # detecties opslaan (ook yolox_m; met 'w' erachter: met kijkvensters)
python slit.py f01b                        # tijd-plak-beeld van elke tellijn
python lastig.py f01b yolox_s yolox_m      # tegen de handtelling in tijdvakken (handtelling/GTV_f01b.json)
python net.py f01b yolox_s yolox_m         # hetzelfde met het vangnet erbij
python regressie.py f01a c10b h6mm h28     # oud tegen nieuw op stukken met een gewone handtelling
python echt2.py f01b yolox_s               # de echte verwerking van begin tot eind
```
