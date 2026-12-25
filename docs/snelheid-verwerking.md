# Hoe snel verwerkt het programma een video?

Doel: een uur beeld in ongeveer een kwartier (vier keer zo snel als afspelen) op een pc met videokaart, zonder dat
de telling verandert.

## Waar zit de rekentijd? (20 december 2026, na 1.5.0)

Gemeten in de rekenomgeving zonder videokaart (4 processorkernen), per geanalyseerd beeld:

| Onderdeel | 1280 x 720 | 1920 x 1080 |
|---|---|---|
| Video uitpakken | 2,1 ms | 4,9 ms |
| Beeld klaarzetten voor het model | 1,4 ms | iets meer |
| Detectiemodel YOLOX-S op de processor | 59 ms | 59 ms |
| Uitkomst van het model omzetten naar kaders | 2,5 ms, nu 0,3 ms | gelijk |
| Volgen, tellen, uitsnedes bewaren | 0,5 tot 1,5 ms | gelijk |

Zonder videokaart is het model dus ruim 90% van de tijd: een uur beeld van 25 tot 30 beelden per seconde kost dan
anderhalf tot twee uur. Met een videokaart valt het model terug naar enkele milliseconden en bepaalt de rest het
tempo. Daarom is die rest nu eerst kleiner gemaakt.

## Wat is veranderd

1. **Beelden vooruit lezen in een eigen draad** (`pipeline.FrameReader`). Het uitpakken van de video loopt nu
   tegelijk met het rekenen van het model in plaats van ervoor. De beelden komen in dezelfde volgorde en
   ongewijzigd binnen.
2. **Lege plekken overslaan** (`detector.Detector.detect`). Het model geeft per beeld ruim 8.000 mogelijke plekken
   terug. Alleen de plekken waar de objectkans boven de drempel ligt worden nog uitgerekend. De score is objectkans
   maal klassekans en kan nooit boven de objectkans uitkomen, dus er valt niets weg.
3. **Snelheidstest** (`Verkeerstelling.exe --snelheidstest [video]`). Meet op de eigen computer de tijd per beeld
   voor beide detectiemodellen en de beeldmodellen, zegt op welke rekenkern ze draaien (videokaart of processor) en
   schat hoe lang een uur beeld duurt. De uitkomst staat in `snelheidstest.txt` in de map
   `%LOCALAPPDATA%\Verkeerstelling`.

## Controle: de telling is exact gelijk gebleven

De drie controlestukken met handtelling (A1, A15 en camera 26; 779 voertuigen) zijn met de oude code (1.5.0) en de
nieuwe code verwerkt. Alle kaders van het model, alle tellingen, de sporen en de gekozen uitsnedes zijn exact
gelijk. De uitkomst tegen de handtelling is dus ook gelijk: 777 van 779 geteld (99,7%), 4 dubbel (0,5%).

| Stuk | Beelden | Oude code | Nieuwe code |
|---|---|---|---|
| A1 (`c10b`, 1080p) | 1.640 | 135 s | 129 s |
| A15 (`dccb`, 1080p) | 5.100 | 397 s | 366 s |
| Camera 26 (`d26b`, 720p) | 5.400 | 349 s | 334 s |

Zonder videokaart is de winst klein (4 tot 8%), omdat het model daar alles bepaalt. Zonder het model (de kaders
opnieuw afgespeeld) kost de rest nu 1,8 ms per beeld op 720p en ongeveer 5 ms op 1080p; daar is het uitpakken van
de video de grens. Met een model dat op de videokaart 4 tot 6 ms per beeld rekent, komt de verwerking daarmee op
papier op 100 tot 125 beelden per seconde, dat is vier tot vijf keer zo snel als afspelen.

## Gemeten op de videokaart (RTX 3090 Ti, 23 en 24 december 2026)

Pc met RTX 3090 Ti en Ryzen 9 7900X, vanuit de broncode met DirectML. De snelheidstest gaf op 1080p: uitpakken
2,6 ms, YOLOX-S 6,7 tot 7,0 ms per beeld (waarvan het model 4,4 ms), YOLOX-M 9,6 tot 9,9 ms, het kleine beeldmodel
6,7 ms per uitsnede en klein en groot samen 19,9 ms.

Twee video's zijn daarna helemaal verwerkt:

| Video | Lengte | Verwerkt in | Tempo |
|---|---|---|---|
| 1920 x 1080, 38 beelden per seconde | 10:56 | 4:19 | 2,5 keer afspelen |
| 1280 x 720, 30 beelden per seconde | 24:56 | 6:56 | 3,6 keer afspelen |

Het doel (vier keer afspelen) werd dus niet gehaald, terwijl de videokaart maar voor 37 tot 39% bezet was. De rem
zat in het werk rond het model: klaarzetten, model, volgen en tellen gebeurden na elkaar in één draad, zodat de
videokaart stilstond terwijl de processor het vorige beeld afwerkte.

## Model, klaarzetten en tellen tegelijk (24 december 2026)

De verwerking loopt nu in drie draden die elkaar de beelden in volgorde doorgeven:

1. de leesdraad pakt de video uit en zet elk beeld alvast klaar voor het model (`FrameReader` met `letterbox`);
2. de rekendraad bepaalt dag of nacht, kiest het model en laat het rekenen (`pipeline.Analyser`);
3. de hoofddraad volgt, telt en bewaart uitsnedes.

Elke stap doet precies wat hij deed, in dezelfde volgorde; alleen wacht de videokaart niet meer op de rest. Het
tempo wordt daarmee bepaald door de langzaamste van de drie stappen in plaats van door de som.

Controle: een dagstuk (A15, 900 beelden) en een nachtstuk (camera 26, 900 beelden, met wisselen van model en de
lichtteller) zijn met de oude en de nieuwe code verwerkt. Alle tellingen met al hun velden en alle bewaarde
snapshots en uitsnedes (288 en 22 bestanden) zijn exact gelijk.

De snelheidstest verwerkt met een video nu ook het begin echt (hooguit 30 seconden) en meldt het werkelijke tempo;
de schatting uit losse metingen bleek te gunstig.

Gemeten op de pc met RTX 3090 Ti (24 december, dezelfde twee video's, elk één keer):

| Video | Eerst | Drie draden | Alleen het tellen |
|---|---|---|---|
| 1080p, 38 beelden per seconde | 2,5 keer afspelen | 3,0 keer | 108 naar 130 beelden per seconde |
| 720p, 30 beelden per seconde | 3,6 keer afspelen | 3,8 keer | 129 naar 141 beelden per seconde |

Alle vastgelegde passages (83 en 526) waren identiek, ook tijdstip, categorie en twijfel. De videokaart bleef rond
40% bezet. Het tellen zelf gaat op een video van 30 beelden per seconde daarmee 4,3 tot 4,7 keer zo snel als
afspelen; wat het totaal onder de vier keer houdt is het voorwerk en vooral de categorie (62 van de 390 seconden
bij 504 voertuigen).

## Geprobeerd en afgevallen: twee exemplaren van het model naast elkaar

Twee of drie exemplaren van het detectiemodel tegelijk laten rekenen op de videokaart werkt niet met DirectML: de
verwerking stopte na ruim 20 seconden met een fout van de videokaart ("80004005 Unspecified error"), bij drie
exemplaren sloot Python hard af. Vaker van beurt wisselen tussen de draden (0,5 in plaats van 5 ms) maakte het met
één exemplaar 6 tot 12% trager. Beide zijn teruggedraaid.

## Categorie in grotere porties (24 december 2026)

De extra uitsnedes gingen per voertuig apart door de beeldmodellen, dus in porties van hooguit vier. Nu gaan de
extra uitsnedes van vier voertuigen samen, en op een videokaart krijgt het grote beeldmodel 16 uitsnedes per keer
in plaats van 4. Controle in de rekenomgeving (A15, 68 voertuigen): categorie, zekerheid en twijfel van elk
voertuig exact gelijk; de categorie kostte 67 in plaats van 103 seconden.

Gemeten op de pc met RTX 3090 Ti (720p-video, 504 tellingen): de categorie kost 29 in plaats van 62 seconden.
Het totaal komt op 372 seconden voor 24:56 beeld: 4,1 keer zo snel als afspelen (zonder het laden van de modellen),
dus een uur beeld in ruim 14 minuten. Alle 526 passages zijn in elk veld identiek, ook categorie, zekerheid en
twijfel, en alle 1.531 bewaarde beelden zijn exact gelijk.

## Stand en wat nog open is

- Beeld van 25 tot 30 beelden per seconde: het doel van vier keer afspelen is op de RTX 3090 Ti gehaald (één meting
  op 720p; een paar procent verschil tussen runs is ruis van de pc).
- De 1080p-testvideo heeft 38 beelden per seconde en komt op 3,0 keer. Per beeld is dat even snel; er zijn alleen
  meer beelden per seconde video.
- De videokaart is tijdens het tellen rond 40% bezet. Meer eruit halen vraagt meerdere beelden per keer door één
  exemplaar van het model (het model moet daarvoor opnieuw worden omgezet); niet gedaan.

## Voorbereiding onthouden en twee video's tegelijk (25 december 2026)

**Voorbereiding onthouden.** De klokmeting en de beoordeling van lastig beeld (beide modellen op 60 plekken) hangen
alleen af van het videobestand, de tellijnen en de instellingen. De uitkomst blijft bij het project
(`Project.voorwerk`); bij opnieuw verwerken van dezelfde video vervalt die stap. Verandert het bestand, een tellijn
of een instelling, dan wordt opnieuw gemeten.

**Twee video's tegelijk** (`verkeerstelling/tegelijk.py`). Twee modellen in één proces lopen op DirectML vast, twee
losse processen niet. Gemeten op de RTX 3090 Ti met twee video's naast elkaar: samen 592 seconden in plaats van 723
na elkaar (18% eerder klaar), geen fout van de videokaart, alle passages identiek; het geheugen van de videokaart
piekte op 9 GB. Het hoofdprogramma start per video `Verkeerstelling.exe --verwerk <video>` en leest de voortgang
mee uit de projectmap. Een video die naast een andere mislukt (bijvoorbeeld te weinig videogeheugen), wordt daarna
nog één keer alleen verwerkt. Zonder videokaart blijft het één video tegelijk. Controle in de rekenomgeving: een
dag- en een nachtstuk na elkaar en naast elkaar verwerkt, alle tellingen met al hun velden en alle bewaarde beelden
exact gelijk.

Nog niet getest: het starten van het tweede proces vanuit het gebouwde programma op Windows.
