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

## Nog niet gemeten

De videokaart zelf. De rekenomgeving heeft er geen. De eerste stap is daarom de snelheidstest op een pc met
videokaart (RTX 3090 Ti) draaien. Pas met die uitkomst is te zeggen of het kwartier gehaald wordt, en of er meer
nodig is (bijvoorbeeld beelden zonder beweging overslaan; dat verandert de telling mogelijk wel en moet dan eerst
tegen de handtellingen gemeten worden).
