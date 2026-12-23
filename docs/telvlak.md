# Telvlak rond de tellijn

De teller telt een voertuig als zijn spoor de tellijn kruist. Rijdt een auto precies op dat moment achter een bestelbus
of vrachtwagen langs, dan breekt het spoor: één stuk houdt vóór de lijn op, een nieuw stuk begint erachter, en geen van
beide kruist de lijn. Zo'n auto werd gemist. Ook in de handtellingen ontbrak hij, omdat die uit modeltellingen zijn
gemaakt.

`verkeerstelling/telvlak.py` kijkt na afloop naar het gebied rond de lijn en verbindt zulke stukken. Alleen overdag en
niet in de kruispuntstand (die heeft een eigen koppeling). Elke telling die zo ontstaat krijgt de twijfelvlag
"verborgen achter een ander voertuig op de tellijn", zodat iemand hem kan nakijken.

## Wanneer worden twee stukken verbonden?

1. Beide stukken zijn minstens drie keer gezien en zelf niet geteld. Ze liggen aan weerszijden van de lijn, en de
   verbinding kruist het getekende stuk van de lijn.
2. Het tweede stuk begint waar het eerste dan zou zijn: hooguit 2,5 kaderhoogte ernaast, zelfde rijrichting, hoogte
   tussen de helft en het dubbele.
3. Een ander voertuig dat dichter bij de camera staat, reed er in de tussentijd voor langs. De onderbreking duurt
   hooguit 1,5 seconde, of 2,2 seconden als het voertuig vrijwel helemaal schuilging. Zonder zo'n voertuig ervoor mag het alleen
   als het tweede stuk vrijwel exact in het verlengde ligt (een kwart kaderhoogte).
4. Geen van beide stukken is een los kader op een voertuig dat al geteld is.
5. Elk stuk wordt hooguit één keer gebruikt; de beste combinatie gaat voor.

## Uitkomst

Gemeten op 23 december 2026 op de 19 stukken met een handtelling. Het telvlak vond op vijf stukken samen negen voertuigen.
Alle negen zijn op beeld nagekeken: het zijn echte voertuigen die niet geteld waren. Op de andere veertien stukken
veranderde er niets. Er kwam nergens een dubbele of valse telling bij. De negen zijn aan de handtellingen toegevoegd.

| Stuk | Voertuigen (aangevuld) | Geteld zonder | Geteld met | Dubbel zonder | Dubbel met |
| --- | --- | --- | --- | --- | --- |
| A15, dcca | 486 | 483 | 485 | 6 | 6 |
| A15, dccb | 395 | 390 | 394 | 1 | 1 |
| Aquaduct, s6mm | 329 | 328 | 329 | 7 | 7 |
| Camera 26, d26a | 154 | 152 | 153 | 3 | 3 |
| Weg achter reling, f01b (met vangnet) | 52 | 51 | 52 | 4 | 4 |

Op dcca en d26a is het resterende verschil
van één een voertuig dat met de verkeerde rijrichting geteld is.

**Kanttekening.** De grenzen hierboven zijn op deze zelfde stukken gekozen, dus de tabel is geen blinde meting. Blind
nagegaan op camera 122 (twee stukken van 2 minuten, 312 tellingen, niet gebruikt bij het instellen): één extra
voertuig gevonden, en dat was echt. Dat is te weinig om een percentage te noemen. Er is daar geen handtelling gemaakt,
dus hoeveel verborgen voertuigen er nog gemist worden is niet bekend. Een voertuig dat aan één kant van de lijn
helemaal niet gezien is, vindt het telvlak niet.

## Wat is afgevallen

- **Een voertuig pas tellen als het een stuk voorbij de lijn is.** Op 14 stukken met 2.869 tellingen zou de eis van een
  halve kaderhoogte ongeveer 52 echte voertuigen kosten en maar 7 van ongeveer 37 dubbele tellingen weghalen.
- **Verbinden zonder te kijken of er iets voor langs reed.** Dan ontstaan ook combinaties van twee verschillende
  voertuigen, van een verkeersbord, of van losse kaders op een fietser.

Nameten: `python tools/meten/telling/telvlak.py --beeld dcca` (maakt ook een blad met beelden per gevonden voertuig).
