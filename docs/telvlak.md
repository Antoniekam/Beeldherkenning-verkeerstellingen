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

**Kanttekening.** De grenzen hierboven zijn op deze zelfde stukken gekozen, dus de tabel is geen blinde meting. De blinde
meting staat hieronder. Een voertuig dat aan één kant van de lijn
helemaal niet gezien is, vindt het telvlak niet.

## Blinde meting (23 december 2026)

Zes stukken die nergens voor afstelling zijn gebruikt, samen 453 voertuigen. Ze zijn met het oog geteld uit het
tijd-plak-beeld van de tellijn, zonder uitkomst van de tool. Camera 54 en 122 zijn eerder bij het afstellen of
uitproberen gebruikt, maar met een ander tijdvak; de drie buitenwegen zijn nieuwe camera's.

| Stuk | Voertuigen | 1.6.0 gemist / dubbel | Vangnet e.d. (PR 20) | Met telvlak (PR 21) |
| --- | --- | --- | --- | --- |
| Camera 122, 10.45 uur | 134 | 13 / 3 | 13 / 2 | 12 / 2 |
| Camera 122, 11.45 uur | 149 | 10 / 0 | 10 / 0 | 9 / 0 |
| Camera 54, avondspits, verre rijbaan | 85 | 2 / 1 | 0 / 0 | 0 / 0 |
| Drie buitenwegen | 85 | 0 / 17 | 0 / 3 | 0 / 3 |
| Samen | 453 | 25 / 21 | 23 / 5 | 21 / 5 |

Geteld: 94,5% met 1.6.0, 94,9% met PR 20 en 95,4% met PR 21. Dubbel: 4,6%, 1,1% en 1,1%. Geen verkeerde rijrichting,
geen valse telling. **De 98% is op dit beeld niet gehaald.** Alle 21 gemiste voertuigen rijden op de verre rijbaan van camera 122,
de meeste achter een vrachtwagen op de voorste rijbaan. Het telvlak vond er daar 2. Bij de rest is meestal maar aan
één kant van de lijn een stuk spoor, en dan heeft het telvlak niets om te verbinden.

Klasse op de drie buitenwegen (met de echte verwerking): 83 van 85 goed, 84 van 85 in de NDW-indeling. Het gaat bijna
alleen om personen- en bestelauto's; over vrachtwagens zegt deze meting niets. PR 20 en 21 veranderen het klassemodel niet.

De handtelling van camera 122 om 11.45 uur is na de eerste vergelijking met twee auto's aangevuld, omdat ze op het beeld duidelijk
te zien waren. Een extra telling telt als dubbel als ze in het tijdvak van een al geteld voertuig valt.

Nameten: `python tools/meten/telling/blind.py b122a b122b r19 r192 r194 b54:yolox_m` en, met klassen,
`python tools/meten/telling/echt3.py r19 r192 r194`.

## Wat is afgevallen

- **Een voertuig pas tellen als het een stuk voorbij de lijn is.** Op 14 stukken met 2.869 tellingen zou de eis van een
  halve kaderhoogte ongeveer 52 echte voertuigen kosten en maar 7 van ongeveer 37 dubbele tellingen weghalen.
- **Verbinden zonder te kijken of er iets voor langs reed.** Dan ontstaan ook combinaties van twee verschillende
  voertuigen, van een verkeersbord, of van losse kaders op een fietser.

Nameten: `python tools/meten/telling/telvlak.py --beeld dcca` (maakt ook een blad met beelden per gevonden voertuig).
