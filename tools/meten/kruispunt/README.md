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
- Rotondes: zie hieronder; daar is 98% nog niet gehaald.

## Voorwaarden voor de lijnen

- Elke plek waar verkeer het kruispunt op of af rijdt heeft een armlijn nodig.
- Lijnen van armen die naast elkaar liggen sluiten op elkaar aan; door een gat kan een voertuig ongezien afslaan.
- Een weg die vlak langs een armlijn loopt maar niet bij het kruispunt hoort, kan valse tellingen geven.

## Rotondes (18 december 2026)

Beelden: rotonde Best (camera 120, 1080p kleur, lage bitrate, kijkt vanaf de zuidelijke toeloop; drie armen W, Z, O)
en rotonde Heerlen D (camera 4, 720p zwart-wit). Lijnen staan in `kbasis.py`.

| fragment | rol | geteld | per armlijn gelijk aan gewone telling | begin of eind geschat | oordeel |
|---|---|---|---|---|---|
| rbe (26 nov 15:00, 5 min) | ontwikkelen | 78 | W 65/67, Z 61/62, O 16/16 | 13 | n.v.t. |
| rbd (26 nov 14:30, 5 min) | blind, daarna hersteld | 83 | W 68/69, Z 67/67, O 15/15 | 21 | ca. 76 echte bewegingen, dus ca. 7 te veel |
| rbf (26 nov 14:00, 10 min) | blind | 155 | W 128/133, Z 122/122, O 25/25 | 37 | ca. 140 echte bewegingen, dus ca. 15 te veel |
| rbg (28 nov 13:00, 10 min, zon) | blind | 174 | W 153/171, Z 132/135, O 34/34 | 34 | ca. 170 echte bewegingen, dus ca. 4 te veel |
| hla (Heerlen, 5 min) | blind | 180 | n.v.t. | 94 | noordarm niet in beeld |

Wat de nakijkbladen laten zien:

- Bewegingen die van armlijn tot armlijn zijn gevolgd (ruim drie kwart op Best) hadden op de nagekeken bladen
  steeds de juiste herkomst en bestemming.
- De fouten zitten in de halve ritten. Een voertuig dat achter het middeneiland langs rijdt raakt zijn kader
  kwijt; het vervolg krijgt een nieuw kader, soms pas vlak voor de armlijn, soms als tweede kader op hetzelfde
  voertuig dat daarna op een geparkeerde auto in de zijstraat blijft hangen. Dat geeft dubbeltellingen met een
  geschatte herkomst. Na de blinde meting op rbf is een deel hiervan hersteld (155 -> 151); niet opnieuw blind gemeten.
- Fietsers op het fietspad langs de rotonde kruisen maar één armlijn en krijgen een geschatte bestemming.
- Heerlen: ritten over de verre kant van de rotonde worden goed aaneengeknoopt, maar de noordarm ligt achter de
  beplanting van het middeneiland. Verkeer van en naar die arm krijgt een geschat eind (W -> N wordt 'W -> O?').
  Met één camera is die rotonde niet te meten.

Na de blinde metingen hersteld (en dus niet meer blind): een tweede kader op een al gevolgd voertuig bij de armlijn
vervalt, ook als het hoofdspoor pas later afloopt (een rit wacht op een lopend spoor dat op hetzelfde voertuig
ligt). Daarmee: rbf 147 (was 155), rbg 170 (was 174), rbd 82, rbe 76. Van de overgebleven tellingen met een geschat
begin of eind (rbf 29, rbg 30) is ruim een derde fietser of voetganger op het fietspad.

Het aantal 'echte bewegingen' is afgeleid uit de lijnkruisingen van de gewone telling (elk voertuig kruist twee
armlijnen); een onafhankelijke handtelling per beweging is voor de rotonde nog niet gemaakt.

Conclusie: op de rotonde is 98% per beweging nog niet aangetoond. Nodig: een standpunt waarbij alle armen en de
hele rijbaan rond het eiland in beeld zijn (hoger, of twee camera's), of het volgen achter het eiland verder
verbeteren. Camera 28 (kruispunt) is na deze wijzigingen ongewijzigd: k28c 109, k28d 121 tellingen.

### Blinde meting met nakijken per beweging: rbh (Best, 25 nov 12:00-12:05, bewolkt)

Stuk niet gebruikt voor ontwikkelen. De tool telde 68 bewegingen; alle 68 zijn op de nakijkbladen bekeken.

| | aantal |
|---|---|
| geteld door de tool | 68 |
| van armlijn tot armlijn gevolgd (geen twijfelvlag) | 53, op beeld alle 53 juiste herkomst en bestemming |
| begin of eind geschat (door de tool gemarkeerd) | 15 |
| waarvan fietser/voetganger op het fietspad (kruist één lijn) | 4 |
| waarvan echt voertuig, geschatte kant niet na te gaan (2 reden al bij het begin van het stuk) | 6 |
| waarvan vals of dubbel | 5 |
| gemist (lijnkruising zonder beweging) | 0 tot 2 (niet zeker vast te stellen) |

De 5 valse of dubbele: 2 keer een kader dat na een paar beelden zonder waarneming naar een bord in de zijstraat
versprong (de rechte lijn ertussen kruiste de W-lijn), 1 tweede kader op hetzelfde voertuig in de W-straat, 1
waarschijnlijk tweede helft van een al getelde auto, en 1 bestelbus die de rotonde rond reed (W terug naar W) en
als twee bewegingen is geteld.

Echte bewegingen dus ongeveer 63 tot 65; de tool zat blind 5 te hoog (ca. 8%). Geen enkele fout zat in een
beweging zonder twijfelvlag. Na de meting hersteld: een spoor wordt geknipt waar het kader na een gat op iets
stilstaands terechtkomt (`_split`). Daarmee telt de tool op dit stuk 66 (de twee versprongen kaders zijn weg);
niet opnieuw blind gemeten. Camera 28 ongewijzigd (108 en 121).

Stand rotonde Best: van elke 100 getelde bewegingen zijn er ruim 80 volledig gevolgd en juist; de rest is
gemarkeerd als geschat en bevat de fouten. 98% per beweging is hier dus nog niet gehaald.

### Tweede blinde meting met nakijken: rbi (Best, 25 nov 12:05-12:10)

Gemeten na het herstel uit rbh. De tool telde 89 bewegingen; de eerste 80 zijn op de nakijkbladen bekeken.

| | aantal (van de 80 bekeken) |
|---|---|
| zonder geschat begin of eind | 67, op beeld alle juist |
| fietser of scooter op het fietspad, geschat | 3 |
| echt voertuig, geschatte kant niet na te gaan | 2 |
| vals: kader op een geparkeerde auto bij de W-arm (of de O-arm) dat één lijn kruist | 8 |

Blind dus ongeveer 10% te veel, weer uitsluitend in gemarkeerde bewegingen. Gemist: geen gevonden (lijnkruisingen
Z 70/70, O 14/16 waarvan 1 vals, W niet bruikbaar door de geparkeerde auto's op de lijn).

Na de meting hersteld: een halve rit die 6 s of langer duurde en voor 70% stilstond telt niet (`_mostly_parked`).
Daarmee rbi 85 (5 van de valse weg, 3 à 4 over), rbh 65, rbf 146, rbg 169; camera 28 ongewijzigd. Niet opnieuw
blind gemeten: daarvoor is een nieuw stuk nodig.

Les voor het instellen: een armlijn in een straat met geparkeerde auto's vlak langs de rijbaan geeft valse halve
tellingen. Leg de lijn waar geen geparkeerde auto's binnen een autolengte staan, of kies een standpunt dat de arm
van dichterbij ziet.

### Derde blinde meting: rbj (Best, 27 nov 11:00-11:05, zon)

Gemeten na al het herstel hierboven. De tool telde 75 bewegingen (69 motorvoertuigen, 6 fietsers/voetgangers).

| | aantal |
|---|---|
| zonder geschat begin of eind | 63; 20 op beeld bekeken, alle juist |
| motorvoertuig met geschatte kant | 7: 2 reden al bij het begin van het stuk, 5 echte voertuigen waarvan één kant niet is gezien |
| fietser/voetganger met geschatte kant | 5, waarvan 1 fietser dubbel |
| vals of dubbel motorvoertuig | geen gevonden |
| lijnkruising van de gewone telling zonder beweging | 3 (W, O en Z elk 1): mogelijk gemist, niet zeker vast te stellen |

Per armlijn: W 63 van 67 gelijk aan de gewone telling, Z 59 van 60, O 18 van 20. Dit is de eerste blinde meting op de
rotonde zonder aangetoonde valse of dubbele motorvoertuigen. Open blijft: de 3 mogelijke missers (hooguit 4%) en de 5
voertuigen met een geschatte herkomst of bestemming (7%). Daarmee is 98% per beweging nog niet bewezen, maar de
grote foutenbron (geparkeerde auto's bij de W-arm, kaders rond het middeneiland) is weg.

Nagekeken op 21 december: de 3 lijnkruisingen zonder beweging zijn geen gemiste voertuigen (een voetganger bij O, een
vrachtwagen die al als W → Z was geteld, en een tweede kader op een auto die al als Z → W was geteld). Van de
geschatte bewegingen bleken er 2 een dubbeltelling (twee verschoven kaders op één auto bij de O-arm) en had er 1 de
verkeerde herkomst (O in plaats van W: de auto kwam achter het eiland vandaan). De eerdere regel "geen vals of dubbel
motorvoertuig" klopte dus niet. Hersteld: twee kaders op hetzelfde voertuig die vlak na elkaar dezelfde lijn kruisen
tellen één keer; een kader dat op een gevolgd voertuig ontstaat en meteen de lijn kruist vervalt. Het stuk telt nu 73.

### Vierde blinde meting, elke beweging nagekeken: rbm (Best, 27 nov 11:05-11:10, zon)

Vers stuk (de tweede helft van dezelfde opname als rbj, niet eerder bekeken). De tool telde 57 bewegingen: 44
motorvoertuigen, 11 fietsers/bromfietsers en 2 voetgangers. Alle 57 zijn op beeld nagekeken; de 4 lijnkruisingen die
alleen de gewone telling zag, zijn geen gemiste voertuigen (samengevoegd kader, voetganger, een auto die langs de
W-lijn schampte en een auto die wel is geteld).

Motorvoertuigen, echt aantal 38:

| beweging | echt | juist geteld | gemist | verkeerde beweging | te veel |
|---|---|---|---|---|---|
| W → Z | 18 | 18 | 0 | 0 | 2 (tweede kader op een pick-up; tweede helft van een auto) |
| Z → W | 15 | 15 | 0 | 0 | 2 (tweede kader op een auto; samengevoegd kader van bestelbus en auto) |
| O → W | 2 | 2 | 0 | 0 | 0 |
| W → W (rondje) | 2 | 0 | 0 | 2 | 2 |
| O → Z | 1 | 0 | 0 | 1 | 0 |
| totaal | 38 | 35 (92,1%) | 0 | 3 | 6 |

Alle 9 fouten zitten in bewegingen die de tool zelf markeert (geschat begin of eind, of twee stukken gekoppeld); de
31 ongemarkeerde motorvoertuigen zijn alle juist. De twee bestelbussen die een heel rondje reden (W op, rond het
eiland, W af) telden elk als twee halve ritten. De auto O → Z raakte halverwege zijn kader kwijt aan de auto voor hem;
de tool schatte W als bestemming en telde het vertrek over Z nog eens los.

Hersteld na deze meting:

- Wie over een arm het kruispunt op rijdt, tot voorbij het midden komt en na minstens 3 s over dezelfde arm vertrekt,
  is één beweging met dezelfde herkomst en bestemming (reden "gekeerd op het kruispunt").
- Een kader dat ineens anderhalf keer zo breed of hoog is als in de beelden eromheen (het model trok één kader om
  twee voertuigen) telt niet mee voor de rijlijn; het midden van zo'n kader verspringt en kruiste hier twee keer
  ten onrechte de W-lijn.

Op dit stuk daarna 40 motorvoertuigen geteld, 37 van 38 juist (97,4%), 2 te veel. Eerdere stukken: rbh 63, rbg 162,
rbj 74, rbi 84, rbe 74, rbd 81, rbf 145; camera 28 ongewijzigd (107 en 121).

Geprobeerd en weer verwijderd: een regel die een spoor knipt als het blijft hangen terwijl een nieuw spoor met het
voertuig verder rijdt (de kaderwissel bij de auto O → Z). Die loste dit voorbeeld op (38 van 38), maar sloeg ook aan
op auto's die voorrang verlenen en liet op rbe een juist getelde auto vallen. Niets missen gaat voor.

### Vijfde blinde meting, elke beweging nagekeken: rbk (Best, 28 nov 08:30-08:35, lage zon)

Ongebruikt stuk, gemeten na het herstel hierboven. De tool telde 39 bewegingen: 35 motorvoertuigen en 4
fietsers/voetgangers. Alle 39 zijn nagekeken, de zes drukke momenten beeld voor beeld.

| | aantal |
|---|---|
| echte motorvoertuigen (na te gaan) | 28, plus 1 dat bij het eind van het stuk nog op de rotonde reed |
| juiste beweging | 28 van 28 |
| gemist | 0 |
| verkeerde beweging | 0 |
| te veel | 6 |

Per beweging: Z → W 16 van 16, W → Z 9 van 9, O → W 3 van 3. De 6 te veel: een aanhanger achter een bestelbus die
apart telde (niet gemarkeerd), twee keer een tweede kader op een auto bij de W-arm, en drie keer een auto waarvan
de binnenkomst en het vertrek als twee losse halve ritten telden omdat het spoor rond het eiland brak en de helften
niet aan elkaar werden gekoppeld (alle vijf gemarkeerd als geschat).

### Stand na vijf blinde metingen op Best

Gemist: in geen enkele meting aangetoond. Verkeerde beweging: 0 tot 3 per stuk, alleen bij gemarkeerde bewegingen.
Te veel: 5 tot 20% per stuk, bijna altijd gemarkeerd. De eis (98% juist en hooguit 2% te veel) is voor "niets missen"
en "juiste beweging van ongemarkeerde voertuigen" gehaald, voor "te veel" niet. De resterende fout heeft één oorzaak:
het volgen breekt als een voertuig achter het middeneiland langs rijdt, en de helften worden daarna niet altijd goed
aan elkaar gekoppeld. Losse regels verschuiven die fout alleen (zie de verwijderde regel hierboven); de koppeling
van sporen rond het eiland moet anders, bijvoorbeeld op uiterlijk van het voertuig in plaats van alleen op plaats.

### Vaste kaders: het middeneiland als "voertuig" (22 december)

Koppelen op uiterlijk is geprobeerd en werkt op deze beelden niet. Proef met 222 volledig gevolgde voertuigen
(uitsnede vóór het eiland tegen uitsnede erna, kandidaten binnen 20 s): een kleurhistogram vindt het juiste voertuig
in 31% van de gevallen, het beeldmodel van de tool (CLIP ViT-B/16) in 16%; toeval is ongeveer 14%. Het aanzicht
draait van voor naar achter en het beeld is overbelicht. Ook koppelen langs geleerde rijlijnen is geprobeerd en
verwijderd: het knoopte auto's die vlak achter elkaar rijden aan elkaar, waardoor een echte auto wegviel.

De echte oorzaak bleek iets anders: het detectiemodel ziet het middeneiland zelf als zwak voertuig (score rond
0,08, in 8 tot 68% van de beelden, steeds op precies dezelfde plek). Een spoor van een auto die erachter langs
rijdt blijft aan dat kader hangen en springt daarna op de volgende auto. Herstel: `kruispunt.Clutter` leert uit
alle ruwe detecties welke kaders vast zijn (minstens 45 s op dezelfde plek, en zwak maar steeds terug, of in meer
dan de helft van de beelden zoals een geparkeerde auto). Een spoor dat minstens 0,6 s stil op zo'n kader ligt,
wordt daar geknipt; een voertuig dat er alleen voorlangs rijdt niet. De detector levert in kruispuntstand kaders
vanaf score 0,05 (het volgen gebruikt ze pas vanaf 0,1).

Effect op de eerder volledig nagekeken stukken: rbm 53 naar 51 (de auto O → Z met de kaderwissel krijgt nu de
juiste beweging en telt niet meer dubbel), rbk 39 naar 36 (de aanhanger telt niet meer apart). Camera 28 blijft
107 en 121. Controle met `vergelijk.py` vóór en na op negen stukken: 11 passages van de gewone tellijn krijgen nu
wel een afslagtelling, 9 andere niet meer; de twee die op rbk zijn nagekeken waren een dubbele passage van de
gewone tellijn en een rit waarvan het vertrek nu met geschatte herkomst telt, geen gemist voertuig.

### Zesde blinde meting: rbn (28 november 08:35 tot 08:40)

Ongebruikt stuk (tweede helft van rb_k), gemeten na het herstel. Halverwege staat een file rond de rotonde achter
een lijnbus. De tool telde 38 bewegingen: 36 motorvoertuigen en 2 tweewielers. Alle 38 zijn nagekeken, de file
beeld voor beeld. Alle 71 passages van de gewone tellijn (W 34, Z 29, O 8) hebben een afslagtelling.

| | aantal |
|---|---|
| echte motorvoertuigen (na te gaan) | 33, plus 1 dat bij het begin van het stuk al op de rotonde reed |
| juiste beweging | 32 van 33 (97,0%) |
| gemist | 0 |
| verkeerde beweging | 1 |
| te veel | 2 |

De drie fouten zitten in de file en zijn alle gemarkeerd als geschat: een witte auto die 16 s op de O-arm wacht en
dan naar Z rijdt, telt als O → W (bestemming geschat) en zijn vertrek nog eens als W → Z; een donkere auto achter
de bus telt als twee halve ritten. De 30 ongemarkeerde motorvoertuigen zijn alle juist.

### Stand na zes blinde metingen op Best

Gemist: nooit aangetoond. Ongemarkeerd is juist. Te veel: was 5 tot 20% per stuk, in de zesde meting 6% (2 op 33).
De eis van 98% juiste beweging en hooguit 2% te veel is dus nog niet gehaald; wat rest zijn voertuigen die lang
stilstaan in een file op de rotonde en waarvan het spoor in stukken breekt.


### Geprobeerd na de zesde meting, zonder winst (23 en 24 december)

- Hogere invoerresolutie (960, 1280) voor YOLOX-S, -M en -X: meer losse kaders, meer passages zonder afslagtelling.
- Zwaarder model op 640 (YOLOX-X): ziet het middeneiland bijna niet meer als voertuig (1,5% van de beelden tegen
  39%), maar verliest grote voertuigen aan de beeldrand eerder: camera 28 105 in plaats van 107.
- YOLOX-S bijtrainen met YOLOX-X als voorbeeld op 25.196 beelden van 540 camera's (drie runs): de gewone tellijn
  mist dan meer (28 tot 38 van 3.390 tegen 19) en het eilandgedrag wordt niet overgenomen.
- Stilstaand spoor niet laten overspringen op een passerend voertuig: geen effect.

Er is dus geen route naar volautomatisch 98% op deze rotonde aangetoond. Gekozen (24 december): opleveren met
nakijken van de gemarkeerde bewegingen; de werkwijze staat in de README in de hoofdmap.

### Zevende blinde meting: rbo (26 november 08:00 tot 08:05, schemer)

Laatste ongebruikte stuk (eerste helft van rb_l). Schemer, koplampen aan, lichtvlekken op nat wegdek, file op de
W-afrit. De tool telde 60 bewegingen, 37 gemarkeerd. Waarheid bepaald met tijd-plakken per armlijn (`kslit.py`) en
de drukke stukken beeld voor beeld; dit is geen volledig onafhankelijke handtelling.

| | aantal |
|---|---|
| echte motorvoertuigen (na te gaan) | 45 |
| juiste beweging | 41 van 45 (91,1%) |
| gemist | 1 |
| verkeerde beweging | 3 |
| te veel | 8 |
| niet meegeteld in de beoordeling | 8: 2 auto's die bij het begin al op de rotonde reden, 3 tweewielers, 3 voetgangers |

- Gemist: een donkere auto komt rond beeld 960 uit W, rijdt om het eiland en verlaat de rotonde weer over W
  (beeld 1174). Het spoor dat hem draagt begon als vast kader op het eiland; hij krijgt geen eigen beweging.
- Verkeerd: W (4127) terug naar W telt als W → Z, aan elkaar geknoopt met een latere auto (gemarkeerd "gekeerd");
  O (4779) → Z telt als O → W (gemarkeerd); W (7340) → Z telt als O → Z en is niet gemarkeerd.
- Te veel: acht halve ritten naar W met geschatte herkomst, alle gemarkeerd.
- Van de 23 ongemarkeerde bewegingen zijn er 22 juist.
- Z en O: elke passage in de tijd-plak heeft een telling. W: twee afritpassages (1010 en rond 5710) dragen geen
  eigen merkteken omdat de rit aan een andere afritpassage is gekoppeld.

Conclusie: wat overdag gold (niets gemist, ongemarkeerd is juist) geldt in de schemer niet. Rotondes in schemer
of donker helemaal nakijken.

### Herstel na de zevende meting (24 december, avond)

Oorzaak van de gemiste auto op rbo: het spoor begon op het vaste kader van het middeneiland. Het eind van dat stuk
schoof al mee met de auto waar het kader op oversprong, zodat begin en eind te ver uit elkaar lagen en het stuk
niet werd afgeknipt. Daarna bleef het kader in de W-arm hangen en sprong het op de binnenkomende auto over; de
regel "bleef in de straat hangen en schoof terug" gooide die binnenkomst weg.

- `Junction._stays`: een spoor dat op een vast kader begon, of er met zwakke score op lag, wordt daar geknipt als
  het ergens in dat stuk 0,6 s stillag (niet alleen begin tegen eind). Voor stukken midden in een spoor met hoge
  score blijft de oude toets gelden: de ruimere toets kostte daar op rbh een echte auto (W → Z, beeld 2742).
- Een binnenkomst na hangen in de straat telt wel als het spoor daarna tot voorbij het midden van het kruispunt
  rijdt (`_round_trip`).

Effect op 13 stukken (voor → na): rbo 60 → 61 (de gemiste auto telt nu als "W (terug)", gemarkeerd; W 4127 terug
naar W is nu juist), rbn 38 (O → W wordt het juiste O → Z), rbh 64 → 62 en rbi 85 → 84 (drie dubbele kaders op één
voertuig weg, op beeld nagekeken), rbj 77 → 76, rbe 75 → 76, rbm 51, rbk 36, rbd 78, rbg 167, rbf 144, camera 28
107 en 121. Op rbo blijft het 41 van 45 juist, 3 verkeerd en 8 te veel; gemist 0.

### Achtste blinde meting: rbp (26 november 08:05 tot 08:10)

Het allerlaatste ongebruikte stuk (tweede helft van rb_l), gemeten na het herstel. Lichter dan rbo, schoolspits
met veel fietsers. 90 bewegingen: 69 auto's, bussen en vrachtwagens, 21 tweewielers en voetgangers. Nagekeken met
tijd-plakken per armlijn; niet elke auto is van begin tot eind gevolgd, dus dit is een telling per arm en per
beweging, geen handtelling per voertuig.

| beweging | op beeld | geteld |
|---|---|---|
| Z → W | 25 | 32 |
| Z → O | 3 | 3 |
| W → Z | 23 | 24 |
| O → Z | 6 | 7 |
| O → W | 2 | 3 |
| samen | 59 | 69 |

- Gemist: niet aangetoond. Elke autopassage in de tijd-plakken van W, Z en O hoort bij een telling.
- Te veel: ongeveer 10 op 59 (17%), vooral halve ritten naar W met geschatte herkomst.
- Verkeerd: minstens 1. Een bus uit Z naar W telt als O → W (samengevoegd met een auto die tegelijk uit O kwam) en
  is niet gemarkeerd.

Alle stukken van Best zijn nu gebruikt; een volgende blinde meting vraagt nieuwe beelden.


### Minder te veel tellen (25 december)

Drie herstellen in `kruispunt.py`, gemeten op 14 gebruikte stukken (camera 28 blijft 107 en 121; elke weggevallen
telling is op beeld nagekeken en was een echte dubbele):

- `_twin`: een tweede kader op hetzelfde voertuig (fietser als persoon én als fiets, auto met een extra kader) dat
  binnen een seconde op dezelfde plek over dezelfde armlijn gaat, is geen eigen halve rit.
- Overlappende halve ritten worden gekoppeld als het vertrek verder op de route ligt (`_fits`), en van een
  binnenkomst die op een vast ding blijft liggen telt het moment van stilvallen (`_still_since`).
- Afgevallen: ritten strikt op volgorde van tijd afhandelen (loste één fout op en maakte een andere).

Uitkomst: rbo 61 → 58 (43 van 45 juist, 5 te veel, was 41 en 8), rbp 90 → 88, rbk 36 → 33 (ideaal), rbm 51 → 49
(twee fietsers die dubbel telden), rbg 167 → 165, rbj 76 → 75.

### Negende blinde meting: vier nieuwe stukken (rbq, rbr, rbs, rbt)

Nooit eerder gebruikt, van andere bronbestanden van camera 120: rbq 27/11 07:58 (schemer, ochtend), rbr 28/11
16:50 (schemer die overgaat in donker), rbs 26/11 10:30 en rbt 27/11 13:30 (dag). Nagekeken met tijd-plakken per
armlijn en beeldbladen op de onduidelijke plekken; tweewielers en voetgangers en voertuigen die bij begin of eind
van het stuk al op de rotonde waren tellen niet mee.

Deze meting vond een nieuwe oorzaak van MISSEN, ook overdag: rijdt een auto over een arm weg en komt er binnen een
paar tellen een andere over dezelfde arm binnen, dan springt het kader over. De regel "sprong over dezelfde arm"
gooide daarna de rest van het spoor weg, dus ook de volledige rit van de tweede auto. Herstel (`HOP_KEEPS_REST`):
volgt het spoor na de sprong een voertuig tot het over een andere arm wegrijdt, dan is dat een eigen rit. Camera 28
blijft 107 en 121. Op de nieuwe stukken komen 5 tellingen bij (rbt 1, rbq 1, rbr 1, rbs 2); de vier die op beeld
zijn nagekeken zijn echte auto's. Op drie oude dagstukken komen er 6 bij, alle op beeld bekeken: rbd 1930, rbg 13020
en rbf 6094 zijn echte auto's die eerder ontbraken, rbg 5582 waarschijnlijk ook, rbg 3988 is niet uit te maken en
rbf 5178 (O → Z) is onterecht. Daarom krijgt een rit die met zo'n sprong begint de reden "spoor onderbroken", zodat
hij bij het nakijken langskomt.

| stuk | licht | voertuigen | gemist vóór / na herstel | juiste beweging | verkeerd | te veel |
|---|---|---|---|---|---|---|
| rbq | schemer | 37 | 1 / 0 | 35 (95%) | 2 | 4 (11%) |
| rbt | dag | 56 | 1 / 0 | 56 | 0 gezien | 3 (5%) |
| rbs | dag | 45 | 0 / 0 | 45 | 0 gezien | 8 (18%) |
| rbr tot beeld 5200 | schemer | 39 | 0 / 0 | 38 | 1 | 5 (13%) |
| rbr vanaf beeld 5200 | donker | ca. 15 | zie onder | | | |

- Alle fouten en dubbelen op rbq, rbt en het schemerdeel van rbr staan bij gemarkeerde bewegingen.
- rbr wordt halverwege donker (helderheid 53 → 35; onder 45 schakelt de app naar het nachtmodel). Met de volledige
  verwerking (`pipeline.run`, YOLOX-M in het donkere deel) ontbreken daar ongeveer 5 van de 9 auto's W → Z; met
  alleen het dagmodel 7. In het donker is de afslagtelling op deze rotonde dus niet bruikbaar.
- rbs: de 8 te veel zijn halve ritten Z → W die achter het eiland niet aan elkaar zijn gekoppeld (bestemming
  geschat plus herkomst geschat), alle gemarkeerd.
- Stukken en detecties: projectmap `testbeelden/rotonde-best/` (rbq t/m rbt, `bron.txt`).
