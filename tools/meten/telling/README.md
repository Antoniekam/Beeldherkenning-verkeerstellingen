# Telnauwkeurigheid meten

Hiermee is gemeten hoeveel voertuigen het programma telt ten opzichte van een handtelling.
De handtellingen staan in `handtelling/GT_<fragment>.json` (per voertuig: tellijn, beeldnummer, plek op de lijn, rijrichting).

## Kleine aanhanger: het soortenmodel kijkt naar het achterste kader (30 december 2026)

Na de regel hieronder bleven op de ReoLink aanhangers dubbel tellen. De teller ziet alleen kaders: twee kaders die
strak op elkaar aansluiten zijn een auto met aanhanger of twee voertuigen vlak achter elkaar, en daar durft hij alleen
samen te voegen als het samenvoegmodel het ook vindt (binnen 2 seconden) of als hij al weet dat ruimte tussen
voertuigen op deze plek te zien is. Op de ReoLink-bestanden van vijf minuten is dat laatste vaak nog niet bekend, en
het samenvoegmodel gaf de paren daar 2 tot 82%.

Nieuw is een stap na het tellen (`pipeline.koppel_aanhangers`). De teller onthoudt elk paar dat aansluit volgens
`zelfde.coupled` maar dat hij niet samenvoegde (`Counter.towed_maybe`). Het soortenmodel bekijkt de uitsnedes van het
achterste kader (`Classifier.aanhanger`) en geeft een score:

- de beschrijvingen (`aanhanger_tekst.npz`, gemaakt door `tools/make_text_embeddings.py`): lijkt het beeld meer op een
  losse aanhanger dan op een voertuig;
- de bijgetrainde beeldlaag: de kans op de klasse "auto met aanhanger" (die klasse bevat ook losse aanhangers), voluit
  vanaf 0,2.

De score is het zwakste van de twee, gemiddeld over de uitsnedes. Vanaf 0,5 vervalt de achterste telling en krijgt het
voorste voertuig de klasse met aanhanger. Onder de 0,5 blijven beide tellingen staan, met de reden "mogelijk dubbel
geteld". De stap geldt niet in het donker, en niet in een stroom waar ook gewone auto's zo op elkaar aansluiten.

Meten: `python aanhanger_klein.py [--beeld] <fragment> ...` draait de echte verwerking op opgeslagen detecties en geeft
de telling met de stap uit en aan, plus elk beoordeeld paar met zijn score. `python paarpak.py <fragment>` maakt van elk
aansluitend paar een map met uitsnedes, `python paaruitleg.py <fragment>` zegt per paar wat teller en soortenmodel zien.
`reopak.py` zet ReoLink-bestanden klaar (kopiëren, detecties, paren).

### Uitkomst

Stukken met handtelling, echte verwerking, stap uit tegen stap aan (`python aanhanger_klein.py c10a c10b ...`):

| Beelden | Voertuigen | Gemist, uit | Gemist, aan | Dubbel of vals, uit | Dubbel of vals, aan |
|---|---|---|---|---|---|
| Alle 16 dagfragmenten (9 camera's) | 3.293 | 6 | 6 | 42 | 42 |

Op deze camera's verandert de telling niet. De stap beoordeelde er 14 paren (`c10a` 1, `c10b` 1, `dcca` 9, `dccb` 3),
allemaal twee losse voertuigen vlak achter elkaar op de snelweg. De hoogste score was 0,15; de rest 0,05 of lager. Geen
enkel echt voertuig is vervallen.

Trainingsbibliotheek (2.300 uitsnedes, een steekproef per klasse): van 700 personenauto's komt er 1 boven de 0,5, van
500 bestelauto's 2, van 150 vrachtwagens 1, van 150 trekkers met oplegger 1. Zonder de beschrijvingen met een cabine
(bestelauto met open laadbak, camper, bakwagen) waren het bij de bestelauto's 5. Zo'n voertuig moet daarnaast nog strak
achter een ander aansluiten om te vervallen; op de 3.293 voertuigen hierboven kwam die combinatie niet voor.

ReoLink, ontwikkeldeel (25 november 12:00 tot 16:00 en 26 november 08:45 tot 12:00, 87 bestanden, plus de vijf stukken
`rtd1` tot `rts2`; met het oog nagekeken): 8 aansluitende paren, alle acht een echte aanhanger. In alle acht noemde het
detectiemodel het achterste kader vrachtwagen en het voorste auto. Twee voegde de teller al samen, drie voegt de stap
samen (score 1,00: personenauto of SUV met open bagagewagen of witte gesloten aanhanger), drie blijven dubbel:

- `rtd2`: bestelbus met open aanhanger met zwart zeil. De beschrijvingen zien de aanhanger (0,97), de beeldlaag niet
  (0,06 tot 0,32). Score 0,16.
- `reo_1126_092654` en `reo_1126_114700`: een hoge gesloten aanhanger en een gele boedelbak, schuin van achteren gezien.
  Zonder dissel in beeld lijkt zo'n aanhanger op een bakwagen ("a box van with a cab"). Score 0,03 en 0,02.

Op deze stukken is de eis aan de beeldlaag verlaagd van 0,4 naar 0,2. Dat veranderde hier geen enkele uitkomst.

**Blinde meting, ReoLink-testdeel** (26 november 12:02 tot 17:17, 53 bestanden die nergens voor gebruikt waren, de
instelling lag vast in commit 5c7d9f0; elk paar met het oog nagekeken):

| | Stap uit | Stap aan |
|---|---|---|
| Tellingen | 4.700 | 4.693 |
| Aanhangers met een eigen kader | 10 | 10 |
| waarvan één telling | 2 | 9 |
| Onterecht samengevoegd (twee losse voertuigen als één) | 0 | 0 |

De zeven die de stap samenvoegt scoren 0,85 tot 1,00: bestelbus met open bagagewagen, met lage aanhanger met deksel, met
aanhanger met zeil en met plateauwagen, pick-up met aanhanger met zeil, SUV met witte gesloten aanhanger en met
huifaanhanger. Wat dubbel blijft is de gele boedelbak van achteren (score 0,14, wel met de reden "mogelijk dubbel
geteld"); het is zo te zien dezelfde combinatie als in het ontwikkeldeel, op de terugweg.

Wat deze meting niet zegt:

- Het zijn tien aanhangers van één camera op één dag. In die 53 bestanden zat geen enkel paar van twee losse voertuigen
  die zo op elkaar aansloten; dat de stap zulke paren met rust laat is gemeten op de snelwegstukken hierboven (14
  paren), niet op de ReoLink.
- Een aanhanger die geen eigen kader kreeg of niet strak aansloot komt in deze telling niet voor.
- In het donker geldt de stap niet. Geen van de 53 bestanden was donker.

Wat nog dubbel kan tellen: een gesloten aanhanger van achteren gezien, en een aanhanger waar de beeldlaag niets in ziet
(zeil over de lading). Volgende stap daarvoor: zulke uitsnedes als "auto met aanhanger" in de trainingsbibliotheek
zetten en de beeldlaag bijtrainen.

## Aanhanger als los kader (26 december 2026)

Op een ReoLink-camera vlak boven een tweestrooksweg (`reo08`, 2560 bij 1440, 15 beelden per seconde, schemer) telde
versie 1.9.0 een bestelbus met aanhanger twee keer. Het detectiemodel gaf de bus en de aanhanger elk een kader, en de
twee voetpunten kruisten de tellijn 2,1 seconde na elkaar. Het samenvoegmodel (`zelfde.py`) kijkt alleen naar paren die
binnen 2,0 seconde na elkaar kruisen, dus dit paar is nooit bekeken. Het aantal beelden per seconde speelt geen rol: de
teller rekent in seconden. Ook zonder die grens had het model niet samengevoegd (kans 8%, nodig is 97%): het is
getraind op camera's die van ver kijken, waar een combinatie binnen een seconde voorbij is.

Daarom is er een eigen regel voor een gekoppeld voertuig (`zelfde.coupled`, aangeroepen in `Counter._same_vehicle`):

- Van het moment dat het voorste kader de lijn kruist tot het achterste dat doet (hooguit 6 seconden later) liggen de
  twee kaders naast elkaar en strak tegen elkaar aan: hooguit 8% van de kaderbreedte ruimte, hooguit 40% over elkaar,
  op minstens 85% van de beelden.
- Het achterste volgt het spoor van het voorste, kruist de lijn op dezelfde plek en rijdt er recht achter (niet schuin
  ervoor in de strook ernaast).
- Het detectiemodel zag minstens één van de twee als vrachtwagen of bus. Een aanhanger heeft geen eigen klasse en wordt
  vrijwel altijd "vrachtwagen". Twee kaders die allebei personenauto zijn, worden niet samengevoegd maar krijgen de
  reden "mogelijk dubbel geteld (deel van het voertuig ervoor)".
- Kruisen de twee binnen 2 seconden na elkaar, dan moet ook het samenvoegmodel het voor minstens 80% eens zijn.
- De teller leert per stroom of ruimte tussen voertuigen daar te zien is. Kijkt een camera van ver langs de weg, dan
  verbergt elk voertuig de weg achter zich en sluiten ook de kaders van twee losse voertuigen op elkaar aan. De teller
  telt daarom de paren gewone auto's die na elkaar in dezelfde strook rijden. Pas na 15 zulke paren, waarvan hooguit
  één op de vijftig aansluit zoals een aanhanger, voegt de regel in die stroom ook paren samen die meer dan 2 seconden
  na elkaar kruisen. Tot die tijd voegt hij alleen samen binnen 2 seconden, met het samenvoegmodel erbij.

De telling die blijft is die van het trekkende voertuig. Die krijgt het kenmerk `aanhanger`; maakt het categoriemodel er
een personenauto of bestelauto van, dan wordt de klasse "Auto met aanhanger".

Gemeten met `python aanhanger.py <fragmenten>` (regel uit tegen regel aan, zelfde detecties, zonder telvlak en vangnet):

| Beelden | Voertuigen | Gemist, regel uit | Gemist, regel aan | Dubbel of vals, uit | Dubbel of vals, aan |
|---|---|---|---|---|---|
| Controlestukken `c10b`, `dccb`, `d26b` (niet gebruikt bij het afstellen van het samenvoegmodel) | 781 | 6 | 6 | 4 | 4 |
| Dertien dagfragmenten waarop het samenvoegmodel is getraind of afgesteld | 2.512 | 10 | 10 | 40 | 37 |
| Samen | 3.293 | 16 | 16 | 44 | 41 |

De regel voegt op deze stukken drie keer samen wat eerst dubbel telde, alle drie terecht (met het oog nagekeken): een
vrachtwagen met een aanhanger vol bouwmateriaal (`s61`), een kipper met een dieplader erachter (`s6mm`) en een pick-up
met een lange aanhanger op een kruispunt (`h28`). Twee paren die het samenvoegmodel al samenvoegde lopen nu via deze
regel (auto met caravan op `dcca`, bestelbus met aanhanger op `h27`). Er komen 9 tellingen bij met de reden "mogelijk
dubbel geteld" (63 tegen 54 op 3.293).

ReoLink (geen handtelling in deze map; elke samenvoeging met het oog nagekeken):

- `reo08`: de bus en de aanhanger worden samengevoegd. Vier andere opnamen uit het trainingsdeel (`reo0805`, `reo0830`,
  `reo1300`, `reo1500`, samen 405 tellingen): niets samengevoegd.
- De vijf stukken van de telmeting van 26 december waar een aanhanger dubbel telde (`rtd1` tot `rts2`, uit het
  testdeel). Op `rtd1` bleek een bestelbus met een gesloten aanhanger die in een halve seconde voorbijkomt net buiten de
  eerste versie van de regel te vallen (kaders 37% over elkaar, in de hoogte 40% naast elkaar, model 82%). De drie
  grenzen zijn daarop verruimd (30 naar 40%, 50 naar 35%, 90 naar 80%); `rtd1` is voor deze regel dus niet meer blind.
  Op de andere vier, blind: één dubbeltelling verdwijnt (`rts2`, pick-up met een aanhanger met graafmachine) en drie
  blijven staan: een personenauto of personenbus met een kleine aanhanger (`rtd2`, twee op `rtd3`). Die krijgen wel de
  reden "mogelijk dubbel geteld". Geen enkele onterechte samenvoeging.

Wat onderweg fout ging en nu is uitgesloten:

- Met een ruimere marge (20% van de kaderbreedte) werden op de A1 (`c10b`) twee vrachtwagens samengevoegd die een
  seconde na elkaar reden. De camera kijkt daar van ver langs de weg en de voorste verbergt de ruimte.
- Op de A15 (`dccb`) werd een personenauto samengevoegd met een bakwagen die schuin achter hem in de strook ernaast
  reed. Binnen 2 seconden beslist daarom het samenvoegmodel mee.
- Met de tellijn ver weg in het ReoLink-beeld (`python aanhanger.py --lijn "((1560,250),(1840,420))" reo08`) sluiten
  4 van de 72 paren gewone auto's op elkaar aan. De regel blijft daar uit, zoals bedoeld.
- Ook twee kaders samenvoegen die allebei personenauto zijn (waar ruimte aantoonbaar te zien is): dat kostte op de A1
  en de A15 vijf echte voertuigen (`c10b` 1, `dcca` 4) en loste op de ReoLink niets op. Niet ingebouwd.

Wat de regel niet doet:

- Bij een camera die van ver langs de weg kijkt en een combinatie die er langer dan 2 seconden over doet, blijft de
  dubbeltelling staan (de regel is daar uit omdat aansluiten er niets zegt).
- De eerste minuten van een opname, tot er 15 paren gewone auto's voorbij zijn, voegt de regel niets samen. Het paar
  krijgt dan wel de reden "mogelijk dubbel geteld".
- In het donker geldt de regel niet (daar gelden de regels voor koplampgloed).
- Een kleine aanhanger achter een personenauto wordt niet samengevoegd als het detectiemodel beide kaders personenauto
  noemt; hij wordt alleen ter controle aangeboden. Op de ReoLink is dat het meest voorkomende geval (3 van de 5).
- Lading op een aanhanger die een eigen kader krijgt (een graafmachine op een dieplader, `rtd1`) kan nog apart tellen.

## Nacht: lampen tellen op de tellijn (14 december 2026)

Op de nachtopname van camera 26 (snelweg, 10 minuten, `n26b`) zijn van de tegenliggers alleen de koplampen met veel
schittering te zien. Het detectiemodel (YOLOX-M) telde er 24 van de 94. Op de andere rijbaan, die van opzij in beeld
is, telde het 49 van de 84. Daarom volgt het programma in het donker ook de beeldpunten onder elke tellijn en telt het
de heldere, scherp begrensde lichtkernen die daar passeren (`verkeerstelling/nachtlicht.py`). Een passage die het
detectiemodel ook al telde valt weg; de rest komt erbij als telling met de reden "alleen lampen gezien (nacht)".

| Nachtbeeld | Stroom | Voertuigen | Geteld, alleen model | Geteld, met lampen | Dubbel of vals, met lampen |
|---|---|---|---|---|---|
| Camera 26 (`n26b`) | N, naar de camera toe | 94 | 25 (26,6%) | 93 (98,9%) | 1 (1,1%) |
| Camera 26 (`n26c`, blind) | N, naar de camera toe | 100 | 31 (31,0%) | 98 (98,0%) | 2 (2,0%) |
| Camera 26 (`n26b`) | V, van opzij | 90 | 49 (54,4%) | 87 (96,7%) | 5 (5,6%) |
| Camera 27 (`s27n`), beide richtingen | A | 54 | 54 (100%) | 54 (100%) | 5 |

Bij N staat één voertuig in de verkeerde rijrichting (een spoor van het detectiemodel op schittering); dat telt hier
als geteld. Blind nagekeken op vier andere minuten van dezelfde nacht (`n26a`, geen handtelling, wel elke lichtstreep
in het tijd-plak-beeld nagelopen): 44 strepen, 44 tellingen (alleen model: 16), waarvan 2 in de verkeerde richting.

**Blinde controle (`n26c`, tien minuten die nergens voor gebruikt waren, 100 tegenliggers):** de lampenteller alleen
vond er 99 en telde er 3 dubbel. De dubbelen kwamen van belijning die in de lichtbundel oplicht vlak voordat de lampen zelf de
lijn raken; zo'n vlek is vager en kleiner dan de lampen erna en telt nu niet meer (0 dubbel, de andere stukken
veranderen niet). De ene misser zijn twee auto's die als één lichtvlek over de lijn gaan. Samen met het
detectiemodel, zoals het programma werkt: 98 van de 100 geteld en 2 dubbel (beide een dubbele telling van het model).

**Correctie op de rijbaan van opzij (V).** De eerste handtelling van V (84) was gemaakt uit lichtkernen en tellingen
en miste daardoor zelf zes zwak verlichte voertuigen. Die zijn gevonden door de rijbaan recht te trekken en het licht
over 220 beeldpunten weg te volgen (`xt.py`, `xtv.py`, `derot.py`): elk voertuig is daar een koplampvlek met zes
beelden later de achterlichten. De handtelling is nu 90. De eerder genoemde 79 van 84 (94,0%) was in werkelijkheid 80
van 90 (88,9%).

**Meebewegend licht.** Naast elke tellijn volgt de lampenteller nu vier evenwijdige lijnen (40 en 80 beeldpunten aan
weerszijden). Hoe het licht daar in tijd en plaats verschuift leert hij per blok van 30 seconden zelf uit het beeld.
Licht dat op alle vijf de lijnen langskomt zoals een rijdend voertuig dat doet, mag zwakker zijn (drempel 90 in
plaats van 200) en kleiner zijn (2 beeldpunten in plaats van 5: een lamp van opzij is één beeld lang een dun streepje)
en telt dan toch. Op V ging dat van 80 naar 87 van de 90; op N en op camera 27 verandert er niets. Van de 47
voertuigen op V die los rijden en eenduidig zijn, telt het programma er nu 45 precies één keer en 2 dubbel (was 39
één keer, 6 niet). 
Los rijdende, eenduidige voertuigen op V (`python vsimple.py FRAG`; de lijst komt uit de lengte-plak, niet uit het
programma):

| Stuk | Eenduidige voertuigen | Precies één keer geteld | Niet geteld | Dubbel |
|---|---|---|---|---|
| `n26b` (hierop afgesteld) | 47 | 45 | 0 | 2 |
| `n26c` | 55 | 54 | 0 | 1 |
| `n26d` | 52 | 52 | 0 | 0 |
| `n26e` (blind, zes minuten) | 29 | 28 | 0 | 1 |

`n26c` en `n26d` waren bij de eerste meting blind: toen 51 van 55 (3 niet, 1 dubbel) en 51 van 52 (1 niet). De
missers daar wezen op drie dingen die daarna zijn aangepast en die de tabel hierboven geven: een kern mag 2
beeldpunten klein zijn, de evenwijdige lijnen zijn 9 beeldpunten breed (een snelle lamp sloeg anders een lijn over) en
het verband tussen de lijnen wordt over de blokken heen onthouden (een blok met weinig verkeer gaf soms geen of een
toevallig verband). Zwak licht tot 1,2 seconde rond een telling van het detectiemodel geldt als hetzelfde voertuig;
die waarde is krap afgesteld (camera 27 heeft 1,2 nodig, bij 1,5 valt op V een echt voertuig weg). `n26e` is pas
daarna voor het eerst bekeken en is dus een blinde meting van de eindversie.

Wat nog niet goed genoeg is:
- Rijbaan van opzij in het donker (V): 3 van de 90 gemist en 5 dubbel of vals (2 daarvan zijn vrachtwagens van de
  andere rijbaan die voor de lijn langs rijden). De rijstroken liggen daar maar 20
  beeldpunten uit elkaar en een auto is 170 beeldpunten lang, dus auto's naast elkaar en een vrachtwagen met
  zijlichten lopen door elkaar. In zulke drukke groepjes (27 van de 74 op `n26b`) is ook met de videobeelden erbij
  niet op één voertuig nauwkeurig vast te stellen hoeveel het er zijn. De handtelling is daar dus zelf onzeker, en
  98% is op deze rijbaan in het donker niet hard aan te tonen.
- Elke lampentelling krijgt categorie Licht: een vrachtwagen waarvan alleen de lampen te zien zijn, is niet te herkennen.
- Rijrichting: bij een lijn dwars op de rijrichting is die 'naar de camera toe' (koplampen zie je alleen van voren).
  Bij een lijn waar verkeer van opzij langs komt wordt gekeken hoe het licht verschuift; lukt dat niet, dan staat er
  "rijrichting onzeker" bij.
- Op een kruispunt (stroom van lijn naar lijn) staat de lampenteller uit.

Afgevallen: het zwaarste model (YOLOX-X) is op de processor te traag om te gebruiken; de rijrichting uit twee
evenwijdige lijnen (12 of 40 beeldpunten uit elkaar) klopte op de rijbaan van opzij maar in de helft van de gevallen;
sporen van het model gebruiken om lichtpassages af te dekken (in het donker springt een spoor over meerdere auto's en
dekte zo echte voertuigen af).

Nameten: `python slit3.py n26b s27n` (tijd-plak op volle resolutie) en `python slit5.py n26b s27n` (de evenwijdige
lijnen), daarna `python nachtcombi2.py n26b`. Alleen lampen tegen de handtelling: `python lonly.py n26c N`. De echte
verwerking: `python echt.py n26b yolox_s` en daarna `python echteval.py n26b` (gaf ook na de laatste wijziging dezelfde
uitkomst als de tabel; voor de eindversie 186 tellingen, waarvan 109 van de lampenteller, N 93 van 94 en V 87 van 90).

## Uitkomst (13 december 2026, avond, met de nieuwe camera's)

Er zijn handtellingen bijgekomen van vier nieuwe camera's: de A1 (10 beelden per seconde), de A15 (schuin op twee
rijbanen), camera 26 (zwart-wit, 720p) en een fietspad met de weg ernaast in de regen. Van drie daarvan is een tweede
stuk uit een later tijdvak apart gehouden als controle: daarop is niets getraind of afgesteld.

| Beelden | Voertuigen | Geteld | Dubbel of vals |
|---|---|---|---|
| Controlestukken A1, A15, camera 26 (niet in de training) | 779 | 777 (99,7%) | 4 (0,5%) |
| Alle 13 dagfragmenten waarop getraind en afgesteld is (9 camera's) | 2.507 | 2.503 (99,8%) | 41 (1,6%) |
| Nacht (`s27n`, YOLOX-M, ca. 10 analyses per seconde) | 54 | 54 (100%) | 5 (9,3%) |

Controlestukken per stroom:

| Fragment | Stroom | Voertuigen | Geteld | Dubbel of vals |
|---|---|---|---|---|
| c10b | L (heen) | 156 | 155 (99,4%) | 1 (0,6%) |
| c10b | R (terug) | 115 | 115 (100,0%) | 0 (0,0%) |
| dccb | A (terug) | 193 | 193 (100,0%) | 1 (0,5%) |
| dccb | B (heen) | 199 | 198 (99,5%) | 0 (0,0%) |
| d26b | N (heen) | 63 | 63 (100,0%) | 2 (3,2%) |
| d26b | V (heen) | 53 | 53 (100,0%) | 0 (0,0%) |

De twee dubbelen op `d26b` lijn N zijn een tweede kadertje op de neus van een witte auto. Eén ding is niet blind
gemeten: op `d26b` werden eerst twee auto's die 1,7 s na elkaar reden als één geteld (zie hieronder). Die fout is
hersteld nadat hij op dit stuk was gevonden; de 53 van 53 op lijn V is dus gemeten ná het herstel.

### Wat de nieuwe camera's lieten zien

- **Elk derde beeld analyseren is te weinig.** De oude standaard (ongeveer 10 analyses per seconde) miste op de nieuwe
  camera's voertuigen omdat de tracker ze tussen twee analyses kwijtraakte: camera 26 lijn N 92,5% bij elk 3e beeld,
  97,5% bij elk 2e en 100% bij elk beeld; A15 verre rijbaan ongeveer 95% bij elk 3e beeld. De app analyseert daarom
  overdag nu standaard elk beeld (tot 30 beelden per seconde; daarboven om en om). Dat kost twee tot drie keer zoveel
  rekentijd. Wie haast heeft kan "Elk 2e beeld" of hoger kiezen, maar mist dan meer.
- **In het donker is het andersom.** Bij elk beeld krijgt elke flikkering van koplampgloed een eigen spoor: 20 dubbel
  op 54 tegen 4 bij 10 analyses per seconde. De app schakelt daarom zelf: licht beeld elk beeld, donker beeld ongeveer
  10 analyses per seconde (`pipeline.auto_stride`).
- **Het eerste samenvoegmodel voegde op de A15 vrachtwagens naast elkaar samen** (6 van de 15 samenvoegingen fout,
  dus 6 gemiste voertuigen). Het model is opnieuw getraind op 13 fragmenten van 9 camera's (167 dubbele paren).
- **Drie fouten in de teller hersteld:** een crash bij een spoor met een leeg stuk, een trage berekening (20 keer
  sneller), en kader-in-kader dat ook telde als een spoor ver weg bleef hangen en daar later samenviel met de volgende
  auto (nu moet de overlap minstens één keer binnen 0,8 s rond de twee kruisingen vallen).

### Waar de lat van 2% dubbel per stroom niet gehaald is

Geteld is overal 98% of meer, behalve op twee kleine stromen die al bekend waren (`s28` AF 28 van 29, `h6mm` A 64 van
66; zie "Gemist" hieronder). Dubbel ligt per stroom op hooguit 2%, behalve:

| Fragment | Stroom | Voertuigen | Geteld | Dubbel of vals |
|---|---|---|---|---|
| s61 | R (terug) | 155 | 154 (99,4%) | 9 (5,8%) |
| s6mm | B (terug) | 185 | 185 (100,0%) | 4 (2,2%) |
| s28 | NW (heen) | 46 | 46 (100,0%) | 1 (2,2%) |
| h27 | A (terug) | 18 | 18 (100,0%) | 1 (5,6%) |
| h28 | AF (terug) | 21 | 21 (100,0%) | 1 (4,8%) |
| h28 | NW (heen) | 29 | 29 (100,0%) | 1 (3,4%) |
| h28 | ZO (heen) | 28 | 28 (100,0%) | 1 (3,6%) |
| h6mm | B (terug) | 93 | 93 (100,0%) | 2 (2,2%) |
| d26a | N (heen) | 80 | 80 (100,0%) | 2 (2,5%) |
| d26a | V (terug) | 0 | n.v.t. | 1 valse telling (auto op een autotransporter in de andere rijbaan) |
| f01a | F (heen) | 25 | 25 (100,0%) | 3 (12,0%) |
| d26b | N (heen) | 63 | 63 (100,0%) | 2 (3,2%) |
| s27n | A (heen) | 26 | 26 (100,0%) | 4 (15,4%) |
| s27n | A (terug) | 28 | 28 (100,0%) | 1 (3,6%) |

Wat daarachter zit:

- `s61` lijn R: vier van de negen komen van één uitzonderlijk transport dat binnen een seconde voorbijkomt (een
  dieplader met kraan in drie kaders en een busje met een auto op de aanhanger in drie kaders).
- Fietspad: een bakfiets wordt als motor gezien en de berijder als losse voetganger; die twee kaders liggen niet in
  elkaar en worden niet samengevoegd (3 dubbel op 26 fietsers). Gewone fietsers met berijder gaan goed (26 van 26
  samenvoegingen terecht).
- Kleine stromen (minder dan 50 voertuigen): één dubbeltelling is daar al meer dan 2%.
- Nacht: koplampgloed in een langzaam rijdende rij, onveranderd sinds de eerdere meting.

Plaats en beweging van twee sporen zijn het plafond: op een camera die niet in de training zat haalt het model, welk
soort model ook (gradient boosting, bos, logistisch), ongeveer een derde van de dubbelen eruit. Op camera's die wel in
de training zitten is dat ruim de helft. Geprobeerd en niet ingebouwd: de detector opnieuw laten kijken op de uitsnede
van beide sporen samen (ziet hij één voertuig of twee?) gaf buiten de training een kleine winst (24 tegen 19 van 52
dubbelen herkend bij hooguit twee fouten) tegen flink meer rekentijd; YOLOX-M op de A15 (even veel gemist); gebroken
sporen over de lijn heen aan elkaar zetten (wint er één, kost er één); extra kenmerken voor het model; de drempel van
97% verlagen (elke dubbeltelling minder kostte op de controlestukken een gemist voertuig).

## Eerdere meting (13 december 2026, middag, toen nog elk 3e beeld, model YOLOX-S)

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
| c10a / c10b | 10-0310_145050-3 | 0 / 165 | 165 |
| dcca / dccb | DCC2 TEST Daglicht 26-8 | 0 / 250 | 170 |
| d26a / d26b | 26-1124130800 | 60 / 900 | 180 |
| f01a | 0101210522 | 0 | 200 |

De tellijnen per fragment staan in `common.py`.

## Zo meet je opnieuw

    set METEN_WERKMAP=D:\meetwerk          (map met frag\, cache\ en gt\)
    python slit.py s61                     tijd-plak-beeld per tellijn (nodig voor de lengte van het fragment)
    python detcache.py s61 yolox_s         detecties per beeld opslaan (duurt het langst)
    python eindmeting.py                   tabel met geteld, gemist, dubbel en vals per stroom (fragmenten van de eerdere meting)
    python eindmeting2.py                  alle fragmenten met de standaard van de app, training en controle apart
    python mergeview.py s61                plaatjes van elke samenvoeging (geel = weggevallen, groen = gebleven)
    python train_zelfde.py                 samenvoegmodel opnieuw trainen en per camera toetsen (vraagt scikit-learn)

Omdat de detecties zijn opgeslagen, meet je een wijziging aan de tracker of de teller daarna in seconden opnieuw.

## Een handtelling maken voor nieuw beeld

1. Voeg het fragment en zijn tellijnen toe aan `common.py`, draai `slit.py` en `detcache.py`.
2. `python gtprep.py <fragment>` zet de tellingen van drie varianten (elk beeld, elk 2e, elk 3e) als stippen op het
   tijd-plak-beeld. Elk voertuig is daarin een vlek; een vlek zonder stip (rood kader) is door geen variant geteld.
3. Bekijk twijfelgevallen met `look.py` (videobeelden met spoorkaders) en leg de beslissing vast met `gtstore.decide`.

Sneller, en zo zijn de handtellingen van de nieuwe camera's gemaakt (`gtbase.py`): neem de telling op elk beeld als
basis en kijk met het oog na (a) alle samenvoegingen, (b) paren waar het model twijfelt (kans vanaf 10%), (c) paren die
vlak na elkaar op bijna dezelfde plek kruisen en (d) tellingen die alleen een andere instelling ziet. `frv.py` en
`evview.py` maken de plaatjes. Let op: dubbelen met een lage modelkans (een tweede kadertje op dezelfde auto) vind je
alleen via (c).

## Lastig beeld (reling, vangrail, overbelicht)

De gewone handtellingen zijn gemaakt uit wat de modellen telden en missen dus wat elk model mist. Voor lastig beeld
staan er handtellingen in tijdvakken (`handtelling/GTV_*.json`), gemaakt uit het tijd-plak-beeld zonder model.
`lastig.py`, `net.py`, `regressie.py` en `echt2.py` meten daartegen; uitleg en uitkomsten in `docs/lastig-beeld.md`.

## Telvlak rond de tellijn

`telvlak.py` laat zien welke voertuigen het telvlak erbij vindt, met `--beeld` ook als blad met beelden. `net.py` en
`regressie.py` tellen het mee. Uitleg en uitkomsten: `docs/telvlak.md`.

## Rode kaders in de controlevideo

`weghaaltoets.py` telt de rode kaders en haalt daarna telkens één telling weg: het voertuig moet dan rood worden. Draai
hem vóór en na elke wijziging in `controlevideo.banen`. Uitkomsten: `docs/controlevideo.md`.
