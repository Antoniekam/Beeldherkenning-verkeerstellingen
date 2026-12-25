# Trainingsbibliotheek en leerkringloop

Het programma wordt beter van elke telling, zonder dat iemand alles hoeft na te kijken. Het uitgangspunt: het
programma doet het meeste zelf, een mens kijkt alleen waar dat iets toevoegt, en een nieuw model wordt pas gebruikt
als een eerlijke meting laat zien dat het beter is.

## In het kort

1. **Verwerk video's zoals altijd.** Na elke video zet het programma vanzelf de uitsnedes klaar waar een mens naar
   moet kijken: de twijfelgevallen over de klasse en een kleine steekproef (3%) van wat het model zeker noemt.
2. **Label af en toe een paar vellen** in het tabblad **4. Leren**. Een vel heeft dertig uitsnedes. Kies rechts een
   klasse (knop of sneltoets) en klik de uitsnedes aan die zo heten. Bij twijfelgevallen staat het voorstel van het
   model erbij; met "De rest klopt" bevestig je de rest in één klik. Enter slaat het vel
   op en toont het volgende.
3. **Open onderaan "Model en bijtrainen" en klik op "Bijtrainen starten"** als er een paar honderd nieuwe labels zijn.
   Er opent een venster met de voortgang. Met een videokaart duurt het enkele minuten.
4. **Lees de modelkaart** die daarna in de lijst "Modelversies" staat: de blinde meting van de nieuwe versie naast
   die van de huidige, en het advies. Alleen bij het advies "overnemen" klik je op "Neem in gebruik".

Wat je in het controlescherm (tabblad 3) bevestigt of corrigeert telt ook mee als label. Dat hoeft dus niet
nog een keer.

## De bibliotheek

Het model bewaart zelf geen beelden, alleen wat het ervan geleerd heeft. Alles waarvan geleerd is staat daarom in één
map, de trainingsbibliotheek. De plek kies je in het tabblad 4. Leren, onder "Gedeelde map en pc's" ("Andere map
kiezen").

| In de map | Wat het is |
|---|---|
| `uitsnedes\` | De beelden, per bron en per videostuk |
| `pcs\<pc>\uitsnedes.csv` | De uitsnedes die deze pc toevoegde: bron, camera, stuk, rol, en wat het model er toen van vond |
| `pcs\<pc>\labels.csv` | Elk label dat op deze pc is gegeven of gewijzigd (oud, nieuw, wie, wanneer) |
| `pcs\<pc>\cameras.csv` | De camera's die deze pc als eerste zag, met hun rol: training of blind |
| `pcs\<pc>\wissels.csv` | Welke modelversie op deze pc voor iedereen in gebruik is genomen of teruggezet |
| `modellen\<versie>\` | Per modelversie de kaart (`kaart.txt`), de meting per uitsnede (`meting.csv`), de labels van dat moment en de modelbestanden |
| `uitsnedes.csv`, `labels.csv`, `historie.csv`, `cameras.csv` | Alleen in een bibliotheek uit versie 1.7.1 of ouder: de stand van toen. Wordt meegelezen en niet meer gewijzigd |

De lijsten zijn gewone CSV-bestanden en openen in Excel. Wijzig labels in het programma en niet in Excel.

## Met meerdere pc's op één gedeelde map

De bibliotheek mag op een gedeelde schijf staan (Google Drive) en door meerdere pc's tegelijk gebruikt worden.

**Instellen.** Op de eerste pc: tabblad 4. Leren, "Gedeelde map en pc's", "Andere map kiezen", en kies een lege map
op de gedeelde schijf. Het programma vraagt of de huidige bibliotheek daarheen gekopieerd moet worden. Op elke
volgende pc: dezelfde knop, dezelfde map. Het programma laat zien hoeveel beelden er staan en welke pc's de map al
gebruiken. Alle pc's hebben een versie nieuwer dan 1.7.1 nodig; een oudere versie
schrijft nog in de gezamenlijke bestanden.

**Waarom niemand een ander overschrijft.** Elke pc schrijft alleen in zijn eigen map onder `pcs\`, en vult zijn
lijsten alleen aan: er wordt nooit een bestand herschreven. Twee pc's raken dus nooit hetzelfde bestand aan, ook niet
als de gedeelde schijf pas minuten later bijwerkt. Bij het openen voegt het programma alles samen:

- Een uitsnede heet naar de inhoud van het beeld. Hetzelfde beeld van twee pc's is dus één uitsnede.
- Voor een label geldt het laatst gegeven. Alle eerdere blijven in de historie staan, met pc en naam.
- Gaven twee pc's hetzelfde beeld een ander label zonder dat de tweede het eerste had gezien, dan staat het beeld
  bij "Verschillend gelabeld" (keuzelijst rechtsboven, en als aantal in de kopregel). Klik aan wat klopt; daarna is
  het verschil weg. Ga met de muis op het beeld staan om te zien wie wat koos.
- Een camera die door één pc blind is genoemd, is blind. Een meetcamera kan zo nooit in de training lekken.

**Wie deed wat.** Onder "Gedeelde map en pc's" staat per pc wie erop werkte, hoeveel labels en beelden hij
toevoegde en wanneer voor het laatst. In "Nakijken" laat elk beeld zien wie het label gaf en op welke pc.

**Niet hetzelfde werk doen.** Labelen er in dezelfde week meer pc's, dan krijgt elke pc eerst zijn eigen deel van de
wachtrij. Is dat op, dan volgt de rest.

**Modellen.** Een bijgetrainde versie komt in `modellen\` op de gedeelde schijf en heet naar de datum en de pc die
hem maakte. "Neem in gebruik" kiest hem voor alle pc's. De andere pc's krijgen bij het starten de vraag "Er is een
ander model gekozen" en halen hem met één klik op. Zo tellen alle pc's met hetzelfde model. De tussenuitkomsten van
het trainen (gigabytes) blijven op de pc die traint, in `%LOCALAPPDATA%\Verkeerstelling\leerkring\cache`.

**Reservekopie.** Elke pc houdt zelf een kopie bij van alle lijsten (de laatste veertien dagen, per dag) en alle
beelden, in `%LOCALAPPDATA%\Verkeerstelling\reservekopie`. Dat gebeurt eens per dag op de achtergrond zodra het
tabblad 4. Leren wordt geopend. Uit de kopie wordt nooit iets weggehaald, ook niet als het in de bibliotheek
verdwijnt. Is de bibliotheek leeg of weg, dan vraagt het programma of de reservekopie teruggezet moet worden. De
grote modelbestanden zitten niet in de kopie; het model dat in gebruik is staat altijd ook op de pc zelf.

Zonder bibliotheek blijft het programma gewoon tellen: het model dat in gebruik is staat op de pc. Alleen labelen en
bijtrainen hebben de bibliotheek nodig.

**Goed om te weten.**

- Is de gedeelde schijf niet bereikbaar tijdens het verwerken, dan gaat de telling gewoon door, maar komen de
  twijfelgevallen van die video niet in de wachtrij.
- Zet de map in Google Drive op "offline beschikbaar" op de pc die bijtraint; anders haalt Drive elk beeld tijdens
  het trainen één voor één op.
- De klokken van de pc's bepalen welk label het laatste is. Windows houdt die zelf gelijk.

### Rollen: training, blind en controle

Elke uitsnede heeft één rol.

- **training**: mag gebruikt worden om het model te trainen.
- **blind**: de uitsnede komt van een blinde camera. Eén op de vier camera's is blind, bepaald door de naam van de
  camera op het moment dat hij voor het eerst in de bibliotheek komt. Een blinde camera komt nooit in de training,
  ook later niet. Daarmee meet je hoe het model het doet op een camera die het nog nooit gezien heeft.
- **controle**: vaste fragmenten van trainingscamera's op een ander moment (uit de eerste set).

Omdat de blinde camera's en de controlestukken nooit in de training komen, is elke modelversie eerlijk te
vergelijken met de vorige.

### Een label verbeteren

Kies in het tabblad 4. Leren rechtsboven, waar "Wachtrij" staat, de regel "Nakijken: <klasse>". Je ziet de uitsnedes
met dat label, de nieuwste eerst. Kies de juiste klasse en klik de uitsnede aan, en sla het vel op. De wijziging staat
daarna in `historie.csv` en telt mee bij de volgende trainronde.

Naast de zeventien klassen zijn er twee bijzondere labels: **niet te bepalen** (uit dit beeld is de klasse niet
vast te stellen) en **geen voertuig**. Die tellen bij trainen en meten niet mee. Gebruik "niet te bepalen" liever
dan gokken: een fout label kost meer dan een ontbrekend label.

## Waar een mens naar kijkt, en waarom

- **Twijfelgevallen.** Voertuigen met een lage zekerheid, een onzekere soort vrachtwagen, motor of brommer, en
  voertuigen waarover de twee beeldmodellen het oneens zijn. De wachtrij zet vooraan: klassen waar nog weinig
  voorbeelden van zijn, camera's met nog weinig labels en de laagste zekerheid.
- **Steekproef.** Drie procent van de voertuigen die het model zeker noemt, willekeurig gekozen. Zo valt het op als
  het model ergens ongemerkt fout gaat, bijvoorbeeld op een nieuw type camera.

Bij de steekproef en bij blinde camera's staat er **geen voorstel** van het model bij de uitsnede. Die labels
dienen om het model te controleren en mogen er dus niet door gestuurd zijn.

Per verwerkte video gaan er hooguit 400 uitsnedes naar de wachtrij.

Wat bewust niet gebeurt: het model leert nooit van zijn eigen antwoorden. Alleen labels die een mens heeft
gegeven doen mee. Anders versterken fouten zichzelf.

## Bijtrainen

"Bijtrainen starten" opent een venster dat achtereenvolgens:

1. de eerste keer de trainingssoftware ophaalt (Python en PyTorch, ongeveer 5 GB, in
   `%LOCALAPPDATA%\Verkeerstelling\leerkring`),
2. het laatste deel van beide beeldmodellen opnieuw traint op alle labels met de rol training,
3. de uitkomst omzet naar de modelbestanden die het programma gebruikt,
4. de nieuwe versie en de versie die nu in gebruik is meet op de blinde camera's en de controlestukken, met
   precies dezelfde rekenstappen als het programma zelf,
5. de modelkaart schrijft in `modellen\<versie>\`.

Het bijtrainen neemt niets vanzelf in gebruik.

Zonder videokaart werkt het ook, maar dan duurt het uren. Het startbestand is `leerkring\Bijtrainen.bat` in de
programmamap; opties: `--alleen-klein` (het grote beeldmodel niet opnieuw trainen), `--zonder-groot` (het grote
model helemaal niet gebruiken) en `--neem-over` (bij een positief advies meteen in gebruik nemen).

## De modelkaart en het advies

Op de kaart staat waarmee de versie getraind is (aantal uitsnedes, camera's, per klasse), de meting blind en op de
controlestukken per klasse (herkend en zuiver), het aantal fouten zonder twijfelvlag, en dezelfde cijfers van de
vorige versie.

Het advies is **overnemen** als alle vier kloppen:

- op de blinde camera's zijn er meer voertuigen juist dan bij de huidige versie,
- het aantal fouten zonder twijfelvlag neemt niet meer toe dan de winst,
- de controlestukken zakken niet meer dan een half procentpunt,
- geen klasse met minstens dertig blinde voorbeelden zakt meer dan twee procentpunten.

Anders is het advies **niet overnemen** en blijft de huidige versie staan. De kaart en de modelbestanden blijven
wel bewaard.

"Neem in gebruik" zet de gekozen versie klaar voor alle volgende tellingen.
"Terug naar meegeleverd model" zet het model van de installatie terug. Een eerdere eigen versie terugzetten kan
ook: kies hem in de lijst en klik "Neem in gebruik". Elke wissel staat in `pcs\<pc>\wissels.csv` van de pc waar
hij is gedaan. Een wissel geldt voor alle pc's die de bibliotheek delen (zie "Met meerdere pc's").

## Voor de beheerder

- Code: `verkeerstelling/bibliotheek.py` (bibliotheek, wachtrij, advies), `verkeerstelling/gui/leren.py` (tabblad),
  `tools/leerkring/bijtrainen.py` (trainen, meten, kaart), `tools/leerkring/Bijtrainen.bat` (omgeving en start).
- Een eigen versie staat in `%LOCALAPPDATA%\Verkeerstelling\models\eigen` en gaat voor op het meegeleverde model
  (`classifier.eigen_model`).
- De uitsnedes en labels van voor de bibliotheek zijn overgezet met `tools/leerkring/importeer_bestaand.py`.
  Beelden waarvan de inhoud gelijk is komen er één keer in.
- Uitsnedes en labels horen niet in deze repository: in de bestandsnamen staan projecten van opdrachtgevers.
- `.github/workflows/leerkring.yml` draait Bijtrainen.bat op Windows met een verzonnen proefbibliotheek, zonder
  videokaart en zonder het grote model. Dat controleert de keten, niet de kwaliteit.
