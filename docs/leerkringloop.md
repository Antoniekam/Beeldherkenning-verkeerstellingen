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
map, de trainingsbibliotheek. De plek kies je in het tabblad 4. Leren, onder "Model en bijtrainen" ("Map van de
bibliotheek kiezen").

| In de map | Wat het is |
|---|---|
| `uitsnedes\` | De beelden, per bron en per videostuk |
| `uitsnedes.csv` | Per uitsnede: bron, camera, stuk, rol, en wat het model er toen van vond |
| `labels.csv` | Het geldende label per uitsnede, met wie het gaf en wanneer |
| `historie.csv` | Elke wijziging van een label (oud, nieuw, wie, wanneer) |
| `cameras.csv` | Per camera de rol: training of blind |
| `modellen\<versie>\` | Per modelversie de kaart (`kaart.txt`), de meting per uitsnede (`meting.csv`), de labels van dat moment en de modelbestanden |
| `modellen\wissels.csv` | Wanneer welke versie in gebruik is genomen of teruggezet, en door wie |
| `cache\` | Tussenuitkomsten van het trainen. Mag weg; dan duurt de volgende trainronde langer |

De lijsten zijn gewone CSV-bestanden en openen in Excel. Wijzig labels in het programma en niet in Excel, dan
klopt de historie. De hele map kopiëren of verplaatsen (bijvoorbeeld naar de Drive) mag altijd; kies daarna de
nieuwe plek in het tabblad.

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

"Neem in gebruik" zet de gekozen versie klaar voor alle volgende tellingen (start het programma daarna opnieuw).
"Terug naar meegeleverd model" zet het model van de installatie terug. Een eerdere eigen versie terugzetten kan
ook: kies hem in de lijst en klik "Neem in gebruik". Elke wissel staat in `modellen\wissels.csv`.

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
