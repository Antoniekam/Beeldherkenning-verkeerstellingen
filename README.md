# Verkeerstelling

Windows-programma dat voertuigen in videobeelden (kleur en zwart-wit, dag en nacht) herkent, volgt en telt per
verkeersstroom, in negen categorieën: Licht, Middelzwaar, Zwaar, Bus, Motor, Brom-/snorfiets, Fiets, Voetganger
en Landbouwvoertuig.

## Installeren

Download de nieuwste `Verkeerstelling-Setup-….exe` bij
[Releases](https://github.com/Antoniekam/Beeldherkenning-verkeerstellingen/releases) en voer hem uit. Er is geen
Python of andere software nodig; de modellen zitten in de installer. Het programma gebruikt automatisch de
grafische kaart (NVIDIA, AMD of Intel, via DirectML). Zorg voor een actuele driver.

## Gebruiken

1. **Video's toevoegen.** Klik op "Video toevoegen" of sleep bestanden het venster in.
2. **Instellen.** Sleep met de muis een tellijn over de weg. De pijl geeft de richting "heen" aan; de andere kant
   heet "terug". Versleep een uiteinde om de lijn bij te stellen. Bij een kruispunt teken je een lijn op elke arm en
   zet je "Kruispunt of rotonde" aan: een stroom is dan "lijn A → lijn B". Controleer het begintijdstip van de opname
   (wordt uit de bestandsnaam gehaald als dat kan).
   Video's van dezelfde camera nemen de tellijnen vanzelf over: het programma leest het cameranummer uit de
   bestandsnaam of uit de klok in beeld. Voeg je er een paar tegelijk toe zonder herkenbaar nummer, dan vraagt het
   één keer of ze vanaf hetzelfde punt zijn opgenomen. Per video vul je ook **Locatie** en **Camera** in (wordt
   voorgesteld); die komen in de export. Bij elke instelling staat uitleg als je er met de muis op blijft staan.
3. **Verwerken.** Klik op "Verwerk video", of links op "Verwerk alle" als er meer klaarstaan. Het programma
   kijkt eerst in een paar beelden of er verkeer langs de lijn heen rijdt en waarschuwt dan. Met
   "Proef: eerste 5 minuten" verwerk je eerst een kort stuk; met **Controlevideo erbij maken** aan krijg
   je van de hele opname (of van de proef) een video met kaders, nummer, soort, richting en oplopende tellers, om één
   op één na te kijken of er niets gemist of dubbel geteld is. Wat over de tellijn ging zonder telling staat er in
   rood. Achteraf maken kan onder Exporteren. Uitleg: [docs/controlevideo.md](docs/controlevideo.md).
   Tijdens het verwerken kun je al verwerkte video's nakijken.
   Met een videokaart staat onder "Verwerk alle" de schakelaar **Twee tegelijk**: twee video's naast elkaar,
   de lijst is dan ongeveer 18% eerder klaar en de telling blijft gelijk. Staat standaard uit.
4. **Controleren.** De lijst toont de twijfelgevallen.
   - *Eerste ronde, galerij.* Twijfel over de soort komt eerst als foto's naast elkaar, per soort ("Is dit allemaal:
     Personenauto?"). Eén klik = klopt, nog een klik of rechtsklik = klopt niet. Je kunt pas verder als elke foto is
     aangeklikt; met de schakelaar "Elke foto aanklikken" zet je dat uit (dan geldt wat je niet aanklikt als goed).
     Wat niet klopt komt daarna één voor één terug.
   - *Eén voor één.* Het fragment speelt versneld af en staat even stil op het moment van tellen (F wisselt naar
     alleen de foto). In beeld staan de tellijn, een geel kader om het voertuig, een pijl met de rijrichting en de
     naam van de stroom. Pijl omlaag = klopt en door naar de volgende, pijl omhoog = terug. De cijfers 1 tot 9
     kiezen de meest voorkomende soorten (grote tegels), letters de rest. R draait de rijrichting om, X of Delete
     is "geen voertuig of dubbel", Z gaat terug.
   - *Dubbel?* Is vlak ervoor of erna op dezelfde lijn al een voertuig geteld, dan staat dat met een blauw kader
     in beeld en er staat een waarschuwing bij. Zie je hetzelfde voertuig twee keer, druk dan op X.
   - Wat je hebt nagekeken krijgt een groen vinkje en een groene rij; de balk bovenaan loopt mee en aan het eind
     staat groot dat alles is gecontroleerd.
5. **Exporteren.** Naar Excel (Samenvatting, Per interval, en elke telling met link naar de snapshot) of CSV.
   Het tabblad **Ruwe data** en de CSV bevatten één rij per passage met alles wat het programma ervan weet:
   tijdstip, datum, weekdag, uur, interval, tellijn, richting, herkomst en bestemming (kruispunt), klasse met
   RDW-categorie, NDW-lengteklasse en driedeling, snelheid en marge, twijfel en reden, dag of nacht, of het
   voertuig door het model of alleen aan zijn lampen is gezien, het model, video, beeldnummer en track-id, en
   achteraan locatie, camera en de stroom zoals het programma die zelf bepaalde (voordat je de richting omdraaide).
   Het tabblad is een Excel-tabel (RuweData): kies Invoegen > Draaitabel en je kunt meteen draaien. Verwijderde
   tellingen staan erin met `telt_mee` = nee; filter daarop. "Ruwe data alle video's" zet de passages van alle
   verwerkte video's in de lijst onder elkaar in één bestand (Excel of CSV).
   **Aansluiten op NDW-meetlussen.** Naast de eigen klassen staan de lengteklassen van het NDW: `ndw_lengteklasse`
   (vijf klassen) en `ndw_3_lengteklassen` (drie klassen, voor lussen die er maar drie tellen). Het tabblad
   **NDW per interval** geeft de aantallen per kwartier en stroom, **Bundelingen** het totaal. De lengte wordt niet
   gemeten: de klasse volgt uit de voertuigsoort (`ndw_bepaald_op`). Zie `docs/klassen.md`.

## Kiezen wat telt

Met **Wat telt mee?…** tel je alleen één strook, een bepaalde route of bepaalde voertuigen, of sluit je een stuk van
het beeld uit. Het is een filter op de uitkomst: de video hoeft niet opnieuw en je kunt altijd terug. Uitleg:
[docs/telkeuze.md](docs/telkeuze.md). Een voertuig dat precies op de tellijn achter een ander schuilgaat, telt mee met
een twijfelvlag: [docs/telvlak.md](docs/telvlak.md).

## Uiterlijk en bediening

Op elk scherm staat alleen wat je voor die stap nodig hebt. Uitleg zit achter het ronde i-knopje, instellingen die je
zelden gebruikt achter "Meer opties" en "Snelheid meten". Houd je bij nieuwe schermen aan die opzet: gebruik `InfoKnop`,
`UitklapKop`, `vraag` en `melding` uit `verkeerstelling/gui/onderdelen.py` in plaats van uitleg op het scherm.

Kleuren, lettertype en opmaak staan op één plek: `verkeerstelling/gui/stijl.py`; de eigen knoppen en schakelaars in
`verkeerstelling/gui/onderdelen.py`. Het lettertype is Inter (SIL Open Font License 1.1, tekst in
`verkeerstelling/gui/middelen/Inter-LICENSE.txt`). De iconen worden door het programma zelf getekend.

## Snelheid per voertuig

Teken in het instelscherm onder "Snelheid meten" twee **ijklijnen** over onderbroken wegmarkering (op de autosnelweg
3 m streep, 9 m gat; andere maten zijn te kiezen). De tweede lijn mag op de andere rijbaan liggen; de afstand dwars
op de weg hoeft niet precies te kloppen, die heeft geen invloed op de snelheid. Het programma zoekt zelf de
streepjes, controleert de uitkomst (lengte van de streepjes, periode per lijn, restfout) en weigert een ijking die
niet klopt. Het gele raster moet daarna 6 m langs en 3,5 m dwars op de weg liggen.

**Gewone weg met alleen een middenstreep.** Teken de eerste ijklijn over de middenstreep en daarna de kantstreep
links en rechts (kies "Doorgetrokken lijn of kantstreep" en vul de afstand tot de middenstreep in, de ene kant plus,
de andere min). Met één kantstreep kan het ook: dan neemt het programma aan dat de camera recht hangt, is de marge
groter en wordt alleen de rijstrook aan weerszijden van de middenstreep gemeten. Zijn er te weinig streepjes in
beeld (minder dan drie), kies dan **Eigen afstand**: trek een lijn langs de weg tussen twee punten waarvan je de
afstand weet, het liefst van het begin van een streepje tot het begin van een streepje verderop (streep plus
tussenruimte is buiten de bebouwde kom meestal 12 m), of een afstand van een luchtfoto of kaart.

- Elke telling krijgt een snelheid in km/h met een **95%-marge** (meetspreiding van het spoor en onzekerheid van de
  ijking samen). In Excel staat een blad "Snelheid" met per stroom en categorie het gemiddelde, V50, V85, maximum en
  een verdeling per 10 km/h; in "Tellingen" en de CSV staan snelheid en marge per voertuig.
- De snelheid wordt alleen gemeten op het geijkte stuk weg en tot ongeveer één rijbaan naast de buitenste ijklijn.
  Teken de ijklijnen dus zo lang mogelijk. Een voertuig dat daar te kort te zien is, krijgt geen snelheid.
- De tijd komt uit de klok die de camera in beeld zet: bij één camera bleek het bestand 25 beelden/s te zeggen
  terwijl de camera er 30 per seconde opnam (alle snelheden zouden 17% te laag zijn). Het programma meet dat zelf.
- Gemeten tegen een onafhankelijke referentie (176 voertuigen, A1 en A15): gemiddeld −0,4% afwijking; per rijrichting
  tussen −1,4% en +0,5%. Zie `tools/meten/snelheid/`.
- Gewone weg (camera 130, eigen afstand van 24 m over de middenstreep plus twee kantstrepen), 46 voertuigen tegen
  dezelfde soort referentie: gemiddeld +3,1%, spreiding 2,3%, 96% binnen de opgegeven marge. Minder nauwkeurig dan
  op de snelweg, en dat staat ook in de marge per voertuig.

## Het programma leert van je correcties

Elke beoordeling in het controlescherm wordt bewaard als voorbeeld. Bij de volgende video vergelijkt het programma
elk voertuig ook met die voorbeelden. Hoe meer je controleert, hoe minder twijfelgevallen. De voorbeelden staan
in `%LOCALAPPDATA%\Verkeerstelling\trainingsdata`; kopieer die map naar een andere pc om de kennis mee te nemen.

## Trainingsbibliotheek en bijtrainen

Na elke video zet het programma de twijfelgevallen over de klasse en een kleine steekproef klaar in het tabblad
**4. Leren**. Daar label je per vel van dertig uitsnedes, start je het bijtrainen en zie je per modelversie de
blinde meting en het advies. Alle uitsnedes, labels (met wie en wanneer), de vaste blinde camera's en de
modelversies staan in één map, de trainingsbibliotheek. Uitleg: [docs/leerkringloop.md](docs/leerkringloop.md). De map mag op een
gedeelde schijf staan en door meerdere pc's tegelijk gebruikt worden: elke pc schrijft een eigen bestand, het
programma voegt samen, en elke pc houdt een reservekopie bij.

## Wat er wordt opgeslagen

Naast elke video komt een map `<videonaam>_telling` met `telling.json` (instellingen, tellijnen en alle
tellingen, zodat je later verder kunt), `snapshots/` (uitsnede met kader per telling), `crops/` en de exports.

## Nauwkeurigheid

Gemeten tegen handtellingen van ruim 3.300 voertuigen op negen camera's (snelweg, kruispunt, woonstraat, dorpsstraat,
fietspad en nacht). Op drie stukken die niet voor trainen of afstellen zijn gebruikt (779 voertuigen) telt het programma
99,7% van de voertuigen en telt het 0,5% dubbel; over alle dagbeelden samen is dat 99,8% en 1,6%. Dubbel is meestal een
aanhanger, oplegger of lading die als los voertuig wordt gezien. Zulke stukken voegt het programma zelf samen; bij
twijfel blijft de telling staan en vind je hem in het controlescherm onder "mogelijk dubbel geteld". Overdag wordt
standaard elk beeld geanalyseerd: sneller kan (instelling "Beelden analyseren"), maar dan raken er voertuigen zoek. De
meting, de handtellingen, de werkwijze en waar het nog niet goed genoeg is staan in
`tools/meten/telling/`. Drie dingen helpen om niets te missen:

- Trek de tellijn over de hele breedte van de weg, op een plek waar de voertuigen helemaal in beeld zijn en niet
  achter een berm, paal of ander voertuig verdwijnen. Niet vlak langs de rand van het beeld.
- Nachtbeelden: het snelste model mist in het donker tegemoetkomende auto's. Het programma herkent nachtbeeld zelf en
  gebruikt dan automatisch minstens "Gebalanceerd" (YOLOX-M); dat staat tijdens het verwerken bij de snelheid.
  Dag en nacht in één opname: om de paar seconden wordt de helderheid gemeten, en per tijdsblok wisselen het
  model, het aantal analyses per seconde, de nachtregels en de lampenteller mee. Een lange dagopname met een kort
  stuk nacht krijgt dus alleen op dat stuk het nachtmodel. In de ruwe data staat per passage dag of nacht.
  Is van een voertuig alleen het licht van de lampen te zien (snelweg in het donker), dan ziet ook dat model het
  vaak niet. Daarom telt het programma in het donker ook de lampen die de tellijn passeren. Zo'n telling krijgt de
  categorie Licht en de reden "alleen lampen gezien (nacht)", zodat je hem in het controlescherm kunt nalopen. Op een
  nachtopname van een snelweg ging het aantal getelde tegenliggers daarmee van 26% naar 99% (zie
  `tools/meten/telling/`). Op een kruispunt (stroom van lijn naar lijn) staat deze lampenteller uit.
- Zet op een autosnelweg het vinkje "Autosnelweg" aan; een motor wordt dan niet als brommer geteld.

Voertuigen die net langs het einde van een tellijn rijden staan in het controlescherm onder "Langs het einde van een
tellijn". Ze tellen niet mee tot je ze bevestigt.

### Afslagbewegingen op een kruispunt of rotonde

Op een gewoon kruispunt (camera 28, twee stukken) klopte elke beweging: 107 van 107 en 121 van 121. Op een rotonde
met een middeneiland verdwijnen auto's achter het eiland en breekt het spoor. De tool telt zo'n rit dan als twee
halve ritten of schat de herkomst of bestemming, en markeert dat. Daarom is de werkwijze op een rotonde:

1. Verwerk de video en open het controlescherm. Loop daar alle bewegingen na met de reden "herkomst geschat",
   "bestemming geschat", "spoor onderbroken" of "gekeerd op het kruispunt": bevestig, verbeter of verwijder ze.
2. Overdag is dat 15 tot 25% van de bewegingen. In metingen overdag op ongebruikte stukken (rotonde Best) waren de
   ongemarkeerde bewegingen juist en telde de tool zonder nakijken 5 tot 20% te veel (op de twee nieuwste
   stukken 5% en 18%). Eén auto werd gemist doordat
   het kader oversprong van een wegrijdende auto; dat is hersteld.
3. In de schemer (koplampen aan, nog licht genoeg om de auto's te zien) is nakijken van alle gemarkeerde
   bewegingen nodig. Op ongebruikte stukken van 5 minuten werd na de herstellen geen auto gemist, had 95% de juiste
   beweging en telde de tool 11 tot 13% te veel; de fouten stonden bij gemarkeerde bewegingen. De helft tot twee
   derde van de bewegingen is dan gemarkeerd.
4. In het donker is de afslagtelling op een rotonde niet bruikbaar: in anderhalve minuut donker beeld ontbrak
   ongeveer een derde van de auto's, ook met het nachtmodel. Tel een rotonde bij daglicht of schemer.
5. De tellingen per arm (hoeveel erin en eruit) zijn ook in de schemer wel bruikbaar: op de zuid- en oostarm had
   elke passage een telling.

De metingen staan in `tools/meten/kruispunt/`.

## Techniek en licenties

- Detectie: YOLOX (Apache 2.0) via ONNX Runtime.
- Categorie: CLIP-beeldmodel ViT-B/16 (open_clip, MIT) plus de voorbeelden van de gebruiker.
- Volgen: eigen tracker in de stijl van ByteTrack.
- Interface: PySide6 (LGPL).

Geen onderdelen met een AGPL- of andere beperkende licentie.

## Ontwikkelen

    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements-windows.txt pytest
    python -m verkeerstelling
    pytest

De installer wordt gebouwd door GitHub Actions (`.github/workflows/installer.yml`) bij elke tag `v*`.
