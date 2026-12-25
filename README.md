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

1. **Video's toevoegen.** Klik links op "Video's toevoegen…" en kies een of meer bestanden.
2. **Instellen.** Sleep met de muis een tellijn over de weg. De pijl geeft de richting "heen" aan; de andere kant
   heet "terug". Bij een kruispunt teken je een lijn op elke arm en vink je "Kruispunt" aan: een stroom is dan
   "lijn A → lijn B". Controleer het begintijdstip van de opname (wordt uit de bestandsnaam gehaald als dat kan).
   Video's van dezelfde camera (zelfde nummer vooraan in de bestandsnaam) nemen de tellijnen vanzelf over; met
   "Tellijnen overnemen van…" kan dat ook handmatig.
3. **Verwerken.** "Verwerk deze video" of "Verwerk alle klaarstaande video's". Je ziet de voortgang, de snelheid
   en de resterende tijd.
4. **Controleren.** De lijst toont eerst alleen de twijfelgevallen. Bij elke telling speelt het stukje video in
   een lus. Toets de letter of het cijfer op de knop voor de categorie, Enter als het klopt, Delete als het geen voertuig of een
   dubbeltelling is. De lijst springt vanzelf naar de volgende.
5. **Exporteren.** Naar Excel (Samenvatting, Per interval, en elke telling met link naar de snapshot) of CSV.
   Het tabblad **Ruwe data** en de CSV bevatten één rij per passage met alles wat het programma ervan weet:
   tijdstip, datum, weekdag, uur, interval, tellijn, richting, herkomst en bestemming (kruispunt), klasse met
   RDW-categorie, NDW-lengteklasse en driedeling, snelheid en marge, twijfel en reden, dag of nacht, of het
   voertuig door het model of alleen aan zijn lampen is gezien, het model, video, beeldnummer en track-id.
   Het tabblad is een Excel-tabel (RuweData): kies Invoegen > Draaitabel en je kunt meteen draaien. Verwijderde
   tellingen staan erin met `telt_mee` = nee; filter daarop. "Ruwe data alle video's" zet de passages van alle
   verwerkte video's in de lijst onder elkaar in één bestand (Excel of CSV).

## Snelheid per voertuig

Teken in het instelscherm onder "Snelheid meten" twee **ijklijnen** over onderbroken wegmarkering (op de autosnelweg
3 m streep, 9 m gat; andere maten zijn te kiezen). De tweede lijn mag op de andere rijbaan liggen; de afstand dwars
op de weg hoeft niet precies te kloppen, die heeft geen invloed op de snelheid. Het programma zoekt zelf de
streepjes, controleert de uitkomst (lengte van de streepjes, periode per lijn, restfout) en weigert een ijking die
niet klopt. Het gele raster moet daarna 6 m langs en 3,5 m dwars op de weg liggen.

- Elke telling krijgt een snelheid in km/h met een **95%-marge** (meetspreiding van het spoor en onzekerheid van de
  ijking samen). In Excel staat een blad "Snelheid" met per stroom en categorie het gemiddelde, V50, V85, maximum en
  een verdeling per 10 km/h; in "Tellingen" en de CSV staan snelheid en marge per voertuig.
- De snelheid wordt alleen gemeten op het geijkte stuk weg en tot ongeveer één rijbaan naast de buitenste ijklijn.
  Teken de ijklijnen dus zo lang mogelijk. Een voertuig dat daar te kort te zien is, krijgt geen snelheid.
- De tijd komt uit de klok die de camera in beeld zet: bij één camera bleek het bestand 25 beelden/s te zeggen
  terwijl de camera er 30 per seconde opnam (alle snelheden zouden 17% te laag zijn). Het programma meet dat zelf.
- Gemeten tegen een onafhankelijke referentie (176 voertuigen, A1 en A15): gemiddeld −0,4% afwijking; per rijrichting
  tussen −1,4% en +0,5%. Zie `tools/meten/snelheid/`.

## Het programma leert van je correcties

Elke beoordeling in het controlescherm wordt bewaard als voorbeeld. Bij de volgende video vergelijkt het programma
elk voertuig ook met die voorbeelden. Hoe meer je controleert, hoe minder twijfelgevallen. De voorbeelden staan
in `%LOCALAPPDATA%\Verkeerstelling\trainingsdata`; kopieer die map naar een andere pc om de kennis mee te nemen.

## Trainingsbibliotheek en bijtrainen

Na elke video zet het programma de twijfelgevallen over de klasse en een kleine steekproef klaar in het tabblad
**4. Leren**. Daar label je per vel van dertig uitsnedes, start je het bijtrainen en zie je per modelversie de
blinde meting en het advies. Alle uitsnedes, labels (met wie en wanneer), de vaste blinde camera's en de
modelversies staan in één map, de trainingsbibliotheek. Uitleg: [docs/leerkringloop.md](docs/leerkringloop.md).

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
   ongemarkeerde bewegingen juist en telde de tool zonder nakijken 5 tot 20% te veel. Eén auto werd gemist doordat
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
