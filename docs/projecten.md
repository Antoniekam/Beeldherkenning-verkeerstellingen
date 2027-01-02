# Projecten en de rij video's

Elk **project** heeft zijn eigen rij video's. Bovenaan de zijbalk staat de naam van het project; klik erop om te
wisselen, een nieuw project te maken (leeg, of in één stap van een map met opnamen), de naam te wijzigen of het
project te verwijderen. Een project verwijderen of een rij leegmaken raakt nooit de video's of de tellingen: die
staan in de map `<video>_telling` naast elke video.

## De rij beheren

- **Meer tegelijk kiezen**: Shift of Ctrl ingedrukt houden, of Ctrl+A. Met Delete of de min-knop gaan ze uit de lijst.
- **Knop met drie puntjes**: verwerkte video's uit de lijst halen, ontbrekende video's opruimen, sorteren (naam,
  begintijd, camera; in die volgorde wordt ook verwerkt) en de rij leegmaken.
- **Rechtermuisknop**: verplaatsen naar een ander project, map openen, opnieuw verwerken.
- **Zoeken en filteren** verschijnen vanaf acht video's: zoeken op naam, camera of locatie, en filteren op stand
  (nog instellen, klaar om te verwerken, verwerkt, nog te controleren, niet gelukt).
- **Tijdens het verwerken** kun je video's die nog wachten uit de wachtrij halen (Delete of rechtermuisknop). Ze
  blijven in de lijst staan en komen alleen in deze ronde niet meer aan de beurt.

## Waarom het starten nu direct gaat

Een project is één bestand op de eigen schijf: `%LOCALAPPDATA%\Verkeerstelling\projecten\<id>.json`, met in
`index.json` de namen en welk project het laatst open stond. Per video staat daarin alles wat de lijst toont:
begintijd, camera, locatie, tellijnen en de stand van de telling (verwerkt, gestopt, aantal geteld, aantal nog te
controleren). Bij het starten wordt dus geen enkel bestand bij de video's gelezen.

Tot en met 1.9.5 las het programma bij het starten voor elke video `telling.json` in de map bij de video, nog voor
het venster verscheen. Met 435 verwerkte video's op een Google Drive-map duurde dat minuten.

De telling zelf (`Project.laad`) wordt pas gelezen als een video wordt geopend, als hij aan de beurt is bij het
verwerken, of voor "Ruwe data van alle video's" (dan met een voortgangsbalk). Een video die de lijnen van een
andere volgt leest niets: hij krijgt lijnen en instellingen van zijn voorbeeld.

De videolijst van 1.9.5 en ouder (`videolijst.json`) wordt bij de eerste start het project "Mijn video's". Eenmalig
haalt het programma dan de stand van elke telling op, met het venster al in beeld en een voortgangsbalk; afbreken
mag, dan gaat het de volgende keer verder.

Video's waarvan het bestand niet te vinden is, blijven in de lijst staan. Vroeger verdwenen ze bij het starten;
stond de Drive-map even niet aangesloten, dan was de hele rij weg.
