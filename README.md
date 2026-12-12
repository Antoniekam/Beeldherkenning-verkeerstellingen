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
   een lus. Toets 1 t/m 9 voor de categorie, Enter als het klopt, Delete als het geen voertuig of een
   dubbeltelling is. De lijst springt vanzelf naar de volgende.
5. **Exporteren.** Naar Excel (Samenvatting, Per interval, en elke telling met link naar de snapshot) of CSV.

## Het programma leert van je correcties

Elke beoordeling in het controlescherm wordt bewaard als voorbeeld. Bij de volgende video vergelijkt het programma
elk voertuig ook met die voorbeelden. Hoe meer je controleert, hoe minder twijfelgevallen. De voorbeelden staan
in `%LOCALAPPDATA%\Verkeerstelling\trainingsdata`; kopieer die map naar een andere pc om de kennis mee te nemen.

## Wat er wordt opgeslagen

Naast elke video komt een map `<videonaam>_telling` met `telling.json` (instellingen, tellijnen en alle
tellingen, zodat je later verder kunt), `snapshots/` (uitsnede met kader per telling), `crops/` en de exports.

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
