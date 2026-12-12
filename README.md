# Verkeerstelling

Windows-programma dat voertuigen in videobeelden (kleur en zwart-wit) herkent, volgt en telt per verkeersstroom.

Categorieën: Licht, Middelzwaar, Zwaar, Bus, Motor, Brom-/snorfiets, Fiets, Voetganger, Landbouwvoertuig.

## Installeren (eenmalig)

1. Installeer Python 3.10 of nieuwer van python.org en vink "Add python.exe to PATH" aan.
2. Dubbelklik op `installeren.bat`. Dit installeert alles, inclusief de NVIDIA-bibliotheken voor de GPU.
3. Zorg voor een actuele NVIDIA-driver.

## Gebruiken

Dubbelklik op `start.bat`.

1. **Instellen.** Open een video en sleep met de muis een tellijn over de weg. De pijl geeft de richting "heen" aan.
   Bij een kruispunt teken je een lijn op elke arm en vink je "Kruispunt" aan; een stroom is dan "lijn A → lijn B".
   Controleer het begintijdstip van de opname (wordt uit de bestandsnaam gehaald als dat kan).
2. **Verwerken.** Het programma laat de voortgang, de snelheid en de resterende tijd zien.
3. **Controleren en exporteren.** De lijst toont eerst alleen de twijfelgevallen. Bij elke telling speelt het
   stukje video in een lus. Toets 1 t/m 9 voor de categorie, Enter als het klopt, Delete als het geen voertuig
   of een dubbeltelling is. Exporteer daarna naar Excel of CSV.

## Wat er wordt opgeslagen

Naast de video komt een map `<videonaam>_telling` met:

- `telling.json`: instellingen, tellijnen en alle tellingen (je kunt later verder controleren)
- `snapshots/`: per getelde passage een uitsnede met kader
- de Excel- en CSV-export (tabbladen Samenvatting, Per interval en Tellingen met link naar elke snapshot)

Elke handmatige beoordeling wordt ook bewaard in `%LOCALAPPDATA%\Verkeerstelling\trainingsdata` en dient later
om het model bij te trainen op de 9 categorieën.

## Techniek en licenties

- Detectie: YOLOX (Apache 2.0) via ONNX Runtime; gebruikt TensorRT of CUDA als die beschikbaar zijn, anders de processor.
- Volgen: eigen tracker in de stijl van ByteTrack.
- Interface: PySide6 (LGPL).

Het basismodel kent zes klassen (voetganger, fiets, auto, motor, bus, vrachtwagen). Tot het model is bijgetraind
geldt: middelzwaar/zwaar wordt geschat op grootte, motor en brom-/snorfiets worden als twijfelgeval aangeboden,
en landbouwvoertuig en auto met aanhanger wijs je handmatig toe in het controlescherm.

## Tests

    pip install pytest
    pytest
