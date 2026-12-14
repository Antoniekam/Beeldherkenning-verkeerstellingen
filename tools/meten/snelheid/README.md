# Snelheid meten: werkwijze en uitkomst

Code: `verkeerstelling/snelheid.py` (klok, ijking, snelheid per spoor), gebruikt in `pipeline.py`, `export.py` en de app.

## Hoe de snelheid wordt bepaald

1. **Tijd.** De camera zet een klok in beeld (zwart vak bovenin). `klok_fps` telt hoeveel beelden er per
   kloksecond in het bestand staan. Wijkt dat meer dan 0,5% af van wat het bestand zegt, dan rekent het programma met
   de klok. Gevonden: `6mm_aquaduct_test.mp4` zegt 25 beelden/s, de camera nam er 30 per seconde op (snelheden
   zouden 17% te laag zijn). De andere clips (61, 27, 0201, A1 10 beelden/s, A15, camera 26) kloppen.
2. **IJking.** Lijnen over de wegmarkering. De streepjes worden gevonden met een top-hat-filter,
   samengevoegd, op een licht gebogen lijn gelegd (lens) en genummerd met een projectieve reeks (RANSAC), met een
   controle op de verhouding streep/periode. Een streep die door de beeldrand of het lijneinde is afgesneden, valt
   af (ook de stukjes die erbij horen). Beelden breder dan 1920 worden voor het zoeken verkleind.
   - Begin en eind van elk streepje worden als paar gebruikt: het model vergelijkt het beeldmidden van de
     afgebeelde begin- en eindpunten met het gemeten beeldmidden. Onscherpte schuift begin en eind allebei naar
     buiten en valt zo weg. Het beeldmidden van een lange streep (9 m) is door het perspectief níet het midden op
     de weg; de oude aanpak gaf daardoor op een proefbeeld 1,2% te kort, nu 0,3-0,5%.
   - Twee rekenmodellen: een vrije homografie, en een cameramodel (brandpuntsafstand, plaats, stand, en
     lensvervorming volgens het delingsmodel met één parameter λ; optisch midden in het beeldmidden). Het
     cameramodel wordt gekozen als de restfout daarmee onder 80% van die van de homografie komt.
   - **Twee onderbroken lijnen** (elk minstens vier streepjes): de dwarsafstand doet er niet toe. Hoe de
     streepjes van de twee lijnen langs de weg ten opzichte van elkaar liggen, is onbekend; dat geeft een scheve
     verschuiving die de afstand langs een rijstrook niet verandert.
   - **Eén onderbroken lijn met aan weerszijden een doorgetrokken lijn** (tweestrooksweg: middenstreep en
     kantstrepen): nu ook mogelijk. Alleen de verhouding van de dwarsafstanden telt (bijv. −3 en +3). Een fout van
     3% in die verhouding wordt doorgerekend en in de marge opgenomen (typisch 1-2,5% in de snelheid). Met één
     onderbroken lijn en één doorgetrokken lijn blijft het wiskundig onbepaald.
   - Van de doorgetrokken lijnen telt alleen het stuk naast de streepjes (plus een kwart): daar wordt gemeten, en
     bij een groothoeklens trekt een lang stuk dichtbij de fit scheef.
   - Zelfcontrole: periode (begin tot begin en eind tot eind) en streeplengte per lijn opnieuw gemeten met de
     uitkomst, restfout. Afgekeurd bij een restfout boven 0,3% van de beeldbreedte of een schaalfout boven 3%.
   - Geschilderde maat: op PDOK-luchtfoto's (8 cm) van 112 ketens op 18 autosnelwegen (`luchtstreep.py`,
     punten in `uitkomst/luchtfoto_punten.txt`) was de periode gemiddeld 12,01 m (p10 11,88, p90 12,11), dus ca.
     0,7% spreiding per lijn. Die zit in de marge.
   - Proefbeeld groothoek (`tests/test_snelheid.py`): tweestrooksweg met 9-3-middenstreep, kantstrepen op ±3,1 m
     opgegeven als ±3, λ = −0,3: λ teruggevonden (−0,300), afstand langs beide rijstroken 40 m → 39,8-39,9 m.
3. **Snelheid per voertuig.** Onderkant-midden van het kader → meters, alleen waarnemingen op het geijkte stuk
   weg en tot 12 m naast de buitenste ijklijn, robuuste helling (Theil-Sen) van afstand tegen tijd. Marge (95%) =
   betrouwbaarheidsinterval van de helling gecombineerd met de schaalfout van de ijking.

## Onafhankelijke referentie (`referentie.py`)

Per voertuig de tijd tussen twee dwarslijnen door het begin van streepje a en b op één ijklijn (afstand = (b − a) ×
12 m). Het moment van passeren komt niet uit het detectiekader, de homografie of de helling, maar uit
achtergrondaftrek op volle resolutie (onderste rij van het voertuig), met interpolatie tussen beelden.

| Stuk | Richting | Afstand | Voertuigen | Afwijking gem. | Spreiding (sd) | Binnen marge |
|---|---|---|---|---|---|---|
| A15 (`dcc_b`, 90 s) | wegrijdend | 60 m | 55 | +0,49% | 0,64% | 96% |
| A1 (`c10b`) | tegemoetkomend | 36 m | 47 | −0,02% | 0,73% | 98% |
| A1 (`c10b`) | wegrijdend | 48 m | 74 | −1,41% | 2,50% | 80% |
| **Samen** | | | **176** | **−0,4%** | | **90%** |

Bij 100 km/h is dat gemiddeld binnen 1,5 km/h per rijrichting. Snelheid gevonden voor alle tellingen van de
geijkte rijbanen (A15 108/108, A1 272/272).

Wat is geprobeerd en afgevallen:
- Ook meten op 25% buiten het geijkte stuk (verder weg): A1 wegrijdend −3,1% en maar 31% binnen de marge. Alleen
  binnen het geijkte stuk: −1,4%. Daarom staat de rand nu op 0.
- Lensvervorming (radiale k1) vrij meeschatten bij de homografie: A1 wegrijdend werd slechter (−4,4%). Nu
  alleen via het cameramodel, en alleen als dat duidelijk beter past (op A15/A1 blijft de homografie gekozen).
- Correctie voor de hoogte van de bumper: niet nodig gebleken (tegemoetkomend −0,0%).
- De 6mm-camera (andere rijbaan niet in hetzelfde vlak) wordt door de zelfcontrole afgekeurd; daar geeft het
  programma geen snelheid.
- Camera 61: de referentie wordt verstoord door lange slagschaduwen; vier voertuigen met de hand nagemeten
  (bumper op de dwarslijn): −2,0, +1,9, +0,6, −1,4%.

### Camera 26 (groothoek, lage camera, 14 dec)

Alleen in de verte streepjes (3-9, 5 stuks); dichtbij alleen één streep, afgesneden door de
beeldrand. De lijn links ernaast heeft streep ≈ tussenruimte (maat onbekend) en de lijnen op de andere rijbaan ook,
dus die kunnen niet als maat dienen. IJking: de 3-9-lijn plus de lijn links (−3,5) en de doorgetrokken lijn rechts
(+3,5), beide als doorgetrokken lijn → cameramodel, λ +0,07, restfout 0,7 beeldpunt, periode 12,16 m, schaalfout 2,9% (marge ca. 6%). Eerst
werd deze camera afgekeurd; nu ijkt hij automatisch (`uitkomst/ijking_d26.json`).

Controle op `d26b` (90 s, 64 tellingen, 98% met snelheid): tegen de referentie +0,8% (16 voertuigen, sd 1,9%,
alle binnen de marge). Maar de referentie zelf hangt hier af van de ijking (de dwarslijn van de streep naar de
rijstrook loopt door een sterk vervormd beeld): met de referentie op een iets andere ijking +4,2% (11 voertuigen,
82% binnen de marge). Eerlijk: camera 26 meet binnen ongeveer ±4%, en de marge (≈6%) zegt dat ook.

### Tweestrooksweg HLT (ReoLink, 2560x1440, 14 dec)

Niet automatisch te ijken: de middenstreep (waarschijnlijk 9-3, waarschuwingslijn) is grotendeels weggesleten en
er lopen gietnaden (bitumen) langs die als streep worden gezien; maar een paar streepjes in de verte. Met de
plek van de camera kan de maat uit een luchtfoto komen (zoals bij de snelwegperiode).

Open: A1 wegrijdend heeft een grotere spreiding (2,5%) dan de andere richtingen; de marge vangt 80%.

## Zelf nadoen

```
python klok.py VIDEO 120                 # beelden per kloksecond
python bg.py VIDEO achtergrond.png       # mediaan van 40 beelden
python ijktest.py achtergrond.png '[[[x1,y1],[x2,y2],0,3,9],[[...],[...],-14,3,9]]' uit.png   # ijking + plaatje
python verwerk.py VIDEO uit.png.json tellijnen.json run.pkl
python referentie.py run.pkl uit.png.json VIDEO achtergrond.png 0 0 4 ref.json
python vergelijk.py run.pkl uit.png.json ref.json
python luchtstreep.py A1:159812,464309   # periode op de luchtfoto (RD-coördinaten)
```

De ijkingen en referentie-uitkomsten per voertuig staan in `uitkomst/`.
