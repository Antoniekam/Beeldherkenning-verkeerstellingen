# Snelheid meten: werkwijze en uitkomst

Code: `verkeerstelling/snelheid.py` (klok, ijking, snelheid per spoor), gebruikt in `pipeline.py`, `export.py` en de app.

## Hoe de snelheid wordt bepaald

1. **Tijd.** De camera zet een klok in beeld (zwart vak bovenin). `klok_fps` telt hoeveel beelden er per
   kloksecond in het bestand staan. Wijkt dat meer dan 0,5% af van wat het bestand zegt, dan rekent het programma met
   de klok. Gevonden: `6mm_aquaduct_test.mp4` zegt 25 beelden/s, de camera nam er 30 per seconde op (snelheden
   zouden 17% te laag zijn). De andere clips (61, 27, 0201, A1 10 beelden/s, A15, camera 26) kloppen.
2. **IJking.** Twee lijnen over onderbroken markering. De streepjes worden gevonden met een top-hat-filter,
   samengevoegd, op een licht gebogen lijn gelegd (lens) en genummerd met een projectieve reeks (RANSAC), met een
   controle op de verhouding streep/periode. Uit het midden van elk streepje (onscherpte schuift begin en eind
   allebei naar buiten, het midden niet) volgt een homografie beeld → wegdek.
   - Eén onderbroken lijn (ook met een doorgetrokken lijn erbij) is wiskundig niet genoeg: er blijft een
     projectieve vervorming over die de andere rijstroken uitrekt. Nagerekend, ook met een cameramodel met
     onbekende brandpuntsafstand. Daarom zijn twee onderbroken lijnen met elk minstens vier streepjes verplicht.
   - Hoe de streepjes van de twee lijnen langs de weg ten opzichte van elkaar liggen, is onbekend. Dat geeft een
     scheve verschuiving die de afstand langs een rijstrook niet verandert. De dwarsafstand schaalt alleen dwars.
   - Zelfcontrole: periode en streeplengte per lijn opnieuw gemeten met de uitkomst, restfout. Afgekeurd bij een
     restfout boven 0,3% van de beeldbreedte of een schaalfout boven 3%.
   - Geschilderde maat: op PDOK-luchtfoto's (8 cm) van 112 ketens op 18 autosnelwegen (`luchtstreep.py`,
     punten in `uitkomst/luchtfoto_punten.txt`) was de periode gemiddeld 12,01 m (p10 11,88, p90 12,11), dus ca.
     0,7% spreiding per lijn. Die zit in de marge.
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
- Lensvervorming (radiale k1) meeschatten in de ijking: A1 wegrijdend werd slechter (−4,4%), eruit gehaald.
- Correctie voor de hoogte van de bumper: niet nodig gebleken (tegemoetkomend −0,0%).
- Camera 26 (lensvervorming, te weinig streepjes) en de 6mm-camera (andere rijbaan niet in hetzelfde vlak) worden
  door de zelfcontrole afgekeurd; daar geeft het programma geen snelheid.
- Camera 61: de referentie wordt verstoord door lange slagschaduwen; vier voertuigen met de hand nagemeten
  (bumper op de dwarslijn): −2,0, +1,9, +0,6, −1,4%.

Open: A1 wegrijdend heeft een grotere spreiding (2,5%) dan de andere richtingen; de marge vangt 80%.

## Gewone weg: één gemeten lijn (25 december 2026)

Op een weg met alleen een middenstreep zijn er geen twee onderbroken lijnen. Met één gemeten lijn blijft er één
vrijheid over (hoe de schaal dwars over de weg verloopt). Die wordt vastgelegd door:

- **drie lijnen**: de gemeten lijn plus twee evenwijdige lijnen op verschillende dwarsafstand (kantstrepen). Alleen
  de verhouding van de dwarsafstanden telt.
- **horizon**: één andere lijn en de aanname dat de camera recht hangt. Alleen meten tot 4,5 m naast de gemeten lijn.

De gemeten lijn is een onderbroken lijn (nu ook met drie streepjes, en het patroon 9-3) of een **eigen afstand**:
twee aangeklikte punten langs de weg met een opgegeven lengte. Ligt die lijn van streepbegin tot streepbegin, dan
worden de streepbegins ertussen gevonden (`tussenstrepen`) en als gelijke stappen meegenomen.

Tegen de ijking met twee onderbroken lijnen (één lijn weggelaten, snelheid langs de weg per dwarspositie):

| Stuk | drie lijnen | horizon, één rijstrook ernaast | horizon, 14 m ernaast |
|---|---|---|---|
| A15 (`dcc_b`) | −2,1 tot +1,1% | −0,6 tot +1,1% | n.v.t. |
| A1 (`c10b`) | −0,4 tot +0,5% | −2,4 tot +2,9% | −10 tot +9% |

De derde lijn is daarbij uit de referentie afgeleid met 1,5 beeldpunt ruis. Met een eigen afstand tussen het eerste
en laatste streepbegin in plaats van de gevonden streepjes: tot 3,9% (drie lijnen).

Camera 130 (`hb_spits_1125_1636.mp4`, 5 minuten, 50 km/h-weg voor een rotonde, drie streepjes 9-3 in beeld): eigen
afstand 24 m over de middenstreep plus beide kantstrepen op ±3 m. 92 van 93 tellingen kregen een snelheid (V50 50,
V85 58 km/h). Tegen de referentie (`referentie.py`, tijd tussen de dwarslijnen door de twee uiteinden, 46 voertuigen):
gemiddeld +3,1%, sd 2,3%, 96% binnen de marge (rijstrook rechts +2,7%, links +5,5% bij 7 voertuigen). Met alleen de
linker kantstreep (horizon): +2,8%, sd 2,7%, 98% binnen de marge. De weg buigt daar en de streepuiteinden zijn
onscherp; de marge (ongeveer ±7% en ±9%) dekt dat.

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
