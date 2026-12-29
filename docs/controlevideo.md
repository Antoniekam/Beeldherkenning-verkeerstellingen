# Controlevideo: één op één nakijken

De controlevideo is de hele verwerkte opname met alles erin wat het programma zag en telde. Je kunt hem op twee
manieren maken:

- zet vóór het verwerken **Controlevideo erbij maken** aan (geldt ook voor "Verwerk alle"); de video komt naast de
  opname te staan als `<naam> controlevideo.mp4`;
- of kies achteraf in Controleren **Exporteren > Controlevideo van alles…**. Je correcties zitten er dan in, en je
  kunt gewoon verder werken terwijl hij wordt gemaakt.

## Zo lees je hem

Eén regel: **elk voertuig voorbij de tellijn hoort precies één gekleurd kader met één nummer te hebben.**

| In beeld | Betekenis |
|---|---|
| Gekleurd kader met nummer, en de eerste 2 seconden ook soort en richting | Geteld. De kleur hoort bij de stroom; het nummer is het nummer in Controleren en Excel. Een `?` betekent dat de telling nog bij de twijfelgevallen staat |
| Wit kader | Gezien, (nog) niet geteld. Voorbij de tellijn hoort geen wit kader meer te rijden |
| **Rood kader, NIET GETELD** | Ging over de tellijn, of verdween er vlak voor of begon er vlak achter, zonder telling. Kijk hier het eerst. Soms is het een los stuk van een voertuig dat al telt, zoals de cabine naast de oplegger |
| Grijs kader | Geteld, maar telt niet mee: weggehaald, langs het einde van de lijn, of buiten "Wat telt mee?" |
| Dun gekleurd kader zonder nummer | Een tweede kader op een voertuig dat al telt, zoals een aanhanger |
| Geen kader | Het programma zag het niet, of het staat stil |

- **Gemist:** een voertuig voorbij de lijn met een wit, rood of ontbrekend kader.
- **Dubbel:** één voertuig met twee nummers. Vermoedt het programma dat zelf, dan staat er "dubbel?" in de lijst rechts.

Rechts naast het beeld lopen de tellers op, per stroom (dus per richting) en per soort, met de laatste tellingen
eronder. Bij meer dan vier stromen staat per soort alleen het totaal.

Na het maken meldt het programma op welke momenten iets rood werd. Een voertuig dat het programma helemaal niet zag,
staat daar niet bij: dat zie je alleen door te kijken.

## Techniek

- `sporen.py` bewaart tijdens het verwerken waar elk gevolgd voertuig was, ook van ongetelde. Zonder dat bestand
  (telling uit 1.7.1 of ouder) staat er alleen rond het tellen een kader; opnieuw verwerken lost dat op.
- Een ongeteld spoor geldt als los stuk van een geteld voertuig als het minstens 80% van zijn leven voor minstens 80%
  in dat kader ligt. Dat is met opzet streng: liever een rood kader te veel dan een gemist voertuig dat niet opvalt.
- Het volgen zet soms kort een tweede kader op een voertuig dat al telt, of gaat na een onderbreking verder onder
  een nieuw spoor. Zo'n kader werd eerst rood, waardoor op een drukke snelweg het rood niets meer zei. Het hoort nu
  bij het getelde voertuig (dun kader zonder nummer) als het minstens de helft van zijn leven samen met dat voertuig
  in beeld is en er minstens 30% van die tijd voor minstens 30% mee samenvalt, of als het ene spoor binnen 8 beelden
  op dezelfde plek verdergaat als het andere. Een voertuig dat alleen even achter of naast een ander rijdt blijft rood.
- Twee gevallen kwamen daar op 29 december 2026 bij. **Overname:** het getelde spoor houdt op terwijl het ongetelde
  kader er minstens 80% van de tijd op lag; dat kader rijdt dan als hetzelfde voertuig door (vrachtwagen met oplegger).
  **Springend kader:** een kader dat bij de lijn begint of ophoudt, in minstens 40% van de beelden niet gezien is en
  minstens 45% van zijn leven op getelde voertuigen ligt, ook als dat er meer dan één zijn. Een spoor dat de lijn zelf
  kruist valt hier nooit onder. Een los stuk mag nu ook in een ander los stuk van hetzelfde getelde voertuig liggen
  (bestuurder achter de voorruit).
- "Vlak voor de lijn verdwenen of er vlak achter begonnen" geldt voor elke klasse, ook voor een los gezien persoon:
  van een motor achter een bestelbus ziet het model soms alleen de bestuurder.
- Een kader telt pas als bewegend wanneer het echt van plaats verandert. Een bord of paal waarvan het kader alleen
  trilt krijgt geen kader meer.
- Lezen, tekenen en coderen lopen tegelijk. Coderen gebeurt met het meegeleverde ffmpeg (los programma, pakket
  `imageio-ffmpeg`): op de videokaart als dat kan (NVIDIA, Intel, AMD), anders op de processor.
- De telling verandert niet: de controlevideo leest alleen de uitkomst.

## Proef op echte beelden

Twee stukken (25 december 2026), geteld zonder het categoriemodel en bij het tweede stuk bewust met alleen het snelle
detectiemodel, dat daar tekortschiet:

- **Weg achter een reling, 52 seconden** (`f01b`, handtelling 13 voertuigen op de weg). Eén voertuig ontbrak: een rode
  auto die op de lijn achter een bestelbus schuilging. In de video wordt hij rood, vlak voor en vlak na de lijn. De
  lijnbus die twee keer telde, draagt zichtbaar twee nummers. Het derde rode kader is een auto die onder "Voetganger"
  telde.
- **Snelweg A1, 70 seconden** (`c10b`, 126 tellingen). Twee rode kaders, allebei bekeken. Eén (16 s) is
  waarschijnlijk een echt gemiste auto, die op de lijn vrijwel helemaal achter een vrachtwagen schuilgaat; het andere (8 s)
  hoort bij een vrachtwagen die al telde.

De afstand waarbinnen "vlak voor de lijn" geldt (`KWIJT`) is op deze twee stukken gekozen, dus dit is geen blinde meting.

### Proef "haal een telling weg" (26 december 2026)

Op 3 minuten drukke snelweg (A15, 399 tellingen) en 3 minuten rotonde (46 tellingen) is telkens één telling
weggehaald; het voertuig hoort dan rood te worden.

| | Rode kaders in de video | Weggehaalde telling wordt rood |
|---|---|---|
| Snelweg, 1.8.0 | 41 | 393 van 398 |
| Snelweg, nu | 20 | 390 van 398 |
| Rotonde, 1.8.0 | 14 | 42 van 46 |
| Rotonde, nu | 8 | 42 van 46 |

Van de drie die op de snelweg niet meer rood worden is er één nagekeken: dat was een dubbeltelling (drie nummers op
twee auto's). Onder de 20 rode kaders zit nu een echt gemiste motor die op de lijn achter een bestelbus reed; in 1.8.0
bleef die wit. De rest is vooral de cabine van een vrachtwagen die naast de eigen oplegger een los kader krijgt. De
grenzen zijn op deze twee stukken gekozen, dus ook dit is geen blinde meting.

### Minder rood na een spoorwissel (29 december 2026)

Opnieuw geteld met de hele tool, nu met een tweede, zwaardere toets: ook het spoor rond de lijn wordt weggehaald, alsof
het voertuig daar achter een ander schuilging. Dat lijkt het meest op een echt gemist voertuig. Script:
`tools/meten/telling/weghaaltoets.py`.

| | Tellingen | Rode kaders, eerst | Rode kaders, nu | Gewone toets, eerst en nu | Zware toets, eerst | Zware toets, nu |
|---|---|---|---|---|---|---|
| Snelweg A15, 170 s | 398 | 20 | 12 | 390 van 398 | 391 van 396 | 390 van 396 |
| Rotonde Best, 5 min | 69 | 16 | 11 | 63 van 69 | 65 van 67 | 65 van 67 |
| Kruispunt camera 28, 3 min | 126 | 7 | 5 | 119 van 126 | 123 van 126 | 123 van 126 |
| ReoLink, schemer, 5 min | 117 | 4 | 3 | 113 van 117 | 115 van 116 | 115 van 116 |
| Snelweg A1, 167 s | 271 | 8 | 8 | 268 van 271 | 271 van 271 | 271 van 271 |

De grenzen zijn gekozen op de eerste twee stukken; de andere zijn pas daarna bekeken. Op de snelweg A15 zijn alle rode
kaders met het oog nagekeken: 7 van de 12 zitten op 5 voertuigen die echt niet geteld zijn (vier auto's achter een
vrachtwagen en de motor achter de bestelbus), de andere 5 zijn nog onterecht. Die vier auto's ontbreken ook in de
handtelling van dit stuk, die op de tool leunde. De ene telling die in de zware toets niet meer rood
wordt (nummer 93) is zelf een dubbeltelling: het voertuig is dan nog steeds geteld als nummer 91. Op de A1 veranderde
er niets: daar is het rood vooral een voertuig dat achter een ander schuilging, plus een paar losse aanhangers en
onderdelen van een vrachtwagen.
