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
| **Rood kader, NIET GETELD** | Ging over de tellijn, of verdween er vlak voor of begon er vlak achter, zonder telling. Kijk hier het eerst. Soms is het een los stuk van een voertuig dat al telt |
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
