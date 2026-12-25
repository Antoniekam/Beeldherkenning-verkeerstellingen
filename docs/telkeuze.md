# Wat telt mee?

Met de knop **Wat telt mee?…** (bij het instellen en bij het controleren) kies je wat in de uitkomst komt:

| Vraag | Zo doe je het |
| --- | --- |
| Alleen één strook tellen | Zet bij de tellijn het aantal stroken, of klik **Zelf zoeken**. Sleep de witte bolletjes naar de strepen op de weg en vink de andere stroken uit. |
| Alleen een bepaalde route | Vink de andere routes uit. Op een kruispunt zijn dat bewegingen als `Noord → Oost`, op een gewone weg de rijrichtingen. |
| Alleen bepaalde voertuigen | Vink de andere soorten uit. |
| Een stuk van het beeld niet tellen | Klik **Vlak tekenen** en klik de hoekpunten aan. Klik op het eerste punt om het vlak te sluiten. |

De keuze is een filter op de uitkomst. Het programma telt altijd alles. Een passage buiten de keuze blijft bewaard,
met de reden, en telt weer mee zodra je de keuze terugzet. De video hoeft niet opnieuw. Je kunt wel altijd meer
uitvinken, maar nooit ongemerkt iets kwijtraken: boven de lijst staat hoeveel passages buiten je keuze vallen, het
filter **Buiten je keuze** toont ze, en de keuze staat bovenaan het Excel-bestand.

## Hoe het werkt

- **Het punt op het wegdek beslist.** Voor elke passage bewaart de teller waar op de tellijn het midden van de onderkant
  van het kader de lijn sneed (`Event.plek`, 0 = begin, 1 = eind). Dat punt ligt in precies één strook en binnen of buiten
  een vlak. Het midden van het kader zou een hoge vrachtwagen in de strook ernaast zetten.
- **Dicht bij een strookgrens** (binnen 12% van de strookbreedte) krijgt de passage `strook_onzeker = ja`.
- **Zelf zoeken** kijkt waar de voertuigen de lijn kruisten. Rijstroken geven bulten; de grens komt in het dal ertussen.
  Er zijn minstens 20 voertuigen nodig, en een bult van minder dan 4 voertuigen telt niet als strook.
- **Uitgevinkt in plaats van aangevinkt** wordt bewaard. Een route of soort die later opduikt telt dus gewoon mee.
- **Een vlak werkt op de tellijn.** Raakt een vlak geen tellijn, dan verandert er niets en zegt het venster dat.

In Excel staat een tabblad **Per strook**. De ruwe data heeft de kolommen `strook`, `strook_onzeker` en `buiten_telkeuze`.

## Waarom geen masker en geen filter in het model

Andere programma's sluiten soms al vóór het volgen een stuk beeld of een voertuigsoort uit. Dan begint of eindigt het
spoor op de rand van dat stuk, of valt het weg als het model een bestelauto enkele beelden "vrachtwagen" noemt. Dat geeft
gemiste en dubbele voertuigen. De documentatie van Frigate waarschuwt daar zelf voor. Het onderzoek met bronnen staat in
het [verslag telmethoden](https://claude.ai/artifact/1Bp8VwyBUVrAa7yEwZRc1W).

## Beproefd

De grenzen uit **Zelf zoeken** zijn op vier opnames naast de strepen op de weg gelegd (A1, aquaduct, camera 54 en camera
28). Op de snelwegen lagen ze tussen de rijstroken. Op een kruispunt, waar voertuigen schuin over de lijn rijden, is het
een beginvoorstel dat je zelf goed sleept. Daarna zijn 120 willekeurige voertuigen op
twee snelwegen (60 op de A1, 60 op het aquaduct) op het oog nagekeken: er was geen duidelijk verkeerde strook bij. De
voertuigen dicht bij een grens waren gemarkeerd als onzeker. Dat is een steekproef, geen volledige handtelling.
