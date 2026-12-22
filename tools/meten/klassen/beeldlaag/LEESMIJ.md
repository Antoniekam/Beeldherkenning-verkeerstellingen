# Bijgetrainde beeldlaag (december 2026)

De klassenlaag (`verkeerstelling/klassen_model.npz`) is een lineaire laag op de vaste CLIP-vector. De beeldlaag
gaat een stap verder: het laatste blok van het beeldmodel is bijgetraind op nagelopen uitsnedes, met een eigen
klassenlaag erachter. De eerste elf blokken blijven gedeeld, dus de CLIP-vector zelf (nodig voor de
beschrijvingen en de eigen voorbeelden van de gebruiker) verandert niet en de rekentijd nauwelijks.

- Gewichten: `tools/meten/klassen/beeldlaag.npz` (float16). `tools/export_clip.py` bouwt ze in
  `clip_vision.onnx` in als tweede uitvoer `klassen` (kans per klasse). De tool gebruikt die uitvoer als hij
  er is (`Classifier.embed(..., with_classes=True)`); een ouder model zonder die uitvoer blijft werken.
- Data: 3.943 uitsnedes van eerder (`../data.npz`) plus 2.572 nieuwe uit 331 stukken van 10 minuten uit het
  eigen projectarchief (snelweg, op- en afritten, kruispunten, rotondes, fietspad; kleur 1080p/4K en grijs
  720p; dag, spits, schemer, donker). De uitsnedes en labels staan niet in deze repository.
- Verdeling: de oude controlestukken en een kwart van de nieuwe camera's (hele camera's) doen niet mee met
  trainen en dienen alleen voor de meting.

Werkwijze (scripts in deze map, paden staan bovenin elk script en horen bij de werkmap van de trainsessie):

1. `mine3.py` haalt per stuk uitsnedes uit de sleutelbeelden (1 beeld per 5 s, YOLOX-s).
2. `embed3.py` filtert stilstaande detecties, rekent de CLIP-vector uit en sorteert voor met het huidige model.
3. `sheet3.py` / `sheetmix.py` maken genummerde contactvellen; `setlab3.py` legt de labels per vel vast.
   Alleen duidelijke gevallen krijgen een klasse, de rest telt niet mee.
4. `train3.py` traint de lineaire laag (startpunt), `ft3.py cache` en `ft3.py train 6` trainen het laatste blok.
5. `pt2npz.py` zet de uitkomst om naar `beeldlaag.npz`; `evalonnx.py` meet het geëxporteerde model met de
   echte `Classifier`.

Uitkomst: zie `docs/klassen.md`, "Bijgetrainde beeldlaag".

Tweede ronde (na 1.3.0): `embed5.py` doet stap 2 in één keer met het nieuwe model (ook `sel4.json` voor
`sheet4.py`), `pred4.py` sorteert bestaande stukken opnieuw voor, `sheet4.py` maakt vellen van nog niet
beoordeelde uitsnedes per voorspelde klasse. `vote1.py` zoekt rond een gelabelde uitsnede het spoor van het
voertuig terug, `vemb.py` controleert dat het spoor hetzelfde voertuig volgt, `vote2.py` vergelijkt één
uitsnede met stemmen. De tussenuitkomsten van `ft3.py cache` nemen 0,6 MB per uitsnede in; reken op 2x de
omvang aan vrije schijfruimte.

Na 1.4.0 (zie docs/klassen.md): `ft4.py` (trainen met beeldvariatie, geen winst), `big1.py`/`big2.py` (vector en
lineaire laag van het grote beeldmodel ViT-L/14), `ft5.py cache|train 6` (laatste blok van het grote model
bijtrainen; `pt2npz.py ft5_L.pt ../beeldlaag_groot.npz`), `evalsave.py` en `ens.py` (twee modellen samen),
`schoon.py` (uitkomst zonder de twijfelachtige labels uit de tweede ronde).

Bij een volgende trainronde met extra uitsnedes: `cacheadd.py B|L` vult de tussenuitkomsten van beide modellen
aan zonder de hele cache te kopiëren, en `predpt.py B|L MODEL.pt UIT` rekent de uitkomst van een bewaard
model op controlestukken en blinde camera's opnieuw uit.
