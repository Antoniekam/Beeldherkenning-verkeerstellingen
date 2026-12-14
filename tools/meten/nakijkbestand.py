"""Maakt een nakijkbestand: één HTML-bestand waarin iemand per uitsnede zelf de klasse kiest.

De keuze van het programma staat er niet in, zodat de beoordeling onafhankelijk is. Het bestand werkt zonder
internet (dubbelklikken). De antwoorden blijven in de browser bewaard en zijn met de knop "Antwoorden opslaan"
als CSV-bestand te downloaden. Met nakijk_uitkomst.py wordt dat bestand naast de keuze van het programma gelegd.

Gebruik in Python:  maak(items, "nakijken.html")  met items = [{"id": ..., "crop": pad, "snapshot": pad}, ...]
"""
from __future__ import annotations

import base64
import html
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from verkeerstelling import categories as cat

EXTRA = [("Niet te zien", "Op deze beelden is niet te zien welke klasse het is"),
         ("Geen voertuig", "Geen voertuig, of maar een deel van een voertuig dat al geteld is")]

PAGE = """<!doctype html>
<html lang="nl"><head><meta charset="utf-8"><title>Nakijken voertuigklassen</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body{font-family:Segoe UI,Arial,sans-serif;margin:0;background:#f3f4f6;color:#111}
header{background:#1f3864;color:#fff;padding:10px 18px;display:flex;gap:18px;align-items:center;flex-wrap:wrap}
header b{font-size:18px} header span{opacity:.9}
main{display:flex;gap:18px;padding:16px;flex-wrap:wrap}
.pics{flex:1 1 520px;display:flex;gap:12px;align-items:flex-start;flex-wrap:wrap}
.pics figure{margin:0;background:#fff;padding:8px;border-radius:8px;box-shadow:0 1px 3px #0002}
.pics img{display:block;max-width:100%;height:auto;image-rendering:auto}
#crop{min-width:300px;max-height:60vh} #snap{max-height:60vh}
figcaption{font-size:13px;color:#555;margin-top:4px}
.keuze{flex:1 1 380px;display:grid;grid-template-columns:1fr 1fr;gap:6px;align-content:start}
button{font:inherit;padding:9px 10px;border:1px solid #9aa3b2;border-radius:6px;background:#fff;cursor:pointer;text-align:left}
button:hover{background:#e8eefc} button.gekozen{background:#cfe3ff;border-color:#1f3864;font-weight:600}
button.extra{background:#fff7e0} .nav{grid-column:1/3;display:flex;gap:6px;margin-top:8px}
.nav button{flex:1;text-align:center} #opslaan{background:#1f3864;color:#fff;border-color:#1f3864}
#uitleg{grid-column:1/3;font-size:13px;color:#444;min-height:2.6em}
kbd{background:#eef;border:1px solid #99a;border-radius:3px;padding:0 4px;font-size:12px}
</style></head><body>
<header><b>Nakijken voertuigklassen</b><span id="teller"></span><span id="klaar"></span>
<span>Kies wat u zelf ziet. Wat het programma koos staat er niet bij.</span></header>
<main>
<div class="pics">
<figure><img id="crop"><figcaption>Scherpste uitsnede van het voertuig</figcaption></figure>
<figure><img id="snap"><figcaption>Moment van tellen, het gele kader is het getelde voertuig</figcaption></figure>
</div>
<div class="keuze" id="keuze"></div>
</main>
<script>
const NAAM = __NAAM__, KLASSEN = __KLASSEN__, ITEMS = __ITEMS__;
const sleutel = 'nakijken-' + NAAM;
let antw = JSON.parse(localStorage.getItem(sleutel) || '{}'), i = 0;
const keuze = document.getElementById('keuze');
KLASSEN.forEach(([naam, uitleg, toets, extra]) => {
  const b = document.createElement('button');
  b.innerHTML = (toets ? '<kbd>' + toets + '</kbd> ' : '') + naam; b.title = uitleg; b.dataset.naam = naam;
  if (extra) b.className = 'extra';
  b.onmouseenter = () => document.getElementById('uitleg').textContent = naam + ': ' + uitleg;
  b.onclick = () => kies(naam); keuze.appendChild(b);
});
keuze.insertAdjacentHTML('beforeend', '<div id="uitleg"></div><div class="nav"><button id="terug">&larr; Vorige</button>' +
  '<button id="verder">Volgende &rarr;</button><button id="opslaan">Antwoorden opslaan</button></div>');
function toon() {
  const it = ITEMS[i];
  document.getElementById('crop').src = it.crop; document.getElementById('snap').src = it.snap || it.crop;
  document.getElementById('teller').textContent = 'Voertuig ' + (i + 1) + ' van ' + ITEMS.length;
  document.getElementById('klaar').textContent = Object.keys(antw).length + ' beoordeeld';
  keuze.querySelectorAll('button[data-naam]').forEach(b => b.classList.toggle('gekozen', antw[it.id] === b.dataset.naam));
}
function kies(naam) {
  antw[ITEMS[i].id] = naam; localStorage.setItem(sleutel, JSON.stringify(antw));
  const open = ITEMS.findIndex((it, k) => k > i && !(it.id in antw));
  if (open >= 0) i = open; else if (i < ITEMS.length - 1) i++;
  toon();
}
function opslaan() {
  const regels = ['id;klasse'].concat(ITEMS.map(it => it.id + ';' + (antw[it.id] || '')));
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob(['\\ufeff' + regels.join('\\r\\n')], {type: 'text/csv'}));
  a.download = 'nakijken-' + NAAM + '-antwoorden.csv'; a.click();
}
document.getElementById('terug').onclick = () => { if (i > 0) i--; toon(); };
document.getElementById('verder').onclick = () => { if (i < ITEMS.length - 1) i++; toon(); };
document.getElementById('opslaan').onclick = opslaan;
document.addEventListener('keydown', e => {
  if (e.key === 'ArrowLeft') document.getElementById('terug').click();
  else if (e.key === 'ArrowRight') document.getElementById('verder').click();
  else { const k = KLASSEN.find(c => c[2] && c[2].toLowerCase() === e.key.toLowerCase()); if (k) kies(k[0]); }
});
const eerste = ITEMS.findIndex(it => !(it.id in antw)); i = eerste >= 0 ? eerste : 0; toon();
</script></body></html>
"""


def _data_uri(path) -> str:
    p = Path(path)
    if not path or not p.exists():
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(p.read_bytes()).decode()


def maak(items: list[dict], out: str | Path, naam: str = "steekproef") -> Path:
    """Schrijft het nakijkbestand. De volgorde van items is de volgorde waarin ze getoond worden."""
    klassen = [[c, cat.DESCRIPTIONS[c], cat.SHORTCUTS[i], False] for i, c in enumerate(cat.FINE)]
    klassen += [[n, u, "", True] for n, u in EXTRA]
    data = [{"id": it["id"], "crop": _data_uri(it["crop"]), "snap": _data_uri(it.get("snapshot", ""))} for it in items]
    page = (PAGE.replace("__NAAM__", json.dumps(naam)).replace("__KLASSEN__", json.dumps(klassen, ensure_ascii=False))
            .replace("__ITEMS__", json.dumps(data)))
    out = Path(out)
    out.write_text(page, encoding="utf-8")
    return out


if __name__ == "__main__":
    print(html.escape(__doc__))
