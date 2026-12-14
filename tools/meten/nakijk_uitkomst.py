"""Legt de antwoorden uit een nakijkbestand naast de keuze van het programma.

Gebruik:  python tools/meten/nakijk_uitkomst.py nakijken-NAAM-antwoorden.csv sleutel.csv

Het eerste bestand komt uit het nakijkbestand (knop "Antwoorden opslaan"), het tweede is het sleutelbestand dat bij
het maken van het nakijkbestand is weggeschreven (id;klasse van het programma). De uitkomst is per klasse:
hoeveel voertuigen de beoordelaar in die klasse zag, hoeveel het programma daarvan dezelfde klasse gaf (herkend)
en hoeveel van wat het programma zo noemde ook echt die klasse was (zuiver).
"""
from __future__ import annotations

import collections
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from verkeerstelling import categories as cat


def lees(path) -> dict:
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f, delimiter=";"))
    return {r[0]: r[1] for r in rows[1:] if len(r) >= 2}


def vergelijk(antwoorden: dict, sleutel: dict) -> list[str]:
    paren = [(antwoorden[k], sleutel[k]) for k in sleutel if antwoorden.get(k)]
    open_ = sum(1 for k in sleutel if not antwoorden.get(k))
    telt = [(a, p) for a, p in paren if a in cat.FINE]
    out = [f"Beoordeeld: {len(paren)} van {len(sleutel)} (nog open: {open_}).",
           f"Niet te zien: {sum(1 for a, _ in paren if a == 'Niet te zien')}, "
           f"geen voertuig: {sum(1 for a, _ in paren if a == 'Geen voertuig')}. Die tellen hieronder niet mee."]
    if not telt:
        return out
    goed = sum(1 for a, p in telt if a == p)
    out.append(f"Zelfde klasse als het programma: {goed} van {len(telt)} ({100 * goed / len(telt):.1f}%).")
    grof = sum(1 for a, p in telt if cat.GROUP[a] == cat.GROUP[p])
    out.append(f"Zelfde groep (bundeling): {grof} van {len(telt)} ({100 * grof / len(telt):.1f}%).")
    out.append("Let op: de steekproef bevat van elke klasse ongeveer evenveel voertuigen. De kolom zuiver is daardoor de eerlijke maat;")
    out.append("het totaalpercentage ligt lager dan in het echte verkeer, waar personenauto's overheersen.")
    out.append("")
    out.append(f"{'Klasse':28s} {'gezien':>6s} {'herkend':>8s} {'zuiver':>8s}  meest verward met")
    for c in cat.FINE:
        n = sum(1 for a, _ in telt if a == c)
        m = sum(1 for _, p in telt if p == c)
        if not n and not m:
            continue
        tp = sum(1 for a, p in telt if a == c == p)
        fout = collections.Counter(p for a, p in telt if a == c and p != c).most_common(2)
        out.append(f"{c:28s} {n:6d} {(f'{100 * tp / n:.0f}%' if n else '-'):>8s} {(f'{100 * tp / m:.0f}%' if m else '-'):>8s}  "
                   + ", ".join(f"{p} ({k})" for p, k in fout))
    return out


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    print("\n".join(vergelijk(lees(sys.argv[1]), lees(sys.argv[2]))))
