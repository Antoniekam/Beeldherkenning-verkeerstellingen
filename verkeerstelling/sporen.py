"""Bewaart van elk gevolgd voertuig waar het in beeld was, ook van voertuigen die niet geteld zijn.

De controlevideo (controlevideo.py) tekent daarmee het kader mee met het voertuig en laat zien wat het programma wel
zag maar niet telde. Eén bestand per telling (`sporen.npz` in de projectmap), ongeveer 10 MB per druk uur beeld."""
from __future__ import annotations

from pathlib import Path

import numpy as np

BESTAND = "sporen.npz"
MIN_HITS = 2          # een spoor van één beeld is vrijwel altijd ruis


class Sporen:
    """`ids`, `klassen`, `eigenaar`: per spoor. `eigenaar` is het spoornummer van de telling waar het bij hoort: het
    spoor zelf, of het voertuig waar dit een los stuk van was (samengevoegd om dubbel tellen te voorkomen)."""

    def __init__(self):
        self.ids: list[int] = []
        self.klassen: list[int] = []
        self.beelden: list[np.ndarray] = []      # per spoor de beeldnummers (oplopend) ...
        self.kaders: list[np.ndarray] = []       # ... en het kader (x1, y1, x2, y2) op dat beeld
        self.hoort_bij: dict[int, int] = {}
        self.tot = 0                             # zoveel beelden zijn er verwerkt

    def add(self, track) -> None:
        h = track.history
        if len(h) < MIN_HITS:
            return
        self.ids.append(track.id)
        self.klassen.append(int(np.bincount([o[3] for o in h]).argmax()))
        self.beelden.append(np.array([o[0] for o in h], np.int32))
        self.kaders.append(np.clip(np.round([o[1] for o in h]), -32000, 32000).astype(np.int16))

    def koppel(self, spoor: int, eigenaar: int) -> None:
        if spoor != eigenaar:
            self.hoort_bij[spoor] = eigenaar

    def eigenaar(self, spoor: int) -> int:
        """Volgt de samenvoegingen tot het voertuig dat uiteindelijk telt."""
        gezien = set()
        while spoor in self.hoort_bij and spoor not in gezien:
            gezien.add(spoor)
            spoor = self.hoort_bij[spoor]
        return spoor

    def save(self, map_: Path) -> None:
        n = [len(b) for b in self.beelden]
        tmp = Path(map_) / "sporen_tmp.npz"
        np.savez_compressed(
            tmp, ids=np.array(self.ids, np.int64), klassen=np.array(self.klassen, np.int16), lengte=np.array(n, np.int32),
            beelden=np.concatenate(self.beelden) if n else np.zeros(0, np.int32),
            kaders=np.concatenate(self.kaders) if n else np.zeros((0, 4), np.int16),
            hoort_bij=np.array(list(self.hoort_bij.items()), np.int64).reshape(-1, 2), tot=self.tot)
        tmp.replace(Path(map_) / BESTAND)

    @classmethod
    def load(cls, map_: Path) -> "Sporen | None":
        """None als de telling uit een eerdere versie komt (toen werden sporen nog niet bewaard)."""
        pad = Path(map_) / BESTAND
        if not pad.exists():
            return None
        try:
            with np.load(pad) as d:
                s = cls()
                knip = np.cumsum(d["lengte"])[:-1]
                s.ids, s.klassen, s.tot = d["ids"].tolist(), d["klassen"].tolist(), int(d["tot"])
                if s.ids:
                    s.beelden, s.kaders = np.split(d["beelden"], knip), np.split(d["kaders"], knip)
                s.hoort_bij = {int(a): int(b) for a, b in d["hoort_bij"]}
                return s
        except (OSError, ValueError, KeyError):
            return None
