"""Maakt een kleine bibliotheek met verzonnen plaatjes, om het bijtrainen van begin tot eind te kunnen proefdraaien
(.github/workflows/leerkring.yml). Niet bedoeld om een bruikbaar model mee te maken.

    python tools/leerkring/proefbibliotheek.py <map>
"""
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from verkeerstelling import bibliotheek as B          # noqa: E402
from verkeerstelling import categories as cat         # noqa: E402

KLASSEN = {cat.PERSONENAUTO: (2, (60, 30)), cat.BESTEL: (2, (70, 55)), cat.OPLEGGER: (7, (180, 50))}   # coco, (breed, hoog)


def main(doel: str, per_camera: int = 12, cameras: int = 12):
    bib, rng = B.Bibliotheek(doel), np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as tmp:
        for c in range(cameras):
            for klasse, (coco, (w, h)) in KLASSEN.items():
                for i in range(per_camera // len(KLASSEN) + 1):
                    img = rng.integers(60, 120, (120, 220, 3), dtype=np.uint8)
                    x, y = int(rng.integers(5, 30)), int(rng.integers(20, 50))
                    cv2.rectangle(img, (x, y), (x + w, y + h), tuple(int(v) for v in rng.integers(120, 255, 3)), -1)
                    f = Path(tmp) / f"c{c}_{klasse[:4]}_{i}.jpg"
                    cv2.imwrite(str(f), img)
                    item = bib.voeg_toe(f, "proef", f"proef/camera{c}", f"stuk{c}", coco={str(coco): 1.0})
                    bib.zet_label(item, klasse, "proef")
    bib.bewaar()
    s = bib.stand()["per_rol"]
    print("proefbibliotheek:", {r: sum(p.values()) for r, p in s.items()})


if __name__ == "__main__":
    main(sys.argv[1])
