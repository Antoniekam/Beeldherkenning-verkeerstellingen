"""Klok in beeld lezen: een kunstmatig klokvak opgebouwd uit de tekenvoorbeelden."""
from datetime import datetime

import cv2
import numpy as np

from verkeerstelling import klok

SIZES = {"1": (4, 24), ":": (2, 14), "/": (14, 27)}


def frame_met_klok(tekst: str) -> np.ndarray:
    f = np.full((720, 1280, 3), 170, np.uint8)
    f[20:52, 400:880] = 0
    x = 420
    for ch in tekst:
        if ch == " ":
            x += 16
            continue
        w, h = SIZES.get(ch, (14, 24))
        g = klok._IMGS[klok._CHARS.index(ch)]
        m = (cv2.resize(g, (w, h), interpolation=cv2.INTER_LINEAR) > 0.5).astype(np.uint8) * 255
        y = 24 if ch != ":" else 30
        f[y:y + h, x:x + w] = m[:, :, None]
        x += w + 3
    return f


def test_lees_klok():
    assert klok.lees(frame_met_klok("16:06:12 26/08/2021")) == datetime(2021, 8, 26, 16, 6, 12)


def test_klok_niet_ingesteld_of_afwezig():
    assert klok.lees(frame_met_klok("21:05:27 01/01/1980")) is None
    assert klok.lees(np.full((720, 1280, 3), 170, np.uint8)) is None
