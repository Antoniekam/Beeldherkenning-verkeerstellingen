"""Bepaalt de telcategorie van een voertuig uit zijn scherpste uitsnede.

Het detectiemodel kent maar zes klassen. Dit tweede model (CLIP-beeldmodel, MIT-licentie) vergelijkt de
uitsnede met beschrijvingen van alle negen categorieën, en daarnaast met de voorbeelden die de gebruiker
in het controlescherm heeft beoordeeld. Zo wordt het programma beter naarmate het meer gebruikt wordt.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from . import categories as cat
from .detector import create_session, ensure_file

CLIP_URL = "https://github.com/Antoniekam/Beeldherkenning-verkeerstellingen/releases/download/modellen-v1/clip_vision.onnx"
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)

# Welke categorieën mogelijk zijn gegeven wat het detectiemodel zag, met een voorkeursgewicht.
PRIOR = {
    cat.COCO_PERSON: {cat.VOETGANGER: 1.0, cat.FIETS: 0.5, cat.BROMFIETS: 0.3, cat.MOTOR: 0.2},
    cat.COCO_BICYCLE: {cat.FIETS: 1.0, cat.BROMFIETS: 0.5, cat.MOTOR: 0.2, cat.VOETGANGER: 0.2},
    cat.COCO_MOTORCYCLE: {cat.MOTOR: 1.0, cat.BROMFIETS: 1.0, cat.FIETS: 0.4},
    cat.COCO_CAR: {cat.LICHT: 1.0, cat.MIDDELZWAAR: 0.25, cat.LANDBOUW: 0.15, cat.ZWAAR: 0.05, cat.BUS: 0.05},
    cat.COCO_BUS: {cat.BUS: 1.0, cat.ZWAAR: 0.4, cat.MIDDELZWAAR: 0.4, cat.LICHT: 0.3, cat.LANDBOUW: 0.1},
    cat.COCO_TRUCK: {cat.MIDDELZWAAR: 1.0, cat.ZWAAR: 1.0, cat.LICHT: 0.6, cat.LANDBOUW: 0.6, cat.BUS: 0.3},
}


def prepare(crop: np.ndarray, size: int = 224) -> np.ndarray:
    """Maakt de uitsnede vierkant (met grijze rand, zodat de vorm van het voertuig behouden blijft)."""
    h, w = crop.shape[:2]
    s = size / max(h, w)
    r = cv2.resize(crop, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_CUBIC)
    canvas = np.full((size, size, 3), 124, np.uint8)
    y, x = (size - r.shape[0]) // 2, (size - r.shape[1]) // 2
    canvas[y:y + r.shape[0], x:x + r.shape[1]] = r
    rgb = canvas[:, :, ::-1].astype(np.float32) / 255.0
    return ((rgb - MEAN) / STD).transpose(2, 0, 1)


class Classifier:
    def __init__(self, model_path: str | None = None, progress=None):
        path = Path(model_path) if model_path else ensure_file("clip_vision.onnx", CLIP_URL, progress)
        self.session, self.provider = create_session(path)
        t = np.load(Path(__file__).with_name("clip_text.npz"), allow_pickle=False)
        self.text = t["emb"]                                  # (P, 512) per beschrijving
        self.scale = float(t["scale"])
        cats = [("Middelzwaar" if c == "Aanhanger" else str(c)) for c in t["cat"]]
        self.text_cat = np.array([cat.CATEGORIES.index(c) for c in cats])
        self.examples = np.zeros((0, 512), np.float32)        # beoordeelde voorbeelden van de gebruiker
        self.example_cat = np.zeros(0, int)

    def embed(self, crops: list[np.ndarray]) -> np.ndarray:
        out = []
        for i in range(0, len(crops), 16):
            batch = np.stack([prepare(c) for c in crops[i:i + 16]])
            out.append(self.session.run(None, {"image": batch})[0])
        return np.concatenate(out) if out else np.zeros((0, 512), np.float32)

    def set_examples(self, emb: np.ndarray, labels: list[str]):
        keep = [i for i, l in enumerate(labels) if l in cat.CATEGORIES]
        self.examples = emb[keep] if len(keep) else np.zeros((0, 512), np.float32)
        self.example_cat = np.array([cat.CATEGORIES.index(labels[i]) for i in keep], int)

    def zero_shot(self, emb: np.ndarray) -> np.ndarray:
        """Kans per categorie op basis van de beschrijvingen. (N, 9)"""
        logits = self.scale * emb @ self.text.T
        e = np.exp(logits - logits.max(1, keepdims=True))
        p = e / e.sum(1, keepdims=True)
        out = np.zeros((len(emb), len(cat.CATEGORIES)), np.float32)
        for k in range(len(cat.CATEGORIES)):
            out[:, k] = p[:, self.text_cat == k].sum(1)
        return out

    def from_examples(self, emb: np.ndarray, k: int = 7):
        """Kans per categorie op basis van de meest gelijkende beoordeelde voorbeelden, plus een gewicht."""
        n = len(self.examples)
        out = np.zeros((len(emb), len(cat.CATEGORIES)), np.float32)
        if n < 20:
            return out, 0.0
        sim = emb @ self.examples.T
        idx = np.argsort(-sim, 1)[:, :k]
        for i in range(len(emb)):
            w = np.exp(25.0 * (sim[i, idx[i]] - 1.0))
            np.add.at(out[i], self.example_cat[idx[i]], w)
        out /= out.sum(1, keepdims=True) + 1e-9
        return out, min(0.7, n / 600.0 + 0.2)

    def classify(self, emb: np.ndarray, coco_votes: list[dict]) -> tuple[list[str], np.ndarray]:
        """Geeft per voertuig de categorie en de kansverdeling, rekening houdend met het detectiemodel."""
        p = self.zero_shot(emb)
        pk, w = self.from_examples(emb)
        p = (1 - w) * p + w * pk
        for i, votes in enumerate(coco_votes):
            total = sum(votes.values()) or 1.0
            prior = np.full(len(cat.CATEGORIES), 0.02, np.float32)
            for cls, v in votes.items():
                for c, weight in PRIOR.get(int(cls), {}).items():
                    prior[cat.CATEGORIES.index(c)] += weight * v / total
            p[i] *= prior
        p /= p.sum(1, keepdims=True) + 1e-9
        return [cat.CATEGORIES[j] for j in p.argmax(1)], p
