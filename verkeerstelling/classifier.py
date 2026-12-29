"""Bepaalt de telcategorie van een voertuig uit zijn scherpste uitsnede.

Het detectiemodel kent maar zes klassen. Dit tweede model (CLIP-beeldmodel, MIT-licentie) vergelijkt de
uitsnede met beschrijvingen van alle zeventien klassen, en daarnaast met de voorbeelden die de gebruiker
in het controlescherm heeft beoordeeld. Zo wordt het programma beter naarmate het meer gebruikt wordt.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from . import categories as cat
from .detector import bundled_models_dir, create_session, ensure_file, models_dir

CLIP_URL = "https://github.com/Antoniekam/Beeldherkenning-verkeerstellingen/releases/download/modellen-v1/clip_vision.onnx"
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)

# Welke klassen mogelijk zijn gegeven wat het detectiemodel zag, met een voorkeursgewicht.
PRIOR = {
    cat.COCO_PERSON: {cat.VOETGANGER: 1.0, cat.FIETS: 0.5, cat.BAKFIETS: 0.3, cat.BROMFIETS: 0.3, cat.MOTOR: 0.2},
    cat.COCO_BICYCLE: {cat.FIETS: 1.0, cat.BAKFIETS: 0.6, cat.BROMFIETS: 0.5, cat.MOTOR: 0.2, cat.VOETGANGER: 0.2},
    cat.COCO_MOTORCYCLE: {cat.MOTOR: 1.0, cat.BROMFIETS: 1.0, cat.FIETS: 0.4, cat.BAKFIETS: 0.4,
                          cat.BROMMOBIEL: 0.3},
    cat.COCO_CAR: {cat.PERSONENAUTO: 1.0, cat.BESTEL: 1.0, cat.AUTO_AANHANGER: 0.5, cat.BROMMOBIEL: 0.3,
                   cat.VRACHT: 0.25, cat.LANDBOUW: 0.15, cat.TREKKER: 0.1, cat.OPLEGGER: 0.05, cat.BUS: 0.05},
    cat.COCO_BUS: {cat.BUS: 1.0, cat.GELEDE_BUS: 1.0, cat.OPLEGGER: 0.4, cat.VRACHT: 0.4, cat.VRACHT_AANHANGER: 0.3,
                   cat.BESTEL: 0.3, cat.LZV: 0.2, cat.PERSONENAUTO: 0.1, cat.LANDBOUW: 0.1},
    cat.COCO_TRUCK: {cat.VRACHT: 1.0, cat.OPLEGGER: 1.0, cat.TREKKER: 1.0, cat.VRACHT_AANHANGER: 1.0, cat.LZV: 1.0,
                     cat.BESTEL: 0.6, cat.AUTO_AANHANGER: 0.6, cat.LANDBOUW: 0.6, cat.BUS: 0.3,
                     cat.GELEDE_BUS: 0.3, cat.PERSONENAUTO: 0.15},
}
K = len(cat.FINE)
# Het grote beeldmodel (clip_groot.onnx, tools/export_groot.py) beslist mee over de klasse als het aanwezig is.
# De twee modellen maken andere fouten; samen (kansen vermenigvuldigd, met dit gewicht voor het grote model)
# is de uitkomst beter dan elk apart. Gemeten op camera's buiten de training, zie docs/klassen.md.
GROOT = "clip_groot.onnx"
GROOT_BATCH_GPU = 16     # zoveel uitsnedes tegelijk door het grote beeldmodel op een videokaart
GROOT_GEWICHT = 0.4
AANHANGER_LAAG = 0.4     # kans 'auto met aanhanger' van de beeldlaag vanaf waar dat oordeel voluit telt (Classifier.aanhanger)


def eigen_model(naam: str = "clip_vision.onnx") -> Path | None:
    """Een zelf bijgetrainde modelversie die in gebruik is genomen (bibliotheek.neem_over) gaat voor op het
    meegeleverde model. Terugzetten = de map 'eigen' weghalen; dat doet het programma zelf."""
    f = models_dir() / "eigen" / naam
    return f if f.exists() and (models_dir() / "eigen" / "clip_vision.onnx").exists() else None


def groot_path() -> Path | None:
    if eigen_model() is not None:
        return eigen_model(GROOT)              # een eigen versie hoort bij zijn eigen grote model (of geen)
    for base in (bundled_models_dir(), models_dir()):
        if base and (base / GROOT).exists():
            return base / GROOT
    return None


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
    def __init__(self, model_path: str | None = None, progress=None, groot: str | bool | None = None):
        """groot: pad naar het grote beeldmodel, False om het niet te gebruiken; standaard het meegeleverde."""
        path = Path(model_path) if model_path else (eigen_model() or ensure_file("clip_vision.onnx", CLIP_URL, progress))
        self.session, self.provider = create_session(path)
        # Nieuwere beeldmodellen geven naast de vector ook de kans per klasse (bijgetrainde beeldlaag).
        outs = self.session.get_outputs()
        self.has_fine = len(outs) > 1 and outs[1].name == "klassen" and outs[1].shape[-1] == K
        self.groot, self.groot_provider = None, None
        big = None if groot is False else (Path(groot) if groot else groot_path())
        if big is not None and self.has_fine:
            try:
                session, provider = create_session(big)
                if session.get_outputs()[0].shape[-1] == K:
                    self.groot, self.groot_provider = session, provider
            except Exception:
                pass                                          # zonder het grote model werkt alles als voorheen
        t = np.load(Path(__file__).with_name("clip_text.npz"), allow_pickle=False)
        self.text = t["emb"]                                  # (P, 512) per beschrijving
        self.scale = float(t["scale"])
        self.text_cat = np.array([cat.FINE.index(str(c)) for c in t["cat"]])
        # Beschrijvingen van een losse aanhanger tegenover een voertuig, voor de vraag of het kader achter een auto
        # een aanhanger is (zie aanhanger).
        self.trailer_text, self.trailer_is = None, None
        extra = Path(__file__).with_name("aanhanger_tekst.npz")
        if extra.exists():
            a = np.load(extra, allow_pickle=False)
            self.trailer_text, self.trailer_is = a["emb"], a["cat"] == "aanhanger"
        # Getrainde laag bovenop het beeldmodel: begint bij de beschrijvingen en is bijgeleerd op nagelopen
        # uitsnedes van verkeerscamera's (tools/meten/klassen/train.py). Ontbreekt hij, dan gelden de beschrijvingen.
        head = Path(__file__).with_name("klassen_model.npz")
        self.head = None
        if head.exists():
            h = np.load(head, allow_pickle=False)
            if [str(c) for c in h["classes"]] == cat.FINE:
                self.head = (h["W"].astype(np.float32), h["b"].astype(np.float32))
        self.oneens = np.zeros(0, bool)
        self.examples = np.zeros((0, 512), np.float32)        # beoordeelde voorbeelden van de gebruiker
        self.example_cat = np.zeros(0, int)

    @property
    def groot_snel(self) -> bool:
        """Draait het grote model op een videokaart? Op de processor kost het ca. 0,5 s per uitsnede."""
        return self.groot is not None and self.groot_provider != "CPUExecutionProvider"

    def embed(self, crops: list[np.ndarray], with_classes: bool = False, groot: bool = True):
        """Vector per uitsnede. Met with_classes=True ook de kans per klasse volgens de bijgetrainde beeldlaag
        (N, 17), of None als het beeldmodel die laag niet heeft (model van voor versie 1.3). Is het grote
        beeldmodel er, dan beslist dat mee (groot=False slaat het over)."""
        out, fine, oneens = [], [], []
        for i in range(0, len(crops), 16):
            batch = np.stack([prepare(c) for c in crops[i:i + 16]])
            res = self.session.run(None, {"image": batch})
            out.append(res[0])
            if self.has_fine and with_classes:
                f = res[1].astype(np.float32)
                if groot and self.groot is not None:
                    n = GROOT_BATCH_GPU if self.groot_snel else 4     # op de processor is groter niet sneller
                    g = np.concatenate([self.groot.run(None, {"image": batch[j:j + n]})[0]
                                        for j in range(0, len(batch), n)]).astype(np.float32)
                    oneens.append(f.argmax(1) != g.argmax(1))
                    f = (f + 1e-6) ** (1 - GROOT_GEWICHT) * (g + 1e-6) ** GROOT_GEWICHT
                    f /= f.sum(1, keepdims=True)
                fine.append(f)
        emb = np.concatenate(out) if out else np.zeros((0, 512), np.float32)
        # Per uitsnede van de laatste aanroep: kozen de twee beeldmodellen een andere klasse? Zulke voertuigen zijn
        # de leerzaamste om na te kijken (bibliotheek.oogst). Leeg als het grote model niet meedeed.
        self.oneens = np.concatenate(oneens) if oneens else np.zeros(0, bool)
        if not with_classes:
            return emb
        return emb, (np.concatenate(fine).astype(np.float32) if fine else None)

    def aanhanger(self, crops: list[np.ndarray]) -> float:
        """Is op deze uitsnedes van één kader een losse aanhanger te zien, en geen voertuig? Geeft een score van 0 tot 1.

        Voor het kader dat strak achter een personenauto of bestelauto aan komt (pipeline.koppel_aanhangers). Twee
        oordelen moeten het eens zijn, en de score is het zwakste van de twee:
        - de beschrijvingen: lijkt het beeld meer op 'een aanhanger' dan op 'een auto' of iets anders op de weg;
        - de bijgetrainde beeldlaag: die kent losse aanhangers uit de klasse 'auto met aanhanger'.
        Een volgende auto, bestelbus of pick-up scoort bij minstens één van de twee laag. Zonder beeldlaag of
        beschrijvingen is de score 0: dan blijft elke telling staan."""
        if getattr(self, "trailer_text", None) is None or not getattr(self, "has_fine", False) or not crops:
            return 0.0
        emb, fine = self.embed(crops, with_classes=True, groot=False)
        logits = self.scale * (emb @ self.trailer_text.T)
        e = np.exp(logits - logits.max(1, keepdims=True))
        tekst = (e[:, self.trailer_is].sum(1) / e.sum(1)).mean()
        laag = fine[:, cat.FINE.index(cat.AUTO_AANHANGER)].mean()
        return float(min(tekst, min(1.0, laag / AANHANGER_LAAG)))

    def set_examples(self, emb: np.ndarray, labels: list[str]):
        # Alleen voorbeelden met een fijne klasse tellen mee. Voorbeelden uit versie 1.x met een grove naam
        # (Licht, Middelzwaar, Zwaar) zeggen niet welke fijne klasse het was en blijven buiten beschouwing.
        labels = [cat.from_label(l) for l in labels]
        keep = [i for i, l in enumerate(labels) if l in cat.FINE]
        self.examples = emb[keep] if len(keep) else np.zeros((0, 512), np.float32)
        self.example_cat = np.array([cat.FINE.index(labels[i]) for i in keep], int)

    def zero_shot(self, emb: np.ndarray) -> np.ndarray:
        """Kans per categorie op basis van de beschrijvingen. (N, 17)"""
        # Fietsers scoren op onscherp camerabeeld structureel te laag tegenover brommers; gemeten correctie.
        bias = np.where(self.text_cat == cat.FINE.index(cat.FIETS), 0.045, 0.0)
        logits = self.scale * (emb @ self.text.T + bias)
        e = np.exp(logits - logits.max(1, keepdims=True))
        p = e / e.sum(1, keepdims=True)
        out = np.zeros((len(emb), K), np.float32)
        for k in range(K):
            out[:, k] = p[:, self.text_cat == k].sum(1)
        return out

    def trained(self, emb: np.ndarray) -> np.ndarray:
        """Kans per klasse volgens de getrainde laag. (N, 17)"""
        W, b = self.head
        logits = emb @ W + b
        e = np.exp(logits - logits.max(1, keepdims=True))
        return (e / e.sum(1, keepdims=True)).astype(np.float32)

    def from_examples(self, emb: np.ndarray, k: int = 5):
        """Kans per categorie op basis van de meest gelijkende beoordeelde voorbeelden, plus per voertuig
        hoe zwaar die mogen meetellen (alleen als er echt gelijkende voorbeelden zijn)."""
        n = len(self.examples)
        out = np.zeros((len(emb), K), np.float32)
        if n < 5:
            return out, np.zeros(len(emb), np.float32)
        sim = emb @ self.examples.T
        idx = np.argsort(-sim, 1)[:, :k]
        # Zeldzame categorieën zwaarder laten wegen, anders overstemmen de vele auto's alles.
        counts = np.bincount(self.example_cat, minlength=K).astype(np.float32)
        rarity = 1.0 / np.sqrt(np.maximum(counts, 1.0))
        for i in range(len(emb)):
            w = np.exp(30.0 * (sim[i, idx[i]] - 1.0)) * rarity[self.example_cat[idx[i]]]
            np.add.at(out[i], self.example_cat[idx[i]], w)
        out /= out.sum(1, keepdims=True) + 1e-9
        trust = 0.9 * np.clip((sim[np.arange(len(emb)), idx[:, 0]] - 0.80) / 0.15, 0.0, 1.0)
        return out, trust.astype(np.float32)

    @staticmethod
    def speed_prior(speed: float | None) -> dict:
        """Een voetganger is veel trager dan een fietser of brommer (snelheid in lichaamslengtes per seconde)."""
        if speed is None:
            return {}
        if speed < 0.7:
            return {cat.VOETGANGER: 3.0, cat.FIETS: 0.7, cat.BAKFIETS: 0.7, cat.BROMFIETS: 0.2, cat.MOTOR: 0.2}
        if speed > 1.5:
            return {cat.VOETGANGER: 0.1}
        return {}

    def classify(self, emb: np.ndarray, coco_votes: list[dict], speeds: list | None = None, exclude=(),
                 fine: np.ndarray | None = None):
        """Geeft per voertuig de categorie en de kansverdeling, rekening houdend met het detectiemodel.
        `fine` is de kans per klasse van de bijgetrainde beeldlaag (zie embed); die gaat voor op de klassenlaag."""
        if fine is not None:
            p = fine.astype(np.float32).copy()
        else:
            p = self.trained(emb) if self.head is not None else self.zero_shot(emb)
        pk, w = self.from_examples(emb)
        p = (1 - w[:, None]) * p + w[:, None] * pk
        for i, votes in enumerate(coco_votes):
            total = sum(votes.values()) or 1.0
            prior = np.full(K, 0.02, np.float32)
            for cls, v in votes.items():
                for c, weight in PRIOR.get(int(cls), {}).items():
                    prior[cat.FINE.index(c)] += weight * v / total
            small = sum(v for c, v in votes.items() if int(c) in (cat.COCO_PERSON, cat.COCO_BICYCLE, cat.COCO_MOTORCYCLE))
            if speeds is not None and small > 0.5 * total:
                for c, f in self.speed_prior(speeds[i]).items():
                    prior[cat.FINE.index(c)] *= f
            for c in exclude:
                # Categorieën die op deze weg niet voorkomen (autosnelweg: geen fiets, brommer of voetganger).
                prior[cat.FINE.index(c)] = 0.0
            p[i] *= prior
        p /= p.sum(1, keepdims=True) + 1e-9
        return [cat.FINE[j] for j in p.argmax(1)], p
