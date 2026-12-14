"""Traint en meet de laag die uit de beeldvector van een uitsnede de fijne klasse bepaalt.

De laag begint bij de beschrijvingen van de klassen (clip_text.npz) en leert bij van nagelopen uitsnedes uit
verkeerscamera's (data.npz, gemaakt met dataset.py). Klassen zonder voorbeelden blijven zo op hun beschrijving
werken. De training trekt de gewichten terug naar de beschrijvingen, zodat weinig voorbeelden niet overheersen.

    python tools/meten/klassen/train.py            meet (andere camera's + controlestukken) en schrijft het model
    python tools/meten/klassen/train.py --meet     alleen meten

Meting 1, andere camera's: voor elke camera is getraind zonder die camera en daarna op die camera gemeten.
Meting 2, controlestukken: getraind op de trainingsfragmenten, gemeten op fragmenten die er niet in zaten.
Het model dat wordt weggeschreven is dat van meting 2 (verkeerstelling/klassen_model.npz).
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from verkeerstelling import categories as cat
from verkeerstelling.classifier import PRIOR

HERE = Path(__file__).parent
K = len(cat.FINE)
# Fragmenten die nooit in de training zitten (zelfde camera's, ander moment).
CONTROLE = {"c10b", "dccb", "d26b", "h61", "h28", "h27", "h6mm", "f01b"}
SNELWEG = {"6mm", "c10", "dcc", "61", "0201"}
L2, STAPPEN, LR, BALANS = 0.02, 400, 1.0, 0.5


def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def text_init():
    t = np.load(ROOT / "verkeerstelling" / "clip_text.npz", allow_pickle=False)
    idx = np.array([cat.FINE.index(str(c)) for c in t["cat"]])
    T = np.stack([t["emb"][idx == k].mean(0) for k in range(K)])
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    return (T.T * float(t["scale"])).astype(np.float64)


def train(E, y, W0):
    """Logistische regressie (Adam) met straf op afwijken van de beschrijvingen en zwaarder wegen van kleine klassen."""
    n = len(E)
    W, b, Y = W0.copy(), np.zeros(K), np.eye(K)[y]
    cnt = np.bincount(y, minlength=K).astype(float)
    w = (1.0 / np.maximum(cnt, 1) ** BALANS)[y]
    w /= w.mean()
    ms, vs = [np.zeros_like(W), np.zeros_like(b)], [np.zeros_like(W), np.zeros_like(b)]
    for t in range(1, STAPPEN + 1):
        G = (softmax(E @ W + b) - Y) * w[:, None] / n
        for p, g, m, v in zip((W, b), (E.T @ G + L2 * (W - W0) / 100.0, G.sum(0)), ms, vs):
            m *= 0.9; m += 0.1 * g
            v *= 0.999; v += 0.001 * g * g
            p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return W, b


def prior(votes: list[dict], snelweg: np.ndarray) -> np.ndarray:
    """Dezelfde weging met wat het detectiemodel zag als in Classifier.classify."""
    out = np.zeros((len(votes), K))
    for i, v in enumerate(votes):
        total = sum(v.values()) or 1.0
        pr = np.full(K, 0.02)
        for cls, n in v.items():
            for c, wgt in PRIOR.get(int(cls), {}).items():
                pr[cat.FINE.index(c)] += wgt * n / total
        if snelweg[i]:
            for c in (cat.FIETS, cat.BAKFIETS, cat.BROMFIETS, cat.VOETGANGER):
                pr[cat.FINE.index(c)] = 0.0
        out[i] = pr
    return out


def rapport(titel, y, pred, conf, drempel=0.7) -> list[str]:
    y, pred = np.asarray(y), np.asarray(pred)
    ok = y == pred
    groep = np.array([cat.GROUP[cat.FINE[a]] == cat.GROUP[cat.FINE[b]] for a, b in zip(y, pred)])
    out = [f"== {titel}: {ok.sum()} van {len(y)} juist ({100 * ok.mean():.1f}%), zelfde groep {100 * groep.mean():.1f}%",
           f"{'Klasse':28s} {'aantal':>6s} {'herkend':>8s} {'zuiver':>8s}  verward met"]
    for k, c in enumerate(cat.FINE):
        n, m = int((y == k).sum()), int((pred == k).sum())
        if not n and not m:
            continue
        tp = int(((y == k) & ok).sum())
        fout = collections.Counter(cat.FINE[p] for p in pred[(y == k) & ~ok]).most_common(3)
        out.append(f"{c:28s} {n:6d} {(f'{100 * tp / n:.0f}%' if n else '-'):>8s} {(f'{100 * tp / m:.0f}%' if m else '-'):>8s}  "
                   + ", ".join(f"{a} ({b})" for a, b in fout))
    tw = conf < drempel
    out.append(f"Twijfel (kans onder {drempel}): {100 * tw.mean():.1f}% van de voertuigen; "
               f"fout zonder twijfel: {int((~ok & ~tw).sum())} van {int((~tw).sum())}")
    return out


def main():
    d = np.load(HERE / "data.npz", allow_pickle=False)
    E, y = d["emb"].astype(np.float64), d["klasse"].astype(int)
    frag, cam = d["fragment"].astype(str), d["camera"].astype(str)
    PR = prior([json.loads(v) for v in d["votes"]], np.isin(cam, list(SNELWEG)))
    W0 = text_init()
    regels = [f"{len(y)} nagelopen uitsnedes, {len(set(cam))} camera's"]

    pred, conf = np.zeros(len(y), int), np.zeros(len(y))
    for c in sorted(set(cam)):
        te = cam == c
        W, b = train(E[~te], y[~te], W0)
        P = softmax(E[te] @ W + b) * PR[te]
        P /= P.sum(1, keepdims=True)
        pred[te], conf[te] = P.argmax(1), P.max(1)
    regels += rapport("Meting 1: camera die niet in de training zat", y, pred, conf)
    for c in sorted(set(cam)):
        te = cam == c
        regels.append(f"   camera {c}: {int((pred[te] == y[te]).sum())} van {int(te.sum())} ({100 * (pred[te] == y[te]).mean():.1f}%)")

    te = np.isin(frag, list(CONTROLE))
    W, b = train(E[~te], y[~te], W0)
    P = softmax(E[te] @ W + b) * PR[te]
    P /= P.sum(1, keepdims=True)
    regels += [""] + rapport("Meting 2: controlestukken (niet in de training)", y[te], P.argmax(1), P.max(1))
    P0 = softmax(E[te] @ W0) * PR[te]
    regels += ["", f"Ter vergelijking, alleen beschrijvingen op de controlestukken: {100 * (P0.argmax(1) == y[te]).mean():.1f}%"]
    print("\n".join(regels))
    if "--meet" not in sys.argv:
        (HERE / "uitkomst.txt").write_text("\n".join(regels) + "\n", encoding="utf-8")
        np.savez(ROOT / "verkeerstelling" / "klassen_model.npz", W=W.astype(np.float32), b=b.astype(np.float32),
                 classes=np.array(cat.FINE))
        print("\nModel geschreven: verkeerstelling/klassen_model.npz")


if __name__ == "__main__":
    main()
