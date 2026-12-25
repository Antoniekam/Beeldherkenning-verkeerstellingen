"""Traint het voertuigklassenmodel bij op de trainingsbibliotheek, meet blind en schrijft een modelkaart.

    python tools/leerkring/bijtrainen.py [--bibliotheek MAP] [--alleen-klein] [--rondes 6] [--neem-over]

Wat er gebeurt:
1. De labels met rol "training" uit de bibliotheek worden gebruikt om het laatste blok van het beeldmodel en de
   klassenlaag opnieuw te trainen (zelfde recept als tools/meten/klassen/beeldlaag/ft3.py en ft5.py). Alleen
   labels die een mens (of een nagekeken sessie) heeft gegeven doen mee; het model leert nooit van zijn eigen
   antwoorden.
2. Het resultaat wordt omgezet naar de bestanden die het programma gebruikt (clip_vision.onnx, clip_groot.onnx).
3. Met de echte Classifier van het programma wordt gemeten op de blinde camera's en de controlestukken, voor de
   nieuwe versie en voor de versie die nu in gebruik is.
4. In <bibliotheek>/modellen/<versie>/ komt de modelkaart: waarmee getraind, de meting per klasse, het advies.
   De bibliotheek mag op een gedeelde schijf staan; de versie krijgt de naam van deze pc en is daarna voor alle
   pc's te kiezen. Tussenuitkomsten blijven op deze pc.
   De nieuwe versie wordt alleen in gebruik genomen met --neem-over en een positief advies, of later met de knop
   in het programma.

Vereist: pip install torch open_clip_torch onnx scikit-learn opencv-python-headless onnxruntime numpy
(met een NVIDIA-kaart de CUDA-versie van torch; zie Bijtrainen.bat). Zonder videokaart werkt het ook, maar
duurt het uren in plaats van minuten.
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "meten" / "klassen"))
import train as T                                             # noqa: E402
from verkeerstelling import bibliotheek as B                  # noqa: E402
from verkeerstelling import categories as cat                 # noqa: E402
from verkeerstelling.classifier import Classifier, prepare    # noqa: E402

K = len(cat.FINE)
SNELWEG_UIT = (cat.FIETS, cat.BAKFIETS, cat.BROMFIETS, cat.VOETGANGER)
KLEIN_URL = "https://github.com/mlfoundations/open_clip/releases/download/v0.2-weights/vit_b_16-laion400m_e32-55e67d44.pt"
# naam -> (open_clip-model, bevroren blokken, vorm tussenuitkomst, ook gespiegeld trainen)
MODELLEN = {"klein": ("ViT-B-16", 11, (197, 768), True), "groot": ("ViT-L-14", 23, (257, 1024), False)}


def log(*a):
    print(*a, flush=True)


def laad_beeldmodel(naam: str, werk: Path):
    import open_clip
    if naam == "klein":
        w = werk / "vit_b_16_laion400m.pt"
        if not w.exists():
            log("beeldmodel ophalen (eenmalig, 600 MB)...")
            urllib.request.urlretrieve(KLEIN_URL, w)
        m, _, _ = open_clip.create_model_and_transforms("ViT-B-16", pretrained=None)
        state = torch.load(w, map_location="cpu", weights_only=False)
        state = state if isinstance(state, dict) else state.state_dict()
        m.load_state_dict({k: v for k, v in state.items() if k not in ("input_resolution", "context_length", "vocab_size")})
    else:
        m, _, _ = open_clip.create_model_and_transforms("ViT-L-14", pretrained="datacomp_xl_s13b_b90k")
    return m.visual.float().eval()


def stem(v, x):
    x = v.conv1(x)
    x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
    cls = v.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device)
    return v.ln_pre(torch.cat([cls, x], 1) + v.positional_embedding.to(x.dtype))


def blokken(v, x, a, b):
    bf = getattr(v.transformer, "batch_first", True)
    if not bf:
        x = x.permute(1, 0, 2)
    for blk in v.transformer.resblocks[a:b]:
        x = blk(x)
    return x if bf else x.permute(1, 0, 2)


def staart(v, x):
    x = v.ln_post(x[:, 0]) @ v.proj
    return x / x.norm(dim=-1, keepdim=True)


class Tussen:
    """De uitkomst van de bevroren blokken per uitsnede, bewaard op deze pc (bibliotheek.werkmap, niet in de
    gedeelde bibliotheek: het zijn gigabytes). Een volgende trainronde rekent alleen de nieuwe uitsnedes uit."""

    def __init__(self, naam: str, bib: B.Bibliotheek, v, dev):
        self.naam, self.bib, self.v, self.dev = naam, bib, v, dev
        _, self.nb, self.vorm, self.spiegel = MODELLEN[naam]
        self.per = (2 if self.spiegel else 1,) + self.vorm
        d = B.werkmap(bib.root)
        self.f, self.lijst = d / f"{naam}.f16", d / f"{naam}.json"
        self.ids = json.loads(self.lijst.read_text()) if self.lijst.exists() and self.f.exists() else []
        stuk = int(np.prod(self.per)) * 2
        if self.f.exists() and self.f.stat().st_size != len(self.ids) * stuk:      # afgebroken run: afkappen op wat klopt
            n = min(len(self.ids), self.f.stat().st_size // stuk)
            self.ids = self.ids[:n]
            with open(self.f, "r+b") as fh:
                fh.truncate(n * stuk)

    def vul(self, items: list):
        heb = set(self.ids)
        todo = [it for it in items if it["id"] not in heb]
        if not todo:
            return
        log(f"[{self.naam}] tussenuitkomst voor {len(todo)} nieuwe uitsnedes ({self.dev})")
        t0, bs = time.time(), 64 if self.dev != "cpu" else 32
        lees = lambda it: prepare(cv2.imread(str(self.bib.root / it["bestand"])))
        with ThreadPoolExecutor(4) as pool, open(self.f, "ab") as fh, torch.no_grad():
            for i in range(0, len(todo), bs):
                part = todo[i:i + bs]
                x = torch.from_numpy(np.stack(list(pool.map(lees, part)))).to(self.dev)
                h = blokken(self.v, stem(self.v, x), 0, self.nb)
                if self.spiegel:
                    h = torch.stack([h, blokken(self.v, stem(self.v, x.flip(3)), 0, self.nb)], 1)
                else:
                    h = h[:, None]
                fh.write(h.cpu().numpy().astype(np.float16).tobytes())
                fh.flush()
                self.ids += [it["id"] for it in part]
                self.lijst.write_text(json.dumps(self.ids))
                if (i // bs) % 10 == 0:
                    log(f"   {i + len(part)} van {len(todo)}, {round(time.time() - t0)} s")

    def open(self):
        self.mm = np.memmap(self.f, np.float16, "r", shape=(len(self.ids),) + self.per)
        self.idx = {k: i for i, k in enumerate(self.ids)}

    def haal(self, ids, kant=None):
        """Tussenuitkomst voor deze ids; kant: per id 0 of 1 (gespiegeld), standaard 0."""
        rij = np.array([self.idx[i] for i in ids])
        kant = np.zeros(len(rij), int) if kant is None or not self.spiegel else kant
        o = np.argsort(rij)
        x = np.asarray(self.mm[rij[o], kant[o]]).astype(np.float32)
        return torch.from_numpy(x[np.argsort(o)])


class Net(torch.nn.Module):
    """Het laatste blok, de eindnorm en de projectie van het beeldmodel (trainbaar) met een klassenlaag erachter."""

    def __init__(self, v, nb, Wh, bh):
        super().__init__()
        self.blk = copy.deepcopy(v.transformer.resblocks[nb:])
        self.ln = copy.deepcopy(v.ln_post)
        self.proj = torch.nn.Parameter(v.proj.detach().clone())
        self.bf = getattr(v.transformer, "batch_first", True)
        self.head = torch.nn.Linear(Wh.shape[1], Wh.shape[0])
        self.head.weight.data = torch.tensor(Wh, dtype=torch.float32)
        self.head.bias.data = torch.tensor(bh, dtype=torch.float32)

    def forward(self, x):
        if not self.bf:
            x = x.permute(1, 0, 2)
        for b in self.blk:
            x = b(x)
        if not self.bf:
            x = x.permute(1, 0, 2)
        e = self.ln(x[:, 0]) @ self.proj
        return self.head(e / e.norm(dim=-1, keepdim=True))


def beginlaag(naam, E, y):
    """Startpunt van de klassenlaag: een lineaire laag op de vectoren van het ongewijzigde beeldmodel."""
    if naam == "klein":
        W, b = T.train(E.astype(np.float64), y, T.text_init())            # begint bij de beschrijvingen van de klassen
        return W.T.astype(np.float32), b.astype(np.float32)
    from sklearn.linear_model import LogisticRegression
    lr = LogisticRegression(C=30, max_iter=3000).fit(E, y)
    W, b = np.zeros((K, E.shape[1]), np.float32), np.full(K, -20, np.float32)
    W[lr.classes_], b[lr.classes_] = lr.coef_, lr.intercept_
    return W, b


def train(naam: str, bib: B.Bibliotheek, werk: Path, rondes: int, dev: str, uit: Path, seed: int = 0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr = bib.voorbeelden((B.TRAINING,))
    v = laad_beeldmodel(naam, werk).to(dev)
    tus = Tussen(naam, bib, v, dev)
    tus.vul([it for it, _ in tr])
    tus.open()
    ids, y = [it["id"] for it, _ in tr], np.array([k for _, k in tr])
    log(f"[{naam}] {len(ids)} trainvoorbeelden")
    with torch.no_grad():
        E = np.concatenate([staart(v, blokken(v, tus.haal(ids[i:i + 128]).to(dev), tus.nb, None)).cpu().numpy()
                            for i in range(0, len(ids), 128)])
    Wh, bh = beginlaag(naam, E, y)
    net = Net(v, tus.nb, Wh, bh).to(dev)
    del v
    cnt = np.bincount(y, minlength=K).astype(float)
    cw = np.minimum(np.where(cnt > 0, (cnt.max() / np.maximum(cnt, 1)) ** 0.5, 0), 6)
    lossf = torch.nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32, device=dev), label_smoothing=0.05)
    lr_b, lr_h = 2e-5, 2e-4
    opt = torch.optim.AdamW([dict(params=[p for n, p in net.named_parameters() if not n.startswith("head")], lr=lr_b),
                             dict(params=net.head.parameters(), lr=lr_h)], weight_decay=0.05)
    bs = 32
    stappen = rondes * ((len(ids) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [lr_b, lr_h], total_steps=stappen, pct_start=0.1)
    t0, st = time.time(), 0
    ids_a = np.array(ids)
    for ronde in range(rondes):
        net.train()
        perm, tot = np.random.permutation(len(ids)), 0.0
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            x = tus.haal(ids_a[b], np.random.randint(0, 2, len(b))).to(dev)
            loss = lossf(net(x), torch.from_numpy(y[b]).to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss) * len(b)
            st += 1
            if st % 50 == 0:
                log(f"   stap {st} van {stappen}, {round(time.time() - t0)} s")
        log(f"[{naam}] ronde {ronde + 1} van {rondes}: verlies {tot / len(perm):.3f}")
    np.savez_compressed(uit, **{k: t.detach().cpu().numpy().astype(np.float16) for k, t in net.state_dict().items()})
    return len(ids)


def meet(bib: B.Bibliotheek, klein: Path, groot: Path | None, bewaar: Path | None = None) -> dict:
    """Meet een model zoals het programma het gebruikt (de echte Classifier), per meetrol."""
    clf = Classifier(str(klein), groot=str(groot) if groot else False)
    out, rijen = {}, []
    for rol in B.MEETROLLEN:
        sel = bib.voorbeelden((rol,))
        if not sel:
            continue
        E, F = [], []
        for i in range(0, len(sel), 16):
            e, f = clf.embed([cv2.imread(str(bib.root / it["bestand"])) for it, _ in sel[i:i + 16]], with_classes=True)
            E.append(e)
            F.append(f)
        E, F = np.concatenate(E), np.concatenate(F)
        y = np.array([k for _, k in sel])
        votes = [json.loads(it["coco"] or "{}") for it, _ in sel]
        snel = np.array([bool(it["snelweg"]) for it, _ in sel])
        P = np.zeros((len(sel), K), np.float32)
        for ex in (False, True):
            m = snel == ex
            if m.any():
                _, P[m] = clf.classify(E[m], [v for v, k in zip(votes, m) if k], None, SNELWEG_UIT if ex else (), fine=F[m])
        out[rol] = B.meting(y, P.argmax(1), P.max(1))
        rijen += [(it["id"], rol, cat.FINE[a], cat.FINE[b], f"{c:.3f}") for (it, _), a, b, c in zip(sel, y, P.argmax(1), P.max(1))]
    if bewaar:
        import csv
        with open(bewaar, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(["id", "rol", "label", "model", "zekerheid"])
            w.writerows(rijen)
    return out


def exporteer(script: str, uit: Path, gewichten: Path):
    r = subprocess.run([sys.executable, str(ROOT / "tools" / script), str(uit), str(gewichten)], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"{script} mislukt:\n{r.stdout[-2000:]}\n{r.stderr[-3000:]}")


def huidig_model(bib: B.Bibliotheek, werk: Path, met_groot: bool = True) -> tuple:
    """De modelbestanden die het programma nu gebruikt: de overgenomen versie, anders het meegeleverde model
    (omgezet uit de gewichten in de repository)."""
    actief = bib.actief()
    d = bib.root / "modellen" / actief if actief else werk / "meegeleverd"
    if not (d / "clip_vision.onnx").exists():
        log("meegeleverd model omzetten om mee te vergelijken...")
        exporteer("export_clip.py", d, ROOT / "tools" / "meten" / "klassen" / "beeldlaag.npz")
        if met_groot:
            exporteer("export_groot.py", d, ROOT / "tools" / "meten" / "klassen" / "beeldlaag_groot.npz")
    return actief, d / "clip_vision.onnx", (d / "clip_groot.onnx" if met_groot and (d / "clip_groot.onnx").exists() else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bibliotheek")
    ap.add_argument("--alleen-klein", action="store_true", help="het grote beeldmodel niet opnieuw trainen")
    ap.add_argument("--zonder-groot", action="store_true", help="het grote beeldmodel helemaal niet gebruiken (pc zonder videokaart)")
    ap.add_argument("--rondes", type=int, default=6)
    ap.add_argument("--minimaal", type=int, default=200, help="minimum aantal trainvoorbeelden")
    ap.add_argument("--neem-over", action="store_true", help="bij een positief advies meteen in gebruik nemen")
    ap.add_argument("--versie")
    ap.add_argument("--toelichting", default="")
    a = ap.parse_args()
    bib = B.Bibliotheek(a.bibliotheek)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    log("bibliotheek:", bib.root, "| rekent op:", torch.cuda.get_device_name(0) if dev == "cuda" else "processor (traag)")
    werk = B.werkmap(bib.root)                 # op deze pc; in de gedeelde map komt alleen het resultaat
    # De naam van de pc in de versie: twee pc's die tegelijk trainen maken zo nooit dezelfde map.
    versie = a.versie or f"{datetime.now():m%Y%m%d-%H%M}-{bib.pc}"
    uit = bib.root / "modellen" / versie
    uit.mkdir(parents=True, exist_ok=True)
    tr = bib.voorbeelden((B.TRAINING,))
    if len(tr) < a.minimaal:
        sys.exit(f"Te weinig trainvoorbeelden in de bibliotheek ({len(tr)}).")
    vorige, v_klein, v_groot = huidig_model(bib, werk, not a.zonder_groot)

    n = train("klein", bib, werk, a.rondes, dev, uit / "beeldlaag.npz")
    exporteer("export_clip.py", uit, uit / "beeldlaag.npz")
    groot = None
    if not a.alleen_klein and not a.zonder_groot:
        train("groot", bib, werk, a.rondes, dev, uit / "beeldlaag_groot.npz")
        exporteer("export_groot.py", uit, uit / "beeldlaag_groot.npz")
        groot = uit / "clip_groot.onnx"
    elif v_groot is not None:
        groot = v_groot                    # het grote model blijft dat van de vorige versie
        if v_groot.parent != uit:
            shutil.copy2(v_groot, uit / "clip_groot.onnx")
            if Path(str(v_groot) + ".data").exists():
                shutil.copy2(str(v_groot) + ".data", uit / "clip_groot.onnx.data")
            groot = uit / "clip_groot.onnx"

    log("meten: nieuwe versie...")
    m_nieuw = meet(bib, uit / "clip_vision.onnx", groot, uit / "meting.csv")
    log("meten: versie die nu in gebruik is...")
    m_oud = meet(bib, v_klein, v_groot)
    adv, redenen = B.advies(m_nieuw, m_oud)
    per = {}
    for _, k in tr:
        per[cat.FINE[k]] = per.get(cat.FINE[k], 0) + 1
    kaart = {
        "versie": versie, "gemaakt": B.nu(), "pc": bib.pc, "door": B.gebruiker(), "toelichting": a.toelichting,
        "training": {"aantal": n, "cameras": len({it["camera"] for it, _ in tr}),
                     "labels_tot": max((bib.labels[it["id"]]["wanneer"] for it, _ in tr), default=""),
                     "per_klasse": {c: per[c] for c in cat.FINE if c in per},
                     "labels": "labels.csv in deze map is de stand van alle labels op het moment van trainen",
                     "rondes": a.rondes,
                     "modellen": ["klein"] + ([] if a.alleen_klein or a.zonder_groot else ["groot"])},
        "meting": m_nieuw, "vorige_meting": m_oud, "vergeleken_met": vorige or "meegeleverd",
        "advies": adv, "advies_redenen": redenen,
    }
    bib.schrijf_kaart(kaart)
    bib.schrijf_labels(uit / "labels.csv")
    log("\n" + B.kaart_tekst(kaart))
    if a.neem_over and adv == "overnemen":
        bib.neem_over(versie, "automatisch na positief advies: " + redenen[0])
        log("De nieuwe versie is in gebruik genomen.")
    elif adv == "overnemen":
        log("Neem de versie in gebruik met de knop in het programma (tabblad 4. Leren).")
    else:
        log("De huidige versie blijft in gebruik.")


if __name__ == "__main__":
    main()
