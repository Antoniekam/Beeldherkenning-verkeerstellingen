"""Meet op deze computer hoe snel de modellen rekenen en schat daarmee de verwerkingstijd van een uur beeld.

    Verkeerstelling.exe --snelheidstest [video]

De uitkomst komt in `snelheidstest.txt` naast `zelftest.txt` (map Verkeerstelling in LOCALAPPDATA). Zonder video
rekent de test op een kunstbeeld van 1280 x 720; met een video op de eerste beelden daarvan, en meet hij ook het
uitpakken van de video en verwerkt hij het begin echt, om het werkelijke tempo te meten.
"""
from __future__ import annotations

import time

import cv2
import numpy as np

from .detector import Detector, models_dir

BEELDEN = 120        # zoveel beelden per model
OPWARMEN = 8         # de eerste keren tellen niet mee: een videokaart bouwt dan nog zijn rekenplan op
UITSNEDES_PER_VOERTUIG = 5   # de scherpste uitsnede plus pipeline.EXTRA_CROPS
PROEF_SECONDEN = 30  # zo lang duurt de echte proefverwerking van een video hooguit


def _frames(video: str | None) -> tuple[list, float, float]:
    """Geeft testbeelden, de tijd voor het uitpakken per beeld (ms) en het aantal beelden per seconde."""
    if video:
        cap = cv2.VideoCapture(video)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        t, frames = time.perf_counter(), []
        while len(frames) < BEELDEN:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        cap.release()
        if frames:
            return frames, 1000 * (time.perf_counter() - t) / len(frames), fps
    rng = np.random.default_rng(1)
    base = cv2.resize(rng.integers(0, 255, (45, 80, 3), dtype=np.uint8), (1280, 720), interpolation=cv2.INTER_CUBIC)
    return [base] * BEELDEN, 0.0, 25.0


def _detector(model: str, frames: list) -> tuple[str, float, float]:
    """Geeft de rekenkern, de tijd per beeld (ms) en het deel daarvan in het model zelf (ms)."""
    det = Detector(model, conf=0.1)
    in_model = [0.0]
    session = det.session

    class Timed:
        def run(self, *a, **k):
            t = time.perf_counter()
            out = session.run(*a, **k)
            in_model[0] += time.perf_counter() - t
            return out

    det.session = Timed()
    for f in frames[:OPWARMEN]:
        det.detect(f)
    in_model[0] = 0.0
    t = time.perf_counter()
    for f in frames:
        det.detect(f)
    n = len(frames)
    return det.device_label, 1000 * (time.perf_counter() - t) / n, 1000 * in_model[0] / n


def _classifier(frames: list) -> list[str]:
    from .classifier import Classifier
    clf = Classifier()
    crops = [f[200:420, 300:620] for f in frames[:16]]
    lines, tijd = [], {}
    for label, groot in (("klein beeldmodel", False), ("klein en groot beeldmodel samen", True)):
        if groot and clf.groot is None:
            lines.append("groot beeldmodel: niet aanwezig")
            continue
        clf.embed(crops[:4], with_classes=True, groot=groot)
        t = time.perf_counter()
        clf.embed(crops, with_classes=True, groot=groot)
        ms = 1000 * (time.perf_counter() - t) / len(crops)
        tijd[groot] = ms
        kern = f"{clf.provider}" + (f" en {clf.groot_provider}" if groot else "")
        lines.append(f"categorie, {label}: {ms:.1f} ms per uitsnede ({kern})")
    # De schatting per uur hierboven telt alleen het tellen zelf. De categorie komt erbij: per voertuig de
    # scherpste uitsnede plus vier extra om over te stemmen.
    # De scherpste uitsnede gaat door alle modellen; de extra uitsnedes alleen met een videokaart ook door het grote.
    extra = tijd[True] if True in tijd and getattr(clf, "groot_snel", False) else tijd[False]
    per_voertuig = (tijd.get(True, tijd[False]) + (UITSNEDES_PER_VOERTUIG - 1) * extra) / 1000
    erbij = " en ".join(f"{n * per_voertuig / 60:.1f} minuten bij {n} voertuigen per uur" for n in (500, 3000))
    lines.append(f"  de categorie komt bovenop de schatting per uur: {per_voertuig:.2f} s per voertuig, dus {erbij}")
    return lines


def _proef(video: str) -> list[str]:
    """Verwerkt het begin van de video echt (lezen, model, volgen, tellen) en geeft het gemeten tempo."""
    import tempfile
    from pathlib import Path

    from . import pipeline
    from .counting import CountLine
    from .project import Project

    cap = cv2.VideoCapture(video)
    w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    cap.release()
    with tempfile.TemporaryDirectory() as tmp:
        class Proef(Project):       # de proef schrijft niets naast de video
            folder = property(lambda self: Path(tmp))

        p = Proef(video=video)
        p.lines = [CountLine("proef", (0.2 * w, 0.6 * h), (0.8 * w, 0.6 * h))]
        seen: list[tuple[float, int]] = []
        # De tijd loopt vanaf het eerste verwerkte beeld; het voorwerk (klok lezen, beeld beoordelen) telt niet mee.
        pipeline.run(p, on_progress=lambda pr: seen.append((time.perf_counter(), pr.frame)) if pr.phase == "tellen" else None,
                     should_stop=lambda: bool(seen) and time.perf_counter() - seen[0][0] > PROEF_SECONDEN)
        fps = p.fps
    if len(seen) < 3:
        return ["echte proefverwerking: te kort om te meten"]
    (ta, fa), (tb, fb) = seen[1], seen[-1]
    tempo = (fb - fa) / max(1e-6, tb - ta)
    return [f"echte proefverwerking (lezen, model, volgen en tellen tegelijk): {fb - fa} beelden, {tempo:.0f} beelden per "
            f"seconde = {tempo / fps:.1f}x zo snel als afspelen; een uur beeld kost zo {60 * fps / tempo:.0f} minuten, "
            "zonder de categorie"]


def run(video: str | None = None) -> list[str]:
    frames, decode, fps = _frames(video)
    h, w = frames[0].shape[:2]
    lines = [f"beeld: {w} x {h}, {fps:g} beelden per seconde" + ("" if video else " (kunstbeeld)")]
    if decode:
        lines.append(f"video uitpakken: {decode:.1f} ms per beeld")
    for model in ("yolox_s", "yolox_m"):
        try:
            kern, ms, in_model = _detector(model, frames)
        except Exception as e:      # een model dat hier niet laadt mag de rest van de test niet tegenhouden
            lines.append(f"detectie {model}: FOUT {e!r}")
            continue
        lines.append(f"detectie {model}: {ms:.1f} ms per beeld, waarvan model {in_model:.1f} ms ({kern})")
        # Het uitpakken loopt in een eigen draad naast het model; de langzaamste van de twee bepaalt het tempo.
        per_beeld = max(ms + 1.0, decode)
        minuten = 3600 * fps * per_beeld / 1000 / 60
        lines.append(f"  schatting: een uur beeld overdag kost met {model} ongeveer {minuten:.0f} minuten "
                     f"({60 / minuten:.1f}x zo snel als afspelen)")
    try:
        lines += _classifier(frames)
    except Exception as e:
        lines.append(f"categorie: FOUT {e!r}")
    if video:
        try:
            lines += _proef(video)
        except Exception as e:
            lines.append(f"echte proefverwerking: FOUT {e!r}")
    return lines


def write(video: str | None = None) -> int:
    try:
        lines, code = run(video), 0
    except Exception as e:
        import traceback
        lines, code = [f"FOUT: {e!r}\n{traceback.format_exc()}"], 1
    (models_dir().parent / "snelheidstest.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return code
