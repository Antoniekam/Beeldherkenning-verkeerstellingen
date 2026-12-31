"""Objectdetectie via ONNX Runtime (GPU waar beschikbaar).

Standaardmodel: YOLOX (Apache 2.0), officiële ONNX-export. De klasse `Detector` is de
enige plek die het model kent, zodat een bijgetraind model (bv. RF-DETR, 9 klassen) later
zonder verdere wijzigingen kan worden ingehangen.
"""
from __future__ import annotations

import os
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from .categories import COCO_RELEVANT

MODEL_URLS = {
    "yolox_s": "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx",
    "yolox_m": "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_m.onnx",
    "yolox_l": "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_l.onnx",
    "yolox_x": "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_x.onnx",
}
MODEL_LABELS = {
    "yolox_s": "Snel (aanbevolen)",
    "yolox_m": "Gebalanceerd",
    "yolox_l": "Nauwkeurig",
    "yolox_x": "Zwaarst",
}
# Wat elk model doet en voor welke video het bedoeld is (uitleg bij de keuzelijst).
MODEL_UITLEG = {
    "yolox_s": "Voor bijna elke video. Het programma test vooraf zelf op 60 plekken of dit model genoeg ziet. In het "
               "donker of in lastig beeld (reling, tegenlicht, veel voertuigen achter elkaar) schakelt het vanzelf "
               "over op Gebalanceerd.",
    "yolox_m": "Voor video's die helemaal in het donker of in lastig beeld zijn opgenomen. Ongeveer anderhalf keer zo "
               "langzaam als Snel.",
    "yolox_l": "Voor kleine voertuigen ver weg, zoals fietsers op een breed kruispunt. Ruim twee keer zo langzaam "
               "als Snel.",
    "yolox_x": "Alleen met een videokaart. Ziet het meest, maar rekent ongeveer vier keer zo lang als Snel. Kies dit "
               "als een proef met Nauwkeurig nog voertuigen mist.",
}


def models_dir() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Verkeerstelling" / "models"
    base.mkdir(parents=True, exist_ok=True)
    return base


def bundled_models_dir() -> Path | None:
    """Map met modellen die met de installer zijn meegeleverd."""
    for base in (getattr(sys, "_MEIPASS", None), Path(sys.executable).parent, Path(__file__).resolve().parent.parent):
        if base and (Path(base) / "models").is_dir():
            return Path(base) / "models"
    return None


def ensure_file(filename: str, url: str, progress=None) -> Path:
    """Geeft het pad naar een modelbestand: meegeleverd, eerder gedownload, of nu downloaden."""
    bundled = bundled_models_dir()
    if bundled and (bundled / filename).exists():
        return bundled / filename
    path = models_dir() / filename
    if not path.exists():
        tmp = path.with_suffix(".part")

        def hook(blocks, block_size, total):
            if progress and total > 0:
                progress(min(1.0, blocks * block_size / total))

        urllib.request.urlretrieve(url, tmp, hook)
        tmp.replace(path)
    return path


def ensure_model(name: str, progress=None) -> Path:
    if Path(name).is_file():
        return Path(name)
    return ensure_file(f"{name}.onnx", MODEL_URLS[name], progress)


def create_session(path: Path):
    """Start het model op de snelste beschikbare rekenkern: TensorRT, CUDA, DirectML en anders de processor."""
    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()   # NVIDIA-bibliotheken die met pip zijn meegeïnstalleerd
        except Exception:
            pass
    available = ort.get_available_providers()
    cache = str(models_dir() / "trt_cache")
    wanted = [
        ("TensorrtExecutionProvider", {"trt_fp16_enable": True, "trt_engine_cache_enable": True,
                                       "trt_engine_cache_path": cache}),
        ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}),
        ("DmlExecutionProvider", {}),
        ("CPUExecutionProvider", {}),
    ]
    providers = [p for p in wanted if p[0] in available]
    # Val netjes terug als een GPU-provider wel is geïnstalleerd maar niet wil starten.
    while providers:
        try:
            options = ort.SessionOptions()
            if providers[0][0] == "DmlExecutionProvider":
                options.enable_mem_pattern = False       # vereist door DirectML
                options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            session = ort.InferenceSession(str(path), sess_options=options, providers=providers)
            return session, session.get_providers()[0]
        except Exception:
            providers = providers[1:]
    raise RuntimeError(f"Kon het model niet laden: {path.name}")


@dataclass
class Detections:
    boxes: np.ndarray    # (N, 4) x1, y1, x2, y2 in pixels van het originele frame
    scores: np.ndarray   # (N,)
    classes: np.ndarray  # (N,) klasse-index van het model


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> np.ndarray:
    order = scores.argsort()[::-1]
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[iou <= iou_thr]
    return np.array(keep, dtype=int)


WINDOW_EDGE = 6          # beeldpunten: zo dicht tegen de vensterrand geldt een kader als afgesneden
WINDOW_REACH = 1.7       # een kijkvenster is zoveel keer de lengte van de tellijn breed en hoog
WINDOW_MIN = 480         # ... maar minstens zoveel beeldpunten
WINDOW_GAIN = 0.75       # een venster heeft pas zin als het duidelijk kleiner is dan het hele beeld


def line_windows(lines, shape) -> list[tuple[int, int, int, int]]:
    """Kijkvensters rond de tellijnen. Het model krijgt het hele beeld verkleind tot 640 beeldpunten; een
    voertuig achter een reling of in overbelicht beeld blijft dan te vaag (gemeten: score 0,1 in het hele
    beeld, 0,6 in het venster). Rond elke tellijn kijkt het model daarom nog een keer op een uitsnede, waar
    het voertuig anderhalf tot drie keer zo groot is. Vensters die grotendeels samenvallen worden er één."""
    h, w = shape[:2]
    wins: list[list[int]] = []
    for l in lines:
        (ax, ay), (bx, by) = l.p1, l.p2
        side = max(WINDOW_MIN, WINDOW_REACH * float(np.hypot(bx - ax, by - ay)))
        if side >= WINDOW_GAIN * max(w, h):
            continue
        sw, sh = min(side, w), min(side, h)
        x1 = int(min(max(0.0, (ax + bx) / 2 - sw / 2), w - sw))
        y1 = int(min(max(0.0, (ay + by) / 2 - sh / 2), h - sh))
        new = [x1, y1, int(x1 + sw), int(y1 + sh)]
        for o in wins:
            ix = max(0, min(o[2], new[2]) - max(o[0], new[0])) * max(0, min(o[3], new[3]) - max(o[1], new[1]))
            small = min((o[2] - o[0]) * (o[3] - o[1]), (new[2] - new[0]) * (new[3] - new[1]))
            u = [min(o[0], new[0]), min(o[1], new[1]), max(o[2], new[2]), max(o[3], new[3])]
            if ix > 0.6 * small and max(u[2] - u[0], u[3] - u[1]) < WINDOW_GAIN * max(w, h):
                o[:] = u
                break
        else:
            wins.append(new)
    return [tuple(o) for o in wins]


INPUT_SIZE = 640         # de kant van het vierkant dat de modellen als invoer krijgen


def letterbox(frame: np.ndarray, size: int = INPUT_SIZE):
    """Zet een beeld klaar voor het model: verkleind in een grijs vierkant. Geeft het vierkant en de schaal terug."""
    h, w = frame.shape[:2]
    r = min(size / h, size / w)
    resized = cv2.resize(frame, (int(round(w * r)), int(round(h * r))), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[: resized.shape[0], : resized.shape[1]] = resized
    return canvas, r


def prepare(frame: np.ndarray, size: int = INPUT_SIZE):
    """Alles wat het model van een beeld nodig heeft en dat niet op de videokaart gebeurt: het verkleinde beeld,
    de schaal, datzelfde beeld als getallenblok voor het model, en de helderheid waarmee `Detector.detect` bepaalt
    of het beeld donker is. De leesdraad rekent dit vooruit, zodat de rekendraad alleen nog het model aanroept
    (gemeten op een RTX 3090 Ti: de rekendraad was hier bijna 30% van zijn tijd mee bezig en de videokaart stond
    intussen stil). De getallen zijn precies dezelfde als wanneer `detect` ze zelf uitrekent."""
    canvas, r = letterbox(frame, size)
    blob = canvas.transpose(2, 0, 1)[None].astype(np.float32)
    return canvas, r, blob, frame[::8, ::8].mean()


class Detector:
    def __init__(self, model: str = "yolox_s", conf: float = 0.25, iou: float = 0.5,
                 keep_classes=COCO_RELEVANT, progress=None, night_boost: bool = True):
        path = ensure_model(model, progress)
        self.conf, self.iou = conf, iou
        self.night_boost = night_boost
        self._clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        self.keep_classes = np.array(sorted(keep_classes)) if keep_classes else None
        self.session, self.provider = create_session(path)
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.size = int(inp.shape[2]) if isinstance(inp.shape[2], int) else 640
        self.fp16 = "float16" in inp.type
        self._grid = self._make_grid(self.size)

    @property
    def device_label(self) -> str:
        return {"TensorrtExecutionProvider": "NVIDIA GPU (TensorRT)",
                "CUDAExecutionProvider": "NVIDIA GPU (CUDA)",
                "DmlExecutionProvider": "GPU (DirectML)",
                "CPUExecutionProvider": "Processor (geen GPU gevonden, traag)"}.get(self.provider, self.provider)

    @staticmethod
    def _make_grid(size: int):
        grids, strides = [], []
        for s in (8, 16, 32):
            n = size // s
            ys, xs = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
            grids.append(np.stack([xs, ys], -1).reshape(-1, 2))
            strides.append(np.full((n * n, 1), s))
        return np.concatenate(grids).astype(np.float32), np.concatenate(strides).astype(np.float32)

    def _preprocess(self, frame: np.ndarray, ready=None):
        if ready is not None and len(ready) > 2:
            # Vooruit klaargezet door de leesdraad (zie `prepare`); hele getallen tot 255 zijn in beide maten exact.
            return (ready[2].astype(np.float16) if self.fp16 else ready[2]), ready[1]
        canvas, r = ready if ready is not None else letterbox(frame, self.size)
        blob = canvas.transpose(2, 0, 1)[None].astype(np.float16 if self.fp16 else np.float32)
        return blob, r

    def _raw(self, frame: np.ndarray, ready=None):
        """Kaders, scores en klassen van één doorgang van het model, vóór het uitdunnen (NMS)."""
        blob, r = self._preprocess(frame, ready)
        out = self.session.run(None, {self.input_name: blob})[0][0]
        grid, stride = self._grid
        # Alleen de plekken uitrekenen waar het model iets ziet: de score is objectkans x klassekans en kan dus
        # nooit boven de objectkans uitkomen. Scheelt per beeld het rekenwerk voor ruim 8.000 lege plekken.
        cand = np.flatnonzero(out[:, 4] >= self.conf)
        out, grid, stride = out[cand].astype(np.float32), grid[cand], stride[cand]
        xy = (out[:, :2] + grid) * stride
        wh = np.exp(out[:, 2:4]) * stride
        cls_scores = out[:, 5:] * out[:, 4:5]
        if self.keep_classes is not None:
            sub = cls_scores[:, self.keep_classes]
            classes = self.keep_classes[sub.argmax(1)]
            scores = sub.max(1)
        else:
            classes, scores = cls_scores.argmax(1), cls_scores.max(1)
        m = scores >= self.conf
        xy, wh = xy[m], wh[m]
        return np.concatenate([xy - wh / 2, xy + wh / 2], 1) / r, scores[m], classes[m]

    def detect(self, frame: np.ndarray, windows=(), ready=None) -> Detections:
        """Zoekt voertuigen in het beeld. `windows` zijn kijkvensters (x1, y1, x2, y2) waar het model nog een
        keer op in ware grootte kijkt (zie `line_windows`); wat het daar vindt komt bij de rest. `ready` is de
        uitkomst van `letterbox` voor ditzelfde beeld, als een andere draad die al heeft klaargezet."""
        if ready is not None and (frame.ndim == 2 or ready[0].shape[0] != self.size):
            ready = None
        if frame.ndim == 2:  # zwart-witbeeld
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        licht = ready[3] if ready is not None and len(ready) > 3 else frame[::8, ::8].mean()
        if self.night_boost and licht < 55:
            ready = None    # het beeld verandert hieronder, dus opnieuw klaarzetten
            # Donker beeld: contrast lokaal versterken, zodat voertuigen achter koplampen beter zichtbaar zijn.
            lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = self._clahe.apply(lab[:, :, 0])
            frame = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        h, w = frame.shape[:2]
        boxes, scores, classes = self._raw(frame) if ready is None else self._raw(frame, ready)
        for (x1, y1, x2, y2) in windows:
            b, sc, c = self._raw(frame[y1:y2, x1:x2])
            if not len(b):
                continue
            b = b + np.array([x1, y1, x1, y1], np.float32)
            # Een kader dat tegen de rand van het venster ligt is een afgesneden stuk van iets groters: dat
            # voertuig staat in het hele beeld al goed. Alleen waar het venster de beeldrand raakt mag het.
            e = WINDOW_EDGE
            cut = (((b[:, 0] < x1 + e) & (x1 > 0)) | ((b[:, 1] < y1 + e) & (y1 > 0))
                   | ((b[:, 2] > x2 - e) & (x2 < w)) | ((b[:, 3] > y2 - e) & (y2 < h)))
            boxes = np.concatenate([boxes, b[~cut]])
            scores = np.concatenate([scores, sc[~cut]])
            classes = np.concatenate([classes, c[~cut]])
        if not len(boxes):
            return Detections(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, int))
        # NMS over alle klassen heen: één voertuig mag maar één kader krijgen.
        keep = _nms(boxes, scores, self.iou)
        all_boxes, all_scores, all_classes = boxes, scores, classes
        boxes, classes = boxes[keep].copy(), classes[keep].copy()
        # Een persoon op een fiets of brommer levert twee overlappende kaders op (persoon + tweewieler).
        # Maak daar één object van met de klasse van de tweewieler, anders wordt een fietser een voetganger.
        riders = np.where(classes == 0)[0]
        wheels = np.where(((all_classes == 1) | (all_classes == 3)) & (all_scores >= 0.2))[0]
        if len(riders) and len(wheels):
            from .tracker import iou_matrix
            iou = iou_matrix(boxes[riders], all_boxes[wheels])
            for a, r in enumerate(riders):
                b = iou[a].argmax()
                wb = all_boxes[wheels[b]]
                cx = (wb[0] + wb[2]) / 2
                if iou[a, b] > 0.2 and boxes[r, 0] - 5 <= cx <= boxes[r, 2] + 5:
                    classes[r] = all_classes[wheels[b]]
                    boxes[r] = [min(boxes[r, 0], wb[0]), min(boxes[r, 1], wb[1]), max(boxes[r, 2], wb[2]), max(boxes[r, 3], wb[3])]
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
        return Detections(boxes, scores[keep], classes)
