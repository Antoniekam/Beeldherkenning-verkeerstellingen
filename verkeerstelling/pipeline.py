"""Verwerkt een video: detecteren, volgen, tellen en per telling een snapshot bewaren."""
from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

from .counting import Counter
from .detector import Detector
from .project import Project
from .tracker import Tracker


@dataclass
class Progress:
    frame: int
    total: int
    fps: float            # verwerkte videoframes per seconde
    counted: int
    preview: np.ndarray | None = None


def auto_stride(fps: float) -> int:
    return max(1, round(fps / 10.0))


def save_snapshot(frame, box, path, pad: float = 0.6, size: int = 480):
    """Uitsnede rond het voertuig, met kader, zodat de telling later te controleren is."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    side = max(bw, bh) * (1 + pad)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    ax, ay = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    bx, by = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
    crop = frame[ay:by, ax:bx].copy()
    cv2.rectangle(crop, (int(x1 - ax), int(y1 - ay)), (int(x2 - ax), int(y2 - ay)), (0, 220, 255), 2)
    scale = size / max(crop.shape[:2])
    if scale < 1:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), crop, [cv2.IMWRITE_JPEG_QUALITY, 88])


def run(project: Project, on_progress=None, should_stop=None, detector: Detector | None = None,
        max_frames: int | None = None):
    """Verwerkt de video van het project en vult project.events. Geeft de gemiddelde snelheid (fps) terug."""
    s = project.settings
    cap = cv2.VideoCapture(project.video)
    if not cap.isOpened():
        raise RuntimeError(f"Kan de video niet openen: {project.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_frames:
        total = min(total, max_frames)
    stride = s.frame_stride or auto_stride(fps)
    project.fps = fps

    detector = detector or Detector(s.model, conf=min(s.confidence, 0.1))
    tracker = Tracker(high_thr=max(s.confidence, 0.3), max_missed=max(8, int(1.5 * fps / stride)))
    counter = Counter(project.lines, s.doubt_threshold, s.junction)
    snap_dir = project.folder / "snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)
    for old in snap_dir.glob("*.jpg"):
        old.unlink()
    project.events = []
    pending: dict[int, str] = {}      # track_id -> snapshotbestand, vastgelegd op het moment van kruisen

    def close(track):
        ev = counter.finish(track, fps)
        snap = pending.pop(track.id, "")
        if ev:
            ev.snapshot = snap
            project.events.append(ev)

    t0 = time.time()
    idx = 0
    while idx < total:
        if should_stop and should_stop():
            break
        if idx % stride:
            if not cap.grab():
                break
            idx += 1
            continue
        ok, frame = cap.read()
        if not ok:
            break
        det = detector.detect(frame)
        tracks, finished = tracker.update(idx, det.boxes, det.scores, det.classes)
        for t in tracks:
            for (_, _, _, box) in counter.observe(t, idx):
                if t.id not in pending:
                    name = f"snapshots/t{t.id:06d}.jpg"
                    save_snapshot(frame, box, project.folder / name)
                    pending[t.id] = name
        for t in finished:
            close(t)
        if on_progress and (idx // stride) % 10 == 0:
            preview = None
            if (idx // stride) % 30 == 0:
                preview = frame.copy()
                for t in tracks:
                    if t.missed == 0 and t.confirmed:
                        x1, y1, x2, y2 = t.box.astype(int)
                        cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 220, 255), 2)
            on_progress(Progress(idx, total, idx / max(1e-6, time.time() - t0), len(project.events), preview))
        idx += 1
    cap.release()
    for t in tracker.flush():
        close(t)
    project.events.sort(key=lambda e: e.frame)
    for i, e in enumerate(project.events, 1):
        e.id = i
    project.processed = True
    project.save()
    speed = idx / max(1e-6, time.time() - t0)
    if on_progress:
        on_progress(Progress(idx, total, speed, len(project.events)))
    return speed
