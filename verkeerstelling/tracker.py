"""Volgen van objecten over frames, in de stijl van ByteTrack.

Twee associatierondes op IoU: eerst de zekere detecties, daarna de onzekere (zodat een
voertuig dat even slecht zichtbaar is niet zijn spoor verliest). Positie wordt tussen
frames voorspeld met een constante snelheid.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


@dataclass
class Track:
    id: int
    box: np.ndarray                    # laatste (voorspelde of gemeten) kader
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(4, np.float32))
    hits: int = 1
    missed: int = 0
    # Geschiedenis van gemeten posities: (frame, box, score, klasse)
    history: list = field(default_factory=list)

    @property
    def confirmed(self) -> bool:
        return self.hits >= 3

    def predict(self):
        self.box = self.box + self.velocity

    def update(self, frame_idx: int, box, score, cls):
        if self.history:
            dt = max(1, self.missed + 1)
            v = (box - self.history[-1][1]) / dt
            self.velocity = 0.6 * self.velocity + 0.4 * v
        self.box = box.astype(np.float32)
        self.hits += 1
        self.missed = 0
        self.history.append((frame_idx, self.box.copy(), float(score), int(cls)))


class Tracker:
    def __init__(self, high_thr: float = 0.5, low_thr: float = 0.1, match_iou: float = 0.2,
                 max_missed: int = 30):
        self.high_thr, self.low_thr, self.match_iou, self.max_missed = high_thr, low_thr, match_iou, max_missed
        self.tracks: list[Track] = []
        self._next_id = 1

    def _match(self, tracks, boxes, thr):
        if not tracks or len(boxes) == 0:
            return [], list(range(len(tracks))), list(range(len(boxes)))
        iou = iou_matrix(np.array([t.box for t in tracks]), boxes)
        rows, cols = linear_sum_assignment(-iou)
        matches = [(r, c) for r, c in zip(rows, cols) if iou[r, c] >= thr]
        mr, mc = {r for r, _ in matches}, {c for _, c in matches}
        return (matches, [i for i in range(len(tracks)) if i not in mr],
                [j for j in range(len(boxes)) if j not in mc])

    def update(self, frame_idx: int, boxes, scores, classes):
        """Verwerkt de detecties van één frame. Geeft (actieve tracks, beëindigde tracks)."""
        for t in self.tracks:
            t.predict()
        high = scores >= self.high_thr
        low = (scores >= self.low_thr) & ~high

        hb, hs, hc = boxes[high], scores[high], classes[high]
        matches, un_t, un_d = self._match(self.tracks, hb, self.match_iou)
        for ti, di in matches:
            self.tracks[ti].update(frame_idx, hb[di], hs[di], hc[di])

        rest = [self.tracks[i] for i in un_t]
        lb, ls, lc = boxes[low], scores[low], classes[low]
        matches2, un_t2, _ = self._match(rest, lb, 0.4)
        for ti, di in matches2:
            rest[ti].update(frame_idx, lb[di], ls[di], lc[di])
        for i in un_t2:
            rest[i].missed += 1

        for di in un_d:
            t = Track(self._next_id, hb[di].astype(np.float32))
            t.history.append((frame_idx, t.box.copy(), float(hs[di]), int(hc[di])))
            self._next_id += 1
            self.tracks.append(t)

        finished = [t for t in self.tracks if t.missed > self.max_missed]
        self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]
        return self.tracks, finished

    def flush(self):
        finished, self.tracks = self.tracks, []
        return finished
