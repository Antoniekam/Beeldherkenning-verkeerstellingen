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


def buffered_iou(a: np.ndarray, b: np.ndarray, buffer: float) -> np.ndarray:
    """IoU nadat beide kaders aan alle kanten met `buffer` maal hun afmeting zijn vergroot. Daarmee overlappen
    twee waarnemingen van een snel voertuig ook als het tussen twee beelden bijna een kaderbreedte opschoof."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)

    def grow(x):
        w, h = (x[:, 2] - x[:, 0]) * buffer, (x[:, 3] - x[:, 1]) * buffer
        return np.stack([x[:, 0] - w, x[:, 1] - h, x[:, 2] + w, x[:, 3] + h], 1)
    return iou_matrix(grow(np.asarray(a, np.float32)), grow(np.asarray(b, np.float32)))


@dataclass
class Track:
    id: int
    box: np.ndarray                    # laatste (voorspelde of gemeten) kader
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(4, np.float32))
    hits: int = 1
    missed: int = 0
    # Geschiedenis van gemeten posities: (frame, box, score, klasse)
    history: list = field(default_factory=list)
    has_velocity: bool = False         # False: snelheid is nog een schatting uit de omgeving

    @property
    def confirmed(self) -> bool:
        return self.hits >= 3

    def predict(self):
        # Verplaats het kader; de afmeting groeit of krimpt alleen zolang het voertuig echt wordt gezien.
        v = self.velocity
        shift = np.array([(v[0] + v[2]) / 2, (v[1] + v[3]) / 2] * 2, np.float32)
        self.box = self.box + (v if self.missed == 0 else shift)

    def update(self, frame_idx: int, box, score, cls):
        if self.history:
            dt = max(1, self.missed + 1)
            v = (box - self.history[-1][1]) / dt
            self.velocity = (0.5 * self.velocity + 0.5 * v) if self.has_velocity else v.astype(np.float32)
            self.has_velocity = True
        self.box = box.astype(np.float32)
        self.hits += 1
        self.missed = 0
        self.history.append((frame_idx, self.box.copy(), float(score), int(cls)))


class _MotionField:
    """Onthoudt per plek in het beeld hoe voertuigen daar gewoonlijk bewegen. Een nieuw spoor krijgt zo direct
    een bruikbare beginsnelheid, in plaats van stil te staan tot het een paar keer is gezien."""

    def __init__(self, cell: int = 48):
        self.cell = cell
        self.v: dict[tuple[int, int], np.ndarray] = {}
        self.n: dict[tuple[int, int], int] = {}

    def _key(self, box):
        return int((box[0] + box[2]) / 2) // self.cell, int(box[3]) // self.cell

    def learn(self, box, velocity):
        k = self._key(box)
        shift = np.array([(velocity[0] + velocity[2]) / 2, (velocity[1] + velocity[3]) / 2], np.float32)
        size = max(1.0, float(box[3] - box[1]))
        rel = shift / size                      # in kaderhoogtes, zodat groot en klein vergelijkbaar zijn
        if k in self.v:
            self.v[k] = 0.8 * self.v[k] + 0.2 * rel
            self.n[k] += 1
        else:
            self.v[k], self.n[k] = rel, 1

    def guess(self, box):
        k = self._key(box)
        if self.n.get(k, 0) < 3:
            return None
        shift = self.v[k] * float(box[3] - box[1])
        return np.array([shift[0], shift[1], shift[0], shift[1]], np.float32)


class Tracker:
    def __init__(self, high_thr: float = 0.5, low_thr: float = 0.1, match_iou: float = 0.2,
                 max_missed: int = 30, buffer: float = 0.5, new_thr: float | None = None):
        self.high_thr, self.low_thr, self.match_iou, self.max_missed = high_thr, low_thr, match_iou, max_missed
        self.buffer = buffer
        self.new_thr = high_thr if new_thr is None else new_thr
        self.tracks: list[Track] = []
        self._next_id = 1
        self._field = _MotionField()

    @staticmethod
    def _assign(score: np.ndarray, thr: float):
        if score.size == 0:
            return [], list(range(score.shape[0])), list(range(score.shape[1]))
        rows, cols = linear_sum_assignment(-score)
        matches = [(r, c) for r, c in zip(rows, cols) if score[r, c] >= thr]
        mr, mc = {r for r, _ in matches}, {c for _, c in matches}
        return (matches, [i for i in range(score.shape[0]) if i not in mr],
                [j for j in range(score.shape[1]) if j not in mc])

    def _match(self, tracks, boxes, thr):
        if not tracks or len(boxes) == 0:
            return [], list(range(len(tracks))), list(range(len(boxes)))
        return self._assign(iou_matrix(np.array([t.box for t in tracks]), boxes), thr)

    def _match_buffered(self, tracks, boxes, thr):
        """Tweede kans voor sporen die net zijn begonnen of snel bewegen: vergelijk vergrote kaders, zowel op
        de voorspelde plek als op de laatst gemeten plek, en eis dat de afmeting ongeveer gelijk is."""
        if not tracks or len(boxes) == 0:
            return [], list(range(len(tracks))), list(range(len(boxes)))
        pred = np.array([t.box for t in tracks])
        last = np.array([t.history[-1][1] for t in tracks])
        score = np.maximum(buffered_iou(pred, boxes, self.buffer), buffered_iou(last, boxes, self.buffer))
        area_t = (last[:, 2] - last[:, 0]) * (last[:, 3] - last[:, 1])
        area_d = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        ratio = area_t[:, None] / (area_d[None, :] + 1e-9)
        score[(ratio < 0.4) | (ratio > 2.5)] = 0.0
        return self._assign(score, thr)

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

        # Ronde 2: vergrote kaders, voor snelle voertuigen en sporen zonder betrouwbare snelheid.
        rest = [self.tracks[i] for i in un_t]
        m2, un_t2, un_d2 = self._match_buffered(rest, hb[un_d], 0.3)
        for ti, di in m2:
            rest[ti].update(frame_idx, hb[un_d[di]], hs[un_d[di]], hc[un_d[di]])
        rest = [rest[i] for i in un_t2]
        un_d = [un_d[j] for j in un_d2]

        # Ronde 3: onzekere detecties houden een bestaand spoor in leven.
        lb, ls, lc = boxes[low], scores[low], classes[low]
        m3, un_t3, un_l = self._match(rest, lb, 0.4)
        for ti, di in m3:
            rest[ti].update(frame_idx, lb[di], ls[di], lc[di])
        rest = [rest[i] for i in un_t3]
        m4, un_t4, _ = self._match_buffered(rest, lb[un_l], 0.45)
        for ti, di in m4:
            rest[ti].update(frame_idx, lb[un_l[di]], ls[un_l[di]], lc[un_l[di]])
        for i in un_t4:
            rest[i].missed += 1

        for t in self.tracks:
            if t.missed == 0 and t.has_velocity and t.hits >= 3:
                self._field.learn(t.box, t.velocity)

        for di in un_d:
            if hs[di] < self.new_thr:
                continue
            t = Track(self._next_id, hb[di].astype(np.float32))
            t.history.append((frame_idx, t.box.copy(), float(hs[di]), int(hc[di])))
            guess = self._field.guess(t.box)
            if guess is not None:
                t.velocity = guess
            self._next_id += 1
            self.tracks.append(t)

        finished = [t for t in self.tracks if t.missed > self.max_missed]
        self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]
        return self.tracks, finished

    def flush(self):
        finished, self.tracks = self.tracks, []
        return finished
