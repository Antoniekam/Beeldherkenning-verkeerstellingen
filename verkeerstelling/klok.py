"""Leest de datum en tijd uit de klok die de camera in beeld zet ("DataCount | 16:06:12 26/08/2021").

De camera schrijft de klok met een vast lettertype in een zwart vak bovenin. Elk teken is een aparte vlek;
die wordt vergeleken met de voorbeelden in `klok_tekens.npz` (gemaakt uit tien camera's). Lukt het lezen niet
precies, dan geeft de functie None en blijft de begintijd uit de bestandsnaam (of leeg) staan.

ReoLink schrijft "26/11/2026 08:00:01 THU" los over het beeld: witte letters met een dunne zwarte rand, zonder vak
erachter. Die cijfers staan op vaste afstanden van elkaar; `_lees_reolink` zoekt precies dat patroon.
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

_SIZE = (10, 16)
_T = np.load(Path(__file__).with_name("klok_tekens.npz"))
_CHARS = [str(c) for c in _T["tekens"]]
_IMGS = _T["beeld"].astype(np.float32) / 255
_PATTERN = re.compile(r"(\d\d):(\d\d):(\d\d)(\d\d)/(\d\d)/(\d{4})")

_R = np.load(Path(__file__).with_name("klok_reolink.npz"))      # voorbeelden van de cijfers 0 t/m 9 van ReoLink
_R_IMGS = _R["beeld"].astype(np.float32) / 255
# Plek van de 14 cijfers van datum en tijd, gemeten in cijferbreedtes vanaf het eerste cijfer.
_R_TIJD = [9.81, 10.81, 12.26, 13.26, 14.71, 15.71]
_R_VORMEN = (("%d%m%Y%H%M%S", np.array([0, 1, 2.695, 3.695, 5.39, 6.39, 7.39, 8.39] + _R_TIJD)),      # 26/11/2026 08:00:01
             ("%Y%m%d%H%M%S", np.array([0, 1, 2, 3, 4.695, 5.695, 7.39, 8.39] + _R_TIJD)))            # 2026/11/26 08:00:01


def klokvak(frame) -> tuple | None:
    """Rechthoek (r0, r1, c0, c1) van het hele zwarte klokvak bovenin, of None."""
    H = frame.shape[0]
    g = frame[: int(H * .09)].mean(2)
    blk = g < 25
    rows = np.where(blk.mean(1) > 0.08)[0]
    if len(rows) < 6:
        return None
    r0, r1 = int(rows.min()), int(rows.max()) + 1
    cols = np.where(blk[r0:r1].mean(0) > 0.3)[0]
    if len(cols) < 40:
        return None
    c0, c1 = int(cols.min()), int(cols.max()) + 1
    if (g[r0:r1, c0:c1] > 150).mean() < 0.03:     # geen witte tekst: geen klokvak
        return None
    return r0, r1, c0, c1


def _vlekken(bw):
    """Knipt een zwart-witstrook in tekens: aaneengesloten kolommen met inkt."""
    ink = bw.any(0)
    out, i, n = [], 0, len(ink)
    while i < n:
        if not ink[i]:
            i += 1
            continue
        j = i
        while j < n and ink[j]:
            j += 1
        m = bw[:, i:j]
        rr = np.where(m.any(1))[0]
        out.append(m[rr.min():rr.max() + 1])
        i = j
    return out


def _stroken(frame):
    """Kandidaat-tekststroken: het zwarte klokvak (overdag), anders de heldere tekstregel bovenin (nacht)."""
    box = klokvak(frame)
    if box is not None:
        r0, r1, c0, c1 = box
        g = frame[r0:r1, c0:c1].mean(2).astype(np.uint8)
        _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        yield bw > 0
    g = frame[: int(frame.shape[0] * .09)].mean(2)
    bw = g > 160
    rows = bw.sum(1) > 3
    i, n = 0, len(rows)
    while i < n:
        if not rows[i]:
            i += 1
            continue
        j = i
        while j < n and rows[j]:
            j += 1
        if 10 <= j - i <= 60:
            yield bw[i:j]
        i = j


def _lees_strook(bw) -> str:
    tekst = ""
    for m in _vlekken(bw):
        h, w = m.shape
        if h < 8 or h > 80 or w > 3 * h:
            tekst += "?"
            continue
        v = cv2.resize(m.astype(np.float32), _SIZE, interpolation=cv2.INTER_AREA)
        d = np.abs(_IMGS - v).mean((1, 2))
        k = int(np.argmin(d))
        tekst += _CHARS[k] if d[k] <= 0.16 else "?"
    return tekst


def _reolink(frame) -> tuple | None:
    """(tijdstip, rechthoek (r0, r1, c0, c1)) van de ReoLink-klok bovenin beeld, of None.
    De zwarte rand maakt elk cijfer een losse witte vlek, ook tegen een witte lucht. Alle 14 cijfers moeten op hun
    plek staan en duidelijk te lezen zijn; anders is het iets anders in beeld, of niet zeker genoeg."""
    H = frame.shape[0]
    strook = (frame[: int(H * .09)].min(2) > 170).astype(np.uint8)
    _, nummer, maten, _ = cv2.connectedComponentsWithStats(strook, connectivity=4)
    vlekken = [(int(x), int(y), int(w), int(h), k) for k, (x, y, w, h, _) in enumerate(maten)
               if k and y > 0 and .02 * H <= h <= .06 * H and .2 * h <= w <= h]
    if len(vlekken) < 14:
        return None
    vlekken.sort()
    midden = np.array([x + w / 2 for x, _, w, _, _ in vlekken])
    boven, hoog = np.array([v[1] for v in vlekken]), np.array([v[3] for v in vlekken])
    for i, (_, y, _, h, _) in enumerate(vlekken):
        regel = np.where((np.abs(boven - y) <= max(1, .04 * h)) & (np.abs(hoog - h) <= max(1, .06 * h)))[0]
        if len(regel) < 14:
            continue
        for vorm, plek in _R_VORMEN:
            ver = np.abs(midden[regel][None] - (midden[i] + plek * .79 * h)[:, None])
            dichtst = ver.argmin(1)
            if ver.min(1).max() > .22 * h or len(set(dichtst.tolist())) < 14:
                continue
            cijfers = ""
            for j in regel[dichtst]:
                x, yy, w, hh, k = vlekken[j]
                m = cv2.resize((nummer[yy:yy + hh, x:x + w] == k).astype(np.float32), _SIZE, interpolation=cv2.INTER_AREA)
                d = np.abs(_R_IMGS - m).mean((1, 2))
                beste, tweede = np.sort(d)[:2]
                if beste > .12 or tweede - beste < .04:
                    break
                cijfers += str(int(np.argmin(d)))
            if len(cijfers) < 14:
                continue
            try:
                t = datetime.strptime(cijfers, vorm)
            except ValueError:
                continue
            if t.year < 2000:
                return None
            a, b = vlekken[i], vlekken[regel[dichtst[-1]]]
            rand = max(2, h // 5)
            return t, (max(0, y - rand), y + h + rand, max(0, a[0] - rand), b[0] + b[2] + rand)
    return None


def tijdvak(frame) -> tuple | None:
    """Rechthoek (r0, r1, c0, c1) met alleen de datum en tijd, om naast de begintijd te laten zien; None zonder klok."""
    box = klokvak(frame)
    if box is not None:
        r0, r1, c0, c1 = box
        return r0, r1, max(c0, c1 - int(9.4 * (r1 - r0))), c1      # 19 tekens: uu:mm:ss dd/mm/jjjj
    gevonden = _reolink(frame)
    return gevonden[1] if gevonden else None


def lees(frame) -> datetime | None:
    """Datum en tijd van de klok in dit beeld, of None als die niet zeker te lezen is."""
    for bw in _stroken(frame):
        m = _PATTERN.search(_lees_strook(bw))
        if not m:
            continue
        hh, mi, ss, dd, mo, yy = map(int, m.groups())
        if yy < 2000:                               # klok van de camera niet ingesteld (bijv. 1980)
            return None
        try:
            return datetime(yy, mo, dd, hh, mi, ss)
        except ValueError:
            continue
    gevonden = _reolink(frame)
    return gevonden[0] if gevonden else None


# 'DataCount [130] [0] 12:00:19': het eerste getal tussen haken. Haken en letters leest de klok als '?', de o van
# DataCount als 0.
_CAMERA = re.compile(r"\?0\?{3,5}(\d{1,4})\?(?:\?\d{1,3}\?)?\?*\d\d:\d\d:\d\d")


def camera(frame) -> str:
    """Cameranummer uit de tekstregel in beeld, zoals 130 in 'DataCount [130] 12:00:19 25/11/2026'; anders leeg."""
    for bw in _stroken(frame):
        m = _CAMERA.search(_lees_strook(bw))
        if m:
            return m.group(1)
    return ""


def begintijd(video: str) -> datetime | None:
    """Begin van de opname volgens de klok in beeld: de klok in een beeld vlak na het begin, min de tijd tot dat
    beeld. Een tweede lezing een paar seconden later moet daarbij passen, anders None."""
    cap = cv2.VideoCapture(str(video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        found = []
        for sec in (1, 2, 4, 6, 9, 12):
            k = int(sec * fps)
            if n and k >= n:
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, k)
            ok, frame = cap.read()
            t = lees(frame) if ok else None
            if t is not None:
                found.append((k, t))
            if len(found) == 2:
                break
    finally:
        cap.release()
    if len(found) < 2:
        return None
    (k0, t0), (k1, t1) = found
    gap = (t1 - t0).total_seconds()
    if not 0 <= gap <= 1.5 * (k1 - k0) / fps + 1.5:      # klok loopt niet mee: niet vertrouwen
        return None
    tik = _tik(video, k0, t0, fps)
    if tik is not None:                                  # het beeld waarop de klok verspringt: begin op het beeld nauwkeurig
        return t0 + timedelta(seconds=1 - tik / fps)
    # De klok toont hele seconden; gemiddeld zit het beeld een halve seconde na de getoonde seconde.
    return (t0 - timedelta(seconds=k0 / fps - 0.5)).replace(microsecond=0)


def _tik(video: str, k0: int, t0: datetime, fps: float) -> int | None:
    """Het eerste beeld na k0 waarop de klok één seconde verder staat dan t0. De klok toont hele seconden; pas op het
    beeld waarop hij verspringt is de tijd precies bekend. Zonder dit loopt de tijd in de telling tot een seconde
    achter op de klok in beeld."""
    cap = cv2.VideoCapture(str(video))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, k0)
        for k in range(k0, k0 + int(1.5 * fps) + 2):
            ok, frame = cap.read()
            if not ok:
                return None
            t = lees(frame)
            if t is not None and t != t0:
                return k if t == t0 + timedelta(seconds=1) else None
    finally:
        cap.release()
    return None
