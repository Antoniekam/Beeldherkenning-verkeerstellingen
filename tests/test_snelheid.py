"""Snelheid: ijking op wegmarkering, meting per voertuig en klokcontrole, op kunstmatige beelden met bekende maat."""
import cv2
import numpy as np
import pytest

from verkeerstelling import snelheid as S



def _camera(f=1100.0, height=9.0, pitch=14.0, yaw=8.0, side=-2.0, back=-15.0):
    """Weg -> beeld voor een echte camera (vierkante beeldpunten, optisch midden in het midden van 1280x1000)."""
    t = np.radians
    R0 = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)          # kijkt horizontaal langs de weg
    Rz = np.array([[np.cos(t(yaw)), -np.sin(t(yaw)), 0], [np.sin(t(yaw)), np.cos(t(yaw)), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, np.cos(t(pitch)), -np.sin(t(pitch))], [0, np.sin(t(pitch)), np.cos(t(pitch))]])
    R = Rx @ R0 @ Rz
    C = np.array([side, back, height])
    K = np.array([[f, 0, 640], [0, f, 500], [0, 0, 1]])
    return K @ np.c_[R[:, 0], R[:, 1], -R @ C]


# Weg -> beeld (x dwars, y langs in meters).
H_WORLD_TO_IMG = _camera()
H_WORLD_TO_IMG /= H_WORLD_TO_IMG[2, 2]


def to_img(pts):
    p = np.c_[np.asarray(pts, float), np.ones(len(pts))] @ H_WORLD_TO_IMG.T
    return p[:, :2] / p[:, 2:3]


def road_image():
    """Grijs wegdek met twee onderbroken lijnen (3 m / 9 m) op x = 0 en x = 3,5 m en een doorgetrokken lijn op 7 m."""
    img = np.full((1000, 1280), 90, np.uint8)
    for lat, offset in ((0.0, 0.0), (3.5, 4.0)):
        for k in range(12):
            y0 = offset + 12 * k
            poly = to_img([(lat - .08, y0), (lat + .08, y0), (lat + .08, y0 + 3), (lat - .08, y0 + 3)])
            cv2.fillPoly(img, [np.round(poly * 8).astype(np.int32)], 235, cv2.LINE_AA, shift=3)
    poly = to_img([(6.92, 0), (7.08, 0), (7.08, 140), (6.92, 140)])
    cv2.fillPoly(img, [np.round(poly * 8).astype(np.int32)], 235, cv2.LINE_AA, shift=3)
    return img


def test_ijking_op_streepjes_geeft_de_echte_maat():
    img = road_image()
    a, b = to_img([(0, -1), (0, 100)])
    c, d = to_img([(3.5, -1), (3.5, 100)])
    lijnen = [S.IjkLijn(tuple(a), tuple(b), 0.0), S.IjkLijn(tuple(c), tuple(d), 3.5)]
    cal = S.ijk(lijnen, img)
    assert len(lijnen[0].punten) >= 8
    assert cal.rest_px < 1.5
    # afstand langs de weg over 60 m, ook op een rijstrook die niet geijkt is (x = 5 m)
    for x in (1.75, 5.0):
        w = cal.naar_wereld(to_img([(x, 10), (x, 70)]))
        assert abs(abs(w[1, 1] - w[0, 1]) - 60) < 0.6


def test_een_onderbroken_lijn_is_te_weinig_en_dwarsafstand_doet_er_niet_toe():
    img = road_image()
    a, b = to_img([(0, -1), (0, 100)])
    c, d = to_img([(7, 2), (7, 100)])
    with pytest.raises(ValueError):
        S.ijk([S.IjkLijn(tuple(a), tuple(b), 0.0), S.IjkLijn(tuple(c), tuple(d), 7.0, 0.0, 0.0)], img)
    # twee onderbroken lijnen met een verkeerd opgegeven dwarsafstand (5 m in plaats van 3,5): langs de weg klopt het
    e, f = to_img([(3.5, -1), (3.5, 100)])
    cal = S.ijk([S.IjkLijn(tuple(a), tuple(b), 0.0), S.IjkLijn(tuple(e), tuple(f), 5.0)], img)
    w = cal.naar_wereld(to_img([(1.75, 10), (1.75, 70)]))
    assert abs(abs(w[1, 1] - w[0, 1]) - 60) < 0.6


def _groothoek_beeld(lam):
    """Tweestrooksweg met groothoeklens: 9-3-middenstreep op x = 0, kantstrepen op +-3,1 m (opgegeven als +-3)."""
    W, Hh = 1280, 720
    Hc = S._cam_H([520.0, -1.0, 6.0, np.radians(-20), np.radians(22), 0.0, -6.0], [W, Hh])
    Hc /= Hc[2, 2]

    def naar(pts):
        p = np.c_[np.asarray(pts, float), np.ones(len(pts))] @ Hc.T
        return S._krom(p[:, :2] / p[:, 2:3], lam, [W, Hh])

    def vlak(x0, x1, y0, y1, n=30):
        ys = np.linspace(y0, y1, n)
        return naar(np.r_[np.c_[np.full(n, x0), ys], np.c_[np.full(n, x1), ys[::-1]]])

    img = np.full((Hh, W), 90, np.uint8)
    for k in range(12):
        cv2.fillPoly(img, [np.round(vlak(-.07, .07, 12 * k, 12 * k + 9) * 8).astype(np.int32)], 235, cv2.LINE_AA, shift=3)
    for x in (-3.1, 3.1):
        cv2.fillPoly(img, [np.round(vlak(x - .07, x + .07, 0, 140, 200) * 8).astype(np.int32)], 235, cv2.LINE_AA, shift=3)
    return img, naar


@pytest.mark.parametrize("lam", [-0.3, 0.0])
def test_groothoeklens_met_een_middenstreep_en_kantstrepen(lam):
    img, naar = _groothoek_beeld(lam)
    lijnen = []
    for x, st, gp in ((0, 9, 3), (-3.1, 0, 0), (3.1, 0, 0)):
        a, b = naar([(x, 1), (x, 60)])
        lijnen.append(S.IjkLijn(tuple(a), tuple(b), float(np.sign(x) * 3), st, gp))
    cal = S.ijk(lijnen, img)
    if lam:
        assert abs(cal.vervorming - lam) < 0.05
    for x in (-1.5, 1.5):
        w = cal.naar_wereld(naar([(x, 10), (x, 50)]))
        assert abs(abs(w[1, 1] - w[0, 1]) - 40) < 0.4      # 1%
    assert cal.rel_fout < 0.03


def test_snelheid_van_een_spoor():
    cal = S.Ijking(H=np.linalg.inv(H_WORLD_TO_IMG).tolist(), y_min=0, y_max=60, x_min=0, x_max=3.5, rel_fout=0.005)
    rng = np.random.default_rng(1)
    v, fps = 100 / 3.6, 30.0
    hist = []
    for f in range(0, 90):
        y = 2 + v * f / fps
        (cx, by), = to_img([(1.75, y)])
        by += rng.normal(0, 0.7)                     # kaderruis
        hist.append((f, np.array([cx - 30, by - 40, cx + 30, by]), 0.9, 2))
    m = S.meet(hist, cal, fps)
    assert m is not None and abs(m.kmh - 100) < 1.5 and m.marge < 4
    # Hetzelfde spoor op een weg 30 m verderop (ander vlak, niet geijkt) krijgt geen snelheid.
    ver = []
    for f, b, sc, k in hist:
        (cx, by), = to_img([(31.75, 2 + v * f / fps)])
        ver.append((f, np.array([cx - 30, by - 40, cx + 30, by]), sc, k))
    assert S.meet(ver, cal, fps) is None


def test_klok_meet_echte_beeldsnelheid(tmp_path):
    """Opgeslagen als 25 beelden/s, maar de klok in beeld springt elke 30 beelden: echte snelheid 30/s."""
    path = str(tmp_path / "klok.avi")
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 25, (640, 360))
    for f in range(30 * 25):
        im = np.full((360, 640, 3), 120, np.uint8)
        cv2.rectangle(im, (180, 4), (460, 26), (0, 0, 0), -1)
        cv2.putText(im, f"DataCount | 12:00:{f // 30:02d}", (186, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        vw.write(im)
    vw.release()
    rate, why = S.klok_fps(path, seconds=13, windows=2)
    assert rate is not None and abs(rate - 30) < 0.2, why
