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


def test_dwarsafstand_doet_er_niet_toe_bij_twee_onderbroken_lijnen():
    img = road_image()
    a, b = to_img([(0, -1), (0, 100)])
    # twee onderbroken lijnen met een verkeerd opgegeven dwarsafstand (5 m in plaats van 3,5): langs de weg klopt het
    e, f = to_img([(3.5, -1), (3.5, 100)])
    cal = S.ijk([S.IjkLijn(tuple(a), tuple(b), 0.0), S.IjkLijn(tuple(e), tuple(f), 5.0)], img)
    assert cal.wijze == "twee lijnen"
    w = cal.naar_wereld(to_img([(1.75, 10), (1.75, 70)]))
    assert abs(abs(w[1, 1] - w[0, 1]) - 60) < 0.6


def _langs(cal, x, y0=10, y1=70):
    w = cal.naar_wereld(to_img([(x, y0), (x, y1)]))
    return abs(w[1, 1] - w[0, 1])


def test_gewone_weg_een_middenstreep_met_kantlijnen():
    """Eén onderbroken lijn is genoeg als er evenwijdige lijnen bij getekend zijn."""
    img = road_image()
    a, b = to_img([(0, -1), (0, 100)])
    kant = lambda x: S.IjkLijn(*map(tuple, to_img([(x, 2), (x, 100)])), x, 0.0, 0.0)
    # met één andere lijn: de camera wordt recht aangenomen (hier is hij dat), marge ruimer, alleen de strook ernaast
    cal = S.ijk([S.IjkLijn(tuple(a), tuple(b), 0.0), kant(7.0)], img)
    assert cal.wijze == "horizon" and 0.04 < cal.rel_fout < 0.06
    assert abs(_langs(cal, 1.75) - 60) < 0.9 and abs(_langs(cal, -1.75) - 60) < 0.9
    # met twee andere lijnen ligt alles vast, ook als de camera scheef zou hangen
    cal = S.ijk([S.IjkLijn(tuple(a), tuple(b), 0.0), kant(7.0), kant(-3.0)], img)
    assert cal.wijze == "drie lijnen" and cal.rel_fout < 0.03
    for x in (-1.75, 1.75, 5.0):
        assert abs(_langs(cal, x) - 60) < 0.9
    with pytest.raises(ValueError):                 # alleen kantlijnen: geen maat langs de weg
        S.ijk([kant(7.0), kant(-3.0)], img)


def test_eigen_afstand_langs_de_weg():
    """Geen bruikbare streepjes: een lijn waarvan je de lengte weet, plus kantlijnen."""
    img = road_image()
    kant = lambda x: S.IjkLijn(*map(tuple, to_img([(x, 2), (x, 100)])), x, 0.0, 0.0)
    # van het begin van een streepje tot het begin van drie streepjes verder: 36 m; de begins ertussen tellen mee
    p, q = to_img([(0, 12), (0, 48)])
    eig = S.IjkLijn(tuple(p), tuple(q), 0.0, 36.0, -1.0)
    cal = S.ijk([eig, kant(7.0), kant(-3.0)], img)
    assert eig.eigen and len([1 for k in eig.punten if k[1] == "t"]) == 2
    assert "eigen afstand 36 m" in cal.controle and cal.wijze == "drie lijnen"
    for x in (-1.75, 1.75):
        assert abs(_langs(cal, x, 12, 48) - 36) < 0.6
    # tussen twee willekeurige punten (geen streepjes op de lijn): alleen de uiteinden en de kantlijnen
    p, q = to_img([(-1.5, 5), (-1.5, 45)])
    los = S.IjkLijn(tuple(p), tuple(q), -1.5, 40.0, -1.0)
    cal = S.ijk([los, kant(7.0), kant(-3.0)], img)
    assert not los.punten and abs(_langs(cal, 1.75, 5, 45) - 40) < 1.0
    # bewaren en teruglezen
    terug = S.Ijking.from_dict(cal.to_dict())
    assert terug.wijze == "drie lijnen" and terug.lijnen[0].eigen


def test_recht_aangenomen_camera_meet_alleen_naast_de_lijn():
    cal = S.Ijking(H=np.linalg.inv(H_WORLD_TO_IMG).tolist(), y_min=0, y_max=60, x_min=0, x_max=7, rel_fout=0.04,
                   wijze="horizon", lijnen=[S.IjkLijn((0, 0), (1, 1), 0.0), S.IjkLijn((0, 0), (1, 1), 7.0, 0.0, 0.0)])
    def spoor(x):
        return [(f, np.array([cx - 30, by - 40, cx + 30, by]), 0.9, 2)
                for f in range(90) for (cx, by), in [to_img([(x, 2 + 25 * f / 30)])]]
    assert S.meet(spoor(1.75), cal, 30.0) is not None
    assert S.meet(spoor(8.0), cal, 30.0) is None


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
