"""Testes da geometria da calibração (pytest tools/test_calib_geometry.py)."""

import math

import numpy as np
import pytest

import calib_geometry as g


def params(dx=0.0, dy=0.0, dz=0.0, D=500.0, **kwargs) -> g.CalibParams:
    return g.CalibParams(dx_mm=dx, dy_mm=dy, dz_mm=dz, distance_mm=D, hfov_deg=66.0, tof_fov_deg=45.0, **kwargs)


def test_focal():
    assert g.focal_px(1600, math.radians(66)) == pytest.approx(1231.89, abs=0.01)


@pytest.mark.parametrize("dx, dy, dz, D, side, x, y, side_f, x_f, y_f", [
    (0, 0, 0, 500, 1021, 290, 90, 1020.5, 289.7, 89.7),
    (10, 20, -5, 500, 1031, 309, 35, 1030.7, 309.3, 35.4),
])
def test_crop_vectors(dx, dy, dz, D, side, x, y, side_f, x_f, y_f):
    p = params(dx, dy, dz, D)
    result = g.compute_calibration(p)
    assert result.crop_size == pytest.approx(side, abs=1)
    assert result.crop_x == pytest.approx(x, abs=1)
    assert result.crop_y == pytest.approx(y, abs=1)
    assert result.window.side == pytest.approx(side_f, abs=0.1)
    assert result.window.x == pytest.approx(x_f, abs=0.1)
    assert result.window.y == pytest.approx(y_f, abs=0.1)
    assert result.window.deformation_px == pytest.approx(0, abs=1e-9)
    assert result.ok

    # A projeção dos cantos bate com a forma fechada
    cx, cy, cs = g.crop_closed_form(p)
    assert result.window.x == pytest.approx(cx, abs=1e-9)
    assert result.window.y == pytest.approx(cy, abs=1e-9)
    assert result.window.side == pytest.approx(cs, abs=1e-9)


def test_ref_to_sensor():
    assert g.ref_to_sensor(279) == 446
    assert g.ref_to_sensor(38) == 60
    assert g.ref_to_sensor(1029) == 1646


@pytest.mark.parametrize("dx, dy, dz, D", [(0, 0, 0, 500), (10, 20, -5, 500), (-7.5, 3, 12, 800)])
def test_zone_centers_fall_on_crop_cells(dx, dy, dz, D):
    p = params(dx, dy, dz, D)
    model = g.build_model(p)
    window = g.crop_window(model, D / 1000)
    centers = g.zone_centers_plane_uv(model, D / 1000)
    cell = window.side / 8
    for r in range(8):
        for c in range(8):
            u, v = centers[r, c]
            assert u == pytest.approx(window.x + (c + 0.5) * cell, abs=1e-6)
            assert v == pytest.approx(window.y + (r + 0.5) * cell, abs=1e-6)


def test_measured_centers_match_plane_when_reading_is_plane_depth():
    # Leitura planar d = D − dz equivale ao ponto no plano Z_cam = D (R = I)
    p = params(4, -6, 8, 600)
    model = g.build_model(p)
    d = np.full((8, 8), p.distance_mm - p.dz_mm)
    np.testing.assert_allclose(g.zone_centers_measured_uv(model, d), g.zone_centers_plane_uv(model, 0.6), atol=1e-9)


def test_zone_polygons_tile_the_crop():
    p = params(10, 20, -5, 500)
    model = g.build_model(p)
    window = g.crop_window(model, 0.5)
    polys = g.zone_polygons_uv(model, 0.5)
    np.testing.assert_allclose(polys[0, 0, 0], [window.x, window.y], atol=1e-9)
    np.testing.assert_allclose(polys[7, 7, 2], [window.x + window.side, window.y + window.side], atol=1e-9)


def test_measured_polygons_match_plane_and_single_zone():
    # Com a leitura planar D − dz, as 64 zonas medidas coincidem com as do plano; cada polígono é o da zona sozinha
    p = params(4, -6, 8, 600)
    model = g.build_model(p)
    d = np.full((8, 8), p.distance_mm - p.dz_mm)
    d[2, 5] = 450.0
    polys = g.zone_polygons_measured_uv(model, d)
    assert polys.shape == (8, 8, 4, 2)
    np.testing.assert_allclose(polys[0, 0], g.zone_polygons_uv(model, 0.6)[0, 0], atol=1e-9)
    np.testing.assert_allclose(polys[2, 5], g.zone_polygon_measured_uv(model, 2, 5, 450.0), atol=1e-9)


@pytest.mark.parametrize("vflip, hflip", [(False, False), (True, False), (False, True), (True, True)])
def test_flips_twice_are_identity(vflip, hflip):
    grid = np.arange(64).reshape(8, 8)
    once = g.apply_flips(grid, vflip, hflip)
    np.testing.assert_array_equal(g.apply_flips(once, vflip, hflip), grid)


def test_flips_match_l5cx_cpp():
    raw = np.arange(64).reshape(8, 8)
    for vflip in (False, True):
        for hflip in (False, True):
            dst = np.empty_like(raw)
            for r in range(8):
                for c in range(8):
                    dst[7 - r if vflip else r, 7 - c if hflip else c] = raw[r, c]
            np.testing.assert_array_equal(g.apply_flips(raw, vflip, hflip), dst)
            for r in range(8):
                for c in range(8):
                    rr, rc = g.raw_index(r, c, vflip, hflip)
                    assert dst[r, c] == raw[rr, rc]


def test_rotation_order():
    # Yaw puro gira em torno de Y: o eixo Z do ToF vai para +X da câmera com yaw positivo
    R = g.rotation_matrix(math.radians(10), 0, 0)
    np.testing.assert_allclose(R @ [0, 0, 1], [math.sin(math.radians(10)), 0, math.cos(math.radians(10))])
    yaw, pitch, roll = 0.1, -0.2, 0.3
    R = g.rotation_matrix(yaw, pitch, roll)
    np.testing.assert_allclose(R, g.rotation_matrix(0, 0, roll) @ g.rotation_matrix(0, pitch, 0)
                               @ g.rotation_matrix(yaw, 0, 0))
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)


def test_rotation_reports_deformation():
    result = g.compute_calibration(params(D=500, roll_deg=3))
    assert result.window.deformation_px > 1
    # Roll puro em torno do eixo comum: o centro não muda e a grade uniforme ajustada à grade girada
    # tem lado·cos(roll)
    base = g.compute_calibration(params(D=500))
    assert result.window.center[0] == pytest.approx(base.window.center[0], abs=1e-6)
    assert result.window.side == pytest.approx(base.window.side * math.cos(math.radians(3)), rel=1e-6)


def test_validation():
    assert g.compute_calibration(params(dx=200)).errors           # sai pela direita
    assert g.compute_calibration(params(dy=100)).errors           # sai por cima
    small = g.compute_calibration(g.CalibParams(distance_mm=500, tof_fov_deg=25))
    assert any("lado" in e for e in small.errors)
    assert g.MIN_REF_SIDE == 640
    assert g.ref_to_sensor(640) == 1024


def test_parallax_zero_at_calibration_distance():
    p = params(10, 20, -5, 500)
    result = g.compute_calibration(p, parallax_distances_mm=(500, 300, 1200))
    at_d, near, far = result.parallax
    assert at_d.max_node_shift_px < 1.0   # só o arredondamento
    assert near.max_node_shift_px > at_d.max_node_shift_px
    assert far.max_node_shift_px > at_d.max_node_shift_px
    # Sensor acima da câmera: perto, a grade real sobe na imagem (v menor)
    assert near.shift_v_px < 0


def test_center_median():
    d = np.full((8, 8), 1000.0)
    d[2:6, 2:6] = 480.0
    valid = np.ones((8, 8), bool)
    valid[3, 3] = False
    d[3, 3] = 0
    assert g.center_median_mm(d, valid) == 480.0
    assert g.center_median_mm(d, np.zeros((8, 8), bool)) is None


def test_patch_defines_preserves_comments():
    text = ("#define CROP_REF_SIZE      1029 ///< Lado\r\n"
            "#define CROP_REF_X         279  ///< Coluna\r\n"
            "#define CROP_REF_XX        5\r\n")
    new, changes, missing = g.patch_defines(text, {"CROP_REF_X": 300, "CROP_REF_SIZE": 1029, "L5CX_VFLIP": 1})
    assert new == ("#define CROP_REF_SIZE      1029 ///< Lado\r\n"
                   "#define CROP_REF_X         300  ///< Coluna\r\n"
                   "#define CROP_REF_XX        5\r\n")
    assert changes == [("CROP_REF_X", "279", "300")]
    assert missing == ["L5CX_VFLIP"]


def test_locate_crop_synthetic():
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(1)
    noise = rng.random((300, 400)).astype(np.float32)
    full = cv2.resize(cv2.GaussianBlur(noise, (0, 0), 3), (1600, 1200), interpolation=cv2.INTER_CUBIC)
    full = (255 * (full - full.min()) / np.ptp(full)).astype(np.uint8)
    full_rgb = np.dstack([full] * 3)

    # Recorte do sensor (446, 60, 1646) -> referência (278.75, 37.5, 1028.75), entregue em 1024x1024
    sx, sy, side = 446, 60, 1646
    scale = 1600 / 2560
    x0, y0, s = sx * scale, sy * scale, side * scale
    m = np.array([[s / 1024, 0, x0], [0, s / 1024, y0]], dtype=np.float64)
    crop = cv2.warpAffine(full, m, (1024, 1024), flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP)
    check = g.locate_crop(full_rgb, np.dstack([crop] * 3), sx, sy, side, 279, 38)
    assert check.score > 0.9
    assert check.shift <= 1.0
    assert check.ok

    assert check.convention == "Y da imagem"

    # Janela espelhada na vertical: identificada como a convenção conhecida do CAMERA_VFLIP, não como falha
    my = 1920 - sy - side
    m[1, 2] = my * scale
    crop = cv2.warpAffine(full, m, (1024, 1024), flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP)
    check = g.locate_crop(full_rgb, np.dstack([crop] * 3), sx, sy, side, 279, 38)
    assert check.mirrored_vertical and check.ok
    assert check.convention.startswith("Y espelhado")

    # Deslocamento que não é espelhamento: falha
    m[1, 2] = (sy + 40) * scale
    crop = cv2.warpAffine(full, m, (1024, 1024), flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP)
    check = g.locate_crop(full_rgb, np.dstack([crop] * 3), sx, sy, side, 279, 38)
    assert not check.ok and not check.mirrored_vertical


def test_projection_matches_opencv():
    cv2 = pytest.importorskip("cv2")
    intr = g.Intrinsics(1600, 1200, 1215.0, 1213.0, 812.3, 588.9, (-0.08, 0.05, 0.001, -0.002, 0.01))
    cam = g.camera_from_intrinsics(intr, 1600, 1200)
    rng = np.random.default_rng(0)
    points = np.column_stack([rng.uniform(-0.2, 0.2, 50), rng.uniform(-0.15, 0.15, 50), rng.uniform(0.3, 1, 50)])
    ref, _ = cv2.projectPoints(points, np.zeros(3), np.zeros(3), intr.camera_matrix, intr.dist_coeffs)
    # OpenCV: centro do pixel i em i; aqui em i + 0,5
    np.testing.assert_allclose(cam.project(points), ref.reshape(-1, 2) + 0.5, atol=1e-6)
    half = g.camera_from_intrinsics(intr, 800, 600)
    np.testing.assert_allclose(half.project(points), cam.project(points) / 2, atol=1e-6)


def test_calibrated_intrinsics_replace_nominal():
    intr = g.Intrinsics(1600, 1200, 1231.892, 1231.892, 799.5, 599.5)
    nominal = g.compute_calibration(params(10, 20, -5, 500))
    calibrated = g.compute_calibration(params(10, 20, -5, 500, intrinsics=intr.to_dict()))
    assert calibrated.window.x == pytest.approx(nominal.window.x, abs=1e-3)
    assert calibrated.window.side == pytest.approx(nominal.window.side, abs=1e-3)
    assert g.Intrinsics.from_dict(intr.to_dict()).hfov_deg == pytest.approx(66.0, abs=1e-3)


def test_euler_roundtrip():
    for angles in [(0.02, -0.01, 0.03), (-0.2, 0.15, -0.1), (0, 0, 0)]:
        R = g.rotation_matrix(*angles)
        np.testing.assert_allclose(g.euler_from_rotation(R), angles, atol=1e-12)


def test_axis_plane_depth():
    model = g.build_model(params(10, 20, -5, 500))
    # Plano frontal Z = 0,4 m: n = (0, 0, −1), d = 0,4
    assert g.axis_plane_depth(model, np.array([0.0, 0.0, -1.0]), 0.4) == pytest.approx(0.4)
    assert g.axis_plane_depth(model, np.array([0.0, 0.0, -1.0]), -0.4) is None  # atrás
