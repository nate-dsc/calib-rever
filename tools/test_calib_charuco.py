"""Testes do ChArUco com imagens renderizadas (pytest tools/test_calib_charuco.py)."""

import io
import math

import numpy as np
import pytest

import calib_charuco as ch
import calib_geometry as g
import calib_sim as sim

SPEC = ch.BoardSpec()
# 800x600 para o teste ser rápido; a câmera real é calibrada em 1600x1200
INTR = g.Intrinsics(800, 600, 607.0, 607.0, 406.2, 294.1, (-0.08, 0.05, 0, 0, 0))
VIEWS = [(0, 0, 0.30), (25, 0, 0.30), (-25, 0, 0.30), (0, 25, 0.30), (0, -25, 0.30), (20, 20, 0.34),
         (-20, -15, 0.28), (15, -20, 0.33)]


@pytest.fixture(scope="module")
def rendered():
    texture = sim.board_texture(SPEC)
    rng = np.random.default_rng(2)
    poses, images = [], []
    for tilt_y, tilt_x, z in VIEWS:
        center = np.array([rng.normal(0, 0.02), rng.normal(0, 0.02), z])
        pose = sim.board_pose_at(SPEC, tilt_y, tilt_x, center)
        poses.append(pose)
        images.append(sim.render_view(SPEC, INTR, pose, texture=texture))
    return poses, images


def test_board_page_has_real_size():
    page = ch.generate_board_page(SPEC, dpi=300)
    assert page.shape == (round(210 / 25.4 * 300), round(297 / 25.4 * 300))
    with pytest.raises(ValueError):
        ch.generate_board_page(ch.BoardSpec(squares_x=12, square_mm=35))


def test_detect_and_pose(rendered):
    poses, images = rendered
    det = ch.detect(images[0], SPEC)
    assert det is not None and det.count == (SPEC.squares_x - 1) * (SPEC.squares_y - 1)
    pose = ch.board_pose(det, INTR, SPEC)
    assert pose.rms_px < 0.3
    assert pose.d == pytest.approx(poses[0].d, abs=5e-4)
    assert math.degrees(math.acos(min(1.0, float(np.dot(pose.normal, poses[0].normal))))) < 0.3
    np.testing.assert_allclose(pose.t, poses[0].t, atol=1e-3)
    assert ch.detect(np.full((600, 800, 3), 128, np.uint8), SPEC) is None


def test_calibrate_intrinsics(rendered):
    _, images = rendered
    detections = [ch.detect(im, SPEC) for im in images]
    result = ch.calibrate_intrinsics(detections)
    i = result.intrinsics
    assert i.fx == pytest.approx(INTR.fx, rel=0.005)
    assert i.fx == i.fy
    assert i.cx == pytest.approx(INTR.cx, abs=2)
    assert i.cy == pytest.approx(INTR.cy, abs=2)
    assert i.dist[0] == pytest.approx(INTR.dist[0], abs=0.02)
    assert i.rms_px < 0.3
    with pytest.raises(ValueError):
        ch.calibrate_intrinsics(detections[:3])


def test_tilt_sign():
    # Ry(+20°) aproxima o lado direito do tabuleiro; Rx(+20°) afasta a parte de baixo
    left_far = sim.board_pose_at(SPEC, 20, 0, [0, 0, 0.3])
    bottom_far = sim.board_pose_at(SPEC, 0, 20, [0, 0, 0.3])
    corners = left_far.outline_cam()
    assert corners[1, 2] < corners[0, 2]  # canto superior direito mais perto que o esquerdo
    assert left_far.tilt_deg[0] == pytest.approx(-20, abs=1e-6)
    corners = bottom_far.outline_cam()
    assert corners[3, 2] > corners[0, 2]  # canto inferior mais longe que o superior
    assert bottom_far.tilt_deg[1] == pytest.approx(20, abs=1e-6)


def test_usable_zones_shrink_with_distance():
    model = g.Model(g.nominal_camera(1600, 1200, 66), math.tan(math.radians(22.5)), np.eye(3), np.zeros(3))
    near = ch.usable_zones(model, sim.board_pose_at(SPEC, 0, 0, [0, 0, 0.22]))
    far = ch.usable_zones(model, sim.board_pose_at(SPEC, 0, 0, [0, 0, 0.45]))
    assert near.sum() == 64
    assert 0 < far.sum() < near.sum()


def test_session_roundtrip(tmp_path):
    session = ch.Session(tmp_path / "s", SPEC)
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (16, 12)).save(buffer, "JPEG")
    for samples in (1, 16):
        pose = ch.PoseRecord(session.next_name(), buffer.getvalue(), np.arange(64, dtype=np.int16).reshape(8, 8),
                             np.full((8, 8), 5, np.uint8),
                             np.ones((8, 8)) if samples > 1 else None,
                             np.full((8, 8), 16, np.uint8) if samples > 1 else None, samples)
        session.poses.append(pose)
        session.save_pose(pose)
    session.priors = {"dx_mm": 3.0}
    session.save_index()
    loaded = ch.Session.load(tmp_path / "s")
    assert [p.name for p in loaded.poses] == ["pose_00", "pose_01"]
    assert loaded.poses[0].tof_std_mm is None and loaded.poses[1].tof_samples == 16
    np.testing.assert_array_equal(loaded.poses[1].distance_mm, session.poses[1].distance_mm)
    assert loaded.priors == {"dx_mm": 3.0}
    loaded.remove_pose("pose_00")
    assert [p.name for p in ch.Session.load(tmp_path / "s").poses] == ["pose_01"]
