"""Testes da pose do rig com o tabuleiro renderizado nas duas câmeras (pytest tools/test_calib_rig.py)."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

import calib_charuco as ch
import calib_geometry as g
import calib_rig as rig
import calib_sim as sim

SPEC = ch.BoardSpec()
# 800x600 para o teste ser rápido; câmeras com intrínsecos diferentes
INTR = {"A": g.Intrinsics(800, 600, 607.0, 607.0, 406.2, 294.1, (-0.08, 0.05, 0, 0, 0)),
        "B": g.Intrinsics(800, 600, 598.0, 598.0, 395.7, 303.4, (-0.06, 0.03, 0, 0, 0))}
# Pose verdadeira de B no rig: 150 mm à direita, girada 8° para dentro
R_TRUE = g.rotation_matrix(math.radians(-8.0), math.radians(1.0), math.radians(0.5))
T_TRUE = np.array([0.150, 0.004, -0.002])
# (inclinação em Y, inclinação em X, centro do padrão no referencial de A)
VIEWS = [(0, 0, (0.075, 0.0, 0.32)), (20, 0, (0.07, 0.01, 0.34)), (-20, 0, (0.08, -0.01, 0.33)),
         (0, 20, (0.075, 0.0, 0.36)), (0, -20, (0.07, 0.0, 0.31)), (15, 15, (0.08, 0.01, 0.40)),
         (-15, -10, (0.075, -0.01, 0.45)), (10, -15, (0.07, 0.0, 0.50)), (25, 5, (0.075, 0.0, 0.42)),
         (-5, 25, (0.08, 0.0, 0.55))]


def pose_in_B(pose_A: ch.BoardPose, R_ab=R_TRUE, t_ab=T_TRUE) -> ch.BoardPose:
    """T_B←board = inv(T_A←B) · T_A←board."""
    R = R_ab.T @ pose_A.R
    t = R_ab.T @ (pose_A.t - t_ab)
    normal = R[:, 2].copy()
    if np.dot(normal, t) > 0:
        normal = -normal
    return ch.BoardPose(R, t, normal, -float(np.dot(normal, t)), 0.0, SPEC.plane_rect_m())


def shifted(pose: ch.BoardPose, delta_m) -> ch.BoardPose:
    t = pose.t + np.asarray(delta_m, float)
    return ch.BoardPose(pose.R, t, pose.normal, -float(np.dot(pose.normal, t)), 0.0, pose.plane_rect)


@pytest.fixture(scope="module")
def scene():
    texture = sim.board_texture(SPEC)
    truths, pairs = [], []
    for k, (tilt_y, tilt_x, center) in enumerate(VIEWS):
        pose_A = sim.board_pose_at(SPEC, tilt_y, tilt_x, center)
        pose_B = pose_in_B(pose_A)
        dets = {"A": ch.detect(sim.render_view(SPEC, INTR["A"], pose_A, texture=texture), SPEC),
                "B": ch.detect(sim.render_view(SPEC, INTR["B"], pose_B, texture=texture), SPEC)}
        truths.append((pose_A, pose_B))
        pairs.append(rig.RigPair(f"pair_{k:02d}", dets))
    for p in pairs:
        p.update_poses(INTR, SPEC)
    return truths, pairs, texture


def angle_deg(R1, R2) -> float:
    return rig.rotation_angle_deg(R1.T @ R2)


def test_relative_pose_exact():
    pose_A = sim.board_pose_at(SPEC, 12, -7, (0.05, 0.02, 0.4))
    R, t = rig.relative_pose(pose_A, pose_in_B(pose_A))
    np.testing.assert_allclose(R, R_TRUE, atol=1e-12)
    np.testing.assert_allclose(t, T_TRUE, atol=1e-12)


def test_scene_is_seen_by_both(scene):
    _, pairs, _ = scene
    for p in pairs:
        assert p.corners("A") >= rig.MIN_CORNERS and p.corners("B") >= rig.MIN_CORNERS, p.name


def test_relative_pose_per_pair(scene):
    _, pairs, _ = scene
    for p in pairs:
        R, t = p.relative()
        # uma posição só, em 800x600: o ruído da pose do tabuleiro chega a ~0,3° e ~3 mm
        # (o 7x7 de 27 mm é menor que o antigo 7x5 de 35 mm, então a pose isolada é mais ruidosa)
        assert angle_deg(R, R_TRUE) < 0.5, p.name
        assert np.linalg.norm(t - T_TRUE) * 1000 < 4.0, p.name


def test_board_motion():
    pose = sim.board_pose_at(SPEC, 10, 5, (0, 0, 0.4))
    assert rig.board_motion_mm(pose, pose, SPEC) == pytest.approx(0.0, abs=1e-9)
    assert rig.board_motion_mm(pose, shifted(pose, (0.001, 0, 0)), SPEC) == pytest.approx(1.0, abs=1e-6)


def test_moved_board_only_warns(scene):
    truths, pairs, texture = scene
    pose_A, pose_B = truths[0]
    moved_A = shifted(pose_A, (0.002, 0.0, 0.0))
    pair = rig.RigPair("mexeu", dict(pairs[0].detections),
                       {"A": ch.detect(sim.render_view(SPEC, INTR["A"], moved_A, texture=texture), SPEC),
                        "B": pairs[0].detections["B"]})
    pair.update_poses(INTR, SPEC)
    motion = pair.motion_mm(SPEC)
    assert motion["A"] > rig.MAX_MOTION_MM and motion["B"] == pytest.approx(0.0, abs=1e-9)
    assert rig.pair_rejections(pair, SPEC) == []
    warnings = rig.pair_warnings(pair, SPEC)
    assert len(warnings) == 1 and warnings[0].startswith("A: tabuleiro mexeu")
    assert rig.describe_pair([], warnings).startswith("válido; aviso: A: tabuleiro mexeu")
    still = rig.RigPair("parado", dict(pairs[0].detections), dict(pairs[0].detections))
    still.update_poses(INTR, SPEC)
    assert rig.pair_rejections(still, SPEC) == [] and rig.pair_warnings(still, SPEC) == []


def test_solve_uses_moved_pairs_with_warning(scene):
    truths, pairs, texture = scene
    pose_A, _ = truths[0]
    moved = rig.RigPair(pairs[0].name, dict(pairs[0].detections),
                        {"A": ch.detect(sim.render_view(SPEC, INTR["A"], shifted(pose_A, (0.002, 0.0, 0.0)),
                                                        texture=texture), SPEC),
                         "B": pairs[0].detections["B"]})
    moved.update_poses(INTR, SPEC)
    result = rig.solve_rig([moved] + list(pairs[1:]), INTR, SPEC, refine=False)
    report = result.pairs[0]
    assert report.used and report.warnings and not report.reasons
    assert any("mexeu entre a captura e a repetição" in w for w in result.warnings)


def test_rejections_for_missing_board(scene):
    _, pairs, _ = scene
    pair = rig.RigPair("so_A", {"A": pairs[0].detections["A"], "B": None})
    pair.update_poses(INTR, SPEC)
    assert any("B: tabuleiro não detectado" in r for r in rig.pair_rejections(pair, SPEC))
    pair.excluded = True
    assert "removida" in rig.pair_rejections(pair, SPEC)


def test_average_rejects_outlier():
    rng = np.random.default_rng(4)
    Rs, ts = [], []
    for _ in range(10):
        noise = g.rotation_matrix(*np.radians(rng.normal(0, 0.05, 3)))
        Rs.append(noise @ R_TRUE)
        ts.append(T_TRUE + rng.normal(0, 0.0004, 3))
    Rs[3] = g.rotation_matrix(math.radians(2.0), 0, 0) @ R_TRUE  # posição em que o tabuleiro mexeu
    ts[7] = ts[7] + np.array([0.008, 0, 0])
    avg = rig.average_poses(Rs, ts)
    assert avg.rejected == [3, 7]
    assert angle_deg(avg.R, R_TRUE) < 0.05
    assert np.linalg.norm(avg.t - T_TRUE) * 1000 < 0.5
    assert avg.rot_std_deg < 0.2 and avg.trans_std_mm < 1.0


def test_average_keeps_clean_set():
    Rs = [R_TRUE] * 6
    ts = [T_TRUE] * 6
    avg = rig.average_poses(Rs, ts)
    assert avg.rejected == [] and avg.rot_std_deg == pytest.approx(0, abs=1e-6)


def test_solve_rig(scene):
    _, pairs, _ = scene
    result = rig.solve_rig(pairs, INTR, SPEC)
    assert result.refined
    assert result.n_poses == len(VIEWS) and result.n_rejected == 0
    assert angle_deg(result.R, R_TRUE) < 0.1
    assert np.linalg.norm(result.t - T_TRUE) * 1000 < 1.0
    assert result.reproj_rms_px["A"] < 0.4 and result.reproj_rms_px["B"] < 0.4
    assert rig.acceptance(result) == []
    assert result.warnings == []
    np.testing.assert_allclose(result.R @ result.R.T, np.eye(3), atol=1e-9)
    # O refino não pode piorar em relação à média
    assert angle_deg(result.R, R_TRUE) <= angle_deg(result.R_mean, R_TRUE) + 0.02
    assert "T_A←B" in rig.format_report(result)
    json.dumps(result.to_dict())  # serializável


def test_predicted_corners(scene):
    _, pairs, _ = scene
    result = rig.solve_rig(pairs, INTR, SPEC)
    for p in pairs:
        predicted = rig.predicted_corners_B(p, result.R, result.t, INTR["B"])
        err = np.linalg.norm(predicted - p.detections["B"].corners, axis=1)
        assert np.sqrt(np.mean(err ** 2)) < 1.0, p.name


def test_solve_rig_with_bad_pair(scene):
    _, pairs, _ = scene
    bad = rig.RigPair("bad", dict(pairs[0].detections))
    bad.update_poses(INTR, SPEC)
    R, t = bad.poses["B"].R, bad.poses["B"].t
    rot = g.rotation_matrix(math.radians(3.0), 0, 0)
    bad.poses["B"] = ch.BoardPose(rot @ R, rot @ t, bad.poses["B"].normal, bad.poses["B"].d, 0.1,
                                  bad.poses["B"].plane_rect)
    result = rig.solve_rig(pairs + [bad], INTR, SPEC, refine=False)
    assert result.n_rejected == 1
    report = result.pairs[-1]
    assert not report.used and "fora de" in report.reasons[0]
    assert angle_deg(result.R, R_TRUE) < 0.15


def test_coverage_warnings(scene):
    _, pairs, _ = scene
    result = rig.solve_rig(pairs[:3], INTR, SPEC, refine=False)
    assert any("ao menos" in w for w in result.warnings)


def test_acceptance_flags_bad_result(scene):
    _, pairs, _ = scene
    result = rig.solve_rig(pairs, INTR, SPEC, refine=False)
    result.rot_std_deg = 0.5
    result.trans_std_mm = 3.0
    result.reproj_rms_px = {"A": 1.4, "B": 0.4}
    violations = rig.acceptance(result)
    assert len(violations) == 3 and "A" in violations[0]


def rig_example() -> dict:
    crop = {"ref_width": 1600, "ref_height": 1200, "ref_x": 288, "ref_y": 88, "ref_size": 946}
    flips = {"camera_vflip": 1, "camera_hflip": 0, "l5cx_vflip": 0, "l5cx_hflip": 0}
    intr = g.Intrinsics(1600, 1200, 1164.16, 1164.16, 814.8, 592.7, (-0.1234, 0.0567, 0, 0, 0), 0.7)
    boards = {"A": rig.board_entry(20261120, intr, crop, flips), "B": rig.board_entry(20261120, None, crop, flips)}
    quality = {"n_poses": 12, "n_rejected": 1, "rot_std_deg": 0.12, "trans_std_mm": 0.8,
               "reproj_rms_px": {"A": 0.41, "B": 0.47}, "plane_gap_mm": None}
    return rig.rig_dict(R_TRUE, T_TRUE, quality, boards, created="2026-11-20T15:04:05")


def test_rig_json_format(tmp_path):
    data = rig_example()
    assert data["version"] == 1 and data["frame"] == "camera_A" and data["source"] == "charuco"
    assert set(data["T_A_from_B"]) == {"R", "t_m", "euler_deg"}
    assert data["T_A_from_B"]["euler_deg"]["yaw"] == pytest.approx(-8.0)
    assert set(data["boards"]["A"]) == {"calib_id", "intrinsics", "crop", "flips"}
    assert data["boards"]["A"]["intrinsics"]["dist"] == [-0.1234, 0.0567, 0.0, 0.0, 0.0]
    assert data["boards"]["B"]["intrinsics"] is None
    path = tmp_path / "rig.json"
    rig.save_rig(path, data)
    R, t, loaded = rig.load_rig(path)
    np.testing.assert_allclose(R, R_TRUE, atol=1e-12)
    np.testing.assert_allclose(t, T_TRUE)
    assert loaded["quality"]["n_poses"] == 12


def test_rig_json_from_euler(tmp_path):
    data = rig_example()
    del data["T_A_from_B"]["R"]
    path = tmp_path / "rig.json"
    rig.save_rig(path, data)
    R, _, _ = rig.load_rig(path)
    np.testing.assert_allclose(R, R_TRUE, atol=1e-9)


APP_V2_TOOLS = Path(__file__).resolve().parents[2] / "app_v2" / "tools"


@pytest.mark.skipif(not (APP_V2_TOOLS / "fusion.py").exists(), reason="app_v2/tools/fusion.py não encontrado")
def test_rig_json_read_by_app_v2(tmp_path):
    sys.path.insert(0, str(APP_V2_TOOLS))
    try:
        fusion = pytest.importorskip("fusion")
    finally:
        sys.path.remove(str(APP_V2_TOOLS))
    path = tmp_path / "rig.json"
    rig.save_rig(path, rig_example())
    loaded = fusion.load_rig(path)
    np.testing.assert_allclose(loaded.T_A_from_B.R, R_TRUE, atol=1e-9)
    np.testing.assert_allclose(loaded.T_A_from_B.t, T_TRUE)
    assert loaded.source == "charuco"
    yaw, pitch, roll = fusion.euler_from_rotation(R_TRUE)
    assert (yaw, pitch, roll) == pytest.approx((-8.0, 1.0, 0.5))


def jpeg_of(image) -> bytes:
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, "JPEG", quality=95)
    return buffer.getvalue()


def test_rig_session_round_trip(tmp_path):
    texture = sim.board_texture(SPEC)
    pose_A = sim.board_pose_at(SPEC, 10, 5, (0.075, 0.0, 0.34))
    images = {"A": sim.render_view(SPEC, INTR["A"], pose_A, texture=texture),
              "B": sim.render_view(SPEC, INTR["B"], pose_in_B(pose_A), texture=texture)}
    session = rig.RigSession.new(tmp_path, SPEC)
    record = rig.RigRecord(session.next_name(), {b: jpeg_of(im) for b, im in images.items()},
                           {"A": jpeg_of(images["A"])})
    session.records.append(record)
    session.save_record(record)
    second = rig.RigRecord(session.next_name(), {b: jpeg_of(im) for b, im in images.items()})
    session.records.append(second)
    session.save_record(second)
    session.intrinsics = {b: i.to_dict() for b, i in INTR.items()}
    session.save_index()
    session.remove_record("pair_01")

    loaded = rig.RigSession.load(session.folder)
    assert [r.name for r in loaded.records] == ["pair_00"] and loaded.next_name() == "pair_01"
    assert set(loaded.records[0].repeat_jpegs) == {"A"}
    assert g.Intrinsics.from_dict(loaded.intrinsics["B"]).fx == INTR["B"].fx
    assert (session.folder / "pair_01_A_removida.jpg").exists()
    pair = loaded.records[0].detect(SPEC)
    pair.update_poses(INTR, SPEC)
    assert pair.corners("A") >= rig.MIN_CORNERS and pair.corners("B") >= rig.MIN_CORNERS
    assert pair.motion_mm(SPEC)["A"] < 0.5 and pair.motion_mm(SPEC)["B"] is None
    R, t = pair.relative()
    assert angle_deg(R, R_TRUE) < 0.5
