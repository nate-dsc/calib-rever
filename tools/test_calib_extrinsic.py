"""Testes do extrínseco ponto-a-plano com cenas sintéticas (pytest tools/test_calib_extrinsic.py)."""

import math

import numpy as np
import pytest

import calib_charuco as ch
import calib_extrinsic as ext
import calib_geometry as g
import calib_sim as sim

SPEC = ch.BoardSpec()
INTR = g.Intrinsics(1600, 1200, 1215.0, 1215.0, 812.3, 588.9, (-0.08, 0.05, 0, 0, 0))
TRUE_X = np.array([1.2, -0.8, 0.5, 12.0, -22.0, -4.0, 44.2])  # yaw pitch roll dx dy dz fov
TILTED = [(0, 0, 0.25), (0, 0, 0.30), (0, 0, 0.22), (25, 0, 0.28), (-25, 0, 0.28), (0, 25, 0.28), (0, -25, 0.28),
          (30, 0, 0.32), (-30, 0, 0.32), (0, 30, 0.32), (0, -30, 0.32), (20, 20, 0.3), (-20, -20, 0.3),
          (20, -20, 0.3), (-20, 20, 0.3), (10, -10, 0.26)]


def observations(poses, vflip=False, hflip=False, x=TRUE_X, seed=5, noise_mm=2.5):
    model = ext.model_from(x, g.camera_from_intrinsics(INTR, 1600, 1200))
    rng = np.random.default_rng(seed)
    result = []
    for k, (tilt_y, tilt_x, z) in enumerate(poses):
        center = model.t + np.array([rng.normal(0, 0.01), rng.normal(0, 0.01), z])
        pose = sim.board_pose_at(SPEC, tilt_y, tilt_x, center)
        raw, status, std, n_valid = sim.simulate_tof(model, pose, vflip, hflip, noise_mm=noise_mm, rng=rng)
        result.append(ext.Observation(f"pose_{k:02d}", pose, raw, status, std, n_valid, 16))
    return result


RULER = ext.Priors(dx_mm=10.0, dy_mm=-20.0, dz_mm=-5.0)


def test_recovers_pose_and_fov():
    result = ext.solve(observations(TILTED, hflip=True), RULER, INTR)
    v = result.values
    assert (result.vflip, result.hflip) == (False, True)
    assert result.flip_confidence > 10
    for name, truth in zip(("yaw_deg", "pitch_deg", "roll_deg"), TRUE_X[:3]):
        assert v[name] == pytest.approx(truth, abs=0.3), name
    for name, truth in zip(("dx_mm", "dy_mm", "dz_mm"), TRUE_X[3:6]):
        assert v[name] == pytest.approx(truth, abs=1.5), name
    assert v["tof_fov_deg"] == pytest.approx(TRUE_X[6], abs=0.4)
    # A estimativa melhora em relação à régua e o erro fica dentro de ~3σ
    for k, name in enumerate(ext.PARAM_NAMES):
        assert abs(v[name] - TRUE_X[k]) < 3 * result.sigma[name] + 0.05, name
    assert result.rms_after_mm < result.rms_before_mm
    assert result.loo_rms_mm is not None and result.loo_rms_mm < 1.3 * result.rms_after_mm
    assert not any("Faltam poses" in w for w in result.warnings)


def test_crop_matches_truth_better_than_ruler():
    result = ext.solve(observations(TILTED), RULER, INTR, leave_one_out=False)

    def crop(x):
        p = g.CalibParams(dx_mm=x[3], dy_mm=x[4], dz_mm=x[5], distance_mm=500, tof_fov_deg=x[6], yaw_deg=x[0],
                          pitch_deg=x[1], roll_deg=x[2], intrinsics=INTR.to_dict())
        w = g.compute_calibration(p).window
        return np.array([w.x, w.y, w.side])

    truth = crop(TRUE_X)
    estimated = crop(np.array([result.values[n] for n in ext.PARAM_NAMES]))
    ruler = crop(np.array([0, 0, 0, 10, -20, -5, 45.0]))
    assert np.abs(estimated - truth).max() < 6       # px na referência (zona = 128 px)
    assert np.abs(ruler - truth).max() > 20


@pytest.mark.parametrize("vflip, hflip", ext.FLIPS)
def test_detects_each_flip(vflip, hflip):
    result = ext.solve(observations(TILTED[:10], vflip, hflip, seed=11), RULER, INTR, leave_one_out=False)
    assert (result.vflip, result.hflip) == (vflip, hflip)


def test_frontal_only_is_reported_as_unobservable():
    frontal = [(0, 0, z) for z in (0.22, 0.25, 0.28, 0.31, 0.34, 0.37)]
    result = ext.solve(observations(frontal), RULER, INTR, leave_one_out=False)
    assert any("Faltam poses" in w for w in result.warnings)
    # Sem inclinação, a translação no plano não aparece nos dados: fica na régua
    assert any(w.startswith("dx (mm)") for w in result.warnings)
    assert any(w.startswith("dy (mm)") for w in result.warnings)
    assert result.values["dx_mm"] == pytest.approx(RULER.dx_mm, abs=1.0)


def test_board_too_far_raises():
    far = [(0, 0, 1.5)]
    with pytest.raises(ValueError, match="Nenhuma zona"):
        ext.solve(observations(far), RULER, INTR)


def test_zone_sigma():
    assert ext.zone_sigma_mm(None, None).shape == (8, 8)
    s = ext.zone_sigma_mm(np.full((8, 8), 8.0), np.full((8, 8), 16))
    assert s[0, 0] == pytest.approx(math.hypot(2.5, ext.SIGMA_FLOOR_MM))
