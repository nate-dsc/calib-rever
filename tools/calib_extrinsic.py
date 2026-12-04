"""Extrínseco ToF → câmera por ajuste ponto-a-plano, com as medidas de régua como priores.

Cada pose do tabuleiro ChArUco dá um plano conhecido no referencial da câmera (calib_charuco.BoardPose).
Cada zona usável do ToF (pegada inteira sobre o plano) dá um ponto P_tof = (x_n·d, y_n·d, d) no raio do
centro da zona; para um plano, a leitura média da pegada (uniforme em tangente) é a do centro. O resíduo é
a distância desse ponto ao plano, em unidades do desvio da zona:
    r = (n · (R·P_tof + t) + d_plano) / σ_zona

Parâmetros: yaw, pitch, roll (R = Rz(roll)·Rx(pitch)·Ry(yaw)), dx, dy, dz (convenção do painel:
t = (dx, −dy, dz)) e o FoV do ToF. As priores (régua para dx/dy/dz, 0 ± 3° para os ângulos, 45 ± 1,5° para
o FoV) entram como resíduos extras, então um parâmetro que os dados não informam fica perto da régua em vez
de divergir, e o relatório avisa.

Os flips da grade são escolhidos testando as 4 combinações: só a orientação certa deixa as leituras
coerentes com os planos.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.optimize import least_squares

import calib_charuco as ch
import calib_geometry as geo

PARAM_NAMES = ("yaw_deg", "pitch_deg", "roll_deg", "dx_mm", "dy_mm", "dz_mm", "tof_fov_deg")
PARAM_LABELS = {"yaw_deg": "yaw (°)", "pitch_deg": "pitch (°)", "roll_deg": "roll (°)", "dx_mm": "dx (mm)",
                "dy_mm": "dy (mm)", "dz_mm": "dz (mm)", "tof_fov_deg": "FoV do ToF (°)"}
FLIPS = ((False, False), (True, False), (False, True), (True, True))

SIGMA_SINGLE_MM = 8.0   # desvio de uma leitura, quando a placa não manda o desvio
SIGMA_FLOOR_MM = 3.0    # erro de modelo (refletância, ponderação da pegada)
ROBUST_SCALE = 3.0      # em desvios: resíduos acima disso pesam como L1
OBSERVABILITY_RATIO = 0.7
MIN_TILT_DEG = 15.0
MAX_ANGLE_DEG = 15.0          # em torno da prior
MAX_T_DEVIATION_MM = 40.0     # em torno da régua
TOF_FOV_RANGE_DEG = (30.0, 60.0)


@dataclass
class Priors:
    dx_mm: float = 0.0
    dy_mm: float = 0.0
    dz_mm: float = 0.0
    sigma_t_mm: float = 2.0
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    sigma_angle_deg: float = 3.0
    tof_fov_deg: float = 45.0
    sigma_fov_deg: float = 1.5
    range_offset_mm: float = 0.0

    def mean(self) -> np.ndarray:
        return np.array([self.yaw_deg, self.pitch_deg, self.roll_deg, self.dx_mm, self.dy_mm, self.dz_mm,
                         self.tof_fov_deg], dtype=np.float64)

    def sigma(self) -> np.ndarray:
        a, t = self.sigma_angle_deg, self.sigma_t_mm
        return np.array([a, a, a, t, t, t, self.sigma_fov_deg], dtype=np.float64)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Observation:
    name: str
    pose: ch.BoardPose
    distance_mm: np.ndarray            # (8, 8) crua
    target_status: np.ndarray          # (8, 8) crua
    std_mm: np.ndarray | None = None   # (8, 8) crua
    n_valid: np.ndarray | None = None  # (8, 8) crua
    samples: int = 1


def build_observations(poses: list[ch.PoseRecord], detections: list, intr: geo.Intrinsics,
                       spec: ch.BoardSpec) -> list[Observation]:
    observations = []
    for pose, det in zip(poses, detections):
        if det is None:
            continue
        board = ch.board_pose(det, intr, spec)
        if board is None:
            continue
        observations.append(Observation(pose.name, board, pose.distance_mm, pose.target_status, pose.tof_std_mm,
                                        pose.tof_n_valid, pose.tof_samples))
    return observations


# ---------------------------------------------------------------- Modelo


def model_from(x: np.ndarray, camera: geo.Camera, range_offset_mm: float = 0.0) -> geo.Model:
    """x no formato de PARAM_NAMES (graus e mm)."""
    yaw, pitch, roll = np.radians(x[:3])
    return geo.Model(camera, math.tan(math.radians(x[6]) / 2), geo.rotation_matrix(yaw, pitch, roll),
                     geo.translation(x[3], x[4], x[5]), range_offset_mm / 1000.0)


def zone_sigma_mm(std_mm: np.ndarray | None, n_valid: np.ndarray | None) -> np.ndarray:
    """Desvio da mediana de cada zona, com piso de erro de modelo."""
    if std_mm is None:
        return np.full((8, 8), math.hypot(SIGMA_SINGLE_MM, SIGMA_FLOOR_MM))
    n = np.maximum(np.asarray(n_valid if n_valid is not None else 1, dtype=float), 1.0)
    return np.hypot(1.25 * np.asarray(std_mm, float) / np.sqrt(n), SIGMA_FLOOR_MM)


@dataclass
class _Prepared:
    obs: Observation
    distance_m: np.ndarray  # (8, 8) orientada
    sigma_m: np.ndarray     # (8, 8) orientada
    valid: np.ndarray       # (8, 8) orientada
    mask: np.ndarray        # (8, 8) zonas usadas no ajuste


def _prepare(observations: list[Observation], vflip: bool, hflip: bool) -> list[_Prepared]:
    prepared = []
    for obs in observations:
        flip = lambda grid: geo.apply_flips(grid, vflip, hflip)  # noqa: E731
        distance = flip(obs.distance_mm).astype(np.float64)
        valid = geo.valid_mask(flip(obs.target_status)) & (distance > 0)
        sigma = flip(zone_sigma_mm(obs.std_mm, obs.n_valid)) / 1000.0
        prepared.append(_Prepared(obs, distance / 1000.0, sigma, valid, np.zeros((8, 8), bool)))
    return prepared


def _update_masks(prepared: list[_Prepared], model: geo.Model) -> None:
    for p in prepared:
        p.mask = p.valid & ch.usable_zones(model, p.obs.pose)


def _zone_points(model: geo.Model, p: _Prepared) -> np.ndarray:
    yy, xx = np.meshgrid(model.centers, model.centers, indexing="ij")
    return geo.tof_points(model, xx[p.mask], yy[p.mask], p.distance_m[p.mask])


def _plane_residuals_m(model: geo.Model, p: _Prepared) -> np.ndarray:
    """Distância (m, com sinal) de cada ponto usado ao plano do tabuleiro."""
    points = _zone_points(model, p)
    return points @ p.obs.pose.normal + p.obs.pose.d


def _residuals(x: np.ndarray, prepared: list[_Prepared], camera: geo.Camera, priors: Priors) -> np.ndarray:
    model = model_from(x, camera, priors.range_offset_mm)
    data = [(_plane_residuals_m(model, p)) / p.sigma_m[p.mask] for p in prepared]
    prior = (x - priors.mean()) / priors.sigma()
    return np.concatenate(data + [prior])


def _bounds(priors: Priors) -> tuple[np.ndarray, np.ndarray]:
    """Limites físicos: sem eles uma orientação errada da grade diverge para valores absurdos."""
    mean = priors.mean()
    span = np.array([MAX_ANGLE_DEG] * 3 + [MAX_T_DEVIATION_MM] * 3 + [0.0])
    low, high = mean - span, mean + span
    low[6], high[6] = TOF_FOV_RANGE_DEG
    return low, high


def _fit(prepared: list[_Prepared], camera: geo.Camera, priors: Priors, x0: np.ndarray):
    low, high = _bounds(priors)
    x0 = np.clip(x0, low + 1e-9, high - 1e-9)
    return least_squares(_residuals, x0, args=(prepared, camera, priors), method="trf", loss="soft_l1",
                         f_scale=ROBUST_SCALE, x_scale=priors.sigma(), bounds=(low, high), max_nfev=200)


def _robust_cost(r: np.ndarray) -> float:
    z = (r / ROBUST_SCALE) ** 2
    return float(np.mean(2 * (np.sqrt(1 + z) - 1))) if r.size else math.inf


# ---------------------------------------------------------------- Resultado


@dataclass
class PoseReport:
    name: str
    zones: int
    rms_before_mm: float
    rms_after_mm: float
    distance_m: float
    tilt_deg: tuple[float, float]


@dataclass
class ExtrinsicResult:
    values: dict              # PARAM_NAMES -> estimativa
    sigma: dict               # PARAM_NAMES -> 1σ posterior
    priors: dict              # Priors.to_dict()
    vflip: bool
    hflip: bool
    flip_costs: dict          # "vflip,hflip" -> custo robusto médio por zona
    flip_confidence: float    # custo da 2ª melhor orientação / custo da melhor
    zones: int
    rms_before_mm: float      # com as priores (régua)
    rms_after_mm: float
    loo_rms_mm: float | None  # validação deixando uma pose de fora
    poses: list[PoseReport] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["poses"] = [asdict(p) for p in self.poses]
        return d


def coverage_warnings(observations: list[Observation]) -> list[str]:
    """Avisos sobre o conjunto de poses: sem inclinações nos dois sentidos dos dois eixos, dx/dy ficam mal
    determinados."""
    warnings = []
    if len(observations) < 6:
        warnings.append(f"Só {len(observations)} poses utilizáveis; faça ao menos 6 (ideal 15–20).")
    tilts = np.array([o.pose.tilt_deg for o in observations]) if observations else np.zeros((0, 2))
    missing = []
    if not (tilts[:, 0] >= MIN_TILT_DEG).any():
        missing.append("lado direito afastado")
    if not (tilts[:, 0] <= -MIN_TILT_DEG).any():
        missing.append("lado esquerdo afastado")
    if not (tilts[:, 1] >= MIN_TILT_DEG).any():
        missing.append("parte de baixo afastada")
    if not (tilts[:, 1] <= -MIN_TILT_DEG).any():
        missing.append("parte de cima afastada")
    if missing:
        warnings.append(f"Faltam poses inclinadas ≥ {MIN_TILT_DEG:.0f}°: " + ", ".join(missing) + ".")
    return warnings


def solve(observations: list[Observation], priors: Priors, intr: geo.Intrinsics,
          flips: tuple[bool, bool] | None = None, leave_one_out: bool = True) -> ExtrinsicResult:
    if not observations:
        raise ValueError("Nenhuma pose com o tabuleiro detectado")
    camera = geo.camera_from_intrinsics(intr, intr.width, intr.height)
    x_prior = priors.mean()
    prior_model = model_from(x_prior, camera, priors.range_offset_mm)

    # Ajuste para cada orientação da grade: máscaras pela régua, ajuste, máscaras pelo ajuste, ajuste final.
    # As orientações são comparadas pelo primeiro ajuste, em que todas usam as mesmas zonas (as da régua);
    # comparar depois favoreceria uma orientação errada que divergiu e ficou com poucas zonas.
    fits = {}
    for vflip, hflip in ([flips] if flips else FLIPS):
        prepared = _prepare(observations, vflip, hflip)
        _update_masks(prepared, prior_model)
        n_first = sum(int(p.mask.sum()) for p in prepared)
        if n_first < 8:
            continue
        first = _fit(prepared, camera, priors, x_prior)
        rank_cost = _robust_cost(first.fun[:n_first])
        _update_masks(prepared, model_from(first.x, camera, priors.range_offset_mm))
        if sum(int(p.mask.sum()) for p in prepared) < 8:
            continue
        final = _fit(prepared, camera, priors, first.x)
        fits[(vflip, hflip)] = (prepared, final, rank_cost)
    if not fits:
        raise ValueError("Nenhuma zona do ToF caiu inteira sobre o tabuleiro; aproxime a folha (0,22–0,35 m)")

    ranked = sorted(fits, key=lambda k: fits[k][2])
    best = ranked[0]
    prepared, fit, best_cost = fits[best]
    confidence = (fits[ranked[1]][2] / best_cost) if len(ranked) > 1 and best_cost > 0 else math.inf

    model = model_from(fit.x, camera, priors.range_offset_mm)
    n_data = sum(int(p.mask.sum()) for p in prepared)
    data = fit.fun[:n_data]
    dof = max(1, n_data - len(PARAM_NAMES))
    scale2 = max(1.0, float(np.sum(data ** 2)) / dof)
    cov = np.linalg.pinv(fit.jac.T @ fit.jac) * scale2
    sigma = np.sqrt(np.clip(np.diag(cov), 0, None))

    reports = []
    before_all, after_all = [], []
    for p in prepared:
        before = _plane_residuals_m(prior_model, p) * 1000.0
        after = _plane_residuals_m(model, p) * 1000.0
        before_all.append(before)
        after_all.append(after)
        rms = lambda r: float(np.sqrt(np.mean(r ** 2))) if r.size else float("nan")  # noqa: E731
        reports.append(PoseReport(p.obs.name, int(p.mask.sum()), rms(before), rms(after), p.obs.pose.distance_m,
                                  p.obs.pose.tilt_deg))
    rms_before = float(np.sqrt(np.mean(np.concatenate(before_all) ** 2)))
    rms_after = float(np.sqrt(np.mean(np.concatenate(after_all) ** 2)))

    loo = None
    if leave_one_out and len(prepared) >= 4:
        errors = []
        for k, held in enumerate(prepared):
            if not held.mask.any():
                continue
            rest = [p for j, p in enumerate(prepared) if j != k]
            sub = _fit(rest, camera, priors, fit.x)
            errors.append(_plane_residuals_m(model_from(sub.x, camera, priors.range_offset_mm), held) * 1000.0)
        if errors:
            loo = float(np.sqrt(np.mean(np.concatenate(errors) ** 2)))

    warnings = coverage_warnings(observations)
    prior_sigma = priors.sigma()
    for name, s_post, s_prior in zip(PARAM_NAMES, sigma, prior_sigma):
        if s_post > OBSERVABILITY_RATIO * s_prior:
            warnings.append(f"{PARAM_LABELS[name]}: os dados quase não informam (±{s_post:.2f} contra ±{s_prior:.2f} "
                            "da prior); o valor fica perto da régua/nominal.")
    if confidence < 2:
        warnings.append(f"Orientação da grade pouco definida (confiança {confidence:.1f}); confirme os flips com o "
                        "teste do dedo.")
    if loo is not None and loo > 1.3 * rms_after:
        warnings.append(f"A validação deixando uma pose de fora ({loo:.1f} mm) piora mais de 30% em relação ao ajuste "
                        f"({rms_after:.1f} mm): há poses ruins ou poucas poses.")
    if not fit.success:
        warnings.append(f"O otimizador não convergiu: {fit.message}")

    return ExtrinsicResult(
        values={n: float(v) for n, v in zip(PARAM_NAMES, fit.x)},
        sigma={n: float(s) for n, s in zip(PARAM_NAMES, sigma)},
        priors=priors.to_dict(),
        vflip=best[0], hflip=best[1],
        flip_costs={f"{int(k[0])},{int(k[1])}": v[2] for k, v in fits.items()},
        flip_confidence=float(confidence),
        zones=n_data, rms_before_mm=rms_before, rms_after_mm=rms_after, loo_rms_mm=loo,
        poses=reports, warnings=warnings,
    )


def format_report(result: ExtrinsicResult) -> str:
    prior_values = {"yaw_deg": result.priors["yaw_deg"], "pitch_deg": result.priors["pitch_deg"],
                    "roll_deg": result.priors["roll_deg"], "dx_mm": result.priors["dx_mm"],
                    "dy_mm": result.priors["dy_mm"], "dz_mm": result.priors["dz_mm"],
                    "tof_fov_deg": result.priors["tof_fov_deg"]}
    lines = ["Parâmetro          régua/nominal   estimado        ±1σ"]
    for name in PARAM_NAMES:
        lines.append(f"  {PARAM_LABELS[name]:<16} {prior_values[name]:>10.2f}   {result.values[name]:>10.2f}"
                     f"   ±{result.sigma[name]:.2f}")
    lines.append(f"Flips: L5CX_VFLIP={int(result.vflip)} L5CX_HFLIP={int(result.hflip)} "
                 f"(confiança {result.flip_confidence:.1f})")
    lines.append(f"{result.zones} zonas em {len(result.poses)} poses; RMS ponto-plano {result.rms_before_mm:.1f} mm "
                 f"(régua) → {result.rms_after_mm:.1f} mm (ajuste)"
                 + (f"; deixando uma pose de fora {result.loo_rms_mm:.1f} mm" if result.loo_rms_mm else ""))
    lines.append("Pose      zonas  dist.   incl. Y/X        RMS antes → depois")
    for p in result.poses:
        lines.append(f"  {p.name:<8} {p.zones:>4}  {p.distance_m:4.2f} m  {p.tilt_deg[0]:+5.1f}°/{p.tilt_deg[1]:+5.1f}°"
                     f"   {p.rms_before_mm:6.1f} → {p.rms_after_mm:5.1f} mm")
    for w in result.warnings:
        lines.append("Aviso: " + w)
    return "\n".join(lines)
