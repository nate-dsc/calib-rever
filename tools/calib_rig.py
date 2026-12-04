"""Pose do rig: a câmera da placa B no referencial da câmera da placa A (T_A←B), pelo tabuleiro ChArUco. Sem Tk.

Convenções (app_v2/CALIB_RIG_SPEC.md §2):
    referencial do rig   o da câmera de A (OpenCV: X direita, Y baixo, Z frente), em metros
    pose                 T_rig←cam: P_rig = R·P_cam + t; a de B é T_A←B
    ângulos              só para leitura: R = Rz(roll)·Rx(pitch)·Ry(yaw) (calib_geometry.rotation_matrix)

O BoardPose do calib_charuco é T_cam←board (P_cam = R·P_board + t). Com o tabuleiro parado e visto pelas duas
câmeras, cada posição dá T_A←B,i = T_A←board,i · inv(T_B←board,i). Procedimento (§4.2 da especificação):
    1. descarte por posição: poucos cantos, reprojeção alta ou tabuleiro que mexeu entre duas capturas seguidas
    2. média robusta (quatérnios para a rotação, média aritmética para a translação), descartando as posições
       fora de 3σ
    3. refino conjunto opcional: mínimos quadrados da reprojeção dos cantos nas duas câmeras, com T_A←B e as
       N poses do tabuleiro em A como incógnitas e os intrínsecos fixos
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

import calib_charuco as ch
import calib_geometry as geo

BOARDS = ("A", "B")
RIG_VERSION = 1
RIG_FRAME = "camera_A"

MIN_CORNERS = 12        # cantos ChArUco mínimos em cada câmera (§4.2.2)
MAX_RMS_PX = 1.0        # reprojeção máxima da pose do tabuleiro em cada câmera (§4.2.2)
MAX_MOTION_MM = 0.5     # acima disso, aviso: o tabuleiro mexeu entre as duas capturas da mesma posição (§4.2.1).
                        # Não descarta: A e B de cada captura são simultâneas, e com o tabuleiro na mão a pose
                        # saiu boa usando essas posições (rig_20261129_232059)
MIN_PAIRS = 8           # posições mínimas (§4.2.1)
OUTLIER_SIGMA = 3.0     # descarte das posições fora de 3σ (§4.2.4)
ROT_FLOOR_DEG = 0.02    # piso do σ no descarte, para não descartar posições num conjunto quase sem ruído
TRANS_FLOOR_MM = 0.2

# Critérios de aceite (§5)
LIMIT_REPROJ_PX = 1.0
LIMIT_ROT_STD_DEG = 0.3
LIMIT_TRANS_STD_MM = 2.0

# Cobertura recomendada (§4.2.1): distância de 0,3 a 1,0 m e inclinação de até ±40°
MIN_DISTANCE_SPAN_M = 0.2
MIN_TILT_DEG = 15.0


# ---------------------------------------------------------------- Poses


def relative_pose(pose_A: ch.BoardPose, pose_B: ch.BoardPose) -> tuple[np.ndarray, np.ndarray]:
    """T_A←B = T_A←board · inv(T_B←board): (R, t) com P_A = R·P_B + t, em metros."""
    R = pose_A.R @ pose_B.R.T
    return R, pose_A.t - R @ pose_B.t


def pattern_corners(spec: ch.BoardSpec) -> np.ndarray:
    """(4, 3) cantos externos do padrão, no referencial do tabuleiro (metros)."""
    w, h = (v / 1000.0 for v in spec.size_mm)
    return np.array([[0, 0, 0], [w, 0, 0], [w, h, 0], [0, h, 0]], dtype=np.float64)


def board_motion_mm(pose1: ch.BoardPose, pose2: ch.BoardPose, spec: ch.BoardSpec) -> float:
    """Maior deslocamento dos cantos do padrão entre duas estimativas na mesma câmera, em mm."""
    corners = pattern_corners(spec)
    p1 = corners @ pose1.R.T + pose1.t
    p2 = corners @ pose2.R.T + pose2.t
    return float(np.max(np.linalg.norm(p1 - p2, axis=1)) * 1000.0)


def euler_deg(R: np.ndarray) -> dict:
    yaw, pitch, roll = geo.euler_from_rotation(R)
    return {"yaw": math.degrees(yaw), "pitch": math.degrees(pitch), "roll": math.degrees(roll)}


def rotation_angle_deg(R: np.ndarray) -> float:
    return float(np.degrees(Rotation.from_matrix(R).magnitude()))


def orthonormalize(R: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(np.asarray(R, dtype=np.float64))
    out = u @ vt
    if np.linalg.det(out) < 0:
        u[:, -1] = -u[:, -1]
        out = u @ vt
    return out


# ---------------------------------------------------------------- Posições do tabuleiro


@dataclass
class RigPair:
    """Uma posição do tabuleiro vista pelas duas câmeras; `repeats` é a segunda captura da mesma posição."""

    name: str
    detections: dict[str, ch.Detection | None]
    repeats: dict[str, ch.Detection | None] = field(default_factory=dict)
    poses: dict[str, ch.BoardPose | None] = field(default_factory=dict, repr=False)
    repeat_poses: dict[str, ch.BoardPose | None] = field(default_factory=dict, repr=False)
    excluded: bool = False  # removida pelo usuário, sem apagar

    def update_poses(self, intrinsics: dict[str, geo.Intrinsics], spec: ch.BoardSpec) -> None:
        def pose(det, intr):
            return ch.board_pose(det, intr, spec) if det is not None and intr is not None else None

        self.poses = {b: pose(self.detections.get(b), intrinsics.get(b)) for b in BOARDS}
        self.repeat_poses = {b: pose(self.repeats.get(b), intrinsics.get(b)) for b in BOARDS}

    def corners(self, board: str) -> int:
        det = self.detections.get(board)
        return det.count if det is not None else 0

    def motion_mm(self, spec: ch.BoardSpec) -> dict[str, float | None]:
        out = {}
        for b in BOARDS:
            p1, p2 = self.poses.get(b), self.repeat_poses.get(b)
            out[b] = board_motion_mm(p1, p2, spec) if p1 is not None and p2 is not None else None
        return out

    def relative(self) -> tuple[np.ndarray, np.ndarray] | None:
        if self.poses.get("A") is None or self.poses.get("B") is None:
            return None
        return relative_pose(self.poses["A"], self.poses["B"])


def pair_rejections(pair: RigPair, spec: ch.BoardSpec, min_corners: int = MIN_CORNERS,
                    max_rms_px: float = MAX_RMS_PX) -> list[str]:
    """Motivos para não usar a posição (lista vazia = posição válida). O movimento entre as capturas não descarta:
    ver pair_warnings."""
    reasons = []
    if pair.excluded:
        reasons.append("removida")
    for b in BOARDS:
        det, pose = pair.detections.get(b), pair.poses.get(b)
        if det is None:
            reasons.append(f"{b}: tabuleiro não detectado")
            continue
        if det.count < min_corners:
            reasons.append(f"{b}: {det.count} cantos (mínimo {min_corners})")
        if pose is None:
            reasons.append(f"{b}: pose não calculada")
        elif pose.rms_px > max_rms_px:
            reasons.append(f"{b}: reprojeção {pose.rms_px:.2f} px (máximo {max_rms_px:g})")
    return reasons


def pair_warnings(pair: RigPair, spec: ch.BoardSpec, max_motion_mm: float = MAX_MOTION_MM) -> list[str]:
    """Avisos que não descartam a posição: o tabuleiro mexeu entre a captura e a repetição."""
    return [f"{b}: tabuleiro mexeu {motion:.2f} mm entre as capturas (referência {max_motion_mm:g})"
            for b, motion in pair.motion_mm(spec).items() if motion is not None and motion > max_motion_mm]


def describe_pair(reasons: list[str], warnings: list[str], ok_text: str = "válido") -> str:
    """Estado de uma posição para a interface: descarte, ou válida com os avisos."""
    if reasons:
        return "descartado: " + "; ".join(reasons)
    return ok_text + ("; aviso: " + "; ".join(warnings) if warnings else "")


# ---------------------------------------------------------------- Média robusta


@dataclass
class PoseAverage:
    R: np.ndarray
    t: np.ndarray
    used: list[int]            # índices nas listas de entrada
    rejected: list[int]        # descartados como fora de 3σ
    rot_dev_deg: np.ndarray    # desvio de cada posição até a média
    trans_dev_mm: np.ndarray
    rot_std_deg: float         # desvio-padrão entre as posições usadas
    trans_std_mm: float


def _robust_sigma(dev: np.ndarray) -> float:
    """σ estimado pela mediana do tamanho do desvio, como num erro 1D (σ = 1,4826 · mediana).

    O erro das posições não é isotrópico: na translação domina a profundidade, quase 1D. Supor 1D dá o limite
    mais folgado, que só descarta erros grosseiros (tabuleiro mexido, detecção errada), não a cauda do ruído.
    """
    return 1.4826 * float(np.median(dev)) if len(dev) else 0.0


def _std(dev: np.ndarray) -> float:
    n = len(dev)
    return float(np.sqrt(np.sum(dev ** 2) / (n - 1))) if n > 1 else 0.0


def average_poses(Rs, ts, sigma: float = OUTLIER_SIGMA, max_iter: int = 10) -> PoseAverage:
    """Média de quatérnios (autovetor de Σ q qᵀ) e média das translações, descartando as posições fora de
    `sigma` vezes o desvio. O desvio é estimado pela mediana, para um outlier grande não mascarar a si mesmo."""
    Rs = np.asarray(Rs, dtype=np.float64).reshape(-1, 3, 3)
    ts = np.asarray(ts, dtype=np.float64).reshape(-1, 3)
    n = len(Rs)
    if n == 0:
        raise ValueError("Nenhuma posição válida para a média")
    rotations = Rotation.from_matrix(Rs)
    used = np.ones(n, bool)
    for _ in range(max_iter):
        mean_rot = rotations[used].mean()
        mean_t = ts[used].mean(axis=0)
        rot_dev = np.degrees((mean_rot.inv() * rotations).magnitude())
        trans_dev = np.linalg.norm(ts - mean_t, axis=1) * 1000.0
        if used.sum() < 4:  # com tão poucas posições o descarte não tem base
            break
        rot_limit = sigma * max(_robust_sigma(rot_dev[used]), ROT_FLOOR_DEG)
        trans_limit = sigma * max(_robust_sigma(trans_dev[used]), TRANS_FLOOR_MM)
        new_used = (rot_dev <= rot_limit) & (trans_dev <= trans_limit)
        if new_used.sum() < 2 or np.array_equal(new_used, used):
            break
        used = new_used
    mean_rot = rotations[used].mean()
    mean_t = ts[used].mean(axis=0)
    rot_dev = np.degrees((mean_rot.inv() * rotations).magnitude())
    trans_dev = np.linalg.norm(ts - mean_t, axis=1) * 1000.0
    return PoseAverage(mean_rot.as_matrix(), mean_t, [int(i) for i in np.flatnonzero(used)],
                       [int(i) for i in np.flatnonzero(~used)], rot_dev, trans_dev,
                       _std(rot_dev[used]), _std(trans_dev[used]))


# ---------------------------------------------------------------- Refino conjunto


@dataclass
class JointRefinement:
    R: np.ndarray
    t: np.ndarray
    board_poses_A: list[tuple[np.ndarray, np.ndarray]]  # T_A←board de cada posição (R, t)
    rms_px: dict[str, float]                            # reprojeção por câmera depois do refino
    sigma_rot_deg: float                                # incerteza aproximada (covariância de Gauss-Newton)
    sigma_trans_mm: float
    success: bool
    message: str


def _project(obj: np.ndarray, R: np.ndarray, t: np.ndarray, intr: geo.Intrinsics) -> np.ndarray:
    rvec, _ = cv2.Rodrigues(R)
    pts, _ = cv2.projectPoints(obj, rvec, t.reshape(3, 1), intr.camera_matrix, intr.dist_coeffs)
    return pts.reshape(-1, 2)


def refine_joint(pairs: list[RigPair], intrinsics: dict[str, geo.Intrinsics], R0: np.ndarray, t0: np.ndarray,
                 f_scale_px: float = 1.0) -> JointRefinement:
    """Minimiza a reprojeção dos cantos nas duas câmeras. Incógnitas: T_A←B (rotvec + t) e T_A←board,i."""
    pairs = [p for p in pairs if p.poses.get("A") is not None and p.detections.get("A") is not None
             and p.detections.get("B") is not None]
    if not pairs:
        raise ValueError("Nenhuma posição para o refino")
    intr_A, intr_B = intrinsics["A"], intrinsics["B"]
    x0 = [Rotation.from_matrix(R0).as_rotvec(), np.asarray(t0, float)]
    for p in pairs:
        x0 += [Rotation.from_matrix(p.poses["A"].R).as_rotvec(), np.asarray(p.poses["A"].t, float)]
    x0 = np.concatenate(x0)

    sizes = [2 * (p.detections["A"].count + p.detections["B"].count) for p in pairs]
    offsets = np.concatenate([[0], np.cumsum(sizes)])

    def unpack(x):
        R_ab = Rotation.from_rotvec(x[0:3]).as_matrix()
        t_ab = x[3:6]
        boards = [(Rotation.from_rotvec(x[6 + 6 * i:9 + 6 * i]).as_matrix(), x[9 + 6 * i:12 + 6 * i])
                  for i in range(len(pairs))]
        return R_ab, t_ab, boards

    def residuals(x, split=False):
        R_ab, t_ab, boards = unpack(x)
        out_A, out_B = [], []
        for p, (R_i, t_i) in zip(pairs, boards):
            dA, dB = p.detections["A"], p.detections["B"]
            out_A.append((_project(dA.object_points, R_i, t_i, intr_A) - dA.corners).ravel())
            # T_B←board = inv(T_A←B) · T_A←board
            R_b = R_ab.T @ R_i
            t_b = R_ab.T @ (t_i - t_ab)
            out_B.append((_project(dB.object_points, R_b, t_b, intr_B) - dB.corners).ravel())
        if split:
            return np.concatenate(out_A), np.concatenate(out_B)
        return np.concatenate([np.concatenate([a, b]) for a, b in zip(out_A, out_B)])

    sparsity = lil_matrix((int(offsets[-1]), len(x0)), dtype=int)
    for i in range(len(pairs)):
        rows = slice(int(offsets[i]), int(offsets[i + 1]))
        sparsity[rows, 0:6] = 1
        sparsity[rows, 6 + 6 * i:12 + 6 * i] = 1

    result = least_squares(residuals, x0, jac_sparsity=sparsity, method="trf", loss="soft_l1",
                           f_scale=f_scale_px, x_scale="jac", max_nfev=200)
    R_ab, t_ab, boards = unpack(result.x)
    res_A, res_B = residuals(result.x, split=True)

    def rms(r):
        return float(np.sqrt(np.mean(np.sum(r.reshape(-1, 2) ** 2, axis=1)))) if len(r) else float("nan")

    sigma_rot = sigma_trans = float("nan")
    J = result.jac.toarray() if hasattr(result.jac, "toarray") else np.asarray(result.jac)
    dof = len(result.fun) - len(result.x)
    if dof > 0:
        s2 = float(np.sum(residuals(result.x) ** 2) / dof)
        try:
            cov = np.linalg.pinv(J.T @ J) * s2
            sigma_rot = float(np.degrees(np.sqrt(np.trace(cov[0:3, 0:3]))))
            sigma_trans = float(np.sqrt(np.trace(cov[3:6, 3:6])) * 1000.0)
        except np.linalg.LinAlgError:
            pass
    return JointRefinement(R_ab, t_ab, boards, {"A": rms(res_A), "B": rms(res_B)}, sigma_rot, sigma_trans,
                           bool(result.success), str(result.message))


# ---------------------------------------------------------------- Resultado


@dataclass
class PairReport:
    name: str
    used: bool
    reasons: list[str]          # descarte por posição (§4.2.2) ou "fora de 3σ"
    corners: dict[str, int]
    rms_px: dict[str, float | None]
    motion_mm: dict[str, float | None]
    distance_m: float | None    # do tabuleiro em A
    tilt_deg: tuple[float, float] | None
    euler_deg: dict | None      # T_A←B desta posição
    t_mm: list[float] | None
    rot_dev_deg: float | None   # até a média
    trans_dev_mm: float | None
    warnings: list[str] = field(default_factory=list)  # não descartam (pair_warnings)

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


@dataclass
class RigResult:
    R: np.ndarray                    # T_A←B final (refinado, se houve refino)
    t: np.ndarray                    # metros
    R_mean: np.ndarray               # média das posições, antes do refino
    t_mean: np.ndarray
    refined: bool
    pairs: list[PairReport]
    n_poses: int
    n_rejected: int
    rot_std_deg: float
    trans_std_mm: float
    reproj_rms_px: dict[str, float]
    sigma_rot_deg: float = float("nan")
    sigma_trans_mm: float = float("nan")
    refine_delta: tuple[float, float] | None = None  # (graus, mm) entre a média e o refino
    warnings: list[str] = field(default_factory=list)

    @property
    def euler_deg(self) -> dict:
        return euler_deg(self.R)

    @property
    def t_mm(self) -> np.ndarray:
        return self.t * 1000.0

    def quality_dict(self) -> dict:
        """Campo `quality` do rig.json (§3.2). plane_gap_mm é medido depois, no app de captura (§4.3)."""
        return {"n_poses": self.n_poses, "n_rejected": self.n_rejected,
                "rot_std_deg": _finite(self.rot_std_deg), "trans_std_mm": _finite(self.trans_std_mm),
                "reproj_rms_px": {b: _finite(v) for b, v in self.reproj_rms_px.items()}, "plane_gap_mm": None}

    def to_dict(self) -> dict:
        return {"R": self.R.tolist(), "t_m": self.t.tolist(), "euler_deg": self.euler_deg,
                "R_mean": self.R_mean.tolist(), "t_mean_m": self.t_mean.tolist(), "refined": self.refined,
                "sigma_rot_deg": _finite(self.sigma_rot_deg), "sigma_trans_mm": _finite(self.sigma_trans_mm),
                "refine_delta": list(self.refine_delta) if self.refine_delta else None,
                "quality": self.quality_dict(), "warnings": self.warnings,
                "pairs": [p.to_dict() for p in self.pairs]}


def _finite(v):
    return float(v) if v is not None and math.isfinite(v) else None


def coverage_warnings(pairs: list[RigPair]) -> list[str]:
    warnings = []
    if len(pairs) < MIN_PAIRS:
        warnings.append(f"Só {len(pairs)} posições válidas; a especificação pede ao menos {MIN_PAIRS}")
    poses = [p.poses["A"] for p in pairs if p.poses.get("A") is not None]
    if poses:
        distances = [p.distance_m for p in poses]
        if max(distances) - min(distances) < MIN_DISTANCE_SPAN_M:
            warnings.append(f"Distâncias de {min(distances):.2f} a {max(distances):.2f} m: varie mais "
                            f"(a faixa de trabalho é 0,3 a 1,0 m)")
        tilt = max(max(abs(a), abs(b)) for a, b in (p.tilt_deg for p in poses))
        if tilt < MIN_TILT_DEG:
            warnings.append(f"Inclinação máxima de {tilt:.0f}°: incline o tabuleiro (até ±40°)")
    return warnings


def solve_rig(pairs: list[RigPair], intrinsics: dict[str, geo.Intrinsics], spec: ch.BoardSpec,
              refine: bool = True) -> RigResult:
    """Pose de B no referencial de A. As poses de `pairs` precisam estar calculadas (RigPair.update_poses)."""
    reasons = [pair_rejections(p, spec) for p in pairs]
    valid = [i for i, r in enumerate(reasons) if not r]
    if len(valid) < 2:
        raise ValueError(f"São precisas ao menos 2 posições válidas (há {len(valid)})")
    rel = [pairs[i].relative() for i in valid]
    avg = average_poses([r[0] for r in rel], [r[1] for r in rel])
    used = [valid[k] for k in avg.used]
    for k in avg.rejected:
        reasons[valid[k]] = [f"fora de {OUTLIER_SIGMA:g}σ: {avg.rot_dev_deg[k]:.2f}°, {avg.trans_dev_mm[k]:.1f} mm"]

    R, t = avg.R, avg.t
    refined = False
    sigma_rot = sigma_trans = float("nan")
    delta = None
    reproj = {b: float(np.sqrt(np.mean([pairs[i].poses[b].rms_px ** 2 for i in used]))) for b in BOARDS}
    warnings = coverage_warnings([pairs[i] for i in used])
    pair_warns = [pair_warnings(p, spec) for p in pairs]
    moved = [i for i in used if pair_warns[i]]
    if moved:
        worst = max(m for i in moved for m in pairs[i].motion_mm(spec).values() if m is not None)
        warnings.append(f"Em {len(moved)} das {len(used)} posições usadas o tabuleiro mexeu entre a captura e a "
                        f"repetição (até {worst:.1f} mm; referência {MAX_MOTION_MM:g} mm). Elas entram no cálculo, "
                        f"porque A e B de cada captura são simultâneas; confira o desvio entre posições")
    if refine:
        joint = refine_joint([pairs[i] for i in used], intrinsics, avg.R, avg.t)
        if joint.success:
            R, t, refined = orthonormalize(joint.R), joint.t, True
            reproj = joint.rms_px
            sigma_rot, sigma_trans = joint.sigma_rot_deg, joint.sigma_trans_mm
            delta = (rotation_angle_deg(avg.R.T @ R), float(np.linalg.norm(t - avg.t) * 1000.0))
        else:
            warnings.append(f"Refino conjunto não convergiu ({joint.message}); usando a média")

    reports = []
    k_of = {i: k for k, i in enumerate(valid)}
    for i, p in enumerate(pairs):
        r = p.relative()
        pose_A = p.poses.get("A")
        k = k_of.get(i)
        reports.append(PairReport(
            p.name, i in used, reasons[i], {b: p.corners(b) for b in BOARDS},
            {b: (p.poses[b].rms_px if p.poses.get(b) is not None else None) for b in BOARDS},
            p.motion_mm(spec),
            pose_A.distance_m if pose_A is not None else None,
            pose_A.tilt_deg if pose_A is not None else None,
            euler_deg(r[0]) if r is not None else None,
            (r[1] * 1000.0).tolist() if r is not None else None,
            float(avg.rot_dev_deg[k]) if k is not None else None,
            float(avg.trans_dev_mm[k]) if k is not None else None,
            pair_warns[i]))
    return RigResult(R, t, avg.R, avg.t, refined, reports, len(used), len(pairs) - len(used),
                     avg.rot_std_deg, avg.trans_std_mm, reproj, sigma_rot, sigma_trans, delta, warnings)


def acceptance(result: RigResult) -> list[str]:
    """Critérios de aceite da especificação (§5) que não passam. A distância entre os planos e a correção do ICP
    são medidas depois, no app de captura (§4.3)."""
    out = []
    for b, rms in result.reproj_rms_px.items():
        if not (rms < LIMIT_REPROJ_PX):
            out.append(f"Reprojeção em {b}: {rms:.2f} px (limite {LIMIT_REPROJ_PX:g} px)")
    if not (result.rot_std_deg < LIMIT_ROT_STD_DEG):
        out.append(f"Desvio da rotação entre posições: {result.rot_std_deg:.2f}° (limite {LIMIT_ROT_STD_DEG:g}°)")
    if not (result.trans_std_mm < LIMIT_TRANS_STD_MM):
        out.append(f"Desvio da translação entre posições: {result.trans_std_mm:.2f} mm "
                   f"(limite {LIMIT_TRANS_STD_MM:g} mm)")
    return out


def predicted_corners_B(pair: RigPair, R: np.ndarray, t: np.ndarray, intr_B: geo.Intrinsics) -> np.ndarray | None:
    """Cantos detectados em B previstos pela pose do tabuleiro em A e por T_A←B (conferência visual)."""
    pose_A, det_B = pair.poses.get("A"), pair.detections.get("B")
    if pose_A is None or det_B is None:
        return None
    return _project(det_B.object_points, R.T @ pose_A.R, R.T @ (pose_A.t - t), intr_B)


def format_report(result: RigResult) -> str:
    e = result.euler_deg
    t = result.t_mm
    lines = [
        f"T_A←B: yaw {e['yaw']:+.3f}°, pitch {e['pitch']:+.3f}°, roll {e['roll']:+.3f}°; "
        f"t = ({t[0]:+.2f}, {t[1]:+.2f}, {t[2]:+.2f}) mm",
        f"Posições: {result.n_poses} usadas, {result.n_rejected} descartadas",
        f"Desvio entre posições: {result.rot_std_deg:.3f}°, {result.trans_std_mm:.2f} mm",
        "Reprojeção: " + ", ".join(f"{b} {v:.2f} px" for b, v in result.reproj_rms_px.items()),
    ]
    if result.refined:
        lines.append(f"Refino conjunto: σ {result.sigma_rot_deg:.3f}°, {result.sigma_trans_mm:.2f} mm; "
                     f"mudou {result.refine_delta[0]:.3f}°, {result.refine_delta[1]:.2f} mm em relação à média")
    lines += [f"Aviso: {w}" for w in result.warnings]
    lines += [f"Fora do aceite: {v}" for v in acceptance(result)]
    return "\n".join(lines)


# ---------------------------------------------------------------- rig.json (§3.2)


def board_entry(calib_id: int, intrinsics: geo.Intrinsics | None, crop: dict, flips: dict) -> dict:
    """Entrada `boards.<placa>` do rig.json.

    crop: {ref_width, ref_height, ref_x, ref_y, ref_size}; flips: {camera_vflip, camera_hflip, l5cx_vflip,
    l5cx_hflip}.
    """
    intr = None
    if intrinsics is not None:
        intr = {"width": intrinsics.width, "height": intrinsics.height, "fx": intrinsics.fx, "fy": intrinsics.fy,
                "cx": intrinsics.cx, "cy": intrinsics.cy, "dist": [float(v) for v in intrinsics.dist],
                "rms_px": _finite(intrinsics.rms_px)}
        if intrinsics.source:
            intr["source"] = intrinsics.source
    return {"calib_id": int(calib_id), "intrinsics": intr,
            "crop": {k: int(crop[k]) for k in ("ref_width", "ref_height", "ref_x", "ref_y", "ref_size")},
            "flips": {k: int(flips[k]) for k in ("camera_vflip", "camera_hflip", "l5cx_vflip", "l5cx_hflip")}}


def pose_dict(R: np.ndarray, t: np.ndarray) -> dict:
    return {"R": orthonormalize(R).tolist(), "t_m": [float(v) for v in t], "euler_deg": euler_deg(R)}


def rig_dict(R: np.ndarray, t: np.ndarray, quality: dict, boards: dict[str, dict], created: str | None = None,
             source: str = "charuco") -> dict:
    return {"version": RIG_VERSION, "frame": RIG_FRAME,
            "created": created or datetime.now().isoformat(timespec="seconds"), "source": source,
            "boards": boards, "T_A_from_B": pose_dict(R, t), "quality": quality}


def save_rig(path: Path | str, data: dict) -> None:
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def load_rig(path: Path | str) -> tuple[np.ndarray, np.ndarray, dict]:
    """(R, t, dados) de um rig.json; aceita euler_deg + t_m sem R, como o app de captura."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("version") != RIG_VERSION or data.get("frame") != RIG_FRAME:
        raise ValueError(f"rig.json com versão {data.get('version')!r} e referencial {data.get('frame')!r}; "
                         f"esperado {RIG_VERSION} e {RIG_FRAME!r}")
    pose = data["T_A_from_B"]
    if "R" in pose:
        R = orthonormalize(np.asarray(pose["R"], float).reshape(3, 3))
    else:
        e = pose["euler_deg"]
        R = geo.rotation_matrix(*(math.radians(e[k]) for k in ("yaw", "pitch", "roll")))
    return R, np.asarray(pose["t_m"], float).reshape(3), data


# ---------------------------------------------------------------- Sessão do rig (results/rig_<data>/)


@dataclass
class RigRecord:
    """Uma posição do tabuleiro: o JPEG de cada placa e, se houve, o da segunda captura."""

    name: str
    jpegs: dict[str, bytes]
    repeat_jpegs: dict[str, bytes] = field(default_factory=dict)
    excluded: bool = False
    images: dict = field(default_factory=dict, repr=False)  # cache RGB: (placa, repetição) -> array

    def rgb(self, board: str, repeat: bool = False) -> np.ndarray | None:
        key = (board, repeat)
        if key not in self.images:
            data = (self.repeat_jpegs if repeat else self.jpegs).get(board)
            if data is None:
                return None
            import io

            from PIL import Image

            with Image.open(io.BytesIO(data)) as im:
                self.images[key] = np.asarray(im.convert("RGB"))
        return self.images[key]

    def detect(self, spec: ch.BoardSpec) -> RigPair:
        """RigPair com as detecções (as poses dependem dos intrínsecos: RigPair.update_poses)."""
        dets = {b: _detect(self.rgb(b), spec) for b in BOARDS}
        repeats = {b: _detect(self.rgb(b, True), spec) for b in BOARDS if b in self.repeat_jpegs}
        return RigPair(self.name, dets, repeats, excluded=self.excluded)


def _detect(image, spec):
    return ch.detect(image, spec) if image is not None else None


@dataclass
class RigSession:
    folder: Path
    spec: ch.BoardSpec = field(default_factory=ch.BoardSpec)
    records: list[RigRecord] = field(default_factory=list)
    intrinsics: dict = field(default_factory=dict)  # placa -> Intrinsics.to_dict() usado no cálculo
    result: dict | None = None                      # RigResult.to_dict() do último cálculo

    @classmethod
    def new(cls, root: Path, spec: ch.BoardSpec) -> "RigSession":
        return cls(Path(root) / f"rig_{datetime.now():%Y%m%d_%H%M%S}", spec)

    def next_name(self) -> str:
        used = {r.name for r in self.records}
        k = len(self.records)
        while f"pair_{k:02d}" in used:
            k += 1
        return f"pair_{k:02d}"

    def _files(self, name: str) -> list[Path]:
        return [self.folder / f"{name}_{b}{suffix}.jpg" for b in BOARDS for suffix in ("", "_r")]

    def save_record(self, record: RigRecord) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        for b, data in record.jpegs.items():
            (self.folder / f"{record.name}_{b}.jpg").write_bytes(data)
        for b, data in record.repeat_jpegs.items():
            (self.folder / f"{record.name}_{b}_r.jpg").write_bytes(data)
        self.save_index()

    def remove_record(self, name: str) -> None:
        self.records = [r for r in self.records if r.name != name]
        for path in self._files(name):
            if path.exists():
                path.rename(path.with_name(path.stem + "_removida.jpg"))
        self.save_index()

    def save_index(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        index = {"board": self.spec.to_dict(),
                 "pairs": [{"name": r.name, "excluded": r.excluded, "repeat": sorted(r.repeat_jpegs)}
                           for r in self.records],
                 "intrinsics": self.intrinsics, "result": self.result,
                 "saved": datetime.now().isoformat(timespec="seconds")}
        (self.folder / "session.json").write_text(json.dumps(index, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path) -> "RigSession":
        folder = Path(folder)
        index = json.loads((folder / "session.json").read_text(encoding="utf-8"))
        session = cls(folder, ch.BoardSpec.from_dict(index.get("board", {})), [], index.get("intrinsics") or {},
                      index.get("result"))
        for item in index.get("pairs", []):
            name = item["name"]
            jpegs = {b: (folder / f"{name}_{b}.jpg").read_bytes() for b in BOARDS
                     if (folder / f"{name}_{b}.jpg").exists()}
            repeats = {b: (folder / f"{name}_{b}_r.jpg").read_bytes() for b in item.get("repeat", [])
                       if (folder / f"{name}_{b}_r.jpg").exists()}
            session.records.append(RigRecord(name, jpegs, repeats, bool(item.get("excluded", False))))
        return session
