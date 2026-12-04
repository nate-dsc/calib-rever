"""Cenas sintéticas para testar a calibração sem a placa: tabuleiro ChArUco visto pela câmera e leituras do ToF.

    render_view       imagem do tabuleiro para intrínsecos e pose conhecidos (com distorção do OpenCV)
    simulate_tof      leituras planares do ToF sobre o plano do tabuleiro, com fundo distante fora dele
    board_pose_at     pose do tabuleiro a partir de inclinações e do ponto central
"""

from __future__ import annotations

import math

import cv2
import numpy as np

import calib_charuco as ch
import calib_geometry as geo

BOARD_PX_PER_MM = 4.0  # perto da resolução da câmera a 0,3 m, para não serrilhar


def board_texture(spec: ch.BoardSpec, px_per_mm: float = BOARD_PX_PER_MM) -> np.ndarray:
    """Imagem do padrão com a borda de papel (plane_extra_mm) em volta, em tons de cinza."""
    w_mm, h_mm = spec.size_mm
    w, h = round(w_mm * px_per_mm), round(h_mm * px_per_mm)
    pattern = spec.board().generateImage((w, h), marginSize=0, borderBits=1)
    e = round(spec.plane_extra_mm * px_per_mm)
    return cv2.copyMakeBorder(pattern, e, e, e, e, cv2.BORDER_CONSTANT, value=255)


def board_pose_at(spec: ch.BoardSpec, tilt_y_deg: float, tilt_x_deg: float, center_cam_m) -> ch.BoardPose:
    """Tabuleiro com o centro do padrão em center_cam_m, inclinado em torno de Y e de X (graus)."""
    ry = geo.rotation_matrix(math.radians(tilt_y_deg), 0, 0)
    rx = geo.rotation_matrix(0, math.radians(tilt_x_deg), 0)
    R = ry @ rx
    w_mm, h_mm = spec.size_mm
    t = np.asarray(center_cam_m, float) - R @ np.array([w_mm / 2000, h_mm / 2000, 0.0])
    normal = R[:, 2].copy()
    if np.dot(normal, t) > 0:
        normal = -normal
    return ch.BoardPose(R, t, normal, -float(np.dot(normal, t)), 0.0, spec.plane_rect_m())


def undistort(pixels: np.ndarray, intr: geo.Intrinsics, iterations: int = 30) -> np.ndarray:
    """Coordenadas normalizadas (N, 2) de pixels (N, 2) do OpenCV, invertendo a distorção por ponto fixo."""
    xd = (pixels[:, 0] - intr.cx) / intr.fx
    yd = (pixels[:, 1] - intr.cy) / intr.fy
    k1, k2, p1, p2, k3 = intr.dist
    x, y = xd.copy(), yd.copy()
    for _ in range(iterations):
        r2 = x * x + y * y
        radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
        dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        x = (xd - dx) / radial
        y = (yd - dy) / radial
    return np.stack([x, y], axis=-1)


def render_view(spec: ch.BoardSpec, intr: geo.Intrinsics, pose: ch.BoardPose, background: int = 90,
                texture: np.ndarray | None = None) -> np.ndarray:
    """Imagem RGB (intr.height, intr.width) do tabuleiro na pose dada, convenção de pixels do OpenCV."""
    texture = board_texture(spec) if texture is None else texture
    w, h = intr.width, intr.height
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    norm = undistort(np.stack([uu.ravel(), vv.ravel()], axis=-1), intr)
    rays = np.concatenate([norm, np.ones((norm.shape[0], 1))], axis=1)
    points = ch.ray_plane_general(np.zeros(3), rays, pose.normal, pose.d)
    board = pose.to_board(points)  # metros
    e = spec.plane_extra_mm
    map_x = ((board[:, 0] * 1000 + e) * BOARD_PX_PER_MM - 0.5).reshape(h, w).astype(np.float32)
    map_y = ((board[:, 1] * 1000 + e) * BOARD_PX_PER_MM - 0.5).reshape(h, w).astype(np.float32)
    map_x[~np.isfinite(map_x)] = -1
    map_y[~np.isfinite(map_y)] = -1
    gray = cv2.remap(texture, map_x, map_y, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=background)
    return np.dstack([gray] * 3)


def simulate_tof(model: geo.Model, pose: ch.BoardPose, vflip: bool = False, hflip: bool = False,
                 noise_mm: float = 2.5, background_mm: float = 2000.0, rng=None):
    """Leituras cruas (ordem do ULD) para o ToF do modelo, com o tabuleiro na pose dada.

    Zonas com a pegada inteira no plano útil leem a distância planar do centro; as outras leem o fundo.
    Devolve (distance_mm, target_status, std_mm, n_valid), como uma captura com 16 leituras.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    on_board = ch.usable_zones(model, pose, margin_m=0.0)
    yy, xx = np.meshgrid(model.centers, model.centers, indexing="ij")
    dirs = np.stack([xx, yy, np.ones_like(xx)], axis=-1) @ model.R.T
    points = ch.ray_plane_general(model.t, dirs, pose.normal, pose.d)
    planar = ((points - model.t) @ model.R)[..., 2] - model.range_offset_m  # leitura = Z no referencial do ToF
    oriented = np.where(on_board, planar * 1000.0, background_mm) + rng.normal(0, noise_mm, (8, 8))
    raw = geo.apply_flips(np.round(oriented).astype(np.int16), vflip, hflip)
    status = np.full((8, 8), 5, np.uint8)
    std = np.full((8, 8), noise_mm * 4 / 1.25)  # desvio de uma leitura que dá noise_mm na mediana de 16
    return raw, status, std, np.full((8, 8), 16, np.uint8)
