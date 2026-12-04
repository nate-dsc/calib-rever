"""Geometria da calibração extrínseca câmera ↔ VL53L5CX. Funções puras com numpy, sem E/S.

Internamente tudo é em metros e radianos; CalibParams guarda as entradas nas unidades da interface
(mm e graus) e build_model converte.

Referenciais
    Câmera (origem): o do OpenCV. X para a direita, Y para baixo, Z para a frente (eixo óptico).
    ToF: mesmos eixos, com origem no centro óptico do sensor. As entradas do usuário são a posição do
    ToF em relação à câmera, vista de trás (olhando na mesma direção que eles):
        dx > 0  sensor à direita       dy > 0  sensor acima       dz > 0  sensor à frente
    e a translação no referencial da câmera é t = (dx, -dy, dz).
    Rotação do ToF para a câmera: R = Rz(roll) · Rx(pitch) · Ry(yaw), ou seja, aplicada a um vetor do ToF,
    primeiro o yaw (em torno de Y), depois o pitch (em torno de X) e por último o roll (em torno de Z).
    P_cam = R · P_tof + t.

Câmera (imagem de referência W x H, campo de visão completo do modo 4:3)
    Coordenadas contínuas com o pixel i ocupando [i, i+1).
    Modelo nominal: f = (W/2) / tan(HFoV/2), pixels quadrados, centro óptico em (W/2, H/2) e distorção
    radial opcional k1.
    Modelo calibrado (Intrinsics, do ChArUco): fx, fy, cx, cy e a distorção do OpenCV (k1, k2, p1, p2, k3).
    O OpenCV põe o centro do pixel i em i; aqui ele fica em i + 0,5, então cx e cy ganham 0,5 na conversão.

ToF
    8x8 zonas uniformes em tangente dentro do FoV. Com T = tan(FoV/2), a borda i (0..8) fica em
    (i/8)·2T − T. A distância é planar: a leitura d na direção (x_n, y_n) é P_tof = (x_n·d, y_n·d, d).
    A grade usada na geometria é a já orientada (depois dos flips): linha 0 em cima, coluna 0 à esquerda.
    range_offset_mm é somado a toda leitura. Em planos frontais ele é indistinguível de dz, por isso fica
    em 0 por padrão.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np

REF_W = 1600
REF_H = 1200
SENSOR_W = 2560
SENSOR_H = 1920
CROP_SIZE = 1024
TOF_GRID = 8
TOF_VALID_STATUS = (5, 9)
PARALLAX_DISTANCES_MM = (300.0, 500.0, 800.0, 1200.0)

# Menor lado na referência cuja janela no sensor ainda tem CROP_SIZE pixels (o sensor só reduz)
MIN_REF_SIDE = math.ceil(CROP_SIZE * REF_W / SENSOR_W)

# Valores medidos à mão no app_v1 (comparação quando não há board_config.h do app_v2)
APP_V1_CURRENT = {"CROP_REF_X": 279, "CROP_REF_Y": 38, "CROP_REF_SIZE": 1029}


# ---------------------------------------------------------------- Entradas


@dataclass
class CalibParams:
    """Entradas da calibração, nas unidades da interface (mm e graus)."""

    dx_mm: float = 0.0           # + = sensor à direita da câmera (vista de trás)
    dy_mm: float = 0.0           # + = sensor acima
    dz_mm: float = 0.0           # + = sensor à frente (mais perto do sujeito)
    distance_mm: float = 300.0   # D: plano do sujeito, ao longo do eixo óptico da câmera
    hfov_deg: float = 69.0       # campo de visão horizontal da câmera na imagem de referência
    tof_fov_deg: float = 45.0    # campo de visão do ToF (horizontal = vertical)
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    k1: float = 0.0
    vflip: bool = False          # L5CX_VFLIP
    hflip: bool = False          # L5CX_HFLIP
    ref_w: int = REF_W
    ref_h: int = REF_H
    range_offset_mm: float = 0.0
    intrinsics: dict | None = None  # Intrinsics.to_dict(); quando presente, substitui hfov_deg e k1

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Intrinsics:
    """Intrínsecos calibrados, na convenção do OpenCV (centro do pixel i em i)."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    dist: tuple = (0.0, 0.0, 0.0, 0.0, 0.0)  # k1, k2, p1, p2, k3
    rms_px: float = float("nan")
    source: str = ""

    @property
    def hfov_deg(self) -> float:
        return math.degrees(2 * math.atan(self.width / 2 / self.fx))

    @property
    def camera_matrix(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]], dtype=np.float64)

    @property
    def dist_coeffs(self) -> np.ndarray:
        return np.array(self.dist, dtype=np.float64)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["dist"] = list(self.dist)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Intrinsics":
        fields = {k: d[k] for k in ("width", "height", "fx", "fy", "cx", "cy") if k in d}
        return cls(**fields, dist=tuple(float(v) for v in d.get("dist", (0,) * 5))[:5],
                   rms_px=float(d.get("rms_px", float("nan"))), source=str(d.get("source", "")))


@dataclass(frozen=True)
class Camera:
    """Câmera em coordenadas contínuas (pixel i em [i, i+1)), modelo de distorção do OpenCV."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    dist: tuple = (0.0, 0.0, 0.0, 0.0, 0.0)  # k1, k2, p1, p2, k3

    @property
    def f(self) -> float:
        return self.fx

    def project(self, points: np.ndarray) -> np.ndarray:
        """Projeta pontos (..., 3) do referencial da câmera em pixels (..., 2)."""
        points = np.asarray(points, dtype=np.float64)
        z = points[..., 2]
        x = points[..., 0] / z
        y = points[..., 1] / z
        k1, k2, p1, p2, k3 = self.dist
        if k1 or k2 or p1 or p2 or k3:
            r2 = x * x + y * y
            radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
            x, y = (x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
                    y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y)
        return np.stack([self.cx + self.fx * x, self.cy + self.fy * y], axis=-1)


def camera_from_intrinsics(intr: Intrinsics, width: int, height: int) -> Camera:
    """Camera na imagem width x height a partir de intrínsecos calibrados em outra resolução de mesma proporção."""
    s = width / intr.width
    return Camera(width, height, intr.fx * s, intr.fy * s, (intr.cx + 0.5) * s, (intr.cy + 0.5) * s,
                  tuple(intr.dist))


@dataclass(frozen=True)
class Model:
    camera: Camera
    half_tan: float          # T = tan(FoV_ToF / 2)
    R: np.ndarray            # 3x3, ToF -> câmera
    t: np.ndarray            # 3, metros, posição do ToF no referencial da câmera
    range_offset_m: float = 0.0

    @property
    def edges(self) -> np.ndarray:
        """Bordas da grade em tangente (9 valores, de −T a +T)."""
        return (np.arange(TOF_GRID + 1) / TOF_GRID) * 2 * self.half_tan - self.half_tan

    @property
    def centers(self) -> np.ndarray:
        """Centros das zonas em tangente (8 valores)."""
        e = self.edges
        return (e[:-1] + e[1:]) / 2


def focal_px(width: float, hfov_rad: float) -> float:
    return (width / 2) / math.tan(hfov_rad / 2)


def rotation_matrix(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """R = Rz(roll) · Rx(pitch) · Ry(yaw), ângulos em radianos."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return rz @ rx @ ry


def euler_from_rotation(R: np.ndarray) -> tuple[float, float, float]:
    """(yaw, pitch, roll) em radianos tais que rotation_matrix(yaw, pitch, roll) = R."""
    pitch = math.asin(float(np.clip(R[2, 1], -1.0, 1.0)))
    yaw = math.atan2(-R[2, 0], R[2, 2])
    roll = math.atan2(-R[0, 1], R[1, 1])
    return yaw, pitch, roll


def translation(dx_mm: float, dy_mm: float, dz_mm: float) -> np.ndarray:
    """Posição do ToF no referencial da câmera, em metros: t = (dx, −dy, dz)."""
    return np.array([dx_mm, -dy_mm, dz_mm], dtype=np.float64) / 1000.0


def nominal_camera(width: int, height: int, hfov_deg: float, k1: float = 0.0) -> Camera:
    f = focal_px(width, math.radians(hfov_deg))
    return Camera(width, height, f, f, width / 2, height / 2, (k1, 0.0, 0.0, 0.0, 0.0))


def build_model(params: CalibParams) -> Model:
    if params.intrinsics:
        camera = camera_from_intrinsics(Intrinsics.from_dict(params.intrinsics), params.ref_w, params.ref_h)
    else:
        camera = nominal_camera(params.ref_w, params.ref_h, params.hfov_deg, params.k1)
    R = rotation_matrix(math.radians(params.yaw_deg), math.radians(params.pitch_deg), math.radians(params.roll_deg))
    return Model(camera, math.tan(math.radians(params.tof_fov_deg) / 2), R,
                 translation(params.dx_mm, params.dy_mm, params.dz_mm), params.range_offset_mm / 1000.0)


# ---------------------------------------------------------------- Projeções


def tof_points(model: Model, xn: np.ndarray, yn: np.ndarray, d_m: np.ndarray) -> np.ndarray:
    """Pontos no referencial da câmera para leituras planares d nas direções (x_n, y_n)."""
    xn, yn, d_m = np.broadcast_arrays(np.asarray(xn, float), np.asarray(yn, float), np.asarray(d_m, float))
    d_m = d_m + model.range_offset_m
    p_tof = np.stack([xn * d_m, yn * d_m, d_m], axis=-1)
    return p_tof @ model.R.T + model.t


def ray_plane(model: Model, xn: np.ndarray, yn: np.ndarray, z_m: float) -> np.ndarray:
    """Interseção dos raios do ToF nas direções (x_n, y_n) com o plano Z_cam = z_m."""
    xn, yn = np.broadcast_arrays(np.asarray(xn, float), np.asarray(yn, float))
    dirs = np.stack([xn, yn, np.ones_like(xn)], axis=-1) @ model.R.T
    s = (z_m - model.t[2]) / dirs[..., 2]
    return model.t + dirs * s[..., None]


def axis_plane_depth(model: Model, normal: np.ndarray, d: float) -> float | None:
    """Z_cam do ponto em que o eixo óptico do ToF cruza o plano n·X + d = 0 (referencial da câmera)."""
    direction = model.R @ np.array([0.0, 0.0, 1.0])
    denom = float(np.dot(normal, direction))
    if abs(denom) < 1e-9:
        return None
    s = -(float(np.dot(normal, model.t)) + d) / denom
    return float(model.t[2] + s * direction[2]) if s > 0 else None


def grid_nodes_uv(model: Model, z_m: float) -> np.ndarray:
    """Cantos das zonas (9, 9, 2) em pixels, no plano Z_cam = z_m. Índices [linha da borda, coluna da borda]."""
    yy, xx = np.meshgrid(model.edges, model.edges, indexing="ij")
    return model.camera.project(ray_plane(model, xx, yy, z_m))


def zone_polygons_uv(model: Model, z_m: float) -> np.ndarray:
    """Polígonos das 64 zonas (8, 8, 4, 2) no plano Z_cam = z_m, cantos em sentido horário na imagem."""
    n = grid_nodes_uv(model, z_m)
    return np.stack([n[:-1, :-1], n[:-1, 1:], n[1:, 1:], n[1:, :-1]], axis=2)


def zone_centers_plane_uv(model: Model, z_m: float) -> np.ndarray:
    """Centros das zonas (8, 8, 2) no plano Z_cam = z_m."""
    yy, xx = np.meshgrid(model.centers, model.centers, indexing="ij")
    return model.camera.project(ray_plane(model, xx, yy, z_m))


def zone_centers_measured_uv(model: Model, distance_mm: np.ndarray) -> np.ndarray:
    """Centros das zonas (8, 8, 2) projetados com a leitura de cada zona (grade já orientada)."""
    yy, xx = np.meshgrid(model.centers, model.centers, indexing="ij")
    d_m = np.asarray(distance_mm, dtype=np.float64) / 1000.0
    return model.camera.project(tof_points(model, xx, yy, d_m))


def zone_polygon_measured_uv(model: Model, row: int, col: int, distance_mm: float) -> np.ndarray:
    """Polígono (4, 2) de uma zona com a leitura dela."""
    e = model.edges
    xs = np.array([e[col], e[col + 1], e[col + 1], e[col]])
    ys = np.array([e[row], e[row], e[row + 1], e[row + 1]])
    return model.camera.project(tof_points(model, xs, ys, distance_mm / 1000.0))


def zone_polygons_measured_uv(model: Model, distance_mm: np.ndarray) -> np.ndarray:
    """Polígonos das 64 zonas (8, 8, 4, 2), cada uma com a própria leitura (grade já orientada)."""
    e = model.edges
    left, right = e[:-1][None, :], e[1:][None, :]
    top, bottom = e[:-1][:, None], e[1:][:, None]
    xs = np.stack(np.broadcast_arrays(left, right, right, left), axis=-1)       # (1|8, 8, 4)
    ys = np.stack(np.broadcast_arrays(top, top, bottom, bottom), axis=-1)       # (8, 1|8, 4)
    xs, ys = np.broadcast_arrays(xs, ys)
    d_m = np.asarray(distance_mm, dtype=np.float64)[..., None] / 1000.0
    return model.camera.project(tof_points(model, xs, ys, d_m))


# ---------------------------------------------------------------- Recorte


@dataclass
class CropWindow:
    """Quadrado que aproxima a projeção do FoV inteiro do ToF num plano, em pixels da referência."""

    x: float
    y: float
    side: float
    corners: np.ndarray        # (4, 2) cantos projetados: sup. esq., sup. dir., inf. dir., inf. esq.
    deformation_px: float      # maior distância entre um canto de zona projetado e o da grade uniforme

    @property
    def center(self) -> tuple[float, float]:
        return self.x + self.side / 2, self.y + self.side / 2


def crop_window(model: Model, z_m: float) -> CropWindow:
    """Recorte que coincide com o FoV do ToF no plano Z_cam = z_m.

    Os 81 cantos de zona são projetados no plano e o quadrado com grade 8x8 uniforme (X, Y, lado) é ajustado
    a eles por mínimos quadrados. Com R = I e sem distorção o ajuste é exato e igual à forma fechada
    (crop_closed_form). A deformação é a maior distância entre um canto projetado e o da grade uniforme.
    """
    nodes = grid_nodes_uv(model, z_m)  # (9, 9, 2), [linha, coluna]
    steps = np.arange(TOF_GRID + 1) / TOF_GRID
    rows, cols = np.meshgrid(steps, steps, indexing="ij")
    n = rows.size
    # u = X + lado·coluna, v = Y + lado·linha
    a = np.zeros((2 * n, 3))
    a[:n, 0] = 1
    a[:n, 2] = cols.ravel()
    a[n:, 1] = 1
    a[n:, 2] = rows.ravel()
    b = np.concatenate([nodes[..., 0].ravel(), nodes[..., 1].ravel()])
    (x, y, side), *_ = np.linalg.lstsq(a, b, rcond=None)
    uniform = np.stack([x + side * cols, y + side * rows], axis=-1)
    deformation = float(np.linalg.norm(nodes - uniform, axis=-1).max())
    corners = np.array([nodes[0, 0], nodes[0, -1], nodes[-1, -1], nodes[-1, 0]])
    return CropWindow(float(x), float(y), float(side), corners, deformation)


def crop_closed_form(params: CalibParams) -> tuple[float, float, float]:
    """(X_ref, Y_ref, lado) pela forma fechada, válida para R = I e câmera nominal sem distorção."""
    f = focal_px(params.ref_w, math.radians(params.hfov_deg))
    T = math.tan(math.radians(params.tof_fov_deg) / 2)
    D = params.distance_mm
    side = 2 * f * T * (D - params.dz_mm) / D
    u0 = params.ref_w / 2 + f * params.dx_mm / D
    v0 = params.ref_h / 2 - f * params.dy_mm / D
    return u0 - side / 2, v0 - side / 2, side


def round_half_up(value: float) -> int:
    return int(math.floor(value + 0.5))


def ref_to_sensor(v: int) -> int:
    """Conversão do app_config.h do app_v2: ((v * 2560 + 800) / 1600) & ~1."""
    return ((int(v) * SENSOR_W + REF_W // 2) // REF_W) & ~1


@dataclass
class ParallaxRow:
    distance_mm: float
    shift_u_px: float        # deslocamento do centro da grade real em relação ao recorte calibrado
    shift_v_px: float
    side_diff_px: float      # lado da grade real menos o do recorte
    max_node_shift_px: float # maior deslocamento entre um canto de zona real e o do recorte uniforme
    zone_fraction: float     # max_node_shift_px em frações da largura de uma zona do recorte


@dataclass
class CalibResult:
    window: CropWindow                 # recorte contínuo no plano D
    crop_x: int                        # CROP_REF_X
    crop_y: int                        # CROP_REF_Y
    crop_size: int                     # CROP_REF_SIZE
    sensor_x: int
    sensor_y: int
    sensor_side: int
    errors: list[str] = field(default_factory=list)
    parallax: list[ParallaxRow] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def capture_crop_command(self) -> str:
        return f"CAPTURE_CROP {self.sensor_x} {self.sensor_y} {self.sensor_side}"

    def to_dict(self) -> dict:
        return {
            "ref": {"CROP_REF_X": self.crop_x, "CROP_REF_Y": self.crop_y, "CROP_REF_SIZE": self.crop_size,
                    "x_float": self.window.x, "y_float": self.window.y, "side_float": self.window.side,
                    "deformation_px": self.window.deformation_px,
                    "projected_corners": self.window.corners.tolist()},
            "sensor": {"x": self.sensor_x, "y": self.sensor_y, "side": self.sensor_side},
            "validation": {"ok": self.ok, "errors": list(self.errors)},
            "parallax": [asdict(row) for row in self.parallax],
        }


def validate(crop_x: int, crop_y: int, crop_size: int, sensor_x: int, sensor_y: int, sensor_side: int,
             ref_w: int = REF_W, ref_h: int = REF_H) -> list[str]:
    errors = []
    if crop_x < 0:
        errors.append(f"X = {crop_x} < 0: o recorte sai pela esquerda da imagem")
    if crop_y < 0:
        errors.append(f"Y = {crop_y} < 0: o recorte sai por cima da imagem")
    if crop_x + crop_size > ref_w:
        errors.append(f"X + lado = {crop_x + crop_size} > {ref_w}: o recorte sai pela direita da imagem")
    if crop_y + crop_size > ref_h:
        errors.append(f"Y + lado = {crop_y + crop_size} > {ref_h}: o recorte sai por baixo da imagem")
    if crop_size < MIN_REF_SIDE:
        errors.append(f"lado = {crop_size} < {MIN_REF_SIDE}: a janela no sensor ficaria menor que {CROP_SIZE} "
                      "e o sensor teria que ampliar (proibido pelo static_assert do app_v2)")
    if not errors:
        # A conversão arredonda: confere também em pixels do sensor
        if sensor_side < CROP_SIZE:
            errors.append(f"lado no sensor = {sensor_side} < {CROP_SIZE}")
        if sensor_x + sensor_side > SENSOR_W:
            errors.append(f"x + lado no sensor = {sensor_x + sensor_side} > {SENSOR_W}")
        if sensor_y + sensor_side > SENSOR_H:
            errors.append(f"y + lado no sensor = {sensor_y + sensor_side} > {SENSOR_H}")
    return errors


def parallax_table(model: Model, crop_x: int, crop_y: int, crop_size: int,
                   distances_mm=PARALLAX_DISTANCES_MM) -> list[ParallaxRow]:
    """Diferença entre a grade ToF real num sujeito a cada distância e a grade uniforme do recorte calibrado."""
    steps = np.arange(TOF_GRID + 1) / TOF_GRID * crop_size
    uniform = np.stack(np.meshgrid(crop_x + steps, crop_y + steps, indexing="xy"), axis=-1)  # (9, 9, 2)
    zone_w = crop_size / TOF_GRID
    rows = []
    for distance in distances_mm:
        z = distance / 1000.0
        window = crop_window(model, z)
        cu, cv = window.center
        nodes = grid_nodes_uv(model, z)
        max_shift = float(np.linalg.norm(nodes - uniform, axis=-1).max())
        rows.append(ParallaxRow(
            distance_mm=float(distance),
            shift_u_px=cu - (crop_x + crop_size / 2),
            shift_v_px=cv - (crop_y + crop_size / 2),
            side_diff_px=window.side - crop_size,
            max_node_shift_px=max_shift,
            zone_fraction=max_shift / zone_w,
        ))
    return rows


def compute_calibration(params: CalibParams, parallax_distances_mm=PARALLAX_DISTANCES_MM) -> CalibResult:
    model = build_model(params)
    window = crop_window(model, params.distance_mm / 1000.0)
    crop_x = round_half_up(window.x)
    crop_y = round_half_up(window.y)
    crop_size = round_half_up(window.side)
    sensor_x, sensor_y, sensor_side = ref_to_sensor(crop_x), ref_to_sensor(crop_y), ref_to_sensor(crop_size)
    errors = validate(crop_x, crop_y, crop_size, sensor_x, sensor_y, sensor_side, params.ref_w, params.ref_h)
    parallax = parallax_table(model, crop_x, crop_y, crop_size, parallax_distances_mm)
    return CalibResult(window, crop_x, crop_y, crop_size, sensor_x, sensor_y, sensor_side, errors, parallax)


# ---------------------------------------------------------------- Grade do ToF


def apply_flips(grid: np.ndarray, vflip: bool, hflip: bool) -> np.ndarray:
    """Orienta a grade crua (8, 8, ...) como o l5cx.cpp do app_v2: dst_r = VFLIP ? 7 − r : r, idem colunas."""
    out = np.asarray(grid)
    if vflip:
        out = out[::-1]
    if hflip:
        out = out[:, ::-1]
    return np.ascontiguousarray(out)


def raw_index(row: int, col: int, vflip: bool, hflip: bool) -> tuple[int, int]:
    """Posição na grade crua da zona (row, col) da grade orientada."""
    return (TOF_GRID - 1 - row if vflip else row), (TOF_GRID - 1 - col if hflip else col)


def valid_mask(target_status: np.ndarray) -> np.ndarray:
    return np.isin(np.asarray(target_status), TOF_VALID_STATUS)


def center_median_mm(distance_mm: np.ndarray, valid: np.ndarray) -> float | None:
    """Mediana das zonas válidas do 4x4 central, ou None se nenhuma for válida."""
    center = slice(2, 6)
    values = np.asarray(distance_mm, dtype=np.float64)[center, center][np.asarray(valid)[center, center]]
    return float(np.median(values)) if values.size else None


# ---------------------------------------------------------------- Verificação do recorte


@dataclass
class CropCheck:
    score: float                  # correlação TM_CCOEFF_NORMED no melhor ponto
    found_x: float                # canto encontrado na imagem de referência (subpixel)
    found_y: float
    expected_x: float             # canto esperado: janela do sensor convertida de volta (/1,6)
    expected_y: float
    shift_x: float
    shift_y: float
    shift_vs_ref_x: float         # deslocamento em relação a (CROP_REF_X, CROP_REF_Y)
    shift_vs_ref_y: float
    template_side: int
    diagnosis: str
    mirrored_vertical: bool = False
    mirrored_horizontal: bool = False
    ambiguous_vertical: bool = False  # janela quase centralizada: não distingue o espelhamento vertical

    @property
    def shift(self) -> float:
        return math.hypot(self.shift_x, self.shift_y)

    @property
    def ok(self) -> bool:
        """Correlação alta e o recorte onde a conversão prevê. O espelhamento vertical do CAMERA_VFLIP é o
        comportamento conhecido do firmware (o mesmo do app_v2) e não conta como falha."""
        return self.score > 0.9 and (self.shift <= 2.0 or self.mirrored_vertical)

    @property
    def convention(self) -> str:
        if self.score <= 0.9:
            return "indeterminada"
        if self.mirrored_vertical:
            return "Y espelhado (1920 − Y − lado)"
        if self.shift <= 2.0:
            return "indeterminada (janela centralizada)" if self.ambiguous_vertical else "Y da imagem"
        return "nenhuma das duas"

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update(shift=self.shift, ok=self.ok, convention=self.convention)
        return d


def _parabola_peak(left: float, mid: float, right: float) -> float:
    denom = left - 2 * mid + right
    if denom == 0:
        return 0.0
    return float(np.clip(0.5 * (left - right) / denom, -0.5, 0.5))


def locate_crop(full_rgb: np.ndarray, crop_rgb: np.ndarray, sensor_x: int, sensor_y: int, sensor_side: int,
                crop_ref_x: int, crop_ref_y: int, tolerance_px: float = 2.0) -> CropCheck:
    """Localiza o recorte recebido da placa dentro da imagem de campo completo.

    O recorte é reduzido para o lado equivalente na referência e procurado com cv2.matchTemplate
    (TM_CCOEFF_NORMED, tons de cinza). A comparação é feita pelos centros, para o arredondamento do lado
    do modelo não deslocar o resultado.
    """
    import cv2  # só esta função precisa do OpenCV

    full_h, full_w = full_rgb.shape[:2]
    scale = full_w / SENSOR_W
    side_ref = sensor_side * scale
    template_side = max(8, round_half_up(side_ref))

    full_gray = cv2.cvtColor(np.ascontiguousarray(full_rgb), cv2.COLOR_RGB2GRAY)
    crop_gray = cv2.cvtColor(np.ascontiguousarray(crop_rgb), cv2.COLOR_RGB2GRAY)
    template = cv2.resize(crop_gray, (template_side, template_side), interpolation=cv2.INTER_AREA)
    if template_side > full_w or template_side > full_h:
        raise ValueError("O recorte é maior que a imagem de campo completo")

    response = cv2.matchTemplate(full_gray, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, (bx, by) = cv2.minMaxLoc(response)
    dx = _parabola_peak(response[by, bx - 1], response[by, bx], response[by, bx + 1]) \
        if 0 < bx < response.shape[1] - 1 else 0.0
    dy = _parabola_peak(response[by - 1, bx], response[by, bx], response[by + 1, bx]) \
        if 0 < by < response.shape[0] - 1 else 0.0

    # Centro encontrado e centros esperados, em pixels contínuos da referência
    found_cx = bx + dx + template_side / 2
    found_cy = by + dy + template_side / 2
    expected_cx = (sensor_x + sensor_side / 2) * scale
    expected_cy = (sensor_y + sensor_side / 2) * scale
    mirror_cy = (SENSOR_H - sensor_y - sensor_side / 2) * scale
    mirror_cx = (SENSOR_W - sensor_x - sensor_side / 2) * scale

    shift_x = found_cx - expected_cx
    shift_y = found_cy - expected_cy
    found_x = found_cx - side_ref / 2
    found_y = found_cy - side_ref / 2
    shift = math.hypot(shift_x, shift_y)

    mirrored_v = mirrored_h = False
    if score <= 0.9:
        diagnosis = (f"Correlação baixa ({score:.3f}): a cena mudou entre as capturas ou tem pouca textura. "
                     "Use um alvo texturizado e parado e repita.")
    elif shift <= tolerance_px:
        diagnosis = f"OK: o recorte saiu onde era esperado (deslocamento {shift:.2f} px)."
    else:
        dist_v = math.hypot(found_cx - expected_cx, found_cy - mirror_cy)
        dist_h = math.hypot(found_cx - mirror_cx, found_cy - expected_cy)
        if dist_v <= tolerance_px:
            mirrored_v = True
            diagnosis = ("O recorte saiu espelhado verticalmente em relação à imagem: com o CAMERA_VFLIP, a janela "
                         "do sensor fica em coordenadas do array (Y_sensor = 1920 − Y − lado). É o comportamento "
                         "conhecido do firmware, o mesmo do app_v2; fica registrado no JSON.")
        elif dist_h <= tolerance_px:
            mirrored_h = True
            diagnosis = ("O recorte saiu espelhado horizontalmente: o app_v2 precisa converter X como "
                         "2560 − X − lado.")
        else:
            diagnosis = (f"Deslocamento de {shift:.1f} px: a conversão referência → sensor não vale "
                         "(confira os offsets do ISP e os flips da câmera).")

    ambiguous = abs(mirror_cy - expected_cy) < 2 * tolerance_px
    if ambiguous and not mirrored_v:
        diagnosis += (" Atenção: a janela está quase centralizada na vertical, então este teste não distingue "
                      "um espelhamento vertical.")

    return CropCheck(
        score=float(score),
        found_x=found_x, found_y=found_y,
        expected_x=expected_cx - side_ref / 2, expected_y=expected_cy - side_ref / 2,
        shift_x=shift_x, shift_y=shift_y,
        shift_vs_ref_x=found_x - crop_ref_x, shift_vs_ref_y=found_y - crop_ref_y,
        template_side=template_side,
        diagnosis=diagnosis,
        mirrored_vertical=mirrored_v, mirrored_horizontal=mirrored_h, ambiguous_vertical=ambiguous,
    )


# ---------------------------------------------------------------- Exportação


def defines_snippet(result: CalibResult, params: CalibParams) -> str:
    return "\n".join([
        f"#define CROP_REF_WIDTH     {params.ref_w}",
        f"#define CROP_REF_HEIGHT    {params.ref_h}",
        f"#define CROP_REF_SIZE      {result.crop_size}",
        f"#define CROP_REF_X         {result.crop_x}",
        f"#define CROP_REF_Y         {result.crop_y}",
        f"#define L5CX_VFLIP         {int(params.vflip)}",
        f"#define L5CX_HFLIP         {int(params.hflip)}",
    ])


def define_values(result: CalibResult, params: CalibParams) -> dict[str, int]:
    return {
        "CROP_REF_WIDTH": params.ref_w,
        "CROP_REF_HEIGHT": params.ref_h,
        "CROP_REF_SIZE": result.crop_size,
        "CROP_REF_X": result.crop_x,
        "CROP_REF_Y": result.crop_y,
        "L5CX_VFLIP": int(params.vflip),
        "L5CX_HFLIP": int(params.hflip),
    }


def patch_defines(text: str, values: dict[str, int]) -> tuple[str, list[tuple[str, str, str]], list[str]]:
    """Troca só o valor de cada `#define NOME valor`, preservando espaçamento e comentários.

    Devolve o texto novo, as mudanças (nome, antigo, novo) e os nomes não encontrados.
    """
    import re

    changes = []
    missing = []
    for name, value in values.items():
        pattern = re.compile(rf"^([ \t]*#define[ \t]+{re.escape(name)}[ \t]+)(\S+)", re.MULTILINE)
        match = pattern.search(text)
        if not match:
            missing.append(name)
            continue
        old = match.group(2)
        new = str(value)
        if old != new:
            changes.append((name, old, new))
        text = text[:match.start(2)] + new + text[match.end(2):]
    return text, changes, missing


# ---------------------------------------------------------------- Bloco CALIB do app_v2 (boards/<placa>/board_config.h)
#
# Formato e regras em app_v2/CALIB_RIG_SPEC.md §3.1. Só o trecho entre os marcadores é reescrito; BOARD_ID,
# BOARD_NAME e BOARD_LED_RGB ficam fora dele e nunca mudam.

CALIB_BEGIN = "/* BEGIN CALIB"
CALIB_END = "/* END CALIB */"
POSE_COMMENT_PREFIX = "// yaw "

CALIB_DEFINES = (
    "BOARD_CALIB_ID",
    "CROP_REF_WIDTH", "CROP_REF_HEIGHT", "CROP_REF_SIZE", "CROP_REF_X", "CROP_REF_Y",
    "CAMERA_VFLIP", "CAMERA_HFLIP", "L5CX_VFLIP", "L5CX_HFLIP",
    "BOARD_HAS_INTRINSICS", "BOARD_INTR_FX", "BOARD_INTR_FY", "BOARD_INTR_CX", "BOARD_INTR_CY", "BOARD_INTR_DIST",
    "BOARD_HAS_POSE", "BOARD_POSE_R", "BOARD_POSE_T_M",
)
# Casas decimais dos floats (a especificação pede ao menos 6 na pose)
DEFINE_DECIMALS = {"BOARD_INTR_FX": 3, "BOARD_INTR_FY": 3, "BOARD_INTR_CX": 3, "BOARD_INTR_CY": 3,
                   "BOARD_INTR_DIST": 6, "BOARD_POSE_R": 6, "BOARD_POSE_T_M": 6}


def _format_float(value: float, decimals: int) -> str:
    text = f"{float(value):.{decimals}f}"
    if float(text) == 0.0:
        text = f"{0.0:.{decimals}f}"  # sem "-0.000000"
    return text + "f"


def format_define(name: str, value) -> str:
    """Valor de um define no estilo do board_config.h: inteiros sem sufixo, BOARD_CALIB_ID com `u`, floats com `f`,
    listas entre chaves."""
    if name == "BOARD_CALIB_ID":
        return f"{int(value)}u"
    decimals = DEFINE_DECIMALS.get(name, 6)
    if isinstance(value, (list, tuple, np.ndarray)):
        return "{" + ", ".join(_format_float(v, decimals) for v in np.asarray(value, float).ravel()) + "}"
    if isinstance(value, (bool, np.bool_, int, np.integer)):
        return str(int(value))
    return _format_float(value, decimals)


def pose_comment(R: np.ndarray, t_m) -> str:
    # round(...) + 0.0 tira o "-0.000"
    yaw, pitch, roll = (round(math.degrees(a), 3) + 0.0 for a in euler_from_rotation(np.asarray(R, float)))
    t = [round(float(v) * 1000.0, 1) + 0.0 for v in np.asarray(t_m, float)]
    return (f"{POSE_COMMENT_PREFIX}{yaw:.3f}°, pitch {pitch:.3f}°, roll {roll:.3f}°; "
            f"t = ({t[0]:.1f}, {t[1]:.1f}, {t[2]:.1f}) mm  (comentário gerado, só para leitura)")


def calib_block_values(crop: dict, flips: dict, intrinsics: Intrinsics | None, pose, calib_id: int,
                       reference: bool) -> dict:
    """Valores do bloco CALIB de uma placa.

    crop: {ref_width, ref_height, ref_x, ref_y, ref_size}; flips: {camera_vflip, camera_hflip, l5cx_vflip,
    l5cx_hflip}; intrinsics: na imagem de referência (None = modelo nominal no host); pose: (R, t_m) = T_rig←cam
    ou None (sem pose). Na placa de referência (A) a pose é sempre a identidade exata.
    """
    values = {
        "BOARD_CALIB_ID": int(calib_id),
        "CROP_REF_WIDTH": int(crop["ref_width"]), "CROP_REF_HEIGHT": int(crop["ref_height"]),
        "CROP_REF_SIZE": int(crop["ref_size"]), "CROP_REF_X": int(crop["ref_x"]), "CROP_REF_Y": int(crop["ref_y"]),
        "CAMERA_VFLIP": int(flips["camera_vflip"]), "CAMERA_HFLIP": int(flips["camera_hflip"]),
        "L5CX_VFLIP": int(flips["l5cx_vflip"]), "L5CX_HFLIP": int(flips["l5cx_hflip"]),
    }
    if intrinsics is not None:
        if (intrinsics.width, intrinsics.height) != (values["CROP_REF_WIDTH"], values["CROP_REF_HEIGHT"]):
            raise ValueError(f"Intrínsecos medidos em {intrinsics.width}x{intrinsics.height}; o bloco CALIB pede a "
                             f"imagem de referência {values['CROP_REF_WIDTH']}x{values['CROP_REF_HEIGHT']}")
        values.update({"BOARD_HAS_INTRINSICS": 1, "BOARD_INTR_FX": intrinsics.fx, "BOARD_INTR_FY": intrinsics.fy,
                       "BOARD_INTR_CX": intrinsics.cx, "BOARD_INTR_CY": intrinsics.cy,
                       "BOARD_INTR_DIST": list(intrinsics.dist)})
    else:
        values.update({"BOARD_HAS_INTRINSICS": 0, "BOARD_INTR_FX": 0.0, "BOARD_INTR_FY": 0.0, "BOARD_INTR_CX": 0.0,
                       "BOARD_INTR_CY": 0.0, "BOARD_INTR_DIST": [0.0] * 5})
    if reference:
        pose = (np.eye(3), np.zeros(3))
    if pose is not None:
        R, t = pose
        values.update({"BOARD_HAS_POSE": 1, "BOARD_POSE_R": np.asarray(R, float).ravel().tolist(),
                       "BOARD_POSE_T_M": np.asarray(t, float).ravel().tolist()})
    else:
        values.update({"BOARD_HAS_POSE": 0, "BOARD_POSE_R": np.eye(3).ravel().tolist(), "BOARD_POSE_T_M": [0.0] * 3})
    return values


def calib_changes(current: dict, values: dict) -> list[tuple[str, str, str]]:
    """(nome, atual, novo) dos defines do bloco CALIB que mudam, comparados já formatados (format_define): a
    calibração atual vem da placa em float32, e a formatação absorve o ruído das últimas casas."""
    changes = []
    for name in CALIB_DEFINES:
        if name not in values:
            continue
        new = format_define(name, values[name])
        old = format_define(name, current[name]) if name in current else "—"
        if old != new:
            changes.append((name, old, new))
    return changes


CALIB_BEGIN_LINE = f"{CALIB_BEGIN} (gerado pelo app de calibração; editar à mão só enquanto ele não existir) */"


def calib_block_text(values: dict, comment: str | None = None) -> str:
    """Bloco CALIB completo (marcadores incluídos, sem os comentários de cada define), para substituir o do
    board_config.h do app_v2 (§3.1)."""
    width = max(len(n) for n in CALIB_DEFINES) + 1
    lines = [CALIB_BEGIN_LINE, ""]
    for name in CALIB_DEFINES:
        if name in values:
            lines.append(f"#define {name:<{width}}{format_define(name, values[name])}")
            if name == "BOARD_POSE_T_M" and comment:
                lines.append(comment)
    lines.append(CALIB_END)
    return "\n".join(lines) + "\n"


def _define_pattern(name: str):
    import re

    # valor = tudo até um comentário ou o fim da linha (aceita {a, b, ...} com espaços); sem \r para o CRLF
    return re.compile(rf"^([ \t]*#define[ \t]+{re.escape(name)}[ \t]+)([^\r\n]*?)([ \t]*(?:/[/*][^\r\n]*)?)(?=\r?$)",
                      re.MULTILINE)


def calib_block_span(text: str) -> tuple[int, int]:
    begin = text.find(CALIB_BEGIN)
    end = text.find(CALIB_END, begin + 1) if begin >= 0 else -1
    if begin < 0 or end < 0:
        raise ValueError(f"Marcadores {CALIB_BEGIN!r} … {CALIB_END!r} não encontrados")
    return begin, end


def patch_calib_block(text: str, values: dict, comment: str | None = None
                      ) -> tuple[str, list[tuple[str, str, str]], list[str]]:
    """Troca os valores dos defines só entre os marcadores CALIB, preservando comentários e, quando dá, a coluna
    do comentário. Cada define precisa aparecer exatamente uma vez no bloco (senão ValueError).

    `comment` (pose_comment) atualiza ou insere, depois de BOARD_POSE_T_M, a linha gerada com os ângulos.
    Devolve o texto novo, as mudanças (nome, antigo, novo) e os nomes não encontrados.
    """
    begin, end = calib_block_span(text)
    block = text[begin:end]
    changes, missing = [], []
    for name, value in values.items():
        matches = list(_define_pattern(name).finditer(block))
        if not matches:
            missing.append(name)
            continue
        if len(matches) > 1:
            raise ValueError(f"{name} aparece {len(matches)} vezes no bloco CALIB")
        m = matches[0]
        old, rest = m.group(2), m.group(3)
        new = format_define(name, value)
        if old != new:
            changes.append((name, old, new))
        if rest.strip():  # mantém a coluna do comentário se o valor novo couber
            gap = len(old) + (len(rest) - len(rest.lstrip())) - len(new)
            rest = " " * max(1, gap) + rest.lstrip()
        block = block[:m.start(2)] + new + rest + block[m.end(3):]
    if comment is not None:
        block, change = _set_pose_comment(block, comment)
        if change:
            changes.append(change)
    return text[:begin] + block + text[end:], changes, missing


def _set_pose_comment(block: str, comment: str):
    import re

    newline = "\r\n" if "\r\n" in block else "\n"
    existing = re.search(rf"^[ \t]*{re.escape(POSE_COMMENT_PREFIX)}[^\r\n]*(?=\r?$)", block, re.MULTILINE)
    if existing:
        old = existing.group(0)
        if old == comment:
            return block, None
        return block[:existing.start()] + comment + block[existing.end():], ("// pose", old, comment)
    anchor = _define_pattern("BOARD_POSE_T_M").search(block)
    if not anchor:
        return block, None
    at = anchor.end()
    return block[:at] + newline + comment + block[at:], ("// pose", "", comment)


def parse_define_value(token: str):
    """'946' -> 946, '0x0000FFu' -> 255, '1.5f' -> 1.5, '{1.0f, 0.0f}' -> [1.0, 0.0], '"A"' -> 'A'."""
    s = token.strip()
    if s.startswith("{") and s.endswith("}"):
        return [parse_define_value(v) for v in s[1:-1].split(",") if v.strip()]
    if s.startswith('"') and s.endswith('"'):
        return s[1:-1]
    try:
        return int(s.rstrip("uUlL"), 0)
    except ValueError:
        pass
    try:
        return float(s.rstrip("fF"))
    except ValueError:
        return s


def read_defines(text: str) -> dict:
    """Todos os `#define NOME valor` do texto, com o valor interpretado (parse_define_value)."""
    import re

    out = {}
    for m in re.finditer(r"^[ \t]*#define[ \t]+(\w+)[ \t]+([^\r\n]*?)[ \t]*(?:/[/*][^\r\n]*)?(?=\r?$)", text, re.MULTILINE):
        out[m.group(1)] = parse_define_value(m.group(2))
    return out


def read_board_config(path) -> dict:
    """Defines de um app_v2/boards/<placa>/board_config.h (vazio se o arquivo não existir)."""
    from pathlib import Path

    p = Path(path)
    if not p.exists():
        return {}
    return read_defines(p.read_text(encoding="utf-8-sig"))


def intrinsics_from_defines(d: dict, origin: str = "placa") -> Intrinsics | None:
    """Intrínsecos de uma calibração no formato dos defines (BOARD_HAS_INTRINSICS 1), na imagem de referência; None
    se não houver ou se os valores não forem utilizáveis (focal zero, imagem de referência de outro tamanho).
    `origin` entra no rótulo (Intrinsics.source): a placa (INFO) ou um board_config.h."""
    if not d.get("BOARD_HAS_INTRINSICS"):
        return None
    try:
        width, height = int(d["CROP_REF_WIDTH"]), int(d["CROP_REF_HEIGHT"])
        fx, fy = float(d["BOARD_INTR_FX"]), float(d["BOARD_INTR_FY"])
        cx, cy = float(d["BOARD_INTR_CX"]), float(d["BOARD_INTR_CY"])
        dist = tuple(float(v) for v in d.get("BOARD_INTR_DIST", [0] * 5))[:5]
    except (KeyError, TypeError, ValueError):
        return None
    if fx <= 0 or fy <= 0 or (width, height) != (REF_W, REF_H):
        return None
    dist = dist + (0.0,) * (5 - len(dist))
    return Intrinsics(width, height, fx, fy, cx, cy, dist,
                      source=f"{origin} (calibração {d.get('BOARD_CALIB_ID', 0)})")
