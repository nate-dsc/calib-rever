"""ChArUco: tabuleiro, detecção, intrínsecos da câmera, pose do tabuleiro e sessões salvas. Sem Tk.

O tabuleiro define um plano conhecido no referencial da câmera, que serve a dois fins:
    intrínsecos   cv2.calibrateCamera na imagem de referência 1600x1200 (CAPTURE_FULL)
    extrínseco    as leituras do ToF sobre o plano (calib_extrinsic.py)

Referencial do tabuleiro (o do OpenCV): origem no canto externo superior esquerdo do padrão, X para a direita,
Y para baixo, Z para dentro do tabuleiro. O plano físico vai além do padrão pela borda de papel
(BoardSpec.plane_extra_mm), que é a mesma folha.

Uso pela linha de comando (reprocessa uma sessão salva, sem a placa):
    python tools/calib_charuco.py results/charuco_20261019_120000
    python tools/calib_charuco.py --board results/tabuleiro.pdf      # gera o tabuleiro para imprimir
"""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

import calib_geometry as geo

MIN_CORNERS = 8           # cantos mínimos para usar uma pose
MIN_VIEWS_INTRINSICS = 6  # poses mínimas para calibrar a câmera
A4_MM = (297.0, 210.0)


# ---------------------------------------------------------------- Tabuleiro


@dataclass
class BoardSpec:
    squares_x: int = 7
    squares_y: int = 7
    square_mm: float = 27.0       # medido na folha impressa
    marker_mm: float = 20.0
    dictionary: str = "DICT_5X5_250"
    plane_extra_mm: float = 15.0  # borda de papel em volta do padrão, no mesmo plano

    @property
    def size_mm(self) -> tuple[float, float]:
        return self.squares_x * self.square_mm, self.squares_y * self.square_mm

    @property
    def marker_ratio(self) -> float:
        return self.marker_mm / self.square_mm

    def board(self) -> cv2.aruco.CharucoBoard:
        dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, self.dictionary))
        return cv2.aruco.CharucoBoard((self.squares_x, self.squares_y), self.square_mm / 1000.0,
                                      self.marker_mm / 1000.0, dictionary)

    def plane_rect_m(self) -> tuple[float, float, float, float]:
        """(x0, y0, x1, y1) do plano útil no referencial do tabuleiro, em metros."""
        w, h = self.size_mm
        e = self.plane_extra_mm
        return -e / 1000.0, -e / 1000.0, (w + e) / 1000.0, (h + e) / 1000.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "BoardSpec":
        known = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        return cls(**known)


def generate_board_page(spec: BoardSpec, dpi: int = 300, page_mm: tuple[float, float] = A4_MM) -> np.ndarray:
    """Página (A4 paisagem por padrão) com o tabuleiro em tamanho real, centralizado, em tons de cinza."""
    px_per_mm = dpi / 25.4
    page = np.full((round(page_mm[1] * px_per_mm), round(page_mm[0] * px_per_mm)), 255, np.uint8)
    w_mm, h_mm = spec.size_mm
    if w_mm > page_mm[0] - 10 or h_mm > page_mm[1] - 16:
        raise ValueError(f"O tabuleiro de {w_mm:.0f}x{h_mm:.0f} mm não cabe na página")
    square_px = spec.square_mm * px_per_mm
    w_px, h_px = round(spec.squares_x * square_px), round(spec.squares_y * square_px)
    image = spec.board().generateImage((w_px, h_px), marginSize=0, borderBits=1)
    y0 = (page.shape[0] - h_px) // 2
    x0 = (page.shape[1] - w_px) // 2
    page[y0:y0 + h_px, x0:x0 + w_px] = image
    label = (f"ChArUco {spec.squares_x}x{spec.squares_y}  quadrado {spec.square_mm:g} mm  marcador "
             f"{spec.marker_mm:g} mm  {spec.dictionary}  - imprimir em 100% (tamanho real) e medir o quadrado")
    cv2.putText(page, label, (x0, y0 + h_px + round(6 * px_per_mm)), cv2.FONT_HERSHEY_SIMPLEX,
                0.9 * dpi / 300, 0, max(1, dpi // 150), cv2.LINE_AA)
    return page


def save_board_page(spec: BoardSpec, path: Path, dpi: int = 300) -> None:
    """Salva PNG ou PDF com a resolução gravada, para imprimir em tamanho real."""
    from PIL import Image

    image = Image.fromarray(generate_board_page(spec, dpi))
    if path.suffix.lower() == ".pdf":
        image.save(path, "PDF", resolution=dpi)
    else:
        image.save(path, dpi=(dpi, dpi))


# ---------------------------------------------------------------- Detecção


@dataclass
class Detection:
    ids: np.ndarray           # (N,) ids dos cantos do xadrez
    corners: np.ndarray       # (N, 2) pixels, convenção do OpenCV (centro do pixel i em i)
    object_points: np.ndarray # (N, 3) metros, referencial do tabuleiro
    image_size: tuple[int, int]

    @property
    def count(self) -> int:
        return len(self.ids)


def detect(image_rgb: np.ndarray, spec: BoardSpec) -> Detection | None:
    gray = cv2.cvtColor(np.ascontiguousarray(image_rgb), cv2.COLOR_RGB2GRAY) if image_rgb.ndim == 3 else image_rgb
    board = spec.board()
    detector = cv2.aruco.CharucoDetector(board)
    charuco_corners, charuco_ids, _, _ = detector.detectBoard(gray)
    if charuco_ids is None or len(charuco_ids) < MIN_CORNERS:
        return None
    obj, img = board.matchImagePoints(charuco_corners, charuco_ids)
    if obj is None or len(obj) < MIN_CORNERS:
        return None
    return Detection(charuco_ids.reshape(-1).astype(int), img.reshape(-1, 2).astype(np.float64),
                     obj.reshape(-1, 3).astype(np.float64), (gray.shape[1], gray.shape[0]))


# ---------------------------------------------------------------- Intrínsecos


@dataclass
class IntrinsicsResult:
    intrinsics: geo.Intrinsics
    std: dict                          # desvio de fx, cx, cy, k1, k2 (px ou adimensional)
    per_view_rms: list[float]          # na ordem das poses usadas
    used: list[int]                    # índices das poses usadas
    rejected: list[int]                # índices descartados por erro de reprojeção alto

    def to_dict(self) -> dict:
        return {"intrinsics": self.intrinsics.to_dict(), "std": self.std, "per_view_rms": self.per_view_rms,
                "used": self.used, "rejected": self.rejected}


def calibrate_intrinsics(detections: list[Detection | None], hfov_guess_deg: float = 69.0) -> IntrinsicsResult:
    """Calibra a câmera com fx = fy, sem distorção tangencial e sem k3 (só k1, k2): modelo pequeno, sem sobreajuste."""
    indices = [i for i, d in enumerate(detections) if d is not None]
    if len(indices) < MIN_VIEWS_INTRINSICS:
        raise ValueError(f"São precisas ao menos {MIN_VIEWS_INTRINSICS} poses com o tabuleiro detectado "
                         f"(há {len(indices)})")
    width, height = detections[indices[0]].image_size
    f0 = geo.focal_px(width, math.radians(hfov_guess_deg))
    flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_ZERO_TANGENT_DIST
             | cv2.CALIB_FIX_K3)

    def run(use: list[int]):
        k0 = np.array([[f0, 0, width / 2 - 0.5], [0, f0, height / 2 - 0.5], [0, 0, 1]], dtype=np.float64)
        obj = [detections[i].object_points.astype(np.float32) for i in use]
        img = [detections[i].corners.astype(np.float32) for i in use]
        return cv2.calibrateCameraExtended(obj, img, (width, height), k0, np.zeros(5), flags=flags)

    used = indices
    rejected: list[int] = []
    rms, K, D, _, _, std_intr, _, per_view = run(used)
    per_view = per_view.reshape(-1)
    limit = max(1.0, 3 * float(np.median(per_view)))
    bad = [used[k] for k, e in enumerate(per_view) if e > limit]
    if bad and len(used) - len(bad) >= MIN_VIEWS_INTRINSICS:
        rejected = bad
        used = [i for i in used if i not in bad]
        rms, K, D, _, _, std_intr, _, per_view = run(used)
        per_view = per_view.reshape(-1)

    std = std_intr.reshape(-1)
    intr = geo.Intrinsics(width, height, float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]),
                          tuple(float(v) for v in D.reshape(-1)[:5]), float(rms),
                          f"ChArUco, {len(used)} poses, {datetime.now():%Y-%m-%d %H:%M}")
    return IntrinsicsResult(intr, {"fx": float(std[0]), "cx": float(std[2]), "cy": float(std[3]),
                                   "k1": float(std[4]), "k2": float(std[5])},
                            [float(e) for e in per_view], used, rejected)


# ---------------------------------------------------------------- Pose do tabuleiro


@dataclass
class BoardPose:
    R: np.ndarray        # 3x3, tabuleiro -> câmera
    t: np.ndarray        # 3, metros
    normal: np.ndarray   # 3, unitária, apontando para a câmera
    d: float             # plano: normal·X + d = 0 (X no referencial da câmera, metros)
    rms_px: float        # erro de reprojeção dos cantos
    plane_rect: tuple[float, float, float, float]  # plano útil no referencial do tabuleiro

    @property
    def tilt_deg(self) -> tuple[float, float]:
        """Inclinação do tabuleiro: (em torno de Y, positiva com o lado direito afastado; em torno de X,
        positiva com a parte de baixo afastada), em graus."""
        n = -self.normal  # aponta para longe da câmera; n_x < 0 = o plano se afasta para a direita
        return -math.degrees(math.atan2(n[0], n[2])), -math.degrees(math.atan2(n[1], n[2]))

    @property
    def distance_m(self) -> float:
        return float(self.t[2])

    def to_board(self, points_cam: np.ndarray) -> np.ndarray:
        return (np.asarray(points_cam) - self.t) @ self.R

    def outline_cam(self) -> np.ndarray:
        """(4, 3) cantos do plano útil no referencial da câmera."""
        x0, y0, x1, y1 = self.plane_rect
        corners = np.array([[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0]])
        return corners @ self.R.T + self.t


def board_pose(detection: Detection, intr: geo.Intrinsics, spec: BoardSpec) -> BoardPose | None:
    K, D = intr.camera_matrix, intr.dist_coeffs
    obj = detection.object_points
    img = detection.corners
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, D, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return None
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, D, rvec, tvec)
    projected, _ = cv2.projectPoints(obj, rvec, tvec, K, D)
    rms = float(np.sqrt(np.mean(np.sum((projected.reshape(-1, 2) - img) ** 2, axis=1))))
    R, _ = cv2.Rodrigues(rvec)
    t = tvec.reshape(3)
    normal = R[:, 2].copy()
    if np.dot(normal, t) > 0:
        normal = -normal
    return BoardPose(R, t, normal, -float(np.dot(normal, t)), rms, spec.plane_rect_m())


def ray_plane_general(origin: np.ndarray, dirs: np.ndarray, normal: np.ndarray, d: float) -> np.ndarray:
    """Interseção dos raios origin + s·dirs (..., 3) com o plano normal·X + d = 0; NaN onde não cruzam à frente."""
    denom = dirs @ normal
    s = -(float(np.dot(normal, origin)) + d) / np.where(np.abs(denom) < 1e-12, np.nan, denom)
    s = np.where(s > 0, s, np.nan)
    return origin + dirs * s[..., None]


def zone_footprints(model: geo.Model, pose: BoardPose) -> np.ndarray:
    """Cantos das zonas (9, 9, 3) no plano do tabuleiro, no referencial do tabuleiro (metros)."""
    yy, xx = np.meshgrid(model.edges, model.edges, indexing="ij")
    dirs = np.stack([xx, yy, np.ones_like(xx)], axis=-1) @ model.R.T
    return pose.to_board(ray_plane_general(model.t, dirs, pose.normal, pose.d))


def usable_zones(model: geo.Model, pose: BoardPose, margin_m: float = 0.010) -> np.ndarray:
    """(8, 8) bool, grade orientada: zonas cuja pegada inteira cai no plano útil, com margem."""
    nodes = zone_footprints(model, pose)
    x0, y0, x1, y1 = pose.plane_rect
    inside = ((nodes[..., 0] >= x0 + margin_m) & (nodes[..., 0] <= x1 - margin_m)
              & (nodes[..., 1] >= y0 + margin_m) & (nodes[..., 1] <= y1 - margin_m))
    inside &= np.isfinite(nodes).all(axis=-1)
    return inside[:-1, :-1] & inside[:-1, 1:] & inside[1:, :-1] & inside[1:, 1:]


# ---------------------------------------------------------------- Sessão


@dataclass
class PoseRecord:
    """Uma captura de campo completo com o tabuleiro: imagem e leituras cruas do ToF."""

    name: str
    jpeg: bytes
    distance_mm: np.ndarray      # (8, 8) crua (ordem do ULD)
    target_status: np.ndarray    # (8, 8) crua
    tof_std_mm: np.ndarray | None = None
    tof_n_valid: np.ndarray | None = None
    tof_samples: int = 1
    image: np.ndarray | None = field(default=None, repr=False)  # RGB, decodificada sob demanda
    detection: Detection | None = field(default=None, repr=False)

    def rgb(self) -> np.ndarray:
        if self.image is None:
            from PIL import Image

            with Image.open(io.BytesIO(self.jpeg)) as im:
                self.image = np.asarray(im.convert("RGB"))
        return self.image

    @classmethod
    def from_frame(cls, name: str, frame) -> "PoseRecord":
        return cls(name, frame.jpeg, frame.distance_mm, frame.target_status, frame.tof_std_mm, frame.tof_n_valid,
                   frame.tof_samples, frame.image)


@dataclass
class Session:
    folder: Path
    spec: BoardSpec = field(default_factory=BoardSpec)
    poses: list[PoseRecord] = field(default_factory=list)
    intrinsics: dict | None = None
    priors: dict | None = None
    board: str | None = None  # placa da sessão (calib_v2: "A" ou "B"); None nas sessões da v1

    @classmethod
    def new(cls, root: Path, spec: BoardSpec, board: str | None = None) -> "Session":
        return cls(root / f"charuco_{datetime.now():%Y%m%d_%H%M%S}", spec, board=board)

    def next_name(self) -> str:
        used = {p.name for p in self.poses}
        k = len(self.poses)
        while f"pose_{k:02d}" in used:
            k += 1
        return f"pose_{k:02d}"

    def save_pose(self, pose: PoseRecord) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / f"{pose.name}.jpg").write_bytes(pose.jpeg)
        extra = {}
        if pose.tof_std_mm is not None:
            extra = {"tof_std_mm": pose.tof_std_mm, "tof_n_valid": pose.tof_n_valid}
        np.savez_compressed(self.folder / f"{pose.name}.npz", distance_mm=pose.distance_mm,
                            target_status=pose.target_status, tof_samples=pose.tof_samples, **extra)
        self.save_index()

    def remove_pose(self, name: str) -> None:
        self.poses = [p for p in self.poses if p.name != name]
        for suffix in (".jpg", ".npz"):
            path = self.folder / f"{name}{suffix}"
            if path.exists():
                path.rename(path.with_name(path.stem + "_removida" + suffix))
        self.save_index()

    def save_index(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        index = {"board": self.spec.to_dict(), "poses": [p.name for p in self.poses],
                 "intrinsics": self.intrinsics, "priors": self.priors, "board_name": self.board,
                 "saved": datetime.now().isoformat(timespec="seconds")}
        (self.folder / "session.json").write_text(json.dumps(index, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path) -> "Session":
        index = json.loads((folder / "session.json").read_text(encoding="utf-8"))
        session = cls(folder, BoardSpec.from_dict(index.get("board", {})), [], index.get("intrinsics"),
                      index.get("priors"), index.get("board_name"))
        for name in index.get("poses", []):
            data = np.load(folder / f"{name}.npz")
            session.poses.append(PoseRecord(
                name, (folder / f"{name}.jpg").read_bytes(), data["distance_mm"], data["target_status"],
                data["tof_std_mm"] if "tof_std_mm" in data else None,
                data["tof_n_valid"] if "tof_n_valid" in data else None,
                int(data["tof_samples"]) if "tof_samples" in data else 1))
        return session


# ---------------------------------------------------------------- Linha de comando


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Reprocessa uma sessão ChArUco salva, ou gera o tabuleiro.")
    parser.add_argument("session", nargs="?", type=Path, help="pasta da sessão (results/charuco_...)")
    parser.add_argument("--board", type=Path, help="gera o tabuleiro neste arquivo (.pdf ou .png)")
    parser.add_argument("--square-mm", type=float, help="lado do quadrado medido na folha (mm)")
    parser.add_argument("--prior", type=float, nargs=3, metavar=("DX", "DY", "DZ"),
                        help="medidas de régua em mm (padrão: as salvas na sessão, ou 0 0 0)")
    args = parser.parse_args()

    if args.board:
        spec = BoardSpec()
        if args.square_mm:
            spec.square_mm = args.square_mm
        save_board_page(spec, args.board)
        print(f"Tabuleiro salvo em {args.board}")
        if not args.session:
            return 0
    if not args.session:
        parser.error("informe a pasta da sessão ou --board")

    import calib_extrinsic as ext

    session = Session.load(args.session)
    if args.square_mm:
        session.spec.square_mm = args.square_mm
    detections = [detect(p.rgb(), session.spec) for p in session.poses]
    for pose, det in zip(session.poses, detections):
        print(f"{pose.name}: {det.count if det else 0} cantos")

    calib = calibrate_intrinsics(detections)
    intr = calib.intrinsics
    print(f"\nCâmera: fx={intr.fx:.1f} (±{calib.std['fx']:.1f})  cx={intr.cx:.1f} cy={intr.cy:.1f}  "
          f"k1={intr.dist[0]:.4f} k2={intr.dist[1]:.4f}  RMS {intr.rms_px:.3f} px  HFoV {intr.hfov_deg:.2f}°"
          + (f"  descartadas: {[session.poses[i].name for i in calib.rejected]}" if calib.rejected else ""))

    priors = ext.Priors(**(session.priors or {}))
    if args.prior:
        priors.dx_mm, priors.dy_mm, priors.dz_mm = args.prior
    observations = ext.build_observations(session.poses, detections, intr, session.spec)
    result = ext.solve(observations, priors, intr)
    print()
    print(ext.format_report(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
