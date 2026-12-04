"""Protocolo serial do firmware de calibração (ver main/usb_link.h).

Comandos (texto, uma linha):  INFO | IDENTIFY | CAPTURE_FULL [n] | CAPTURE_CROP <x> <y> <lado> [n]
                              | BENCH <kB> | STREAM [800|1600] [q] | STOP
(n = leituras do ToF combinadas pela placa: mediana, desvio e contagem de válidas por zona)
Resposta (binária, little-endian), exatamente uma por comando:
    [u32 magic_start] [u16 kind] [u16 status] [u32 payload_len] [payload] [u32 crc32] [u32 magic_end]

Também serve de script mínimo para testar o firmware sem o app:
    python tools/calib_protocol.py info
    python tools/calib_protocol.py full --save results/
    python tools/calib_protocol.py --tof 16 full     # mediana de 16 leituras do ToF
    python tools/calib_protocol.py crop 446 60 1646
    python tools/calib_protocol.py stress 10        # 10 CAPTURE_FULL seguidos
    python tools/calib_protocol.py --port COM7 info
    python tools/calib_protocol.py bench 64 256 1024  # banda do USB, em kB/s
    python tools/calib_protocol.py stream 30 --half   # stream 800x600 por 30 s, com estatísticas

Duas placas (calib_v2: cada uma gravada com .\\build.ps1 -Board A|B; o INFO diz qual é qual):
    python tools/calib_protocol.py detect                    # porta de cada placa
    python tools/calib_protocol.py --board B info            # uma placa, escolhida pelo nome
    python tools/calib_protocol.py --board B identify        # pisca o LED da placa B
    python tools/calib_protocol.py pair 10                   # 10 CAPTURE_FULL simultâneos nas duas
    python tools/calib_protocol.py --port A=COM7,B=COM9 pair # portas dadas à mão

Calibração na NVS da placa (vale também para o app_v2, sem recompilar; blob em app_v2/shared/board_calib.h):
    python tools/calib_protocol.py --board A calib-set ../app_v2/boards/A/board_config.h
    python tools/calib_protocol.py --board A calib-clear     # volta para o board_config.h compilado
"""

from __future__ import annotations

import argparse
import io
import json
import queue
import struct
import sys
import threading
import time
import zlib
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import serial
from serial.tools import list_ports

# Empacotador do blob da calibração: é do app_v2 (dono do formato e dos board_config.h)
APP_V2_TOOLS = Path(__file__).resolve().parents[2] / "app_v2" / "tools"
if str(APP_V2_TOOLS) not in sys.path:
    sys.path.append(str(APP_V2_TOOLS))
import board_calib  # noqa: E402

MAGIC_START = 0xA55AAA55
MAGIC_END = 0x55AA5AA5
HEADER = struct.Struct("<HHI")             # kind, status, payload_len (depois do magic_start)
TRAILER = struct.Struct("<II")             # crc32, magic_end
FRAME_HEADER = struct.Struct("<HHHHHHhHI") # img_w, img_h, win_x, win_y, win_w, win_h, skew_ms, tof_samples, jpeg_len
TOF_ZONES = 64

KIND_INFO = 1
KIND_FRAME = 2
KIND_STREAM_JPEG = 3
KIND_STREAM_TOF = 4
KIND_STREAM_END = 5
KIND_BENCH = 6
KIND_IDENTIFY = 7
KIND_CALIB = 8  # resposta de CALIB_SET/CALIB_CLEAR, sem payload

STREAM_JPEG_HEADER = struct.Struct("<IIHHII")  # frame_id, t_ms, img_w, img_h, total_len, offset
STREAM_TOF_HEADER = struct.Struct("<II")       # tof_id, t_ms
STREAM_END_PAYLOAD = struct.Struct("<III")     # frames, tof_frames, frames_dropped
STREAM_WIDTHS = (1600, 800)

STATUS_OK = 0
STATUS_NAMES = {
    0: "ok",
    1: "ocupado: captura anterior em andamento",
    2: "falha de captura após esgotar as tentativas",
    3: "argumento inválido",
    4: "falta de memória na placa",
    5: "tempo máximo de stream",
    6: "calibração recusada: formato do blob (hex, tamanho, magic ou versão)",
    7: "calibração recusada: CRC do blob",
    8: "calibração recusada: é de outra placa (board_id)",
    9: "calibração recusada: valores fora da faixa (janela fora do sensor, focal <= 0...)",
    10: "falha ao gravar na NVS da placa",
}

DEFAULT_TIMEOUT_S = 15.0
RX_BUFFER_BYTES = 4 * 1024 * 1024
VALID_STATUS = (5, 9)

# USB Serial/JTAG embutido da ESP32-S3
ESPRESSIF_VID = 0x303A


class ProtocolError(Exception):
    """Falha de comunicação ou erro reportado pela placa."""


class ReadTimeout(ProtocolError):
    """O prazo de leitura acabou."""


class BoardError(ProtocolError):
    """A placa respondeu com status de erro."""

    def __init__(self, status: int):
        self.status = status
        super().__init__(f"A placa respondeu com erro {status}: {STATUS_NAMES.get(status, 'status desconhecido')}")


@dataclass
class Frame:
    image: np.ndarray           # (img_h, img_w, 3) uint8 RGB
    jpeg: bytes
    img_w: int
    img_h: int
    window: tuple[int, int, int, int]  # x, y, largura, altura em pixels do sensor
    skew_ms: int
    distance_mm: np.ndarray     # (8, 8) int16, ordem crua do ULD
    target_status: np.ndarray   # (8, 8) uint8, ordem crua do ULD
    tof_samples: int = 1        # leituras combinadas pela placa
    tof_std_mm: np.ndarray | None = None   # (8, 8) float, desvio das leituras válidas (só com tof_samples > 1)
    tof_n_valid: np.ndarray | None = None  # (8, 8) uint8, leituras válidas por zona (só com tof_samples > 1)

    @property
    def valid(self) -> np.ndarray:
        return np.isin(self.target_status, VALID_STATUS)

    def describe(self) -> str:
        x, y, w, h = self.window
        valid = self.valid
        d = self.distance_mm[valid]
        tof = f"{valid.sum()}/64 zonas válidas"
        if d.size:
            tof += f", {d.min()}–{d.max()} mm (mediana {int(np.median(d))})"
        if self.tof_std_mm is not None and valid.any():
            tof += f", {self.tof_samples} leituras, desvio mediano {np.median(self.tof_std_mm[valid]):.1f} mm"
        return (f"{self.img_w}x{self.img_h}, janela {w}x{h} em ({x}, {y}), JPEG {len(self.jpeg) / 1000:.0f} kB, "
                f"defasagem {self.skew_ms:+d} ms, {tof}")


# ---------------------------------------------------------------- Portas


def find_ports() -> tuple[str | None, str | None]:
    """(porta de dados, porta de log). Dados = USB nativo (VID 0x303A); log = a primeira outra porta."""
    ports = sorted(list_ports.comports(), key=lambda p: p.device)
    data = next((p.device for p in ports if p.vid == ESPRESSIF_VID), None)
    log = next((p.device for p in ports if p.vid != ESPRESSIF_VID and p.vid is not None), None)
    return data, log


def open_port(port: str) -> serial.Serial:
    """Abre a porta sem mexer em DTR/RTS, que no USB Serial/JTAG reiniciam a placa."""
    link = serial.Serial()
    link.port = port
    link.baudrate = 115200  # ignorado pelo USB CDC
    link.timeout = 0.2
    link.dtr = False
    link.rts = False
    link.open()
    if hasattr(link, "set_buffer_size"):
        # Windows: o buffer de recepção padrão (4 kB) transborda no stream enquanto um JPEG é decodificado
        link.set_buffer_size(rx_size=RX_BUFFER_BYTES)
    return link


def read_exact(link, count: int, deadline: float) -> bytes:
    """Lê exatamente count bytes ou falha quando o prazo acaba."""
    data = bytearray()
    while len(data) < count:
        if time.monotonic() > deadline:
            raise ReadTimeout(f"Tempo esgotado: chegaram {len(data)} de {count} bytes")
        data += link.read(count - len(data))
    return bytes(data)


# ---------------------------------------------------------------- Respostas


def read_response(link, timeout_s: float) -> tuple[int, int, bytes]:
    """Sincroniza no magic_start e devolve (kind, status, payload), conferindo CRC e magic_end."""
    deadline = time.monotonic() + timeout_s
    magic = struct.pack("<I", MAGIC_START)

    # Qualquer byte antes do magic (resto de uma resposta interrompida, por exemplo) é descartado
    window = bytearray()
    while bytes(window) != magic:
        window += read_exact(link, 1, deadline)
        del window[:-4]

    kind, status, payload_len = HEADER.unpack(read_exact(link, HEADER.size, deadline))
    if payload_len > 8 * 1024 * 1024:
        raise ProtocolError(f"Cabeçalho inconsistente: payload de {payload_len} bytes")
    payload = read_exact(link, payload_len, deadline)
    crc, magic_end = TRAILER.unpack(read_exact(link, TRAILER.size, deadline))

    if magic_end != MAGIC_END:
        raise ProtocolError(f"Fim de resposta inválido (0x{magic_end:08X})")
    if zlib.crc32(payload) != crc:
        raise ProtocolError("CRC não confere: dados corrompidos na transferência")
    return kind, status, payload


def decode_jpeg(jpeg: bytes) -> np.ndarray:
    from PIL import Image

    with Image.open(io.BytesIO(jpeg)) as image:
        return np.asarray(image.convert("RGB"))


def parse_frame(payload: bytes) -> Frame:
    if len(payload) < FRAME_HEADER.size:
        raise ProtocolError(f"Payload de FRAME curto ({len(payload)} bytes)")
    img_w, img_h, win_x, win_y, win_w, win_h, skew_ms, samples, jpeg_len = FRAME_HEADER.unpack_from(payload)
    samples = max(1, samples)  # 0 = firmware da versão 1
    extra = TOF_ZONES * 3 if samples > 1 else 0
    expected = FRAME_HEADER.size + jpeg_len + TOF_ZONES * 2 + TOF_ZONES + extra
    if len(payload) != expected:
        raise ProtocolError(f"Payload de FRAME com {len(payload)} bytes, esperado {expected}")

    offset = FRAME_HEADER.size
    jpeg = payload[offset:offset + jpeg_len]
    offset += jpeg_len
    distance = np.frombuffer(payload, dtype="<i2", count=TOF_ZONES, offset=offset).reshape(8, 8).copy()
    offset += TOF_ZONES * 2
    status = np.frombuffer(payload, dtype=np.uint8, count=TOF_ZONES, offset=offset).reshape(8, 8).copy()
    offset += TOF_ZONES
    std_mm = n_valid = None
    if samples > 1:
        std_mm = np.frombuffer(payload, dtype="<u2", count=TOF_ZONES, offset=offset).reshape(8, 8) / 10.0
        offset += TOF_ZONES * 2
        n_valid = np.frombuffer(payload, dtype=np.uint8, count=TOF_ZONES, offset=offset).reshape(8, 8).copy()

    if not (jpeg.startswith(b"\xff\xd8") and jpeg.endswith(b"\xff\xd9")):
        raise ProtocolError("JPEG truncado (sem SOI/EOI)")
    try:
        image = decode_jpeg(jpeg)
    except Exception as error:  # Pillow levanta vários tipos para JPEG corrompido
        raise ProtocolError(f"JPEG inválido: {error}") from error
    if image.shape[:2] != (img_h, img_w):
        raise ProtocolError(f"JPEG de {image.shape[1]}x{image.shape[0]}, cabeçalho diz {img_w}x{img_h}")

    return Frame(image, jpeg, img_w, img_h, (win_x, win_y, win_w, win_h), skew_ms, distance, status,
                 samples, std_mm, n_valid)


def command(link, line: str, expected_kind: int, timeout_s: float = DEFAULT_TIMEOUT_S) -> bytes:
    """Envia um comando e devolve o payload; status de erro vira BoardError."""
    link.reset_input_buffer()
    link.write(line.encode("ascii") + b"\n")
    link.flush()

    kind, status, payload = read_response(link, timeout_s)
    if kind != expected_kind:
        raise ProtocolError(f"Resposta de tipo {kind}, esperado {expected_kind}")
    if status != STATUS_OK:
        raise BoardError(status)
    return payload


def request_info(link, timeout_s: float = DEFAULT_TIMEOUT_S) -> dict:
    payload = command(link, "INFO", KIND_INFO, timeout_s)
    try:
        return json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ProtocolError(f"INFO com JSON inválido: {error}") from error


def _samples_arg(samples: int) -> str:
    return f" {int(samples)}" if samples > 1 else ""


def capture_full(link, timeout_s: float = DEFAULT_TIMEOUT_S, samples: int = 1) -> Frame:
    return parse_frame(command(link, "CAPTURE_FULL" + _samples_arg(samples), KIND_FRAME, timeout_s))


def capture_crop(link, x: int, y: int, side: int, timeout_s: float = DEFAULT_TIMEOUT_S, samples: int = 1) -> Frame:
    line = f"CAPTURE_CROP {int(x)} {int(y)} {int(side)}" + _samples_arg(samples)
    return parse_frame(command(link, line, KIND_FRAME, timeout_s))


# ---------------------------------------------------------------- Placas A e B (calib_v2)

BOARD_NAMES = ("A", "B")


@dataclass
class BoardInfo:
    """Identidade e calibração em uso numa placa, tiradas do INFO (NVS ou, sem ela, o board_config.h da build)."""

    board_id: int
    board_name: str
    led_rgb: int
    calib_id: int
    version: str
    camera_vflip: int
    camera_hflip: int
    l5cx_vflip: int
    l5cx_hflip: int
    crop_ref: dict           # {w, h, x, y, size}
    has_intrinsics: bool
    intr: tuple              # fx, fy, cx, cy
    dist: tuple              # k1, k2, p1, p2, k3
    has_pose: bool
    pose_r: tuple            # 9, linha a linha
    pose_t: tuple            # 3, metros
    raw: dict

    @property
    def calib_source(self) -> str:
        """"nvs", "firmware" (board_config.h compilado) ou "" (firmware anterior à calibração na NVS)."""
        return str(self.raw.get("calib_source", ""))

    @property
    def calib_store(self) -> bool:
        """O firmware aceita CALIB_SET/CALIB_CLEAR."""
        return bool(self.raw.get("calib_store", False))

    @property
    def calib_fallback(self) -> str:
        return str(self.raw.get("calib_fallback", ""))

    @classmethod
    def from_info(cls, info: dict) -> "BoardInfo":
        if "board_id" not in info or "board_name" not in info:
            raise ProtocolError(f"Firmware {info.get('version', '?')} sem identidade de placa: regrave com o "
                                f"calib_v2 (.\\build.ps1 all -Board A|B)")
        return cls(int(info["board_id"]), str(info["board_name"]), int(info.get("led_rgb", 0)),
                   int(info.get("calib_id", 0)), str(info.get("version", "")),
                   int(info.get("camera_vflip", 0)), int(info.get("camera_hflip", 0)),
                   int(info.get("l5cx_vflip", 0)), int(info.get("l5cx_hflip", 0)), dict(info.get("crop_ref", {})),
                   bool(info.get("has_intrinsics", 0)), tuple(info.get("intr", (0.0,) * 4)),
                   tuple(info.get("dist", (0.0,) * 5)), bool(info.get("has_pose", 0)),
                   tuple(info.get("pose_r", (1, 0, 0, 0, 1, 0, 0, 0, 1))), tuple(info.get("pose_t", (0.0,) * 3)),
                   info)

    @property
    def led_hex(self) -> str:
        return f"#{self.led_rgb & 0xFFFFFF:06x}"

    def defines(self) -> dict:
        """Calibração em uso na placa no formato dos defines do board_config.h (os mesmos nomes do bloco CALIB,
        mais BOARD_ID, BOARD_NAME e BOARD_LED_RGB), para as funções de calib_geometry."""
        c = self.crop_ref
        return {
            "BOARD_ID": self.board_id, "BOARD_NAME": self.board_name, "BOARD_LED_RGB": self.led_rgb,
            "BOARD_CALIB_ID": self.calib_id,
            "CROP_REF_WIDTH": int(c.get("w", 0)), "CROP_REF_HEIGHT": int(c.get("h", 0)),
            "CROP_REF_SIZE": int(c.get("size", 0)), "CROP_REF_X": int(c.get("x", 0)), "CROP_REF_Y": int(c.get("y", 0)),
            "CAMERA_VFLIP": self.camera_vflip, "CAMERA_HFLIP": self.camera_hflip,
            "L5CX_VFLIP": self.l5cx_vflip, "L5CX_HFLIP": self.l5cx_hflip,
            "BOARD_HAS_INTRINSICS": int(self.has_intrinsics),
            "BOARD_INTR_FX": float(self.intr[0]), "BOARD_INTR_FY": float(self.intr[1]),
            "BOARD_INTR_CX": float(self.intr[2]), "BOARD_INTR_CY": float(self.intr[3]),
            "BOARD_INTR_DIST": [float(v) for v in self.dist],
            "BOARD_HAS_POSE": int(self.has_pose),
            "BOARD_POSE_R": [float(v) for v in self.pose_r], "BOARD_POSE_T_M": [float(v) for v in self.pose_t],
        }

    def describe(self) -> str:
        c = self.crop_ref
        source = {"nvs": " (NVS)", "firmware": " (board_config.h)"}.get(self.calib_source, "")
        return (f"placa {self.board_name} ({self.version}), calibração {self.calib_id}{source}, recorte "
                f"{c.get('size')} em ({c.get('x')}, {c.get('y')}), flips câmera {self.camera_vflip}/"
                f"{self.camera_hflip}, ToF {self.l5cx_vflip}/{self.l5cx_hflip}, intrínsecos "
                f"{'sim' if self.has_intrinsics else 'não'}, pose {'sim' if self.has_pose else 'não'}")


def request_board_info(link, timeout_s: float = 3.0) -> BoardInfo:
    return BoardInfo.from_info(request_info(link, timeout_s))


def identify(link, timeout_s: float = 2.0) -> None:
    """Pisca o LED da placa (STATUS_LED_IDENTIFY_MS)."""
    command(link, "IDENTIFY", KIND_IDENTIFY, timeout_s)


def calib_set(link, blob: bytes, timeout_s: float = 5.0) -> BoardInfo:
    """Grava a calibração (blob de board_calib.pack) na NVS da placa; devolve o INFO depois da gravação."""
    try:
        board_calib.unpack(blob)  # confere antes de mandar
    except board_calib.CalibError as error:
        raise ProtocolError(f"Blob de calibração inválido: {error}") from error
    command(link, f"CALIB_SET {blob.hex()}", KIND_CALIB, timeout_s)
    return request_board_info(link, timeout_s)


def calib_clear(link, timeout_s: float = 5.0) -> BoardInfo:
    """Apaga a calibração da NVS (a placa volta ao board_config.h compilado); devolve o INFO depois."""
    command(link, "CALIB_CLEAR", KIND_CALIB, timeout_s)
    return request_board_info(link, timeout_s)


def calib_blob_from_defines(defines: dict) -> bytes:
    """Blob da calibração a partir dos valores no formato dos defines (BOARD_ID + bloco CALIB), sem arquivo."""
    try:
        return board_calib.pack(board_calib.calib_from_defines(defines))
    except board_calib.CalibError as error:
        raise ProtocolError(f"Calibração inválida: {error}") from error


def calib_blob_from_board_config(path) -> bytes:
    """Blob da calibração de um app_v2/boards/<placa>/board_config.h."""
    try:
        return board_calib.pack(board_calib.calib_from_board_config(path))
    except board_calib.CalibError as error:
        raise ProtocolError(f"{path}: {error}") from error


def list_data_ports() -> list[str]:
    """Todas as portas USB Serial/JTAG da Espressif (uma por placa), em ordem de nome."""
    return sorted(p.device for p in list_ports.comports() if p.vid == ESPRESSIF_VID)


@dataclass
class DetectedBoard:
    port: str
    info: BoardInfo


def detect_boards(ports: list[str] | None = None, timeout_s: float = 3.0, opener=None
                  ) -> tuple[dict[str, DetectedBoard], dict[str, str]]:
    """Manda STOP e INFO em cada porta e devolve ({nome da placa: DetectedBoard}, {porta: erro}).

    Duas portas com a mesma placa são erro: as duas foram gravadas com o mesmo -Board.
    `opener(port)` abre a porta (padrão: open_port); os testes passam um link falso.
    """
    opener = opener or open_port
    ports = list_data_ports() if ports is None else list(ports)
    found: dict[str, DetectedBoard] = {}
    errors: dict[str, str] = {}
    for port in ports:
        try:
            link = opener(port)
        except (serial.SerialException, OSError) as error:
            errors[port] = f"não abriu: {error}"
            continue
        try:
            stop_stream(link, 1.0)
            info = request_board_info(link, timeout_s)
        except ProtocolError as error:
            errors[port] = str(error)
            continue
        finally:
            link.close()
        if info.board_name in found:
            raise ProtocolError(f"{found[info.board_name].port} e {port} são as duas a placa {info.board_name}: "
                                f"grave uma delas com o outro -Board")
        found[info.board_name] = DetectedBoard(port, info)
    return found, errors


@dataclass
class PairCapture:
    frames: dict[str, Frame]
    errors: dict[str, Exception]
    sent_at: dict[str, float]     # time.perf_counter() do envio de cada comando
    elapsed_s: float

    @property
    def complete(self) -> bool:
        return not self.errors and len(self.frames) >= 2

    @property
    def send_skew_ms(self) -> float | None:
        if len(self.sent_at) < 2:
            return None
        values = list(self.sent_at.values())
        return (max(values) - min(values)) * 1000.0


def capture_full_pair(links: dict[str, object], timeout_s: float = DEFAULT_TIMEOUT_S, samples: int = 1,
                      line: str | None = None) -> PairCapture:
    """CAPTURE_FULL nas placas ao mesmo tempo: uma thread por placa, com uma barreira antes do envio.

    Não há disparo sincronizado por hardware: as fotos saem com dezenas de ms de diferença, então o tabuleiro
    precisa estar parado. Uma placa com erro não invalida as outras (o resultado diz quem falhou).
    """
    line = line or ("CAPTURE_FULL" + _samples_arg(samples))
    barrier = threading.Barrier(len(links))
    frames: dict[str, Frame] = {}
    errors: dict[str, Exception] = {}
    sent_at: dict[str, float] = {}
    lock = threading.Lock()

    def worker(name, link):
        try:
            barrier.wait(5.0)
            link.reset_input_buffer()
            with lock:
                sent_at[name] = time.perf_counter()
            link.write(line.encode("ascii") + b"\n")
            link.flush()
            kind, status, payload = read_response(link, timeout_s)
            if kind != KIND_FRAME:
                raise ProtocolError(f"Resposta de tipo {kind}, esperado {KIND_FRAME}")
            if status != STATUS_OK:
                raise BoardError(status)
            frame = parse_frame(payload)
            with lock:
                frames[name] = frame
        except (ProtocolError, serial.SerialException, threading.BrokenBarrierError, OSError) as error:
            with lock:
                errors[name] = error

    started = time.perf_counter()
    threads = [threading.Thread(target=worker, args=item, daemon=True, name=f"pair-{item[0]}")
               for item in links.items()]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout_s + 10.0)
    for name in links:
        if name not in frames and name not in errors:
            errors[name] = ReadTimeout(f"Placa {name} não respondeu")
    return PairCapture(frames, errors, sent_at, time.perf_counter() - started)


# ---------------------------------------------------------------- Banda e stream


def bench(link, kb: int, timeout_s: float = DEFAULT_TIMEOUT_S) -> float:
    """Pede kb·1024 bytes à placa e devolve a taxa em kB/s (do envio do comando ao fim da resposta)."""
    started = time.monotonic()
    payload = command(link, f"BENCH {int(kb)}", KIND_BENCH, timeout_s)
    elapsed = time.monotonic() - started
    if len(payload) != kb * 1024:
        raise ProtocolError(f"BENCH com {len(payload)} bytes, esperado {kb * 1024}")
    return len(payload) / 1000 / max(elapsed, 1e-6)


@dataclass
class StreamImage:
    image: np.ndarray | None  # (img_h, img_w, 3) uint8 RGB; None até decodificar
    jpeg: bytes
    frame_id: int
    t_ms: int          # instante do quadro, relógio da placa
    img_w: int
    img_h: int


@dataclass
class StreamTof:
    tof_id: int
    t_ms: int
    distance_mm: np.ndarray    # (8, 8) int16, ordem crua do ULD
    target_status: np.ndarray  # (8, 8) uint8, ordem crua do ULD

    @property
    def valid(self) -> np.ndarray:
        return np.isin(self.target_status, VALID_STATUS)


@dataclass
class StreamEnd:
    status: int
    frames: int
    tof_frames: int
    frames_dropped: int

    def describe(self) -> str:
        reason = "STOP" if self.status == STATUS_OK else STATUS_NAMES.get(self.status, f"status {self.status}")
        return (f"stream encerrado ({reason}): {self.frames} quadros, {self.tof_frames} leituras do ToF, "
                f"{self.frames_dropped} quadros descartados na placa")


class StreamAssembler:
    """Remonta os pacotes do stream. Um pedaço fora de ordem descarta o JPEG incompleto (conta em errors).

    Com decode=False o JPEG sai sem decodificar (image=None), para quem lê a porta não atrasar a leitura;
    decode() faz a decodificação depois, em outra thread.
    """

    def __init__(self, decode: bool = True):
        self.decode_now = decode
        self.errors = 0
        self.error_log: deque[str] = deque(maxlen=20)  # motivos dos últimos erros
        self._lock = threading.Lock()
        self._frame_id: int | None = None
        self._buffer = bytearray()

    def error(self, reason: str) -> None:
        with self._lock:
            self.errors += 1
            self.error_log.append(reason)

    def decode(self, item: StreamImage) -> bool:
        try:
            image = decode_jpeg(item.jpeg)
        except Exception as exc:  # Pillow levanta vários tipos para JPEG corrompido
            self.error(f"quadro {item.frame_id}: JPEG inválido ({exc})")
            return False
        if image.shape[:2] != (item.img_h, item.img_w):
            self.error(f"quadro {item.frame_id} de {image.shape[1]}x{image.shape[0]}, "
                       f"esperado {item.img_w}x{item.img_h}")
            return False
        item.image = image
        return True

    def feed(self, kind: int, status: int, payload: bytes) -> StreamImage | StreamTof | StreamEnd | None:
        if kind == KIND_STREAM_TOF:
            if len(payload) != STREAM_TOF_HEADER.size + TOF_ZONES * 3:
                self.error(f"STREAM_TOF com {len(payload)} bytes")
                return None
            tof_id, t_ms = STREAM_TOF_HEADER.unpack_from(payload)
            offset = STREAM_TOF_HEADER.size
            distance = np.frombuffer(payload, dtype="<i2", count=TOF_ZONES, offset=offset).reshape(8, 8).copy()
            status_grid = np.frombuffer(payload, dtype=np.uint8, count=TOF_ZONES,
                                        offset=offset + TOF_ZONES * 2).reshape(8, 8).copy()
            return StreamTof(tof_id, t_ms, distance, status_grid)

        if kind == KIND_STREAM_END:
            counters = STREAM_END_PAYLOAD.unpack(payload) if len(payload) == STREAM_END_PAYLOAD.size else (0, 0, 0)
            return StreamEnd(status, *counters)

        if kind != KIND_STREAM_JPEG or len(payload) < STREAM_JPEG_HEADER.size:
            self.error(f"pacote inesperado (tipo {kind}, {len(payload)} bytes)")
            return None

        frame_id, t_ms, img_w, img_h, total_len, offset = STREAM_JPEG_HEADER.unpack_from(payload)
        data = payload[STREAM_JPEG_HEADER.size:]
        if offset == 0:
            if self._frame_id is not None:
                self.error(f"quadro {self._frame_id} incompleto")
            self._frame_id, self._buffer = frame_id, bytearray()
        elif frame_id != self._frame_id or offset != len(self._buffer):
            if self._frame_id is not None:
                self.error(f"quadro {frame_id}: pedaço em {offset}, esperado {len(self._buffer)}")
            self._frame_id, self._buffer = None, bytearray()
            return None
        self._buffer += data
        if len(self._buffer) < total_len:
            return None

        jpeg = bytes(self._buffer)
        self._frame_id, self._buffer = None, bytearray()
        if len(jpeg) != total_len:
            self.error(f"quadro {frame_id} com {len(jpeg)} bytes, esperado {total_len}")
            return None
        item = StreamImage(None, jpeg, frame_id, t_ms, img_w, img_h)
        if self.decode_now and not self.decode(item):
            return None
        return item


def stop_stream(link, timeout_s: float = 2.0) -> StreamEnd | None:
    """Envia STOP e descarta o que chegar até o STREAM_END (encerra um stream que tenha sobrado)."""
    link.write(b"STOP\n")
    link.flush()
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            kind, status, payload = read_response(link, max(0.05, deadline - time.monotonic()))
        except ReadTimeout:
            return None
        except ProtocolError:
            continue
        if kind == KIND_STREAM_END:
            result = StreamAssembler().feed(kind, status, payload)
            return result if isinstance(result, StreamEnd) else None
    return None


class StreamStats:
    """Taxas numa janela deslizante, para mostrar no app e na linha de comando."""

    def __init__(self, window_s: float = 3.0):
        self.window_s = window_s
        self.started = time.monotonic()
        self.images: deque[tuple[float, int]] = deque()  # (instante no PC, bytes)
        self.tofs: deque[float] = deque()
        self.last_tof_t_ms: int | None = None
        self.skew_ms: int | None = None

    def _trim(self, now: float) -> None:
        while self.images and now - self.images[0][0] > self.window_s:
            self.images.popleft()
        while self.tofs and now - self.tofs[0] > self.window_s:
            self.tofs.popleft()

    def add_image(self, image: StreamImage) -> None:
        self.images.append((time.monotonic(), len(image.jpeg)))
        if self.last_tof_t_ms is not None:
            self.skew_ms = self.last_tof_t_ms - image.t_ms

    def add_tof(self, tof: StreamTof) -> None:
        self.tofs.append(time.monotonic())
        self.last_tof_t_ms = tof.t_ms

    def rates(self) -> tuple[float, float, float]:
        """(quadros/s, leituras do ToF/s, kB/s de imagem)"""
        now = time.monotonic()
        self._trim(now)
        span = max(1e-3, min(self.window_s, now - self.started))
        return len(self.images) / span, len(self.tofs) / span, sum(b for _, b in self.images) / 1000 / span

    def describe(self) -> str:
        fps, tof_hz, kbps = self.rates()
        skew = f" · ToF − imagem {self.skew_ms:+d} ms" if self.skew_ms is not None else ""
        return f"imagem {fps:.1f} q/s · ToF {tof_hz:.1f} Hz · {kbps:.0f} kB/s{skew}"


class _LatestDecoder:
    """Decodifica numa thread própria sempre o JPEG mais recente; os que chegam antes de ela terminar são
    pulados (dropped). Quem entrega os quadros nunca espera a decodificação."""

    def __init__(self, assembler: StreamAssembler, on_image):
        self.assembler, self.on_image = assembler, on_image
        self.dropped = 0
        self._pending: StreamImage | None = None
        self._open = True
        self._ready = threading.Condition()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def put(self, item: StreamImage) -> None:
        with self._ready:
            if self._pending is not None:
                self.dropped += 1
            self._pending = item
            self._ready.notify()

    def close(self, timeout_s: float = 2.0) -> None:
        with self._ready:
            self._open = False
            self._ready.notify()
        if self._thread.is_alive():
            self._thread.join(timeout_s)

    def _loop(self) -> None:
        while True:
            with self._ready:
                while self._pending is None and self._open:
                    self._ready.wait()
                item, self._pending = self._pending, None
            if item is None:
                return
            if self.assembler.decode(item):
                self.on_image(item)


class StreamReader(threading.Thread):
    """Inicia o stream numa porta já aberta e entrega imagens, leituras do ToF e o fim por callbacks.

    on_tof(StreamTof) e on_end(StreamEnd | None, erro: str | None) são chamados nesta thread, que só lê a porta.
    Com decode=True, on_image(StreamImage) é chamado na thread de decodificação (_LatestDecoder); com
    decode=False, nesta thread, com image=None.

    Ler devagar perde bytes no driver serial do Windows (bastam 20 ms parado): num processo com interface,
    use StreamProcess, que roda este leitor num processo próprio.
    """

    READ_TIMEOUT_S = 2.0
    MAX_TIMEOUTS = 3  # o primeiro quadro demora pelo ajuste da câmera (cerca de 2 s); o ToF vem antes

    def __init__(self, link, on_image, on_tof, on_end, width: int = 1600, quality: int | None = None,
                 decode: bool = True):
        super().__init__(daemon=True)
        self.link = link
        self.on_image, self.on_tof, self.on_end = on_image, on_tof, on_end
        self.line = stream_command(width, quality)
        self.assembler = StreamAssembler(decode=False)
        self.decoder = _LatestDecoder(self.assembler, on_image) if decode else None
        self._stop_requested = threading.Event()

    @property
    def errors(self) -> int:
        return self.assembler.errors

    @property
    def host_dropped(self) -> int:
        return self.decoder.dropped if self.decoder else 0

    def run(self) -> None:
        end, error = None, None
        if self.decoder:
            self.decoder.start()
        try:
            self.link.reset_input_buffer()
            self.link.write(self.line.encode("ascii") + b"\n")
            self.link.flush()
            timeouts = 0
            while True:
                try:
                    kind, status, payload = read_response(self.link, self.READ_TIMEOUT_S)
                except ReadTimeout:
                    timeouts += 1
                    if self._stop_requested.is_set() or timeouts >= self.MAX_TIMEOUTS:
                        if not self._stop_requested.is_set():
                            error = "a placa parou de enviar"
                        break
                    continue
                except ProtocolError as exc:
                    self.assembler.error(str(exc))  # CRC ou fim inválido: o próximo pacote ressincroniza
                    continue
                timeouts = 0
                item = self.assembler.feed(kind, status, payload)
                if isinstance(item, StreamImage):
                    if self.decoder:
                        self.decoder.put(item)
                    else:
                        self.on_image(item)
                elif isinstance(item, StreamTof):
                    self.on_tof(item)
                elif isinstance(item, StreamEnd):
                    end = item
                    break
        except (serial.SerialException, OSError) as exc:
            error = str(exc)
        if self.decoder:
            self.decoder.close()
        if end is not None and end.status != STATUS_OK and error is None:
            error = STATUS_NAMES.get(end.status, f"status {end.status}")
        self.on_end(end, error)

    def stop(self, timeout_s: float = 3.0) -> None:
        """Pede o fim do stream e espera o STREAM_END (a placa termina o pedaço e o quadro em andamento)."""
        if not self._stop_requested.is_set():
            self._stop_requested.set()
            try:
                self.link.write(b"STOP\n")
                self.link.flush()
            except (serial.SerialException, OSError):
                pass
        if self.is_alive() and threading.current_thread() is not self:
            self.join(timeout_s)


def stream_command(width: int = 1600, quality: int | None = None) -> str:
    if width not in STREAM_WIDTHS:
        raise ValueError(f"Largura do stream deve ser uma de {STREAM_WIDTHS}")
    return f"STREAM {width}" + (f" {int(quality)}" if quality is not None else "")


def _stream_child(port: str, width: int, quality: int | None, out, stop_event) -> None:
    """Processo do StreamProcess: abre a porta, lê sem decodificar e repassa tudo pela fila out."""
    try:
        link = open_port(port)
    except serial.SerialException as exc:
        out.put(("end", None, f"não foi possível abrir {port}: {exc}", 0, []))
        return
    with link:
        stop_stream(link, 1.0)  # stream que tenha sobrado
        reader = None

        def on_end(end, error):
            out.put(("end", end, error, reader.errors, list(reader.assembler.error_log)))

        reader = StreamReader(link, lambda item: out.put(("image", item)), lambda item: out.put(("tof", item)),
                              on_end, width, quality, decode=False)
        reader.start()
        while reader.is_alive():
            if stop_event.wait(0.1):
                reader.stop()
        reader.join(3.0)


class StreamProcess:
    """Mesmos callbacks do StreamReader, com a leitura da porta num processo próprio: a interface (matplotlib,
    Tk) pode segurar o GIL à vontade sem a leitura parar. A porta não pode estar aberta neste processo.

    on_image (na thread de decodificação) e on_tof, on_end (na thread que recebe do processo).
    """

    def __init__(self, port: str, on_image, on_tof, on_end, width: int = 1600, quality: int | None = None):
        import multiprocessing

        self.port = port
        self.on_image, self.on_tof, self.on_end = on_image, on_tof, on_end
        self.line = stream_command(width, quality)
        self.assembler = StreamAssembler(decode=False)  # só decodifica e guarda os motivos de erro
        self.decoder = _LatestDecoder(self.assembler, on_image)
        self.remote_errors = 0
        context = multiprocessing.get_context("spawn")
        self._queue = context.Queue()
        self._stop_event = context.Event()
        self._process = context.Process(target=_stream_child, args=(port, width, quality, self._queue,
                                                                      self._stop_event), daemon=True)
        self._receiver = threading.Thread(target=self._receive, daemon=True)

    @property
    def errors(self) -> int:
        return self.remote_errors + self.assembler.errors

    @property
    def host_dropped(self) -> int:
        return self.decoder.dropped

    @property
    def error_log(self) -> list[str]:
        return list(self.assembler.error_log)

    def start(self) -> None:
        self._process.start()
        self.decoder.start()
        self._receiver.start()

    def is_alive(self) -> bool:
        return self._receiver.is_alive()

    def _receive(self) -> None:
        end, error = None, None
        while True:
            try:
                message = self._queue.get(timeout=0.5)
            except queue.Empty:
                if not self._process.is_alive():
                    error = "o processo do stream terminou sem resposta"
                    break
                continue
            if message[0] == "image":
                self.decoder.put(message[1])
            elif message[0] == "tof":
                self.on_tof(message[1])
            elif message[0] == "end":
                _, end, error, self.remote_errors, reasons = message
                for reason in reasons:
                    self.assembler.error_log.append(reason)
                break
        self.decoder.close()
        self._process.join(3.0)
        self.on_end(end, error)

    def stop(self, timeout_s: float = 4.0) -> None:
        """Pede o fim do stream e espera o STREAM_END."""
        self._stop_event.set()
        if self._receiver.is_alive() and threading.current_thread() is not self._receiver:
            self._receiver.join(timeout_s)


# ---------------------------------------------------------------- Linha de comando


def save_frame(frame: Frame, folder: Path, prefix: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    base = folder / f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}"
    base.with_suffix(".jpg").write_bytes(frame.jpeg)
    np.savez_compressed(base.with_suffix(".npz"), distance_mm=frame.distance_mm, target_status=frame.target_status,
                        window=np.array(frame.window), skew_ms=frame.skew_ms)
    return base


def run_stream_cli(port: str, seconds: float, width: int, quality: int | None) -> int:
    stats = StreamStats()
    done = threading.Event()
    outcome: dict = {}

    def on_end(end, error):
        outcome.update(end=end, error=error)
        done.set()

    reader = StreamProcess(port, stats.add_image, stats.add_tof, on_end, width, quality)
    started = time.monotonic()
    reader.start()
    try:
        while not done.wait(1.0):
            elapsed = time.monotonic() - started
            print(f"{elapsed:5.1f} s  {stats.describe()}  (erros {reader.errors})")
            if elapsed >= seconds:
                stop_started = time.monotonic()
                reader.stop()
                print(f"STOP confirmado em {time.monotonic() - stop_started:.2f} s")
                break
    except KeyboardInterrupt:
        reader.stop()
    done.wait(4.0)
    end, error = outcome.get("end"), outcome.get("error")
    if end:
        print(end.describe())
    if error:
        print(f"Erro: {error}", file=sys.stderr)
    print(f"Erros de recepção: {reader.errors}; quadros pulados no PC: {reader.host_dropped}")
    for reason in reader.error_log:
        print(f"  {reason}")
    return 1 if error or reader.errors else 0


def parse_port_args(values: list[str] | None) -> tuple[dict[str, str], list[str]]:
    """--port COM7 | --port A=COM7 B=COM9 -> ({nome: porta}, [portas sem nome])."""
    named: dict[str, str] = {}
    plain: list[str] = []
    for value in (v.strip() for item in values or [] for v in item.split(",") if v.strip()):
        name, sep, port = value.partition("=")
        if sep:
            if name.upper() not in BOARD_NAMES:
                raise ProtocolError(f"Placa desconhecida em --port {value!r} (placas: {', '.join(BOARD_NAMES)})")
            named[name.upper()] = port
        else:
            plain.append(value)
    return named, plain


def choose_port(named: dict[str, str], plain: list[str], board: str | None) -> str:
    """Porta de um comando de uma placa só."""
    if board:
        if board in named:
            return named[board]
        found, _ = detect_boards(plain or None)
        if board not in found:
            raise ProtocolError(f"Placa {board} não encontrada (achadas: {', '.join(found) or 'nenhuma'})")
        return found[board].port
    if plain:
        return plain[0]
    if named:
        return next(iter(named.values()))
    ports = list_data_ports()
    if not ports:
        raise ProtocolError("Nenhuma porta da Espressif encontrada; informe --port.")
    if len(ports) > 1:
        print(f"Várias placas ({', '.join(ports)}); usando {ports[0]}. Escolha com --board ou --port.",
              file=sys.stderr)
    return ports[0]


def run_detect(ports: list[str] | None, timeout_s: float) -> int:
    found, errors = detect_boards(ports, min(timeout_s, 3.0))
    for name in sorted(found):
        board = found[name]
        print(f"{name}: {board.port}  {board.info.describe()}")
    for port, error in errors.items():
        print(f"{port}: {error}", file=sys.stderr)
    return 0 if found else 1


def run_pair(named: dict[str, str], plain: list[str], count: int, timeout_s: float, samples: int,
             save: Path | None) -> int:
    if len(named) < 2:
        found, errors = detect_boards(plain or None)
        for port, error in errors.items():
            print(f"{port}: {error}", file=sys.stderr)
        named = {**{n: b.port for n, b in found.items()}, **named}
    if len(named) < 2:
        print(f"São precisas duas placas (achadas: {', '.join(named) or 'nenhuma'})", file=sys.stderr)
        return 1
    links = {}
    try:
        for name in sorted(named):
            links[name] = open_port(named[name])
        failures = 0
        for index in range(count):
            result = capture_full_pair(links, timeout_s, samples)
            parts = []
            for name in sorted(links):
                if name in result.frames:
                    parts.append(f"{name}: {result.frames[name].describe()}")
                else:
                    parts.append(f"{name}: erro {result.errors[name]}")
            failures += 0 if result.complete else 1
            print(f"[{index + 1}/{count}] {result.elapsed_s:.1f} s, envios a {result.send_skew_ms:.1f} ms")
            for part in parts:
                print(f"    {part}")
            if save and result.complete:
                for name, frame in result.frames.items():
                    save_frame(frame, save, f"pair{index:02d}_{name}")
        print(f"{count - failures} de {count} pares sem falha")
        return 1 if failures else 0
    except (ProtocolError, serial.SerialException) as error:
        print(f"Erro: {error}", file=sys.stderr)
        return 1
    finally:
        for link in links.values():
            link.close()


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")  # console do Windows sem UTF-8
    parser = argparse.ArgumentParser(description="Teste mínimo do firmware de calibração.")
    parser.add_argument("--port", action="append", metavar="PORTA",
                        help="porta de dados (padrão: detecta pelo VID da Espressif); com duas placas, "
                             "--port A=COMx --port B=COMy (ou A=COMx,B=COMy)")
    parser.add_argument("--board", choices=BOARD_NAMES, help="usa a placa com esse nome (pelo INFO)")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S)
    parser.add_argument("--save", type=Path, help="pasta onde salvar JPEG e zonas")
    parser.add_argument("--tof", type=int, default=1, help="leituras do ToF combinadas pela placa (padrão: 1)")
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("info")
    sub.add_parser("detect")
    sub.add_parser("identify")
    calib_set_cmd = sub.add_parser("calib-set", help="grava na NVS da placa a calibração de um board_config.h")
    calib_set_cmd.add_argument("board_config", type=Path)
    sub.add_parser("calib-clear", help="apaga a calibração da NVS (volta ao board_config.h compilado)")
    pair_cmd = sub.add_parser("pair")
    pair_cmd.add_argument("count", type=int, nargs="?", default=1)
    sub.add_parser("full")
    crop = sub.add_parser("crop")
    crop.add_argument("x", type=int)
    crop.add_argument("y", type=int)
    crop.add_argument("side", type=int)
    stress = sub.add_parser("stress")
    stress.add_argument("count", type=int, nargs="?", default=10)
    bench_cmd = sub.add_parser("bench")
    bench_cmd.add_argument("sizes", type=int, nargs="*", default=[64, 256, 1024], help="tamanhos em kB")
    stream_cmd = sub.add_parser("stream")
    stream_cmd.add_argument("seconds", type=float, nargs="?", default=20.0)
    stream_cmd.add_argument("--half", action="store_true", help="800x600 em vez de 1600x1200")
    stream_cmd.add_argument("--quality", type=int, help="qualidade do JPEG (5 a 30)")
    args = parser.parse_args()

    try:
        named, ports = parse_port_args(args.port)
        if args.action == "detect":
            return run_detect(ports or None, args.timeout)
        if args.action == "pair":
            return run_pair(named, ports, args.count, args.timeout, args.tof, args.save)
        port = choose_port(named, ports, args.board)
    except ProtocolError as error:
        print(f"Erro: {error}", file=sys.stderr)
        return 1

    try:
        link = open_port(port)
    except serial.SerialException as error:
        print(f"Erro: {error}", file=sys.stderr)
        return 1

    with link:
        try:
            if args.action in ("info", "bench", "stream"):
                leftover = stop_stream(link)  # stream que tenha sobrado de outra sessão
                if leftover and leftover.frames:
                    print(f"Stream anterior encerrado: {leftover.describe()}")
            if args.action == "info":
                info = request_info(link, args.timeout)
                print(json.dumps(info, indent=2))
                if "board_name" in info:
                    print(BoardInfo.from_info(info).describe())
            elif args.action == "identify":
                identify(link)
                print(f"IDENTIFY enviado para {port}")
            elif args.action in ("calib-set", "calib-clear"):
                stop_stream(link)
                before = request_board_info(link, args.timeout)
                if not before.calib_store:
                    raise ProtocolError(f"Firmware {before.version} sem CALIB_SET: regrave o calib_v2")
                if args.action == "calib-set":
                    info = calib_set(link, calib_blob_from_board_config(args.board_config))
                else:
                    info = calib_clear(link)
                print(f"Antes:  {before.describe()}")
                print(f"Depois: {info.describe()}")
            elif args.action == "bench":
                for kb in args.sizes:
                    print(f"BENCH {kb} kB: {bench(link, kb, args.timeout):.0f} kB/s")
            elif args.action == "stream":
                link.close()  # o stream abre a porta no próprio processo
                return run_stream_cli(port, args.seconds, 800 if args.half else 1600, args.quality)
            elif args.action in ("full", "crop"):
                started = time.monotonic()
                if args.action == "full":
                    frame = capture_full(link, args.timeout, args.tof)
                else:
                    frame = capture_crop(link, args.x, args.y, args.side, args.timeout, args.tof)
                print(f"{frame.describe()}  ({time.monotonic() - started:.1f} s)")
                print("distance_mm (crua):")
                print(frame.distance_mm)
                if frame.tof_std_mm is not None:
                    print(f"desvio das {frame.tof_samples} leituras (mm):")
                    print(np.round(frame.tof_std_mm, 1))
                    print("leituras válidas por zona:")
                    print(frame.tof_n_valid)
                if args.save:
                    print(f"salvo em {save_frame(frame, args.save, args.action)}.*")
            else:
                failures = 0
                for index in range(args.count):
                    started = time.monotonic()
                    try:
                        frame = capture_full(link, args.timeout, args.tof)
                        print(f"[{index + 1}/{args.count}] {frame.describe()}  ({time.monotonic() - started:.1f} s)")
                    except ProtocolError as error:
                        failures += 1
                        print(f"[{index + 1}/{args.count}] Erro: {error}", file=sys.stderr)
                print(f"{args.count - failures} de {args.count} capturas sem falha")
                return 1 if failures else 0
        except (ProtocolError, serial.SerialException) as error:
            print(f"Erro: {error}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
