"""Testes do framing do protocolo com uma placa simulada (pytest tools/test_calib_protocol.py)."""

import io
import json
import struct
import zlib

import numpy as np
import pytest

import calib_protocol as p


def response(kind: int, status: int, payload: bytes, crc: int | None = None) -> bytes:
    crc = zlib.crc32(payload) if crc is None else crc
    return (struct.pack("<IHHI", p.MAGIC_START, kind, status, len(payload)) + payload
            + struct.pack("<II", crc, p.MAGIC_END))


def jpeg_bytes(w: int, h: int) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (w, h), (10, 120, 200)).save(buffer, "JPEG", quality=80)
    return buffer.getvalue()


def frame_payload(w=160, h=120, window=(0, 0, 2560, 1920), skew=-12) -> bytes:
    jpeg = jpeg_bytes(w, h)
    distance = np.arange(64, dtype="<i2") + 400
    status = np.full(64, 5, np.uint8)
    status[0] = 255
    return (struct.pack("<HHHHHHhHI", w, h, *window, skew, 0, len(jpeg)) + jpeg
            + distance.tobytes() + status.tobytes())


class FakeLink:
    def __init__(self, data: bytes):
        self.rx = io.BytesIO(data)
        self.sent = b""

    def read(self, count):
        return self.rx.read(count)

    def write(self, data):
        self.sent += data

    def flush(self):
        pass

    def reset_input_buffer(self):
        pass


def test_info():
    info = {"sensor_w": 2560, "camera_vflip": 1}
    link = FakeLink(b"lixo" + response(p.KIND_INFO, 0, json.dumps(info).encode()))
    assert p.request_info(link, 1) == info
    assert link.sent == b"INFO\n"


def test_frame():
    link = FakeLink(response(p.KIND_FRAME, 0, frame_payload()))
    frame = p.capture_crop(link, 446, 60, 1646, 1)
    assert link.sent == b"CAPTURE_CROP 446 60 1646\n"
    assert frame.image.shape == (120, 160, 3)
    assert frame.window == (0, 0, 2560, 1920)
    assert frame.skew_ms == -12
    assert frame.distance_mm[0, 1] == 401 and frame.distance_mm[7, 7] == 463
    assert frame.valid.sum() == 63 and not frame.valid[0, 0]


def test_errors():
    with pytest.raises(p.BoardError) as error:
        p.capture_full(FakeLink(response(p.KIND_FRAME, 1, b"")), 1)
    assert error.value.status == 1
    with pytest.raises(p.ProtocolError, match="CRC"):
        p.capture_full(FakeLink(response(p.KIND_FRAME, 0, frame_payload(), crc=1)), 1)
    truncated = bytearray(frame_payload())
    truncated[-64 - 128 - 1] = 0  # último byte do JPEG (EOI)
    with pytest.raises(p.ProtocolError, match="truncado"):
        p.capture_full(FakeLink(response(p.KIND_FRAME, 0, bytes(truncated))), 1)
    with pytest.raises(p.ProtocolError, match="Tempo esgotado"):
        p.capture_full(FakeLink(b""), 0.3)


def test_frame_with_tof_samples():
    jpeg = jpeg_bytes(32, 24)
    distance = np.arange(64, dtype="<i2") + 400
    status = np.full(64, 5, np.uint8)
    std = np.full(64, 37, "<u2")  # 3,7 mm
    n_valid = np.full(64, 16, np.uint8)
    payload = (struct.pack("<HHHHHHhHI", 32, 24, 0, 0, 2560, 1920, 3, 16, len(jpeg)) + jpeg
               + distance.tobytes() + status.tobytes() + std.tobytes() + n_valid.tobytes())
    link = FakeLink(response(p.KIND_FRAME, 0, payload))
    frame = p.capture_full(link, 1, samples=16)
    assert link.sent == b"CAPTURE_FULL 16\n"
    assert frame.tof_samples == 16
    assert frame.tof_std_mm[0, 0] == pytest.approx(3.7)
    assert frame.tof_n_valid[7, 7] == 16
    # Sem os campos extras, o tamanho não confere
    with pytest.raises(p.ProtocolError, match="esperado"):
        p.capture_full(FakeLink(response(p.KIND_FRAME, 0, payload[:-64 * 3])), 1)
    # Firmware antigo: reserved = 0 vale como 1 leitura
    assert p.capture_full(FakeLink(response(p.KIND_FRAME, 0, frame_payload())), 1).tof_samples == 1


# ---------------------------------------------------------------- Stream


def jpeg_chunks(frame_id: int, jpeg: bytes, w: int, h: int, chunk: int, t_ms: int = 1000) -> list[bytes]:
    return [response(p.KIND_STREAM_JPEG, 0, struct.pack("<IIHHII", frame_id, t_ms, w, h, len(jpeg), offset)
                     + jpeg[offset:offset + chunk])
            for offset in range(0, len(jpeg), chunk)]


def tof_packet(tof_id: int, t_ms: int, base: int = 500) -> bytes:
    distance = np.arange(64, dtype="<i2") + base
    status = np.full(64, 5, np.uint8)
    return response(p.KIND_STREAM_TOF, 0, struct.pack("<II", tof_id, t_ms) + distance.tobytes() + status.tobytes())


def end_packet(status: int = 0, counters=(2, 3, 1)) -> bytes:
    return response(p.KIND_STREAM_END, status, struct.pack("<III", *counters))


def run_reader(data: bytes) -> tuple[list, list, dict, p.StreamReader]:
    images, tofs, outcome = [], [], {}
    reader = p.StreamReader(FakeLink(data), images.append, tofs.append,
                            lambda end, error: outcome.update(end=end, error=error), width=800, quality=12)
    reader.run()  # na thread do teste; a decodificação continua na thread própria
    return images, tofs, outcome, reader


def test_stream_reassembles_jpeg_with_tof_interleaved():
    jpeg = jpeg_bytes(80, 60)
    chunks = jpeg_chunks(7, jpeg, 80, 60, chunk=len(jpeg) // 3 + 1)
    assert len(chunks) == 3
    data = chunks[0] + tof_packet(0, 990) + chunks[1] + chunks[2] + tof_packet(1, 1090) + end_packet()
    images, tofs, outcome, reader = run_reader(data)

    assert reader.link.sent == b"STREAM 800 12\n"
    assert [i.frame_id for i in images] == [7]
    assert images[0].image.shape == (60, 80, 3) and images[0].jpeg == jpeg and images[0].t_ms == 1000
    assert [t.tof_id for t in tofs] == [0, 1] and tofs[1].t_ms == 1090
    assert tofs[0].distance_mm[0, 1] == 501 and tofs[0].valid.all()
    assert outcome["error"] is None
    assert (outcome["end"].frames, outcome["end"].tof_frames, outcome["end"].frames_dropped) == (2, 3, 1)
    assert reader.errors == 0


def test_stream_lost_chunk_drops_only_that_frame():
    jpeg = jpeg_bytes(80, 60)
    first = jpeg_chunks(1, jpeg, 80, 60, chunk=len(jpeg) // 4 + 1)
    second = jpeg_chunks(2, jpeg, 80, 60, chunk=len(jpeg) // 4 + 1)
    assert len(first) >= 3
    data = b"".join(first[:1] + first[2:]) + b"".join(second) + end_packet()
    images, _, outcome, reader = run_reader(data)

    assert [i.frame_id for i in images] == [2]
    assert reader.errors == 1 and "esperado" in reader.assembler.error_log[0]
    assert outcome["error"] is None


def test_stream_bad_crc_resyncs():
    jpeg = jpeg_bytes(80, 60)
    chunks = jpeg_chunks(3, jpeg, 80, 60, chunk=len(jpeg))
    corrupt = bytearray(tof_packet(0, 10))
    corrupt[-9] ^= 0xFF  # CRC
    data = bytes(corrupt) + chunks[0] + end_packet()
    images, tofs, _, reader = run_reader(data)

    assert [i.frame_id for i in images] == [3] and tofs == []
    assert reader.errors == 1 and "CRC" in reader.assembler.error_log[0]


def test_stream_end_with_failure_reports_error():
    _, _, outcome, _ = run_reader(tof_packet(0, 10) + end_packet(status=2, counters=(0, 1, 0)))
    assert outcome["end"].status == 2
    assert "falha de captura" in outcome["error"]


def test_stream_board_silent_reports_error(monkeypatch):
    monkeypatch.setattr(p.StreamReader, "READ_TIMEOUT_S", 0.05)
    _, _, outcome, _ = run_reader(b"")
    assert outcome["end"] is None and outcome["error"] == "a placa parou de enviar"


def test_stop_stream_skips_leftover_packets():
    link = FakeLink(tof_packet(5, 10) + b"lixo" + end_packet(counters=(9, 9, 0)))
    end = p.stop_stream(link, 1)
    assert link.sent == b"STOP\n"
    assert end.frames == 9


def test_bench():
    link = FakeLink(response(p.KIND_BENCH, 0, bytes(4 * 1024)))
    assert p.bench(link, 4, 1) > 0
    assert link.sent == b"BENCH 4\n"


# ---------------------------------------------------------------- Placas A e B (calib_v2)

BOARD_INFO = {"version": "calib_v2 2.0", "camera_vflip": 1, "camera_hflip": 0, "board_id": 1, "board_name": "B",
              "led_rgb": 0xFF6000, "calib_id": 20261120,
              "crop_ref": {"w": 1600, "h": 1200, "x": 288, "y": 88, "size": 946},
              "l5cx_vflip": 0, "l5cx_hflip": 1, "has_intrinsics": 1, "has_pose": 0,
              "intr": [1164.16, 1164.16, 814.8, 592.7], "dist": [-0.12, 0.05, 0, 0, 0],
              "pose_r": [1, 0, 0, 0, 1, 0, 0, 0, 1], "pose_t": [0, 0, 0]}


class ClosableLink(FakeLink):
    closed = False

    def close(self):
        self.closed = True


def idle_end() -> bytes:
    return response(p.KIND_STREAM_END, 0, struct.pack("<III", 0, 0, 0))


def info_response(**changes) -> bytes:
    return response(p.KIND_INFO, 0, json.dumps({**BOARD_INFO, **changes}).encode())


def test_board_info():
    info = p.BoardInfo.from_info(BOARD_INFO)
    assert info.board_name == "B" and info.board_id == 1 and info.led_hex == "#ff6000"
    assert info.calib_id == 20261120 and info.crop_ref["size"] == 946 and info.l5cx_hflip == 1
    assert info.has_intrinsics and not info.has_pose and info.intr[0] == pytest.approx(1164.16)
    assert "placa B" in info.describe()


def test_board_info_from_calib_v1_firmware():
    with pytest.raises(p.ProtocolError, match="calib_v2"):
        p.BoardInfo.from_info({"version": "calib_v1 1.2", "camera_vflip": 1})


def test_identify():
    link = FakeLink(response(p.KIND_IDENTIFY, 0, b""))
    p.identify(link, 1)
    assert link.sent == b"IDENTIFY\n"


def test_detect_boards():
    links = {"COM7": ClosableLink(idle_end() + info_response(board_id=0, board_name="A", led_rgb=0x0000FF)),
             "COM9": ClosableLink(idle_end() + info_response()),
             "COM3": ClosableLink(idle_end() + response(p.KIND_INFO, 0, b'{"version": "calib_v1 1.2"}'))}
    found, errors = p.detect_boards(list(links), 0.5, opener=links.__getitem__)
    assert set(found) == {"A", "B"}
    assert found["A"].port == "COM7" and found["B"].port == "COM9"
    assert found["A"].info.led_rgb == 0x0000FF
    assert list(errors) == ["COM3"] and "calib_v2" in errors["COM3"]
    assert all(link.closed for link in links.values())
    assert links["COM7"].sent == b"STOP\nINFO\n"


def test_detect_boards_duplicated():
    links = {"COM7": ClosableLink(idle_end() + info_response()), "COM9": ClosableLink(idle_end() + info_response())}
    with pytest.raises(p.ProtocolError, match="COM7 e COM9"):
        p.detect_boards(list(links), 0.5, opener=links.__getitem__)


def test_capture_full_pair():
    links = {"A": FakeLink(response(p.KIND_FRAME, 0, frame_payload())),
             "B": FakeLink(response(p.KIND_FRAME, 2, b""))}
    result = p.capture_full_pair(links, 1.0)
    assert set(result.frames) == {"A"} and set(result.errors) == {"B"}
    assert isinstance(result.errors["B"], p.BoardError) and result.errors["B"].status == 2
    assert not result.complete and result.send_skew_ms is not None and result.send_skew_ms < 1000
    assert links["A"].sent == b"CAPTURE_FULL\n" and links["B"].sent == b"CAPTURE_FULL\n"
    ok = p.capture_full_pair({"A": FakeLink(response(p.KIND_FRAME, 0, frame_payload())),
                              "B": FakeLink(response(p.KIND_FRAME, 0, frame_payload()))}, 1.0)
    assert ok.complete and ok.frames["B"].img_w == 160


def test_parse_port_args():
    assert p.parse_port_args(["A=COM7,B=COM9"]) == ({"A": "COM7", "B": "COM9"}, [])
    assert p.parse_port_args(["a=COM7", "COM3"]) == ({"A": "COM7"}, ["COM3"])
    with pytest.raises(p.ProtocolError):
        p.parse_port_args(["C=COM1"])
