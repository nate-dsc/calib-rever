"""O app de calibração lê a calibração das placas pelo INFO e grava na NVS, sem o board_config.h
(pytest tools/test_calib_board_source.py)."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from calib_protocol import BoardInfo, ProtocolError, calib_blob_from_defines  # põe app_v2/tools no sys.path

import board_calib  # noqa: E402  (app_v2/tools)
import calib_app_rig as car  # noqa: E402
import calib_geometry as g  # noqa: E402

APP_V2_BOARDS = Path(__file__).resolve().parents[2] / "app_v2" / "boards"


def info_like_firmware(defines: dict, source: str = "nvs") -> dict:
    """INFO como o calib_v2 monta (usb_link.cpp, info_append_board), com floats em float32 como na placa."""
    f32 = lambda values: [float(np.float32(v)) for v in values]  # noqa: E731
    return {
        "version": "calib_v2 2.0", "camera_vflip": defines["CAMERA_VFLIP"], "camera_hflip": defines["CAMERA_HFLIP"],
        "board_id": defines["BOARD_ID"], "board_name": defines["BOARD_NAME"], "led_rgb": defines["BOARD_LED_RGB"],
        "calib_id": defines["BOARD_CALIB_ID"], "calib_source": source, "calib_fallback": "", "calib_store": True,
        "crop_ref": {"w": defines["CROP_REF_WIDTH"], "h": defines["CROP_REF_HEIGHT"], "x": defines["CROP_REF_X"],
                     "y": defines["CROP_REF_Y"], "size": defines["CROP_REF_SIZE"]},
        "l5cx_vflip": defines["L5CX_VFLIP"], "l5cx_hflip": defines["L5CX_HFLIP"],
        "has_intrinsics": defines["BOARD_HAS_INTRINSICS"], "has_pose": defines["BOARD_HAS_POSE"],
        "intr": f32([defines[k] for k in ("BOARD_INTR_FX", "BOARD_INTR_FY", "BOARD_INTR_CX", "BOARD_INTR_CY")]),
        "dist": f32(defines["BOARD_INTR_DIST"]), "pose_r": f32(defines["BOARD_POSE_R"]),
        "pose_t": f32(defines["BOARD_POSE_T_M"]),
    }


@pytest.fixture(params=["A", "B"])
def board(request):
    defines = g.read_board_config(APP_V2_BOARDS / request.param / "board_config.h")
    if not defines:
        pytest.skip("app_v2/boards não encontrado")
    return request.param, defines, BoardInfo.from_info(info_like_firmware(defines))


def test_info_defines_match_board_config(board):
    _, file_defines, info = board
    d = info.defines()
    for name in g.CALIB_DEFINES + ("BOARD_ID", "BOARD_NAME", "BOARD_LED_RGB"):
        if isinstance(file_defines[name], list):
            assert d[name] == pytest.approx(file_defines[name], abs=1e-5), name
        elif isinstance(file_defines[name], float):
            assert d[name] == pytest.approx(file_defines[name], rel=1e-6), name
        else:
            assert d[name] == file_defines[name], name
    # Mesmos intrínsecos que o app usava do arquivo, só com outro rótulo
    from_file = g.intrinsics_from_defines(file_defines, "board_config.h")
    from_info = g.intrinsics_from_defines(d)
    assert (from_file is None) == (from_info is None)
    if from_info is not None:
        assert from_info.fx == pytest.approx(from_file.fx, rel=1e-6)
        assert from_info.source.startswith("placa (calibração")


def test_blob_from_info_matches_blob_from_file(board):
    name, file_defines, info = board
    blob = calib_blob_from_defines(info.defines())
    file_blob = board_calib.pack(board_calib.calib_from_defines(file_defines))
    a, b = board_calib.unpack(blob), board_calib.unpack(file_blob)
    for key in a:
        assert a[key] == pytest.approx(b[key], abs=1e-6), key
    assert a["board_id"] == "AB".index(name)


def test_invalid_calibration_is_refused_before_sending(board):
    _, _, info = board
    d = info.defines()
    with pytest.raises(ProtocolError):
        calib_blob_from_defines({**d, "CROP_REF_SIZE": 100})  # janela menor que o recorte de 1024 px


def test_changes_ignore_float32_noise(board):
    _, file_defines, info = board
    assert g.calib_changes(info.defines(), file_defines) == []
    moved = {**file_defines, "BOARD_INTR_FX": float(file_defines["BOARD_INTR_FX"]) + 1.0,
             "BOARD_HAS_INTRINSICS": 1}
    names = [c[0] for c in g.calib_changes(info.defines(), moved)]
    assert "BOARD_INTR_FX" in names


def test_block_text_round_trips(board):
    _, file_defines, _ = board
    values = {k: file_defines[k] for k in g.CALIB_DEFINES}
    text = g.calib_block_text(values, "// yaw 0.000°, pitch 0.000°, roll 0.000°; t = (0.0, 0.0, 0.0) mm")
    assert text.startswith(g.CALIB_BEGIN_LINE) and text.rstrip().endswith(g.CALIB_END)
    back = g.read_defines(text)
    assert g.calib_changes(back, values) == []
    # O bloco salvo substitui o do arquivo sem mudar nenhum valor
    original = (APP_V2_BOARDS / ("A" if file_defines["BOARD_ID"] == 0 else "B") / "board_config.h").read_text(
        encoding="utf-8-sig")
    begin, end = g.calib_block_span(original)
    replaced = original[:begin] + text.rstrip("\n").removesuffix(g.CALIB_END) + original[end:]
    assert g.calib_changes(g.read_defines(replaced), values) == []


def fake_panel(info: BoardInfo, board: str, result=None, charuco_intr=None):
    slot = SimpleNamespace(board_info=info, calib_defines=info.defines(), result=None, params=None,
                           charuco=SimpleNamespace(calibrated_intrinsics=charuco_intr))
    return SimpleNamespace(app=SimpleNamespace(slots={board: slot}), result=result)


def test_plan_without_changes_keeps_calib_id(board):
    name, file_defines, info = board
    plan = car.RigPanel.plan_board(fake_panel(info, name), name, False, False, False)
    assert plan["changes"] == []
    assert plan["values"]["BOARD_CALIB_ID"] == info.calib_id
    assert board_calib.unpack(plan["blob"])["calib_id"] == info.calib_id


def test_plan_with_new_pose_for_b():
    defines = g.read_board_config(APP_V2_BOARDS / "B" / "board_config.h")
    if not defines:
        pytest.skip("app_v2/boards não encontrado")
    info = BoardInfo.from_info(info_like_firmware(defines))
    R = g.rotation_matrix(np.radians(-61.0), np.radians(0.5), np.radians(0.2))
    t = np.array([0.25, -0.002, 0.14])
    result = SimpleNamespace(R=R, t=t)
    plan = car.RigPanel.plan_board(fake_panel(info, "B", result=result), "B", False, False, True)
    names = {c[0] for c in plan["changes"]}
    assert {"BOARD_POSE_R", "BOARD_POSE_T_M", "BOARD_CALIB_ID"} <= names
    assert plan["values"]["BOARD_CALIB_ID"] == car.today_calib_id()
    calib = board_calib.unpack(plan["blob"])
    assert calib["board_id"] == 1 and calib["has_pose"] == 1
    assert calib["pose_t"] == pytest.approx(t.tolist(), abs=1e-6)
    assert calib["pose_r"] == pytest.approx(R.ravel().tolist(), abs=1e-6)
    # Intrínsecos e janela continuam os da placa
    assert calib["intr"] == pytest.approx(list(info.intr), abs=1e-3)
    assert (calib["ref_x"], calib["ref_y"], calib["ref_size"]) == (defines["CROP_REF_X"], defines["CROP_REF_Y"],
                                                                   defines["CROP_REF_SIZE"])


def test_plan_needs_board_info():
    panel = SimpleNamespace(app=SimpleNamespace(slots={"A": SimpleNamespace(board_info=None, calib_defines={})}))
    with pytest.raises(ValueError, match="sem INFO"):
        car.RigPanel.plan_board(panel, "A", False, False, False)


def test_saved_block_has_blob_and_values(tmp_path, board):
    name, file_defines, info = board
    plan = car.RigPanel.plan_board(fake_panel(info, name), name, False, False, False)
    path = car.save_calib_block(tmp_path, name, plan, info.board_id)
    text = path.read_text(encoding="utf-8")
    assert plan["blob"].hex() in text
    assert g.calib_changes(g.read_defines(text), plan["values"]) == []
