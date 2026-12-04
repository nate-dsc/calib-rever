"""Testes do bloco CALIB do app_v2/boards/<placa>/board_config.h (pytest tools/test_calib_board_config.py)."""

import math
from pathlib import Path

import numpy as np
import pytest

import calib_geometry as g

# Cópia reduzida de app_v2/boards/B/board_config.h (mesmo formato, mesmos marcadores)
BOARD_B = """\
/**
 * @file board_config.h
 */
#pragma once

#define BOARD_ID        1           ///< 0 = A (referência do rig), 1 = B
#define BOARD_NAME      "B"
#define BOARD_LED_RGB   0xFF6000u   ///< Cor da placa no WS2812 (0xRRGGBB): laranja
#define CROP_REF_SIZE_OUTSIDE 1     ///< fora do bloco: não pode mudar

/* BEGIN CALIB (gerado pelo app de calibração; editar à mão só enquanto ele não existir) */

#define BOARD_CALIB_ID  0u          ///< Identifica a calibração (AAAAMMDD ou CRC do rig.json); 0 = provisória

#define CROP_REF_WIDTH     1600 ///< Largura da imagem de referência
#define CROP_REF_HEIGHT    1200 ///< Altura da imagem de referência
#define CROP_REF_SIZE      946  ///< Lado da janela, em pixels da imagem de referência
#define CROP_REF_X         288  ///< Coluna do canto superior esquerdo da janela, na imagem de referência
#define CROP_REF_Y         88   ///< Linha do canto superior esquerdo da janela, na imagem de referência

#define CAMERA_VFLIP       1    ///< Inversão vertical da câmera
#define CAMERA_HFLIP       0    ///< Inversão horizontal da câmera
#define L5CX_VFLIP         0    ///< Inversão vertical da grade 8x8
#define L5CX_HFLIP         0    ///< Inversão horizontal da grade 8x8

#define BOARD_HAS_INTRINSICS  0
#define BOARD_INTR_FX         0.0f
#define BOARD_INTR_FY         0.0f
#define BOARD_INTR_CX         0.0f
#define BOARD_INTR_CY         0.0f
#define BOARD_INTR_DIST       {0.0f, 0.0f, 0.0f, 0.0f, 0.0f} ///< k1, k2, p1, p2, k3

#define BOARD_HAS_POSE        0   ///< Sem pose até a calibração do rig: o app usa um rig.json
#define BOARD_POSE_R          {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f} ///< Linha a linha
#define BOARD_POSE_T_M        {0.0f, 0.0f, 0.0f}

/* END CALIB */
"""

CROP = {"ref_width": 1600, "ref_height": 1200, "ref_x": 301, "ref_y": 92, "ref_size": 940}
FLIPS = {"camera_vflip": 1, "camera_hflip": 0, "l5cx_vflip": 1, "l5cx_hflip": 0}
INTR = g.Intrinsics(1600, 1200, 1164.1567, 1164.1567, 814.8018, 592.6806, (-0.133831, 0.493058, 0, 0, 0), 0.7)
R_B = g.rotation_matrix(math.radians(-8.0), 0.0, 0.0)
T_B = np.array([0.150, 0.0, 0.0])


def test_format_define():
    assert g.format_define("BOARD_CALIB_ID", 20261120) == "20261120u"
    assert g.format_define("CROP_REF_X", 288) == "288"
    assert g.format_define("BOARD_HAS_POSE", True) == "1"
    assert g.format_define("BOARD_INTR_FX", 1164.15670) == "1164.157f"
    assert g.format_define("BOARD_POSE_T_M", [0.15, -0.0, 1e-9]) == "{0.150000f, 0.000000f, 0.000000f}"
    assert g.format_define("BOARD_POSE_R", np.eye(3)).count("f") == 9


def test_parse_define_value():
    assert g.parse_define_value("946") == 946
    assert g.parse_define_value("0xFF6000u") == 0xFF6000
    assert g.parse_define_value("20261120u") == 20261120
    assert g.parse_define_value("-0.1234f") == pytest.approx(-0.1234)
    assert g.parse_define_value("{1.0f, 0.0f}") == [1.0, 0.0]
    assert g.parse_define_value('"B"') == "B"


def test_patch_board_b():
    values = g.calib_block_values(CROP, FLIPS, INTR, (R_B, T_B), 20261120, reference=False)
    assert set(values) == set(g.CALIB_DEFINES)
    new, changes, missing = g.patch_calib_block(BOARD_B, values, g.pose_comment(R_B, T_B))
    assert missing == []
    names = [c[0] for c in changes]
    assert "BOARD_ID" not in names and "CROP_REF_WIDTH" not in names and "// pose" in names
    d = g.read_defines(new)
    assert d["BOARD_ID"] == 1 and d["BOARD_NAME"] == "B" and d["BOARD_LED_RGB"] == 0xFF6000
    assert d["CROP_REF_SIZE_OUTSIDE"] == 1
    assert d["BOARD_CALIB_ID"] == 20261120 and d["CROP_REF_X"] == 301 and d["L5CX_VFLIP"] == 1
    assert d["BOARD_HAS_INTRINSICS"] == 1 and d["BOARD_INTR_FX"] == pytest.approx(1164.157)
    assert d["BOARD_INTR_DIST"] == pytest.approx([-0.133831, 0.493058, 0, 0, 0])
    assert d["BOARD_HAS_POSE"] == 1
    np.testing.assert_allclose(np.reshape(d["BOARD_POSE_R"], (3, 3)), R_B, atol=1e-6)
    assert d["BOARD_POSE_T_M"] == pytest.approx([0.15, 0, 0])
    # Comentários preservados, coluna mantida quando o valor cabe
    assert "#define CROP_REF_X         301  ///< Coluna do canto superior esquerdo" in new
    assert "#define BOARD_HAS_POSE        1   ///< Sem pose" in new
    assert "///< k1, k2, p1, p2, k3" in new and "///< Linha a linha" in new
    assert "// yaw -8.000°, pitch 0.000°, roll 0.000°; t = (150.0, 0.0, 0.0) mm" in new
    # A linha gerada fica logo depois de BOARD_POSE_T_M, dentro do bloco
    lines = new.splitlines()
    i = next(k for k, line in enumerate(lines) if line.startswith("#define BOARD_POSE_T_M"))
    assert lines[i + 1].startswith("// yaw")
    # Fora do bloco nada muda
    begin = BOARD_B.index(g.CALIB_BEGIN)
    assert new[:begin] == BOARD_B[:begin]
    assert new.endswith("/* END CALIB */\n")


def test_intrinsics_from_defines():
    # Sem intrínsecos gravados (o arquivo de hoje): o app usa o modelo nominal
    assert g.intrinsics_from_defines(g.read_defines(BOARD_B)) is None
    # Gravados pelo "Aplicar": voltam iguais (com a precisão do arquivo) e dizem de onde vieram
    values = g.calib_block_values(CROP, FLIPS, INTR, (R_B, T_B), 20261120, reference=False)
    new, _, _ = g.patch_calib_block(BOARD_B, values, None)
    intr = g.intrinsics_from_defines(g.read_defines(new), "board_config.h")
    assert intr is not None and (intr.width, intr.height) == (1600, 1200)
    assert intr.fx == pytest.approx(INTR.fx, abs=1e-3) and intr.cy == pytest.approx(INTR.cy, abs=1e-3)
    assert intr.dist == pytest.approx(INTR.dist, abs=1e-6)
    assert intr.source == "board_config.h (calibração 20261120)"
    assert g.intrinsics_from_defines(g.read_defines(new)).source == "placa (calibração 20261120)"
    # Focal zero ou imagem de referência de outro tamanho: não utilizáveis
    d = g.read_defines(new)
    assert g.intrinsics_from_defines({**d, "BOARD_INTR_FX": 0.0}) is None
    assert g.intrinsics_from_defines({**d, "CROP_REF_WIDTH": 800, "CROP_REF_HEIGHT": 600}) is None


def test_patch_is_idempotent():
    values = g.calib_block_values(CROP, FLIPS, INTR, (R_B, T_B), 20261120, reference=False)
    comment = g.pose_comment(R_B, T_B)
    once, _, _ = g.patch_calib_block(BOARD_B, values, comment)
    twice, changes, _ = g.patch_calib_block(once, values, comment)
    assert twice == once and changes == []
    # Pose nova troca a linha gerada em vez de duplicá-la
    R2 = g.rotation_matrix(math.radians(-7.5), 0, 0)
    values2 = g.calib_block_values(CROP, FLIPS, INTR, (R2, T_B), 20261121, reference=False)
    third, _, _ = g.patch_calib_block(once, values2, g.pose_comment(R2, T_B))
    assert third.count("// yaw") == 1 and "yaw -7.500°" in third


def test_reference_board_gets_identity():
    values = g.calib_block_values(CROP, FLIPS, None, (R_B, T_B), 20261120, reference=True)
    assert values["BOARD_HAS_POSE"] == 1
    assert values["BOARD_POSE_R"] == np.eye(3).ravel().tolist() and values["BOARD_POSE_T_M"] == [0, 0, 0]
    assert values["BOARD_HAS_INTRINSICS"] == 0
    assert g.format_define("BOARD_POSE_R", values["BOARD_POSE_R"]).startswith("{1.000000f, 0.000000f")


def test_no_pose_and_wrong_intrinsics_size():
    values = g.calib_block_values(CROP, FLIPS, INTR, None, 1, reference=False)
    assert values["BOARD_HAS_POSE"] == 0
    with pytest.raises(ValueError):
        g.calib_block_values(CROP, FLIPS, g.Intrinsics(800, 600, 600, 600, 400, 300), None, 1, reference=False)


def test_patch_errors():
    values = g.calib_block_values(CROP, FLIPS, INTR, None, 1, reference=False)
    with pytest.raises(ValueError):
        g.patch_calib_block(BOARD_B.replace("/* END CALIB */", ""), values)
    duplicated = BOARD_B.replace("#define CROP_REF_Y ", "#define CROP_REF_X         1\n#define CROP_REF_Y ")
    with pytest.raises(ValueError, match="CROP_REF_X"):
        g.patch_calib_block(duplicated, values)
    # BOARD_ID fora do bloco não conta como encontrado
    _, _, missing = g.patch_calib_block(BOARD_B, {"BOARD_ID": 0})
    assert missing == ["BOARD_ID"]


def test_crlf_preserved():
    text = BOARD_B.replace("\n", "\r\n")
    values = g.calib_block_values(CROP, FLIPS, INTR, (R_B, T_B), 20261120, reference=False)
    new, _, missing = g.patch_calib_block(text, values, g.pose_comment(R_B, T_B))
    assert missing == [] and "\n" not in new.replace("\r\n", "")
    assert g.read_defines(new)["CROP_REF_X"] == 301


APP_V2_BOARDS = Path(__file__).resolve().parents[2] / "app_v2" / "boards"


@pytest.mark.skipif(not APP_V2_BOARDS.exists(), reason="app_v2/boards não encontrado")
@pytest.mark.parametrize("board", ["A", "B"])
def test_real_board_configs(board):
    path = APP_V2_BOARDS / board / "board_config.h"
    current = g.read_board_config(path)
    assert current["BOARD_NAME"] == board
    values = {name: current[name] for name in g.CALIB_DEFINES}
    new, changes, missing = g.patch_calib_block(path.read_text(encoding="utf-8"), values)
    assert missing == []
    assert g.read_defines(new) == current
