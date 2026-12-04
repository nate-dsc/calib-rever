"""App de calibração das duas placas do app_v2 (A e B).

Uso:
    python tools/calib_app.py

Cada placa usa duas portas:
    dados  USB nativo da ESP32-S3 (USB Serial/JTAG, VID 0x303A): comandos e respostas (calib_protocol.py)
    log    conversor USB-serial ligado à UART0: logs do firmware (ESP_LOGx), opcional
As duas placas ficam conectadas ao mesmo tempo, gravadas com o firmware de calibração de cada uma
(.\\build.ps1 all -Board A|B): o INFO diz qual porta é qual ("Detectar placas").

Fluxo por placa (placa ativa, escolhida no topo): capturar o campo completo, conferir as sobreposições e os
flips do ToF, corrigir com o ChArUco (intrínsecos e extrínseco do ToF), verificar o recorte na placa.
Fluxo do rig (aba Rig): o tabuleiro visto pelas duas câmeras dá a pose de B em relação a A.
A calibração em uso em cada placa vem do INFO (NVS ou, sem ela, a compilada no firmware); o app não lê nem grava o
board_config.h. "Aplicar nas placas…" grava a calibração nova na NVS (CALIB_SET) e salva uma cópia do bloco CALIB
e o rig.json em results/ (formato em app_v2/CALIB_RIG_SPEC.md). A geometria fica em calib_geometry.py e
calib_rig.py; aqui só há interface.
"""

from __future__ import annotations

import json
import math
import queue
import re
import sys
import threading
import time
import tkinter as tk
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

import numpy as np
import serial
from serial.tools import list_ports
import matplotlib.patheffects as patheffects
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Polygon, Rectangle
from matplotlib.path import Path as MplPath
from mpl_toolkits.axes_grid1 import axes_size, make_axes_locatable

import calib_geometry as geo
from calib_app_charuco import CharucoPanel
from calib_app_rig import RigPanel
from calib_protocol import (ESPRESSIF_VID, BoardError, BoardInfo, Frame, ProtocolError, StreamImage, StreamProcess,
                            StreamStats, StreamTof, capture_crop, capture_full, detect_boards, identify, open_port,
                            request_info, stop_stream)

def _root_dir() -> Path:
    """Pasta onde fica results/. No executável (PyInstaller), __file__ fica na pasta temporária da extração:
    procura, da pasta do .exe para cima, uma que já tenha results/ (o .exe em calib_v2/dist/ usa calib_v2/results);
    sem nenhuma, results/ é criada ao lado do .exe."""
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        for folder in (exe_dir, *exe_dir.parents):
            if (folder / "results").is_dir():
                return folder
        return exe_dir
    return Path(__file__).resolve().parent.parent


ROOT_DIR = _root_dir()
RESULTS_DIR = ROOT_DIR / "results"
BOARDS = ("A", "B")
DEFAULT_COLORS = {"A": "#0000ff", "B": "#ff6000"}  # BOARD_LED_RGB do app_v2, até a placa responder o INFO

LOG_BAUDRATE = 115200
LOG_MAX_LINES = 5000
POLL_MS = 50
REDRAW_DELAY_MS = 40
LIVE_REDRAW_MS = 100  # no modo ao vivo, no máximo 10 redesenhos por segundo
COLORMAP = "turbo"
COLORBAR_LABEL_IN = 0.75  # largura reservada à direita da escala para rótulos ("10000") e título
ZONE_FILL_ALPHA = 0.45
ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*m")
TEXT_OUTLINE = [patheffects.withStroke(linewidth=2.2, foreground="black")]
PANEL_FIELDS = ("dx", "dy", "dz", "distance", "hfov", "tof_fov", "yaw", "pitch", "roll", "k1")

HELP_TEXT = """\
Como calibrar (duas placas)

0. Grave o firmware de calibração em cada placa, pela UART (porta de log):
     .\\build.ps1 all -Board A -Port COMx      e      .\\build.ps1 all -Board B -Port COMy
   Ligue as duas no USB nativo e clique em "Detectar placas" (ou "Conectar" com a porta de dados em automático;
   a porta de log, se quiser, escolha à mão): o INFO diz qual porta é A e qual é B e traz a
   calibração em uso na placa (NVS ou, sem ela, a compilada no firmware), que é o ponto de partida do app. "Identificar" pisca o LED da placa (A azul, B laranja). A placa ativa (no topo) é a que recebe
   os comandos de captura, o ChArUco e a verificação do recorte; troque para calibrar a outra.

Por placa (placa ativa)

1. Meça com régua as distâncias entre o centro da lente da câmera e o centro da janela do ToF
   e digite-as no painel da esquerda (vista de trás, olhando na mesma direção que os sensores):
     direita(+)/esquerda(−), cima(+)/baixo(−), frente(+)/trás(−).
   Shift + seta muda o valor em passos maiores.

   Atalho para os passos 3 e 4: "Ao vivo" mostra a imagem (cerca de 3 quadros/s; 4 a 5 em 800x600) e as
   zonas (10 por segundo) em tempo real. Mova a mão ou a caixa e ajuste dx/dy até as zonas que mudam
   caírem sobre o objeto. "Parar" deixa o último par na tela, como uma captura normal.
2. Ponha um alvo plano e texturizado (parede ou papel com padrão) a uma distância D típica do uso
   (rosto: cerca de 0,5 m), clique em "Capturar campo completo" e digite D, ou use
   "Usar mediana do ToF" (mediana das zonas válidas do 4x4 central, convertida para a câmera: D = d + dz).

3. Orientação: aponte o dedo ou um objeto pequeno, bem perto, para o canto superior esquerdo da cena
   e capture. A zona destacada em vermelho (a mais próxima) precisa aparecer sobre o objeto na imagem.
   Se aparecer espelhada, marque o flip correspondente ("Inverter ToF vertical/horizontal").
   Repita em outro canto para confirmar.

4. Alinhamento: com um objeto de borda nítida (uma caixa) na distância D cobrindo parte das zonas,
   as leituras que mudam devem cair sobre o objeto na imagem. Ajuste dx e dy (e dz ou o HFoV, se a
   escala não bater) até coincidir. Os campos avançados (yaw/pitch/roll) servem para o ajuste fino.

5. Confira a tabela de paralaxe na aba Resultado para a faixa de distâncias de uso: o alinhamento só
   é exato na distância D.

6. Opcional: "Verificar recorte na placa" pede o recorte calculado à placa e o localiza dentro da
   captura de campo completo. O esperado é deslocamento ≤ 2 px com correlação > 0,9.
   Mantenha a cena parada entre a captura de campo completo e a verificação.

7. "Exportar" grava o JSON da placa, a imagem, as zonas e um PNG em results/<placa>/.

Correção com ChArUco (aba ChArUco, uma sessão por placa), recomendada: corrige as medidas de régua e mede o
que a régua não mede (rotação do ToF, FoV real do ToF, focal, centro óptico e distorção da câmera)

A. "Gerar tabuleiro…" e imprimir em 100% (tamanho real), ou usar a folha que já existe. Cole a folha numa
   superfície rígida e plana (prancheta, capa dura). Meça o lado do quadrado com régua (meça 5 quadrados de
   uma vez e divida por 5) e digite o valor: um erro de escala vira erro de distância.
B. Digite primeiro as medidas de régua (passo 1): elas viram as priores do ajuste.
C. Segure a folha entre 0,22 e 0,35 m da placa, com o fundo longe (mais de 1 m), e clique em
   "Capturar pose". Fique parado uns 3 s. Faça de 15 a 20 poses: 3 frontais em distâncias diferentes,
   inclinadas de 20 a 35° para a esquerda, a direita, cima e baixo, e 2 diagonais. O indicador de
   cobertura mostra o que falta. As zonas verdes são as que caem inteiras na folha e entram no ajuste.
D. "Calibrar câmera" (a partir de 6 poses; ideal 15 a 25, cobrindo bordas e cantos) e deixe "Usar
   intrínsecos calibrados" marcado.
E. "Otimizar ToF": a tabela mostra régua → estimado ± incerteza. Leia os avisos: um parâmetro "que os dados
   quase não informam" ficou na régua. Os flips sugeridos devem concordar com o teste do dedo (passo 3).
F. "Aplicar ao painel" preenche dx, dy, dz, rotação, FoV do ToF e flips. Depois siga dos passos 4 a 7.
A sessão fica salva em results/<placa>/charuco_<data>/ e pode ser reaberta ("Abrir sessão…").

Pose de B em relação a A (aba Rig), com as duas placas presas no suporte definitivo
(qualquer folga no suporte invalida a calibração; app_v2/CALIB_RIG_SPEC.md §4.2)

R1. Calibre antes os intrínsecos das duas placas (ChArUco, passo D), ou use os que a placa já tem (INFO).
R2. Posicione o tabuleiro onde as duas câmeras o vejam inteiro ou em boa parte ("Ao vivo A+B" mostra
    quantos cantos cada uma vê). Com o tabuleiro PARADO, clique em "Capturar par" (ou "Parar e capturar par"
    no ao vivo): cada placa tira duas fotos seguidas, e a posição recebe um aviso se o tabuleiro mexer mais de
    0,5 mm entre elas (não é descartada).
R3. Faça 8 posições ou mais, variando a distância (0,3 a 1,0 m) e a inclinação (até ±40°).
R4. "Calcular pose": média das poses por posição (descarta as fora de 3σ) e refino conjunto da reprojeção nas
    duas câmeras. Critérios de aceite: reprojeção < 1 px, desvio entre posições < 0,3° e < 2 mm.
R5. "Ver par" mostra os cantos de B previstos pela pose de A e por T_A←B: devem cair sobre os detectados.
R6. "Aplicar nas placas…" mostra o que muda em relação à calibração de cada placa, grava a nova na NVS das
    duas (CALIB_SET) e salva em results/ uma cópia do bloco CALIB (para atualizar o board_config.h do
    repositório) e o rig.json. Depois grave o app_v2 nas duas (.\\build.ps1 flash -Board A|B, no app_v2; a
    gravação não apaga a NVS) e valide com uma parede no app de captura: os planos de A e B devem coincidir a
    menos de 3 mm (CALIB_RIG_SPEC.md §4.3).

Camadas da imagem
   amarelo     recorte calculado e a grade 8x8 uniforme que a rede supõe
   branco      zonas do ToF projetadas no plano D (com rotação, mostra a deformação)
   círculos    centro de cada zona projetado com a própria leitura (cor = distância)
               ou, com "Zonas preenchidas", a zona inteira pintada e o valor escrito no meio dela
   x cinza     zonas inválidas, desenhadas no plano D
   vermelho    zona mais próxima, para o teste de orientação
   verde       numa pose ChArUco: cantos detectados e pegadas das zonas que entram no ajuste
"""


AUTO_PORT = "(automático)"  # porta de dados: ao conectar, a placa é achada pelo INFO (como no capture_app)
NO_PORT = "(nenhuma)"


def list_serial_ports() -> list:
    return sorted(list_ports.comports(), key=lambda p: p.device)


def port_label(port) -> str:
    return f"{port.device} — {port.description}"


def rgb_hex(value) -> str | None:
    try:
        return f"#{int(value) & 0xFFFFFF:06x}"
    except (TypeError, ValueError):
        return None


def readable_color(color: str) -> str:
    """Cor do LED escurecida o suficiente para texto sobre fundo claro."""
    r, g, b = (int(color[i:i + 2], 16) for i in (1, 3, 5))
    scale = min(1.0, 170 / max(1, max(r, g, b)))
    return f"#{int(r * scale):02x}{int(g * scale):02x}{int(b * scale):02x}"


class LogReader(threading.Thread):
    """Lê a UART de log de uma placa em segundo plano e entrega linhas completas na fila."""

    def __init__(self, link: serial.Serial, events: queue.Queue, board: str):
        super().__init__(daemon=True)
        self.link = link
        self.events = events
        self.board = board
        self.running = True

    def run(self) -> None:
        pending = b""
        while self.running:
            try:
                chunk = self.link.read(4096)
            except (serial.SerialException, OSError) as error:
                if self.running:
                    self.events.put(("log_error", str(error), self.board))
                return
            if not chunk:
                continue
            pending += chunk
            *lines, pending = pending.split(b"\n")
            for line in lines:
                text = line.rstrip(b"\r").decode("utf-8", errors="replace")
                self.events.put(("log", ANSI_ESCAPE.sub("", text), self.board))

    def stop(self) -> None:
        self.running = False


class NumberField:
    """Spinbox numérico com passo normal nas setas e passo maior com Shift + seta."""

    def __init__(self, parent, row: int, label: str, default: float, step: float, big_step: float,
                 low: float, high: float, digits: int, on_change):
        self.low, self.high, self.digits = low, high, digits
        self.default = default
        self.var = tk.StringVar(value=self.format(default))
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky=tk.W, pady=1)
        self.spin = ttk.Spinbox(parent, from_=low, to=high, increment=step, textvariable=self.var, width=9,
                                format=f"%.{digits}f")
        self.spin.grid(row=row, column=1, sticky=tk.EW, pady=1, padx=(6, 0))
        self.spin.bind("<Shift-Up>", lambda _: self.bump(big_step))
        self.spin.bind("<Shift-Down>", lambda _: self.bump(-big_step))
        self.var.trace_add("write", lambda *_: on_change())

    def format(self, value: float) -> str:
        return f"{value:.{self.digits}f}"

    def get(self) -> float | None:
        try:
            value = float(self.var.get().strip().replace(",", "."))
        except ValueError:
            return None
        return value if math.isfinite(value) else None

    def set(self, value: float) -> None:
        self.var.set(self.format(min(self.high, max(self.low, value))))

    def bump(self, delta: float) -> str:
        value = self.get()
        if value is not None:
            self.set(value + delta)
        return "break"


@dataclass
class BoardSlot:
    """Tudo o que é de uma placa: conexão, última captura, parâmetros do painel e resultado."""

    name: str
    color: str
    # Calibração em uso na placa (último INFO; NVS ou a compilada), no formato dos defines do board_config.h.
    # Vazia até a placa responder o INFO; continua com a última leitura se a placa desconectar.
    calib_defines: dict = field(default_factory=dict)
    data_link: serial.Serial | None = None
    log_link: serial.Serial | None = None
    log_reader: LogReader | None = None
    busy: bool = False
    info: dict | None = None
    board_info: BoardInfo | None = None
    full_frame: Frame | None = None
    full_stamp: str = ""
    verification: dict | None = None
    verify_view: tuple | None = None  # (frame, check, request, probe) da última verificação, para redesenhar
    params: geo.CalibParams | None = None
    result: geo.CalibResult | None = None
    model: geo.Model | None = None
    panel: dict | None = None  # valores do painel guardados enquanto a placa não está ativa
    stream: StreamProcess | None = None
    stream_stats: StreamStats | None = None
    live_image: StreamImage | None = None
    live_tof: StreamTof | None = None
    live_shown: tuple = (None, None)
    live_last_draw: float = 0.0
    charuco: CharucoPanel | None = None
    widgets: dict = field(default_factory=dict)

    @property
    def connected(self) -> bool:
        return self.data_link is not None or self.stream is not None

    @property
    def idle(self) -> bool:
        return self.data_link is not None and not self.busy and self.stream is None

    def set_board_info(self, board_info: BoardInfo) -> None:
        """INFO novo (conexão, detecção ou depois do CALIB_SET): passa a usar a calibração que a placa informou."""
        self.board_info = board_info
        self.calib_defines = board_info.defines()
        color = rgb_hex(board_info.led_rgb) if board_info.led_rgb else None
        if color:
            self.color = color
        if self.charuco is not None:
            self.charuco.on_board_calib_changed()


class CalibApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.events: queue.Queue = queue.Queue()
        self.ports: list = []
        self.slots = {b: BoardSlot(b, DEFAULT_COLORS[b]) for b in BOARDS}
        self.active = "A"
        self.detecting = False

        self.plane_polygons: list[MplPath] = []
        self.overlay_artists: list = []
        self.redraw_pending = False

        root.title("Calibração das placas A e B (app_v2)")
        root.geometry("1500x900")
        root.minsize(1150, 680)
        try:
            root.state("zoomed")  # Windows: abre maximizada
        except tk.TclError:
            pass
        root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.build_ui()
        for slot in self.slots.values():
            slot.panel = self.default_panel_state(slot)
        self.load_panel_state(self.slot.panel)
        self.refresh_ports()
        self.switch_board("A", force=True)
        root.after(POLL_MS, self.process_events)

    @property
    def slot(self) -> BoardSlot:
        return self.slots[self.active]

    # ------------------------------------------------------------ Interface

    def build_ui(self) -> None:
        self.build_connection_bar()
        self.build_bottom_bar()

        panes = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        panes.pack(fill=tk.BOTH, expand=True, padx=8)

        left = ttk.Frame(panes, padding=(0, 0, 6, 0))
        self.build_params_panel(left)
        panes.add(left, weight=0)

        center = ttk.Frame(panes)
        self.build_image_panel(center)
        panes.add(center, weight=4)

        right = ttk.Notebook(panes, width=480)
        self.notebook = right
        self.build_result_tab(right)
        charuco_tab = ttk.Frame(right)
        charuco_tab.rowconfigure(0, weight=1)
        charuco_tab.columnconfigure(0, weight=1)
        right.add(charuco_tab, text="ChArUco")
        self.charuco_tab = charuco_tab
        for board, slot in self.slots.items():
            slot.charuco = CharucoPanel(charuco_tab, self, RESULTS_DIR, board)
        self.rig = RigPanel(right, self, RESULTS_DIR)
        self.build_verify_tab(right)
        self.build_log_tab(right)
        panes.add(right, weight=2)

    def build_connection_bar(self) -> None:
        bar = ttk.Frame(self.root, padding=(8, 8, 8, 2))
        bar.pack(fill=tk.X)
        ttk.Button(bar, text="Detectar placas", command=self.detect).pack(side=tk.LEFT)
        ttk.Button(bar, text="Atualizar portas", command=self.refresh_ports).pack(side=tk.LEFT, padx=(8, 0))
        ttk.Label(bar, text="Placa ativa:").pack(side=tk.LEFT, padx=(24, 4))
        self.active_var = tk.StringVar(value=self.active)
        self.active_radios = {}
        for board in BOARDS:
            radio = tk.Radiobutton(bar, text=f"Placa {board}", value=board, variable=self.active_var,
                                   command=lambda b=board: self.switch_board(b), indicatoron=False, width=9,
                                   font=("Segoe UI", 9, "bold"), relief=tk.RAISED, offrelief=tk.FLAT)
            radio.pack(side=tk.LEFT, padx=2)
            self.active_radios[board] = radio
        ttk.Button(bar, text="Como calibrar", command=self.show_help).pack(side=tk.RIGHT)

        for board, slot in self.slots.items():
            row = ttk.Frame(self.root, padding=(8, 2, 8, 2))
            row.pack(fill=tk.X)
            w = slot.widgets
            w["swatch"] = tk.Label(row, text=f" {board} ", font=("Segoe UI", 10, "bold"), foreground="white",
                                   background=slot.color, width=3)
            w["swatch"].pack(side=tk.LEFT)
            ttk.Label(row, text="dados").pack(side=tk.LEFT, padx=(8, 2))
            w["data"] = ttk.Combobox(row, state="readonly", width=30)
            w["data"].pack(side=tk.LEFT)
            ttk.Label(row, text="log").pack(side=tk.LEFT, padx=(8, 2))
            w["log"] = ttk.Combobox(row, state="readonly", width=30)
            w["log"].pack(side=tk.LEFT)
            w["connect"] = ttk.Button(row, text="Conectar", command=lambda b=board: self.toggle_connection(b))
            w["connect"].pack(side=tk.LEFT, padx=(8, 0))
            w["identify"] = ttk.Button(row, text="Identificar", command=lambda b=board: self.identify(b),
                                       state=tk.DISABLED)
            w["identify"].pack(side=tk.LEFT, padx=(4, 0))
            w["reset"] = ttk.Button(row, text="Reiniciar", command=lambda b=board: self.reset_board(b),
                                    state=tk.DISABLED)
            w["reset"].pack(side=tk.LEFT, padx=(4, 0))
            w["state"] = tk.StringVar(value="desconectada")
            w["state_label"] = ttk.Label(row, textvariable=w["state"], anchor=tk.W)
            w["state_label"].pack(side=tk.LEFT, padx=(10, 0), fill=tk.X, expand=True)
        self.update_colors()

    def build_bottom_bar(self) -> None:
        bar = ttk.Frame(self.root, padding=(8, 6, 8, 8))
        bar.pack(side=tk.BOTTOM, fill=tk.X)
        self.active_label = tk.Label(bar, text="", font=("Segoe UI", 9, "bold"), foreground="white", width=9)
        self.active_label.pack(side=tk.LEFT, padx=(0, 8))
        self.full_button = ttk.Button(bar, text="Capturar campo completo", command=self.start_full_capture,
                                      state=tk.DISABLED)
        self.full_button.pack(side=tk.LEFT)
        self.verify_button = ttk.Button(bar, text="Verificar recorte na placa", command=self.start_verify,
                                        state=tk.DISABLED)
        self.verify_button.pack(side=tk.LEFT, padx=(8, 0))
        self.live_button = ttk.Button(bar, text="Ao vivo", command=self.toggle_live, state=tk.DISABLED)
        self.live_button.pack(side=tk.LEFT, padx=(8, 0))
        self.live_half = tk.BooleanVar(value=False)
        self.live_half_check = ttk.Checkbutton(bar, text="800x600", variable=self.live_half)
        self.live_half_check.pack(side=tk.LEFT, padx=(4, 0))
        self.export_button = ttk.Button(bar, text="Exportar", command=self.export)
        self.export_button.pack(side=tk.LEFT, padx=(8, 0))
        self.status = tk.StringVar(value="Desconectado")
        ttk.Label(bar, textvariable=self.status, anchor=tk.W).pack(side=tk.LEFT, padx=(16, 0), fill=tk.X,
                                                                    expand=True)

    def build_params_panel(self, parent) -> None:
        change = self.schedule_redraw

        self.params_title = tk.Label(parent, text="", font=("Segoe UI", 10, "bold"), anchor=tk.W)
        self.params_title.pack(fill=tk.X, pady=(0, 4))

        offsets = ttk.LabelFrame(parent, text="Sensor em relação à câmera (mm)", padding=6)
        offsets.pack(fill=tk.X)
        offsets.columnconfigure(1, weight=1)
        self.dx = NumberField(offsets, 0, "Direita (+) / esquerda (−)", 0, 0.5, 5, -300, 300, 1, change)
        self.dy = NumberField(offsets, 1, "Cima (+) / baixo (−)", 0, 0.5, 5, -300, 300, 1, change)
        self.dz = NumberField(offsets, 2, "Frente (+) / trás (−)", 0, 0.5, 5, -100, 100, 1, change)

        subject = ttk.LabelFrame(parent, text="Sujeito", padding=6)
        subject.pack(fill=tk.X, pady=(8, 0))
        subject.columnconfigure(1, weight=1)
        self.distance = NumberField(subject, 0, "Distância D (mm)", 300, 1, 10, 100, 5000, 0, change)
        ttk.Button(subject, text="Usar mediana do ToF", command=self.use_tof_median).grid(
            row=1, column=0, columnspan=2, sticky=tk.EW, pady=(4, 0))
        ttk.Button(subject, text="D do ChArUco (pose atual)",
                   command=lambda: self.slot.charuco.use_board_distance()).grid(
            row=2, column=0, columnspan=2, sticky=tk.EW, pady=(4, 0))

        optics = ttk.LabelFrame(parent, text="Óptica", padding=6)
        optics.pack(fill=tk.X, pady=(8, 0))
        optics.columnconfigure(1, weight=1)
        self.hfov = NumberField(optics, 0, "HFoV da câmera (°)", 69, 0.1, 1, 20, 140, 1, change)
        self.tof_fov = NumberField(optics, 1, "FoV do ToF (°)", 45, 0.1, 1, 10, 90, 1, change)

        self.advanced_open = False
        self.advanced_button = ttk.Button(parent, text="▸ Avançado", command=self.toggle_advanced)
        self.advanced_button.pack(fill=tk.X, pady=(8, 0))
        self.advanced = ttk.LabelFrame(parent, text="Rotação do ToF (°) e distorção", padding=6)
        self.advanced.columnconfigure(1, weight=1)
        self.yaw = NumberField(self.advanced, 0, "Yaw (em torno de Y)", 0, 0.1, 1, -30, 30, 2, change)
        self.pitch = NumberField(self.advanced, 1, "Pitch (em torno de X)", 0, 0.1, 1, -30, 30, 2, change)
        self.roll = NumberField(self.advanced, 2, "Roll (em torno de Z)", 0, 0.1, 1, -30, 30, 2, change)
        self.k1 = NumberField(self.advanced, 3, "k1 da câmera", 0, 0.01, 0.1, -1, 1, 3, change)
        ttk.Label(self.advanced, text="R = Rz(roll) · Rx(pitch) · Ry(yaw)", foreground="#666666").grid(
            row=4, column=0, columnspan=2, sticky=tk.W, pady=(4, 0))
        self.advanced_anchor = ttk.Frame(parent)
        self.advanced_anchor.pack(fill=tk.X)

        orientation = ttk.LabelFrame(parent, text="Orientação da grade", padding=6)
        orientation.pack(fill=tk.X, pady=(8, 0))
        self.vflip = tk.BooleanVar(value=False)
        self.hflip = tk.BooleanVar(value=False)
        ttk.Checkbutton(orientation, text="Inverter ToF vertical (L5CX_VFLIP)", variable=self.vflip,
                        command=change).pack(anchor=tk.W)
        ttk.Checkbutton(orientation, text="Inverter ToF horizontal (L5CX_HFLIP)", variable=self.hflip,
                        command=change).pack(anchor=tk.W)

        layers = ttk.LabelFrame(parent, text="Camadas visíveis", padding=6)
        layers.pack(fill=tk.X, pady=(8, 0))
        self.layers = {}
        for key, label in (("crop", "Recorte e grade uniforme"), ("plane", "Grade ToF no plano D"),
                           ("measured", "Zonas na distância medida"), ("values", "Valores em mm")):
            self.layers[key] = tk.BooleanVar(value=True)
            ttk.Checkbutton(layers, text=label, variable=self.layers[key], command=change).pack(anchor=tk.W)
            if key == "measured":
                # Pontos: centro de cada zona com a cor da leitura e o valor ao lado.
                # Zonas: o polígono da zona (com a própria leitura) pintado, e o valor no meio dele.
                self.zone_style = tk.StringVar(value="points")
                style = ttk.Frame(layers)
                style.pack(anchor=tk.W, padx=(20, 0))
                ttk.Radiobutton(style, text="Pontos", value="points", variable=self.zone_style,
                                command=change).pack(side=tk.LEFT)
                ttk.Radiobutton(style, text="Zonas preenchidas", value="zones", variable=self.zone_style,
                                command=change).pack(side=tk.LEFT, padx=(8, 0))

    def toggle_advanced(self) -> None:
        self.advanced_open = not self.advanced_open
        if self.advanced_open:
            self.advanced.pack(fill=tk.X, pady=(4, 0), before=self.advanced_anchor)
            self.advanced_button.config(text="▾ Avançado")
        else:
            self.advanced.pack_forget()
            self.advanced_button.config(text="▸ Avançado")

    def build_image_panel(self, parent) -> None:
        # Layout fixo, sem constrained_layout: ele recalculava o tamanho da imagem a cada mudança na largura
        # dos rótulos da escala (300 → 1000 mm), e a imagem pulsava no modo ao vivo
        self.figure = Figure(figsize=(8, 6))
        self.axes = self.figure.add_axes((0.005, 0.005, 0.99, 0.99))
        self.axes.set_xticks([])
        self.axes.set_yticks([])
        self.placeholder = np.full((geo.REF_H, geo.REF_W, 3), 48, np.uint8)
        # Pixel i em [i, i+1), a convenção da geometria (o padrão do matplotlib centra o pixel em i)
        self.image_artist = self.axes.imshow(self.placeholder, interpolation="antialiased",
                                             extent=(0, geo.REF_W, geo.REF_H, 0))
        self.placeholder_text = self.axes.text(geo.REF_W / 2, geo.REF_H / 2,
                                               "Conecte e clique em Capturar campo completo",
                                               ha="center", va="center", fontsize=12, color="#aaaaaa")
        self.axes.set_xlim(0, geo.REF_W)
        self.axes.set_ylim(geo.REF_H, 0)
        self.axes.set_autoscale_on(False)  # zonas projetadas fora da imagem não mexem nos eixos
        self.scalar = ScalarMappable(norm=Normalize(300, 1000), cmap=COLORMAP)
        # Imagem | espaço | barra | faixa fixa para rótulos e título da escala, tudo com a proporção da imagem
        divider = make_axes_locatable(self.axes)
        colorbar_axes = divider.append_axes("right", size="2.5%", pad=0.08)
        divider.append_size("right", axes_size.Fixed(COLORBAR_LABEL_IN))
        self.colorbar = self.figure.colorbar(self.scalar, cax=colorbar_axes)
        self.colorbar.set_label("Distância medida (mm)")
        self.colorbar.outline.set_visible(False)

        self.canvas = FigureCanvasTkAgg(self.figure, master=parent)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.canvas.mpl_connect("motion_notify_event", self.on_hover)
        self.hover_text = tk.StringVar(value="")
        ttk.Label(parent, textvariable=self.hover_text, anchor=tk.W, font=("Consolas", 9)).pack(fill=tk.X)

    def build_result_tab(self, notebook: ttk.Notebook) -> None:
        tab = ttk.Frame(notebook, padding=6)
        notebook.add(tab, text="Resultado")
        self.result_text = tk.Text(tab, wrap=tk.NONE, font=("Consolas", 9), height=28, state=tk.DISABLED,
                                   relief=tk.FLAT, background="#fafafa")
        self.result_text.tag_configure("title", font=("Consolas", 9, "bold"))
        self.result_text.tag_configure("error", foreground="#c0392b")
        self.result_text.tag_configure("warn", foreground="#b9770e")
        self.result_text.tag_configure("ok", foreground="#1e8449")
        self.result_text.tag_configure("muted", foreground="#777777")
        self.result_text.pack(fill=tk.BOTH, expand=True)

        self.snippet_label = tk.StringVar(value="")
        ttk.Label(tab, textvariable=self.snippet_label).pack(anchor=tk.W, pady=(8, 2))
        self.snippet_text = tk.Text(tab, wrap=tk.NONE, font=("Consolas", 9), height=7, state=tk.DISABLED,
                                    relief=tk.FLAT, background="#f0f0f0")
        self.snippet_text.pack(fill=tk.X)
        buttons = ttk.Frame(tab)
        buttons.pack(fill=tk.X, pady=(4, 0))
        ttk.Button(buttons, text="Copiar", command=self.copy_snippet).pack(side=tk.LEFT)
        ttk.Button(buttons, text="Aplicar na placa…",
                   command=lambda: self.rig.open_apply_dialog((self.active,))).pack(side=tk.LEFT, padx=(8, 0))

    def build_verify_tab(self, notebook: ttk.Notebook) -> None:
        tab = ttk.Frame(notebook, padding=6)
        notebook.add(tab, text="Verificação de recorte")
        self.verify_tab = tab
        self.verify_figure = Figure(figsize=(4, 4), constrained_layout=True)
        self.verify_axes = self.verify_figure.add_subplot()
        self.verify_canvas = FigureCanvasTkAgg(self.verify_figure, master=tab)
        self.verify_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.verify_text = tk.Text(tab, wrap=tk.WORD, font=("Consolas", 9), height=10, state=tk.DISABLED,
                                   relief=tk.FLAT, background="#fafafa")
        self.verify_text.tag_configure("error", foreground="#c0392b")
        self.verify_text.tag_configure("ok", foreground="#1e8449")
        self.verify_text.pack(fill=tk.X, pady=(6, 0))
        self.clear_verification()

    def build_log_tab(self, notebook: ttk.Notebook) -> None:
        tab = ttk.Frame(notebook, padding=6)
        notebook.add(tab, text="Log das placas")
        bar = ttk.Frame(tab)
        bar.pack(fill=tk.X)
        ttk.Button(bar, text="Limpar", command=self.clear_log).pack(side=tk.RIGHT)
        self.autoscroll = tk.BooleanVar(value=True)
        ttk.Checkbutton(bar, text="Rolar automaticamente", variable=self.autoscroll).pack(side=tk.RIGHT, padx=8)
        self.log = ScrolledText(tab, wrap=tk.CHAR, font=("Consolas", 9), state=tk.DISABLED,
                                background="#1e1e1e", foreground="#d4d4d4", insertbackground="#d4d4d4")
        self.log.pack(fill=tk.BOTH, expand=True, pady=(4, 0))
        self.log.tag_configure("E", foreground="#f48771")
        self.log.tag_configure("W", foreground="#e5c07b")
        self.log.tag_configure("I", foreground="#98c379")
        self.log.tag_configure("app", foreground="#61afef")

    def show_help(self) -> None:
        window = tk.Toplevel(self.root)
        window.title("Como calibrar")
        window.geometry("880x700")
        text = ScrolledText(window, wrap=tk.WORD, font=("Segoe UI", 10), padx=12, pady=10)
        text.insert("1.0", HELP_TEXT)
        text.config(state=tk.DISABLED)
        text.pack(fill=tk.BOTH, expand=True)

    def update_colors(self) -> None:
        for board, slot in self.slots.items():
            slot.widgets["swatch"].config(background=slot.color)
            radio = self.active_radios[board]
            radio.config(selectcolor=slot.color, activebackground=slot.color,
                         foreground="white" if board == self.active else readable_color(slot.color))

    # ------------------------------------------------------------ Placa ativa

    def panel_state(self) -> dict:
        state = {name: getattr(self, name).var.get() for name in PANEL_FIELDS}
        state.update(vflip=self.vflip.get(), hflip=self.hflip.get())
        return state

    def default_panel_state(self, slot: BoardSlot) -> dict:
        state = {name: getattr(self, name).format(getattr(self, name).default) for name in PANEL_FIELDS}
        state.update(vflip=bool(slot.calib_defines.get("L5CX_VFLIP", 0)),
                     hflip=bool(slot.calib_defines.get("L5CX_HFLIP", 0)))
        return state

    def load_panel_state(self, state: dict) -> None:
        for name in PANEL_FIELDS:
            if name in state:
                getattr(self, name).var.set(state[name])
        self.vflip.set(bool(state.get("vflip", False)))
        self.hflip.set(bool(state.get("hflip", False)))

    def panel_value(self, board: str, name: str) -> float | None:
        """Valor de um campo do painel para a placa (o painel mostra só a ativa)."""
        if board == self.active:
            return getattr(self, name).get()
        state = self.slots[board].panel or {}
        try:
            return float(str(state.get(name, "")).replace(",", "."))
        except ValueError:
            return None

    def board_hfov(self, board: str) -> float:
        return self.panel_value(board, "hfov") or 69.0

    def switch_board(self, board: str, force: bool = False) -> None:
        if board == self.active and not force:
            return
        old = self.slot
        if board != self.active:
            if old.stream is not None and not self.rig.owns_stream(old.name):
                self.stop_live()  # o stream de uma placa só aparece com ela ativa
            old.panel = self.panel_state()
        self.active = board
        self.active_var.set(board)
        slot = self.slot
        self.load_panel_state(slot.panel or self.default_panel_state(slot))
        slot.charuco.tab.tkraise()
        if slot.full_frame is not None:
            self.image_artist.set_data(slot.full_frame.image)
            self.placeholder_text.set_visible(False)
        else:
            self.image_artist.set_data(self.placeholder)
            self.placeholder_text.set_visible(True)
        charuco = slot.charuco
        self.set_intrinsics_mode(charuco.intrinsics if charuco.use_intrinsics.get() else None, board)
        if slot.verify_view:
            self.draw_verification(*slot.verify_view)
        else:
            self.clear_verification()
        color = readable_color(slot.color)
        self.params_title.config(text=f"Placa {board}: janela e ToF", foreground=color)
        self.active_label.config(text=f"Placa {board}", background=slot.color)
        self.snippet_label.set(f"Janela e flips do ToF da placa {board} (defines do bloco CALIB)")
        self.update_colors()
        self.redraw_overlays()
        self.update_buttons()

    def ensure_active(self, board: str) -> None:
        if board != self.active:
            self.switch_board(board)

    # ------------------------------------------------------------ Portas e conexão

    def refresh_ports(self) -> None:
        self.ports = list_serial_ports()
        labels = [port_label(p) for p in self.ports]
        # Sem palpite pela ordem das portas: a de dados fica em automático (o INFO diz qual placa está em cada uma) e
        # a de log em nenhuma, como no capture_app
        for slot in self.slots.values():
            w = slot.widgets
            if slot.connected:
                continue
            previous_data, previous_log = w["data"].get(), w["log"].get()
            w["data"]["values"] = [AUTO_PORT] + labels
            w["log"]["values"] = [NO_PORT] + labels
            w["data"].set(previous_data if previous_data in w["data"]["values"] else AUTO_PORT)
            w["log"].set(previous_log if previous_log in w["log"]["values"] else NO_PORT)

    def selected_port(self, combo: ttk.Combobox) -> str | None:
        """Porta escolhida na caixa; None para automático/nenhuma (as duas caixas têm uma opção antes das portas)."""
        index = combo.current() - 1
        if index < 0 or index >= len(self.ports):
            return None
        return self.ports[index].device

    def select_port(self, combo: ttk.Combobox, device: str) -> None:
        for i, p in enumerate(self.ports):
            if p.device == device:
                combo.current(i + 1)
                return

    def detect(self, only: str | None = None) -> None:
        """INFO em todas as portas da Espressif livres; conecta cada placa achada no seu slot (só a `only`, se
        dada: é o Conectar de um slot em automático)."""
        if self.detecting:
            return
        self.refresh_ports()
        in_use = {s.data_link.port for s in self.slots.values() if s.data_link is not None}
        in_use |= {s.stream.port for s in self.slots.values() if s.stream is not None}
        ports = [p.device for p in self.ports if p.vid == ESPRESSIF_VID and p.device not in in_use]
        if not ports:
            message = "Nenhuma porta da Espressif livre para detectar"
            self.set_status(message)
            if only:
                messagebox.showerror("Calibração", f"{message}: ligue a placa {only} no USB nativo.")
            return
        self.detecting = True
        self.set_status(f"Detectando {'a placa ' + only if only else 'placas'} em {', '.join(ports)}...")

        def work():
            try:
                found, errors = detect_boards(ports)
                self.events.put(("detected", (found, errors, only), None))
            except ProtocolError as error:
                self.events.put(("detected", ({}, {"": str(error)}, only), None))

        threading.Thread(target=work, daemon=True).start()

    def on_detected(self, found: dict, errors: dict, only: str | None = None) -> None:
        self.detecting = False
        for port, error in errors.items():
            self.on_command_error(f"{port}: {error}" if port else error)
        if only and only not in found:
            seen = ", ".join(f"{n} em {b.port}" for n, b in sorted(found.items()))
            self.set_status(f"Placa {only} não encontrada")
            messagebox.showerror("Calibração", f"A placa {only} não respondeu em nenhuma porta livre da Espressif"
                                 + (f" (achadas: {seen})" if seen else "") + ".\n\nConfira o cabo no USB nativo.")
            return
        if not found:
            self.set_status("Nenhuma placa com o firmware calib_v2 encontrada")
            return
        for name, board in sorted(found.items()):
            if name not in self.slots:
                self.append_app_log(f"{board.port}: placa {name} desconhecida (esperadas A e B)")
                continue
            slot = self.slots[name]
            color = rgb_hex(board.info.led_rgb)
            if color and board.info.led_rgb:
                slot.color = color
            if slot.connected:
                continue
            if only and name != only:
                if not self.selected_port(slot.widgets["data"]):  # em automático: já deixa a porta certa
                    self.select_port(slot.widgets["data"], board.port)
                continue
            self.select_port(slot.widgets["data"], board.port)
            self.append_app_log(f"{board.port}: {board.info.describe()}", name)
            self.connect(name)
        self.update_colors()
        self.set_status("Placas detectadas: " + ", ".join(f"{n} em {b.port}" for n, b in sorted(found.items())))

    def toggle_connection(self, board: str) -> None:
        if self.slots[board].connected:
            self.disconnect(board)
        else:
            self.connect(board)

    def connect(self, board: str) -> None:
        slot = self.slots[board]
        w = slot.widgets
        data_port = self.selected_port(w["data"])
        log_port = self.selected_port(w["log"])
        if not data_port:
            if w["data"].get() == AUTO_PORT:
                self.detect(only=board)  # acha a porta pelo INFO e volta aqui com ela escolhida
            else:
                messagebox.showerror("Calibração", f"Escolha a porta de dados da placa {board} (USB nativo).")
            return
        others = [s for s in self.slots.values() if s is not slot]
        used = {s.data_link.port for s in others if s.data_link} | {s.log_link.port for s in others if s.log_link}
        if data_port == log_port or data_port in used or (log_port and log_port in used):
            messagebox.showerror("Calibração", "Cada porta só pode ser usada por uma placa e uma função.")
            return

        try:
            slot.data_link = open_port(data_port)
            if log_port:
                slot.log_link = open_port(log_port)
                slot.log_link.baudrate = LOG_BAUDRATE
        except serial.SerialException as error:
            self.disconnect(board)
            messagebox.showerror("Calibração", f"Não foi possível abrir a porta:\n{error}")
            return

        if slot.log_link:
            slot.log_reader = LogReader(slot.log_link, self.events, board)
            slot.log_reader.start()

        w["connect"].config(text="Desconectar")
        w["data"].config(state=tk.DISABLED)
        w["log"].config(state=tk.DISABLED)
        log_info = f", log em {log_port}" if log_port else ", sem log"
        w["state"].set(f"conectada: dados em {data_port}{log_info}")
        self.append_app_log(f"Conectada (dados {data_port}{log_info})", board)
        self.update_buttons()
        self.run_command("INFO", self.info_worker, board=board)

    def swap_ports(self, board: str, actual: str) -> bool:
        """A porta escolhida para `board` respondeu como `actual` (o preenchimento automático só segue a ordem das
        portas). Com o slot `actual` livre, troca as portas dos dois slots e conecta cada placa no seu."""
        other = self.slots.get(actual)
        if other is None or other.connected:
            return False
        mine, theirs = self.slots[board].widgets, other.widgets
        for key in ("data", "log"):
            a, b = mine[key].current(), theirs[key].current()
            for combo, index in ((mine[key], b), (theirs[key], a)):
                if index >= 0:
                    combo.current(index)
                else:
                    combo.set("")
        self.append_app_log(f"A porta escolhida é a placa {actual}: portas de {board} e {actual} trocadas", board)
        self.connect(actual)
        if mine["data"].get():  # porta que estava no outro slot, ou automático (detecta)
            self.connect(board)
        return True

    def disconnect(self, board: str) -> None:
        slot = self.slots[board]
        if slot.stream:
            reader, slot.stream = slot.stream, None
            reader.stop()
        if slot.log_reader:
            slot.log_reader.stop()
            slot.log_reader.join(timeout=1)
            slot.log_reader = None
        for link in (slot.data_link, slot.log_link):
            if link:
                try:
                    link.close()
                except serial.SerialException:
                    pass
        slot.data_link = None
        slot.log_link = None
        slot.busy = False
        w = slot.widgets
        w["connect"].config(text="Conectar")
        w["data"].config(state="readonly")
        w["log"].config(state="readonly")
        w["state"].set("desconectada")
        w["state_label"].config(foreground="")
        self.update_buttons()

    def reset_board(self, board: str) -> None:
        """Pulso no RTS da porta de log, que no conversor USB-serial aciona o EN da placa."""
        slot = self.slots[board]
        if not slot.log_link:
            return
        self.append_app_log("Reiniciando a placa", board)
        slot.log_link.dtr = False
        slot.log_link.rts = True
        time.sleep(0.1)
        slot.log_link.rts = False

    def identify(self, board: str) -> None:
        self.run_command("IDENTIFY", lambda link, post: identify(link), board=board)

    def update_buttons(self) -> None:
        for board, slot in self.slots.items():
            w = slot.widgets
            w["identify"].config(state=tk.NORMAL if slot.idle else tk.DISABLED)
            w["reset"].config(state=tk.NORMAL if slot.log_link else tk.DISABLED)
            slot.charuco.update_buttons(slot.idle)
        slot = self.slot
        live = slot.stream is not None  # durante o stream a porta de dados fica com o processo do stream
        idle = slot.idle
        self.full_button.config(state=tk.NORMAL if idle else tk.DISABLED)
        self.verify_button.config(state=tk.NORMAL if idle else tk.DISABLED)
        own_live = live and not self.rig.owns_stream(self.active)
        self.live_button.config(text="Parar" if own_live else "Ao vivo",
                                state=tk.NORMAL if own_live or idle else tk.DISABLED)
        self.live_half_check.config(state=tk.DISABLED if live else tk.NORMAL)
        self.rig.update_buttons()

    # ------------------------------------------------------------ Comandos (em thread)

    def poster(self, board: str | None):
        return lambda kind, payload: self.events.put((kind, payload, board))

    def run_command(self, name: str, worker, *args, board: str | None = None) -> bool:
        """Roda worker(link, post, *args) numa thread, com a placa ocupada até o fim."""
        board = board or self.active
        slot = self.slots[board]
        if not slot.idle:
            return False
        slot.busy = True
        self.update_buttons()
        self.set_status(f"[{board}] {name}...")
        self.append_app_log(f"{name} enviado", board)
        threading.Thread(target=self.command_thread, args=(name, worker, slot.data_link, board) + args,
                         daemon=True).start()
        return True

    def command_thread(self, name: str, worker, link, board: str, *args) -> None:
        post = self.poster(board)
        try:
            worker(link, post, *args)
        except (ProtocolError, serial.SerialException, OSError, ValueError) as error:
            post("cmd_error", f"{name}: {error}")
        finally:
            post("cmd_done", None)

    def run_pair_command(self, name: str, worker, *args) -> bool:
        """Roda worker(links, post, *args) com as duas placas ocupadas (links = {nome: porta aberta})."""
        if not all(s.idle for s in self.slots.values()):
            return False
        links = {b: s.data_link for b, s in self.slots.items()}
        for slot in self.slots.values():
            slot.busy = True
        self.update_buttons()
        self.set_status(f"[A+B] {name}...")
        self.append_app_log(f"{name} enviado às duas placas")

        def thread():
            post = self.poster(None)
            try:
                worker(links, post, *args)
            except (ProtocolError, serial.SerialException, OSError, ValueError) as error:
                post("cmd_error", f"{name}: {error}")
            except Exception as error:  # cv2.error e afins, para a placa não ficar ocupada para sempre
                post("cmd_error", f"{name}: {type(error).__name__}: {error}")
            finally:
                for board in links:
                    self.events.put(("cmd_done", None, board))

        threading.Thread(target=thread, daemon=True).start()
        return True

    def info_worker(self, link, post) -> None:
        stop_stream(link)  # stream que tenha sobrado de uma sessão anterior
        post("info_ok", request_info(link))

    def full_worker(self, link, post) -> None:
        started = time.monotonic()
        frame = capture_full(link)
        post("full_ok", (frame, time.monotonic() - started))

    def verify_worker(self, link, post, request: dict, full: Frame | None) -> None:
        started = time.monotonic()
        frame = capture_crop(link, request["sensor_x"], request["sensor_y"], request["sensor_side"])
        check = probe = None
        if full is not None:
            check = geo.locate_crop(full.image, frame.image, request["sensor_x"], request["sensor_y"],
                                    request["sensor_side"], request["crop_x"], request["crop_y"])
            if check.ambiguous_vertical:
                # Janela centralizada não distingue o espelhamento: repete com a janela encostada no topo
                post("status", "Janela centralizada: conferindo a convenção com uma janela no topo...")
                top = capture_crop(link, request["sensor_x"], 0, request["sensor_side"])
                probe = geo.locate_crop(full.image, top.image, request["sensor_x"], 0, request["sensor_side"],
                                        request["crop_x"], 0)
        post("crop_ok", (frame, check, request, time.monotonic() - started, probe))

    def start_full_capture(self) -> None:
        self.run_command("CAPTURE_FULL", self.full_worker)

    def start_verify(self) -> None:
        slot = self.slot
        result, params = slot.result, slot.params
        if result is None or params is None:
            messagebox.showerror("Calibração", "Parâmetros inválidos.")
            return
        if not result.ok:
            messagebox.showerror("Calibração", "O recorte calculado é inválido:\n\n" + "\n".join(result.errors))
            return
        if slot.full_frame is None:
            if not messagebox.askyesno("Calibração", "Ainda não há captura de campo completo, então o recorte não "
                                       "poderá ser localizado. Pedir o recorte mesmo assim?"):
                return
        request = {
            "crop_x": result.crop_x, "crop_y": result.crop_y, "crop_size": result.crop_size,
            "sensor_x": result.sensor_x, "sensor_y": result.sensor_y, "sensor_side": result.sensor_side,
            "vflip": params.vflip, "hflip": params.hflip,
        }
        self.run_command(result.capture_crop_command(), self.verify_worker, request, slot.full_frame)

    # ------------------------------------------------------------ Stream (ao vivo)

    def begin_stream(self, board: str, width: int, on_image, on_tof, end_kind: str) -> StreamProcess | None:
        """Passa a porta de dados da placa para um StreamProcess. O fim chega como evento end_kind."""
        slot = self.slots[board]
        if not slot.idle:
            return None
        # A leitura roda num processo próprio, que abre a porta: o desenho do matplotlib segura o GIL por
        # dezenas de ms, e o driver serial do Windows perde bytes com 20 ms sem leitura
        port = slot.data_link.port
        slot.data_link.close()
        slot.data_link = None
        reader = StreamProcess(port, on_image, on_tof, None, width)
        post = self.poster(board)
        reader.on_end = lambda end, error: post(end_kind, (reader, end, error))
        slot.stream = reader
        reader.start()
        self.append_app_log(f"Ao vivo: {reader.line}", board)
        self.update_buttons()
        return reader

    def finish_stream(self, board: str, reader: StreamProcess) -> bool:
        """Depois do fim de um stream: reabre a porta de dados. False se o stream era de outra sessão."""
        slot = self.slots[board]
        if reader is not slot.stream:
            return False
        slot.stream = None
        try:
            slot.data_link = open_port(reader.port)
        except serial.SerialException as exc:
            self.on_command_error(f"Não foi possível reabrir {reader.port}: {exc}", board)
            self.disconnect(board)
            return False
        self.update_buttons()
        return True

    def stop_stream_of(self, board: str) -> None:
        reader = self.slots[board].stream
        if reader is not None:
            threading.Thread(target=reader.stop, daemon=True).start()  # o fim chega pelo evento do stream

    def toggle_live(self) -> None:
        if self.slot.stream:
            self.stop_live()
        else:
            self.start_live()

    def start_live(self) -> None:
        slot, board = self.slot, self.active
        width = 800 if self.live_half.get() else geo.REF_W
        slot.stream_stats = StreamStats()
        slot.live_image = slot.live_tof = None
        slot.live_shown = (None, None)

        def on_image(item: StreamImage) -> None:
            """Thread de decodificação do stream: a imagem vira 1600x1200, a resolução da geometria."""
            if (item.img_w, item.img_h) != (geo.REF_W, geo.REF_H):
                import cv2

                item.image = cv2.resize(item.image, (geo.REF_W, geo.REF_H), interpolation=cv2.INTER_LINEAR)
            slot.stream_stats.add_image(item)
            slot.live_image = item

        def on_tof(item: StreamTof) -> None:
            slot.stream_stats.add_tof(item)
            slot.live_tof = item

        if self.begin_stream(board, width, on_image, on_tof, "live_end"):
            self.set_status(f"[{board}] Ao vivo: ajustando a câmera...")

    def stop_live(self) -> None:
        if self.slot.stream:
            self.set_status(f"[{self.active}] Parando o stream...")
            self.live_button.config(state=tk.DISABLED)
            self.stop_stream_of(self.active)

    def update_live(self, force: bool = False) -> None:
        """Mostra o par mais recente da placa ativa como a captura atual, no máximo a cada LIVE_REDRAW_MS."""
        slot = self.slot
        image, tof = slot.live_image, slot.live_tof
        key = (image.frame_id if image else None, tof.tof_id if tof else None)
        if tof is None or key == slot.live_shown:
            return
        now = time.monotonic()
        if not force and (now - slot.live_last_draw) * 1000 < LIVE_REDRAW_MS:
            return

        if image is not None and key[0] != slot.live_shown[0]:
            self.image_artist.set_data(image.image)
            self.placeholder_text.set_visible(False)
        pixels = image.image if image is not None else self.image_artist.get_array()
        skew = tof.t_ms - image.t_ms if image is not None else 0
        slot.full_frame = Frame(pixels, image.jpeg if image else b"", geo.REF_W, geo.REF_H,
                                (0, 0, geo.SENSOR_W, geo.SENSOR_H), skew, tof.distance_mm, tof.target_status)
        slot.full_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        slot.live_shown = key
        slot.live_last_draw = now

        self.redraw_overlays()
        if slot.stream:
            self.set_status(f"[{self.active}] Ao vivo: {slot.stream_stats.describe()}")

    def on_live_end(self, board: str, reader, end, error) -> None:
        if board == self.active:
            self.update_live(force=True)  # o último par fica na tela, como uma captura
        if not self.finish_stream(board, reader):
            return
        if error:
            self.on_command_error(f"Ao vivo: {error}", board)
        summary = end.describe() if end else "stream interrompido"
        if reader.errors or reader.host_dropped:
            summary += f"; {reader.errors} erros de recepção, {reader.host_dropped} quadros pulados no PC"
            for reason in reader.error_log:
                self.append_log(f"» [{board}] Ao vivo: {reason}", "W")
        self.append_app_log(f"Ao vivo: {summary}", board)
        if not error:
            self.set_status(f"[{board}] Ao vivo parado: {summary}")
        self.update_buttons()

    # ------------------------------------------------------------ Resultados dos comandos

    def on_info(self, board: str, info: dict) -> None:
        slot = self.slots[board]
        slot.info = info
        self.append_app_log("INFO: " + json.dumps(info, ensure_ascii=False), board)
        try:
            board_info = BoardInfo.from_info(info)
        except ProtocolError as error:
            slot.board_info = None
            self.on_command_error(str(error), board)
            self.set_slot_state(board, f"{slot.widgets['state'].get()}; firmware sem identidade", "warn")
            return
        if board_info.board_name != board:
            port = slot.data_link.port if slot.data_link else "?"
            self.disconnect(board)
            if self.swap_ports(board, board_info.board_name):
                return
            messagebox.showerror("Calibração", f"A porta {port} é a placa {board_info.board_name}, não a {board}.\n\n"
                                 "Use \"Detectar placas\" ou escolha a porta no outro slot.")
            return
        slot.set_board_info(board_info)
        self.rig.on_board_info()
        self.update_colors()
        source = {"nvs": " (NVS)", "firmware": " (compilada)"}.get(board_info.calib_source, "")
        state = (f"{slot.widgets['state'].get().split(';')[0]}; {board_info.version}, calibração "
                 f"{board_info.calib_id}{source}")
        if board_info.calib_source == "firmware" and board_info.calib_fallback:
            self.append_log(f"» [{board}] Calibração compilada no firmware: {board_info.calib_fallback}", "I")
        if not board_info.calib_store:
            self.append_log(f"» [{board}] Atenção: firmware sem CALIB_SET; o \"Aplicar nas placas…\" não funciona "
                            "nesta placa (regrave o calib_v2)", "W")
            self.set_slot_state(board, state + "; firmware sem CALIB_SET", "warn")
        else:
            self.set_slot_state(board, state, None)
        if board == self.active:
            self.update_result_text()

    def set_slot_state(self, board: str, text: str, level: str | None) -> None:
        w = self.slots[board].widgets
        w["state"].set(text)
        w["state_label"].config(foreground={"warn": "#b9770e", "error": "#c0392b"}.get(level, ""))

    def on_full_capture(self, board: str, frame: Frame, elapsed_s: float) -> None:
        if (frame.img_w, frame.img_h) != (geo.REF_W, geo.REF_H):
            self.on_command_error(f"Captura de {frame.img_w}x{frame.img_h}, esperado {geo.REF_W}x{geo.REF_H}", board)
            return
        self.show_frame(frame, board)
        message = f"Campo completo: {frame.describe()} ({elapsed_s:.1f} s)"
        self.append_app_log(message, board)
        self.set_status(f"[{board}] {message}")

    def show_frame(self, frame: Frame, board: str | None = None) -> None:
        """Guarda a captura de campo completo da placa (nova ou uma pose ChArUco) e, se ativa, redesenha."""
        board = board or self.active
        slot = self.slots[board]
        slot.full_frame = frame
        slot.full_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if board == self.active:
            self.image_artist.set_data(frame.image)
            self.placeholder_text.set_visible(False)
            self.redraw_overlays()

    def on_crop(self, board: str, frame: Frame, check: geo.CropCheck | None, request: dict, elapsed_s: float,
                probe: geo.CropCheck | None = None) -> None:
        slot = self.slots[board]
        slot.verification = {
            "request": request,
            "received": {"img_w": frame.img_w, "img_h": frame.img_h, "window": list(frame.window),
                         "skew_ms": frame.skew_ms},
            "check": check.to_dict() if check else None,
            "probe_top": probe.to_dict() if probe else None,
            "window_convention": (probe or check).convention if check else None,
            "stamp": datetime.now().isoformat(timespec="seconds"),
        }
        slot.verify_view = (frame, check, request, probe)
        summary = check.diagnosis if check else "recorte recebido (sem campo completo para comparar)"
        self.append_app_log(f"Recorte: {frame.describe()} ({elapsed_s:.1f} s) — {summary}", board)
        self.set_status(f"[{board}] {summary}")
        if board == self.active:
            self.draw_verification(*slot.verify_view)
            self.notebook.select(self.verify_tab)
            self.update_result_text()

    def on_command_error(self, message: str, board: str | None = None) -> None:
        prefix = f"[{board}] " if board else ""
        self.append_log(f"» {datetime.now():%H:%M:%S}  {prefix}Erro: {message}", "E")
        self.set_status(f"{prefix}Erro: {message}")

    # ------------------------------------------------------------ Parâmetros e sobreposições

    def read_params(self) -> geo.CalibParams | str:
        fields = {"dx": self.dx, "dy": self.dy, "dz": self.dz, "D": self.distance, "HFoV": self.hfov,
                  "FoV do ToF": self.tof_fov, "yaw": self.yaw, "pitch": self.pitch, "roll": self.roll,
                  "k1": self.k1}
        values = {}
        for name, field_ in fields.items():
            value = field_.get()
            if value is None:
                return f"valor inválido em {name}"
            values[name] = value
        if values["D"] - values["dz"] < 50:
            return "D − dz precisa ser de pelo menos 50 mm"
        if not 10 <= values["HFoV"] <= 170 or not 5 <= values["FoV do ToF"] <= 120:
            return "campo de visão fora da faixa"
        return geo.CalibParams(
            dx_mm=values["dx"], dy_mm=values["dy"], dz_mm=values["dz"], distance_mm=values["D"],
            hfov_deg=values["HFoV"], tof_fov_deg=values["FoV do ToF"],
            yaw_deg=values["yaw"], pitch_deg=values["pitch"], roll_deg=values["roll"], k1=values["k1"],
            vflip=self.vflip.get(), hflip=self.hflip.get(),
            intrinsics=self.slot.charuco.active_intrinsics(),
        )

    def set_panel_values(self, values: dict, board: str | None = None) -> None:
        """Preenche os campos do painel (nomes de calib_extrinsic.PARAM_NAMES) e redesenha."""
        self.ensure_active(board or self.active)
        fields = {"dx_mm": self.dx, "dy_mm": self.dy, "dz_mm": self.dz, "yaw_deg": self.yaw,
                  "pitch_deg": self.pitch, "roll_deg": self.roll, "tof_fov_deg": self.tof_fov}
        for name, value in values.items():
            if name in fields:
                fields[name].set(value)
        if any(name in values for name in ("yaw_deg", "pitch_deg", "roll_deg")) and not self.advanced_open:
            self.toggle_advanced()
        self.schedule_redraw()

    def set_intrinsics_mode(self, intrinsics, board: str | None = None) -> None:
        """Com intrínsecos calibrados, HFoV e k1 só mostram o equivalente (só para a placa ativa)."""
        if board is not None and board != self.active:
            return
        state = tk.DISABLED if intrinsics else tk.NORMAL
        self.hfov.spin.config(state=state)
        self.k1.spin.config(state=state)
        if intrinsics:
            self.hfov.var.set(self.hfov.format(intrinsics.hfov_deg))
            self.k1.var.set(self.k1.format(intrinsics.dist[0]))
        self.schedule_redraw()

    def schedule_redraw(self) -> None:
        if not self.redraw_pending:
            self.redraw_pending = True
            self.root.after(REDRAW_DELAY_MS, self.redraw_overlays)

    def oriented_tof(self) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """(distância, status, válida) da última captura da placa ativa, orientados com os flips escolhidos."""
        slot = self.slot
        frame = slot.full_frame
        if frame is None or slot.params is None:
            return None
        flip = lambda grid: geo.apply_flips(grid, slot.params.vflip, slot.params.hflip)  # noqa: E731
        return flip(frame.distance_mm), flip(frame.target_status), flip(frame.valid)

    def redraw_overlays(self) -> None:
        self.redraw_pending = False
        slot = self.slot
        params = self.read_params()
        if isinstance(params, str):
            self.set_status(f"Parâmetros: {params}")
            return
        slot.params = params
        slot.model = geo.build_model(params)
        slot.result = geo.compute_calibration(params)

        for artist in self.overlay_artists:
            artist.remove()
        self.overlay_artists = []
        add = self.overlay_artists.append
        ax = self.axes
        model, result = slot.model, slot.result
        z = params.distance_mm / 1000.0

        polygons = geo.zone_polygons_uv(model, z)
        self.plane_polygons = [MplPath(polygons[r, c]) for r in range(8) for c in range(8)]

        if self.layers["crop"].get():
            x, y, s = result.crop_x, result.crop_y, result.crop_size
            color = "#ffd60a" if result.ok else "#ff4d4d"
            add(ax.add_patch(Rectangle((x, y), s, s, fill=False, edgecolor=color, linewidth=2)))
            steps = [s * i / 8 for i in range(1, 8)]
            lines = [[(x + k, y), (x + k, y + s)] for k in steps] + [[(x, y + k), (x + s, y + k)] for k in steps]
            add(ax.add_collection(LineCollection(lines, colors=color, linewidths=0.7, linestyles="--", alpha=0.85)))

        if self.layers["plane"].get():
            add(ax.add_collection(PolyCollection(polygons.reshape(64, 4, 2), facecolors="none",
                                                 edgecolors="white", linewidths=0.6, alpha=0.9)))

        tof = self.oriented_tof()
        if tof is not None and self.layers["measured"].get():
            self.draw_measured_zones(tof, z)

        for artist in slot.charuco.overlay_artists(ax, model):
            add(artist)

        self.canvas.draw_idle()
        self.update_result_text()
        if result.ok:
            self.set_status(f"[{self.active}] Recorte X={result.crop_x} Y={result.crop_y} lado={result.crop_size}  |  "
                            f"{result.capture_crop_command()}")
        else:
            self.set_status(f"[{self.active}] Recorte inválido: " + "; ".join(result.errors))

    def draw_measured_zones(self, tof, z: float) -> None:
        distance, _, valid = tof
        add = self.overlay_artists.append
        ax = self.axes
        model = self.slot.model

        plane_centers = geo.zone_centers_plane_uv(model, z)
        usable = valid & (distance > 0)
        measured = geo.zone_centers_measured_uv(model, np.where(usable, distance, 1000))

        if usable.any():
            values = distance[usable].astype(float)
            low, high = float(values.min()), float(values.max())
            if high - low < 1:
                low, high = low - 10, high + 10
            self.scalar.set_clim(low, high)
            uv = measured[usable]
            show_values = self.layers["values"].get()
            if self.zone_style.get() == "zones":
                polygons = geo.zone_polygons_measured_uv(model, np.where(usable, distance, 1000))[usable]
                colors = self.scalar.to_rgba(values, alpha=ZONE_FILL_ALPHA)
                add(ax.add_collection(PolyCollection(polygons, facecolors=colors, edgecolors="black",
                                                     linewidths=0.5, zorder=3)))
                if show_values:
                    for (u, v), d in zip(uv, values):
                        add(ax.text(u, v, f"{int(d)}", fontsize=8, color="white", ha="center", va="center",
                                    zorder=5, path_effects=TEXT_OUTLINE, clip_on=True))
            else:
                add(ax.scatter(uv[:, 0], uv[:, 1], c=values, cmap=COLORMAP, norm=self.scalar.norm, s=46,
                               edgecolors="black", linewidths=0.6, zorder=4))
                if show_values:
                    for (u, v), d in zip(uv, values):
                        add(ax.text(u + 9, v, f"{int(d)}", fontsize=7, color="white", va="center", zorder=5,
                                    path_effects=TEXT_OUTLINE, clip_on=True))

            # Zona mais próxima, para o teste de orientação
            masked = np.where(usable, distance, np.iinfo(np.int16).max)
            row, col = np.unravel_index(np.argmin(masked), masked.shape)
            corners = geo.zone_polygon_measured_uv(model, row, col, float(distance[row, col]))
            add(ax.add_patch(Polygon(corners, closed=True, fill=False, edgecolor="#ff1f1f", linewidth=2.2,
                                     zorder=6)))

        if (~usable).any():
            uv = plane_centers[~usable]
            add(ax.scatter(uv[:, 0], uv[:, 1], marker="x", c="#9a9a9a", s=30, linewidths=1.2, zorder=4))

    # ------------------------------------------------------------ Leitura sob o cursor

    def on_hover(self, event) -> None:
        slot = self.slot
        if event.inaxes is not self.axes or event.xdata is None or slot.result is None:
            self.hover_text.set("")
            return
        x, y = event.xdata, event.ydata
        parts = [f"[{self.active}] x={x:7.1f}  y={y:7.1f}"]
        frame = slot.full_frame
        if frame is not None:
            col, row = int(x), int(y)
            if 0 <= row < frame.img_h and 0 <= col < frame.img_w:
                r, g, b = frame.image[row, col]
                parts.append(f"RGB({r},{g},{b})")

        result = slot.result
        cell = result.crop_size / 8
        cr, cc = math.floor((y - result.crop_y) / cell), math.floor((x - result.crop_x) / cell)
        if 0 <= cr < 8 and 0 <= cc < 8:
            parts.append(f"célula do recorte ({cr},{cc})")

        zone = next((i for i, path in enumerate(self.plane_polygons) if path.contains_point((x, y))), None)
        if zone is not None:
            zr, zc = divmod(zone, 8)
            rr, rc = geo.raw_index(zr, zc, slot.params.vflip, slot.params.hflip)
            text = f"zona ToF ({zr},{zc}) [crua ({rr},{rc})]"
            tof = self.oriented_tof()
            if tof is not None:
                distance, status, valid = tof
                state = "válida" if valid[zr, zc] else "inválida"
                text += f": {distance[zr, zc]} mm, status {status[zr, zc]} ({state})"
            parts.append(text)
        self.hover_text.set("   |   ".join(parts))

    def use_tof_median(self) -> None:
        frame = self.slot.full_frame
        if frame is None:
            messagebox.showinfo("Calibração", "Capture o campo completo primeiro.")
            return
        median = geo.center_median_mm(frame.distance_mm, frame.valid)
        if median is None:
            messagebox.showwarning("Calibração", "Nenhuma zona válida no 4x4 central.")
            return
        dz = self.dz.get() or 0.0
        self.distance.set(median + dz)
        self.append_app_log(f"D = mediana do ToF {median:.0f} mm + dz {dz:.1f} mm = {median + dz:.0f} mm",
                            self.active)

    # ------------------------------------------------------------ Resultado

    def write_text(self, widget: tk.Text, chunks: list[tuple[str, str | None]]) -> None:
        widget.config(state=tk.NORMAL)
        widget.delete("1.0", tk.END)
        for text, tag in chunks:
            widget.insert(tk.END, text, tag or ())
        widget.config(state=tk.DISABLED)

    def update_result_text(self) -> None:
        slot = self.slot
        result, params = slot.result, slot.params
        if result is None or params is None:
            return
        w = result.window
        out: list[tuple[str, str | None]] = []
        put = lambda text, tag=None: out.append((text, tag))  # noqa: E731

        put(f"Placa {self.active} — recorte na imagem de referência (1600x1200)\n", "title")
        put(f"  CROP_REF_X     {result.crop_x:5d}   ({w.x:.2f})\n")
        put(f"  CROP_REF_Y     {result.crop_y:5d}   ({w.y:.2f})\n")
        put(f"  CROP_REF_SIZE  {result.crop_size:5d}   ({w.side:.2f})\n")
        put(f"  deformação     {w.deformation_px:7.2f} px (cantos projetados vs. quadrado)\n")
        put("  câmera: " + (f"intrínsecos calibrados ({params.intrinsics.get('source', '')})" if params.intrinsics
                            else f"nominal, HFoV {params.hfov_deg:.1f}°") + "\n", "muted")
        put("\nJanela no sensor (2560x1920)\n", "title")
        put(f"  x={result.sensor_x}  y={result.sensor_y}  lado={result.sensor_side}\n")
        put(f"  {result.capture_crop_command()}\n")

        put("\nValidação\n", "title")
        if result.ok:
            put("  OK\n", "ok")
        for error in result.errors:
            put(f"  ✗ {error}\n", "error")

        put("\nOrientação da grade\n", "title")
        put(f"  L5CX_VFLIP = {int(params.vflip)}   L5CX_HFLIP = {int(params.hflip)}\n")

        cur = slot.calib_defines
        if all(k in cur for k in ("CROP_REF_X", "CROP_REF_Y", "CROP_REF_SIZE")):
            put(f"\nCalibração em uso na placa {self.active} (comparação)\n", "title")
            put(f"  X={cur['CROP_REF_X']}  Y={cur['CROP_REF_Y']}  lado={cur['CROP_REF_SIZE']}"
                f"   →  diferença X {result.crop_x - cur['CROP_REF_X']:+d}, Y {result.crop_y - cur['CROP_REF_Y']:+d},"
                f" lado {result.crop_size - cur['CROP_REF_SIZE']:+d}\n", "muted")
            put(f"  flips do ToF {cur.get('L5CX_VFLIP')}/{cur.get('L5CX_HFLIP')}, câmera "
                f"{cur.get('CAMERA_VFLIP')}/{cur.get('CAMERA_HFLIP')}, calibração {cur.get('BOARD_CALIB_ID')}, "
                f"intrínsecos {'sim' if cur.get('BOARD_HAS_INTRINSICS') else 'não'}, "
                f"pose {'sim' if cur.get('BOARD_HAS_POSE') else 'não'}\n", "muted")
        else:
            put(f"\nPlaca {self.active} sem INFO: conecte para comparar com a calibração em uso\n", "warn")

        put("\nParalaxe: grade ToF real vs. recorte calibrado\n", "title")
        put("  sujeito   Δu px   Δv px  Δlado px  máx px  zonas\n", "muted")
        for row in result.parallax:
            tag = "error" if row.zone_fraction > 0.5 else None
            put(f"  {row.distance_mm / 1000:5.2f} m {row.shift_u_px:+7.1f} {row.shift_v_px:+7.1f} "
                f"{row.side_diff_px:+9.1f} {row.max_node_shift_px:7.1f}  {row.zone_fraction:5.2f}\n", tag)
        put("  (máx = maior deslocamento de um canto de zona; zonas = máx / largura de uma zona)\n", "muted")

        if slot.verification and slot.verification.get("check"):
            check = slot.verification["check"]
            req = slot.verification["request"]
            put("\nVerificação do recorte na placa\n", "title")
            same = (req["crop_x"], req["crop_y"], req["crop_size"]) == (result.crop_x, result.crop_y,
                                                                         result.crop_size)
            put(f"  deslocamento {check['shift']:.2f} px, correlação {check['score']:.3f}\n",
                "ok" if check["ok"] else "error")
            if not same:
                put("  (feita com outro recorte; verifique de novo)\n", "muted")

        if slot.info:
            put(f"\nPlaca {self.active} (INFO)\n", "title")
            if slot.board_info is not None and not slot.board_info.calib_store:
                put("  ! firmware sem CALIB_SET: regrave o calib_v2 para aplicar a calibração na placa\n", "warn")
            for key, value in slot.info.items():
                put(f"  {key}: {value}\n", "muted")

        self.write_text(self.result_text, out)
        self.write_text(self.snippet_text, [(geo.defines_snippet(result, params), None)])

    def copy_snippet(self) -> None:
        slot = self.slot
        if slot.result is None or slot.params is None:
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(geo.defines_snippet(slot.result, slot.params))
        self.set_status("Defines copiados")

    # ------------------------------------------------------------ Verificação do recorte

    def clear_verification(self) -> None:
        ax = self.verify_axes
        ax.clear()
        ax.set_axis_off()
        ax.text(0.5, 0.5, "Clique em \"Verificar recorte na placa\"", ha="center", va="center",
                color="#888888", transform=ax.transAxes)
        self.verify_canvas.draw_idle()
        self.write_text(self.verify_text, [])

    def draw_verification(self, frame: Frame, check: geo.CropCheck | None, request: dict,
                          probe: geo.CropCheck | None = None) -> None:
        ax = self.verify_axes
        ax.clear()
        ax.set_axis_off()
        size = frame.img_w
        ax.imshow(frame.image, interpolation="antialiased", extent=(0, size, frame.img_h, 0))
        steps = [size * i / 8 for i in range(1, 8)]
        lines = [[(u, 0), (u, size)] for u in steps] + [[(0, v), (size, v)] for v in steps]
        ax.add_collection(LineCollection(lines, colors="#ffd60a", linewidths=0.7, linestyles="--"))

        distance = geo.apply_flips(frame.distance_mm, request["vflip"], request["hflip"])
        valid = geo.apply_flips(frame.valid, request["vflip"], request["hflip"])
        cell = size / 8
        for r in range(8):
            for c in range(8):
                text = f"{distance[r, c]}" if valid[r, c] else "×"
                ax.text((c + 0.5) * cell, (r + 0.5) * cell, text, ha="center", va="center", fontsize=8,
                        color="white" if valid[r, c] else "#bbbbbb", path_effects=TEXT_OUTLINE)
        ax.set_xlim(0, size)
        ax.set_ylim(size, 0)
        self.verify_canvas.draw_idle()

        chunks = [(f"Placa {self.active}. Pedido: CAPTURE_CROP {request['sensor_x']} {request['sensor_y']} "
                   f"{request['sensor_side']}  (referência X={request['crop_x']} Y={request['crop_y']} "
                   f"lado={request['crop_size']})\n", None),
                  (f"Recebido: {frame.describe()}\n", None)]
        if check is None:
            chunks.append(("Sem captura de campo completo: o recorte não foi localizado.\n", "error"))
        else:
            chunks += [
                (f"Encontrado em ({check.found_x:.2f}, {check.found_y:.2f}); esperado "
                 f"({check.expected_x:.2f}, {check.expected_y:.2f}) = janela do sensor / 1,6\n", None),
                (f"Deslocamento ({check.shift_x:+.2f}, {check.shift_y:+.2f}) = {check.shift:.2f} px; "
                 f"em relação a (X_ref, Y_ref): ({check.shift_vs_ref_x:+.2f}, {check.shift_vs_ref_y:+.2f})\n", None),
                (f"Correlação {check.score:.3f} (modelo de {check.template_side} px)\n", None),
                (check.diagnosis + "\n", "ok" if check.ok else "error"),
            ]
            if probe is not None:
                chunks.append((f"Sonda com a janela no topo (y = 0): encontrada em Y = {probe.found_y:.1f}, "
                               f"esperado {probe.expected_y:.1f} → convenção: {probe.convention}.\n",
                               "ok" if probe.ok else "error"))
            else:
                chunks.append((f"Convenção da janela: {check.convention}.\n", None))
        self.write_text(self.verify_text, chunks)

    # ------------------------------------------------------------ Exportação (registro de uma placa)

    def export(self) -> None:
        slot, board = self.slot, self.active
        result, params = slot.result, slot.params
        if result is None or params is None:
            messagebox.showerror("Exportar", "Parâmetros inválidos.")
            return
        if not result.ok:
            messagebox.showerror("Exportar", "O recorte calculado é inválido; nada foi exportado.\n\n"
                                 + "\n".join(result.errors))
            return
        if slot.full_frame is None and not messagebox.askyesno(
                "Exportar", "Não há captura de campo completo. Exportar só os parâmetros?"):
            return

        folder = RESULTS_DIR / board
        folder.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        chosen = filedialog.asksaveasfilename(title=f"Salvar resultado da placa {board}", initialdir=folder,
                                              initialfile=f"calib_{board}_{stamp}.json", defaultextension=".json",
                                              filetypes=[("JSON", "*.json")])
        if not chosen:
            return
        json_path = Path(chosen)
        base = json_path.with_suffix("")
        files = {"json": json_path.name}

        try:
            if slot.full_frame is not None:
                frame = slot.full_frame
                jpg = base.with_name(base.name + "_full.jpg")
                jpg.write_bytes(frame.jpeg)
                npz = base.with_name(base.name + "_zones.npz")
                np.savez_compressed(npz, distance_mm_raw=frame.distance_mm, target_status_raw=frame.target_status,
                                    distance_mm_oriented=geo.apply_flips(frame.distance_mm, params.vflip, params.hflip),
                                    target_status_oriented=geo.apply_flips(frame.target_status, params.vflip,
                                                                           params.hflip),
                                    vflip=params.vflip, hflip=params.hflip, window=np.array(frame.window),
                                    skew_ms=frame.skew_ms)
                files.update(full_jpeg=jpg.name, zones=npz.name)
            png = base.with_name(base.name + "_overlay.png")
            self.figure.savefig(png, dpi=150)
            files["overlay_png"] = png.name

            verification = slot.verification
            if verification:
                req = verification["request"]
                verification = dict(verification, matches_exported_crop=(
                    (req["crop_x"], req["crop_y"], req["crop_size"]) == (result.crop_x, result.crop_y,
                                                                         result.crop_size)
                    and (req["vflip"], req["hflip"]) == (params.vflip, params.hflip)))
                check = verification.get("check") or {}
                if check.get("mirrored_vertical") or check.get("mirrored_horizontal"):
                    verification["finding"] = check["diagnosis"]

            document = {
                "created": datetime.now().isoformat(timespec="seconds"),
                "board": board,
                "inputs": params.to_dict(),
                "outputs": result.to_dict(),
                "defines": geo.define_values(result, params),
                "snippet": geo.defines_snippet(result, params),
                "capture_crop_command": result.capture_crop_command(),
                "board_calib_before": slot.calib_defines,  # calibração em uso na placa (INFO) na hora de exportar
                "full_capture": None if slot.full_frame is None else {
                    "stamp": slot.full_stamp, "window": list(slot.full_frame.window),
                    "skew_ms": slot.full_frame.skew_ms, "valid_zones": int(slot.full_frame.valid.sum())},
                "crop_verification": verification,
                "charuco": slot.charuco.export_dict(),
                "board_info": slot.info,
                "files": files,
            }
            json_path.write_text(json.dumps(document, indent=2, ensure_ascii=False), encoding="utf-8")
        except OSError as error:
            messagebox.showerror("Exportar", f"Falha ao salvar:\n{error}")
            return

        self.append_app_log(f"Exportado em {json_path}", board)
        self.set_status(f"[{board}] Exportado em {json_path.name}. Para gravar na placa: "
                        "\"Aplicar nas placas…\"")

    # ------------------------------------------------------------ Log

    def append_log(self, line: str, tag: str | None = None) -> None:
        if tag is None and len(line) > 1 and line[1] == " " and line[0] in "EWI":
            tag = line[0]
        self.log.config(state=tk.NORMAL)
        self.log.insert(tk.END, line + "\n", tag or ())
        lines = int(self.log.index("end-1c").split(".")[0])
        if lines > LOG_MAX_LINES:
            self.log.delete("1.0", f"{lines - LOG_MAX_LINES}.0")
        self.log.config(state=tk.DISABLED)
        if self.autoscroll.get():
            self.log.see(tk.END)

    def append_board_log(self, board: str, line: str) -> None:
        tag = line[0] if len(line) > 1 and line[1] == " " and line[0] in "EWI" else None
        self.append_log(f"[{board}] {line}", tag)

    def append_app_log(self, message: str, board: str | None = None) -> None:
        prefix = f"[{board}] " if board else ""
        self.append_log(f"» {datetime.now():%H:%M:%S}  {prefix}{message}", "app")

    def clear_log(self) -> None:
        self.log.config(state=tk.NORMAL)
        self.log.delete("1.0", tk.END)
        self.log.config(state=tk.DISABLED)

    # ------------------------------------------------------------ Eventos

    def set_status(self, message: str) -> None:
        self.status.set(message)

    def process_events(self) -> None:
        try:
            while True:
                kind, payload, board = self.events.get_nowait()
                try:
                    self.dispatch(kind, payload, board)
                except Exception as error:  # um evento com erro não pode parar o laço da interface
                    self.on_command_error(f"{kind}: {type(error).__name__}: {error}", board)
        except queue.Empty:
            pass
        if self.slot.stream and not self.rig.owns_stream(self.active):
            self.update_live()
        self.root.after(POLL_MS, self.process_events)

    def dispatch(self, kind: str, payload, board: str | None) -> None:
        if kind == "log":
            self.append_board_log(board, payload)
        elif kind == "log_error":
            self.append_app_log(f"Porta de log perdida: {payload}", board)
        elif kind == "status":
            self.set_status(f"[{board}] {payload}" if board else payload)
        elif kind == "detected":
            self.on_detected(*payload)
        elif kind == "info_ok":
            self.on_info(board, payload)
        elif kind == "full_ok":
            self.on_full_capture(board, *payload)
        elif kind == "crop_ok":
            self.on_crop(board, *payload)
        elif kind == "cmd_error":
            self.on_command_error(payload, board)
        elif kind == "live_end":
            self.on_live_end(board, *payload)
        elif kind == "cmd_done":
            self.slots[board].busy = False
            self.update_buttons()
        elif kind.startswith("charuco_"):
            self.slots[board].charuco.handle_event(kind, payload)
        elif kind.startswith("rig_"):
            self.rig.handle_event(kind, payload, board)

    def on_close(self) -> None:
        self.rig.close()
        for board in BOARDS:
            self.disconnect(board)
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    CalibApp(root)
    root.mainloop()


if __name__ == "__main__":
    # No .exe (PyInstaller) o processo filho do ao vivo (StreamProcess, "spawn") é o próprio executável de novo:
    # sem isto ele roda main() e abre outra janela do app em vez de só ler a porta.
    import multiprocessing
    multiprocessing.freeze_support()
    main()
