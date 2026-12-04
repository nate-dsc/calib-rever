"""Aba ChArUco do app de calibração: sessão de poses, intrínsecos da câmera e extrínseco do ToF, por placa.

Há um CharucoPanel por placa (A e B), empilhados na mesma aba; o app mostra o da placa ativa. Cada um tem a sua
sessão (results/<placa>/charuco_<data>/) e os seus intrínsecos.
A lógica fica em calib_charuco.py e calib_extrinsic.py; aqui só há interface. Os cálculos pesados rodam em
thread e voltam pela fila de eventos do app (eventos "charuco_*", com o nome da placa).
"""

from __future__ import annotations

import math
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.patches import Polygon

import calib_charuco as ch
import calib_extrinsic as ext
import calib_geometry as geo
from calib_protocol import Frame, capture_full

POSE_TOF_SAMPLES = 16
POSE_TIMEOUT_S = 20.0
POSE_TIMER_S = 5
GREEN = "#39d353"
DICTIONARIES = ("DICT_6X6_250", "DICT_5X5_250", "DICT_4X4_250", "DICT_6X6_1000", "DICT_5X5_1000")


def nominal_intrinsics(hfov_deg: float) -> geo.Intrinsics:
    f = geo.focal_px(geo.REF_W, math.radians(hfov_deg))
    return geo.Intrinsics(geo.REF_W, geo.REF_H, f, f, geo.REF_W / 2 - 0.5, geo.REF_H / 2 - 0.5, source="nominal")


class CharucoPanel:
    def __init__(self, parent: ttk.Frame, app, results_dir: Path, board: str):
        self.app = app
        self.board = board
        self.results_dir = results_dir / board
        self.spec = ch.BoardSpec()
        self.session: ch.Session | None = None
        self.detections: dict[str, ch.Detection | None] = {}
        self.board_poses: dict[str, ch.BoardPose | None] = {}
        # Intrínsecos em uso: os calibrados nesta sessão ou os que a placa informa no INFO (board_intrinsics), que são
        # o ponto de partida enquanto a sessão não tem os seus
        self.intrinsics: geo.Intrinsics | None = None
        self.board_intrinsics: geo.Intrinsics | None = geo.intrinsics_from_defines(self.slot.calib_defines)
        self.intrinsics_info: dict | None = None
        self.result: ext.ExtrinsicResult | None = None
        self.ruler: ext.Priors | None = None
        self.current: str | None = None
        self.current_frame: Frame | None = None
        self.working = False
        self.countdown_job: str | None = None
        self.countdown_left = 0
        self.build(parent)
        self.intrinsics = self.board_intrinsics
        self.show_intrinsics_source()

    @property
    def slot(self):
        return self.app.slots[self.board]

    @property
    def calibrated_intrinsics(self) -> geo.Intrinsics | None:
        """Intrínsecos calibrados nesta sessão (ou lidos de uma sessão salva); None se só há os da placa."""
        if self.intrinsics is None or self.intrinsics is self.board_intrinsics:
            return None
        return self.intrinsics

    def show_intrinsics_source(self) -> None:
        i = self.intrinsics
        if i is None:
            text = "Intrínsecos: nenhum (modelo nominal, HFoV do painel)"
        elif i is self.board_intrinsics:
            text = f"Intrínsecos: {i.source}, fx {i.fx:.1f}, cx {i.cx:.1f}, cy {i.cy:.1f}, k1 {i.dist[0]:.4f}"
        else:
            rms = f", RMS {i.rms_px:.2f} px" if i.rms_px == i.rms_px else ""
            text = f"Intrínsecos: sessão ChArUco, fx {i.fx:.1f}, cx {i.cx:.1f}, cy {i.cy:.1f}{rms}"
        self.intrinsics_label.set(text)

    def on_board_calib_changed(self) -> None:
        """A placa mandou um INFO novo (conexão ou depois do "Aplicar"): acompanha os intrínsecos dela."""
        using_board = self.intrinsics is self.board_intrinsics
        self.board_intrinsics = geo.intrinsics_from_defines(self.slot.calib_defines)
        if using_board:
            self.intrinsics = self.board_intrinsics
            self.app.set_intrinsics_mode(self.intrinsics if self.use_intrinsics.get() else None, self.board)
        self.show_intrinsics_source()

    # ------------------------------------------------------------ Interface

    def build(self, parent: ttk.Frame) -> None:
        tab = ttk.Frame(parent, padding=6)
        tab.grid(row=0, column=0, sticky="nsew")  # os painéis das placas ficam empilhados; o app ergue o ativo
        self.tab = tab
        tk.Label(tab, text=f"Placa {self.board}", font=("Segoe UI", 10, "bold"), anchor=tk.W,
                 foreground=self.slot.color).pack(fill=tk.X, pady=(0, 4))

        board = ttk.LabelFrame(tab, text="Tabuleiro (medido na folha impressa)", padding=4)
        board.pack(fill=tk.X)
        self.board_vars = {}
        fields = (("squares_x", "Quadrados X", self.spec.squares_x), ("squares_y", "Quadrados Y", self.spec.squares_y),
                  ("square_mm", "Quadrado (mm)", self.spec.square_mm), ("marker_mm", "Marcador (mm)", self.spec.marker_mm),
                  ("plane_extra_mm", "Borda de papel (mm)", self.spec.plane_extra_mm))
        for k, (key, label, default) in enumerate(fields):
            row, col = divmod(k, 2)
            ttk.Label(board, text=label).grid(row=row, column=2 * col, sticky=tk.W, padx=(0, 4))
            var = tk.StringVar(value=str(default))
            ttk.Entry(board, textvariable=var, width=7).grid(row=row, column=2 * col + 1, sticky=tk.W, padx=(0, 10))
            self.board_vars[key] = var
        ttk.Label(board, text="Dicionário").grid(row=2, column=2, sticky=tk.W)
        self.dictionary = ttk.Combobox(board, state="readonly", width=14, values=DICTIONARIES)
        self.dictionary.set(self.spec.dictionary)
        self.dictionary.grid(row=2, column=3, sticky=tk.W)
        buttons = ttk.Frame(board)
        buttons.grid(row=3, column=0, columnspan=4, sticky=tk.W, pady=(4, 0))
        ttk.Button(buttons, text="Aplicar tabuleiro", command=self.apply_spec).pack(side=tk.LEFT)
        ttk.Button(buttons, text="Gerar tabuleiro…", command=self.generate_board).pack(side=tk.LEFT, padx=6)

        session = ttk.Frame(tab)
        session.pack(fill=tk.X, pady=(6, 0))
        self.capture_button = ttk.Button(session, text="Capturar pose", command=self.on_capture_click, state=tk.DISABLED)
        self.capture_button.pack(side=tk.LEFT)
        self.use_timer = tk.BooleanVar(value=True)
        ttk.Checkbutton(session, text=f"Timer {POSE_TIMER_S} s", variable=self.use_timer).pack(side=tk.LEFT, padx=(4, 0))
        ttk.Button(session, text="Remover pose", command=self.remove_pose).pack(side=tk.LEFT, padx=4)
        ttk.Button(session, text="Nova sessão", command=self.new_session).pack(side=tk.LEFT, padx=4)
        ttk.Button(session, text="Abrir sessão…", command=self.open_session).pack(side=tk.LEFT)
        self.session_label = tk.StringVar(value="Sem sessão (a primeira pose cria uma)")
        ttk.Label(tab, textvariable=self.session_label, foreground="#666666").pack(anchor=tk.W)

        columns = ("cantos", "zonas", "dist", "incl", "rms")
        self.tree = ttk.Treeview(tab, columns=columns, height=8, selectmode="browse")
        self.tree.heading("#0", text="pose")
        self.tree.column("#0", width=70, stretch=False)
        for key, title, width in (("cantos", "cantos", 50), ("zonas", "zonas", 50), ("dist", "dist. (m)", 60),
                                  ("incl", "incl. Y/X (°)", 90), ("rms", "resíduo (mm)", 90)):
            self.tree.heading(key, text=title)
            self.tree.column(key, width=width, anchor=tk.E)
        self.tree.pack(fill=tk.X, pady=(4, 0))
        self.tree.bind("<<TreeviewSelect>>", lambda _: self.on_select())
        self.coverage = tk.StringVar(value="")
        ttk.Label(tab, textvariable=self.coverage, wraplength=440, justify=tk.LEFT).pack(anchor=tk.W, pady=(2, 0))

        camera = ttk.Frame(tab)
        camera.pack(fill=tk.X, pady=(6, 0))
        ttk.Button(camera, text="Calibrar câmera", command=self.calibrate_camera).pack(side=tk.LEFT)
        self.use_intrinsics = tk.BooleanVar(value=True)
        ttk.Checkbutton(camera, text="Usar intrínsecos calibrados", variable=self.use_intrinsics,
                        command=self.on_intrinsics_toggle).pack(side=tk.LEFT, padx=8)
        self.intrinsics_label = tk.StringVar(value="")
        ttk.Label(tab, textvariable=self.intrinsics_label, foreground="#666666", wraplength=440,
                  justify=tk.LEFT).pack(anchor=tk.W)

        priors = ttk.LabelFrame(tab, text="Incerteza das priores", padding=4)
        priors.pack(fill=tk.X, pady=(6, 0))
        self.sigma_vars = {}
        for k, (key, label, default) in enumerate((("sigma_t_mm", "régua (mm)", 2.0),
                                                   ("sigma_angle_deg", "ângulos (°)", 3.0),
                                                   ("sigma_fov_deg", "FoV (°)", 1.5))):
            ttk.Label(priors, text=label).grid(row=0, column=2 * k, sticky=tk.W, padx=(0, 4))
            var = tk.StringVar(value=str(default))
            ttk.Entry(priors, textvariable=var, width=5).grid(row=0, column=2 * k + 1, sticky=tk.W, padx=(0, 10))
            self.sigma_vars[key] = var
        self.ruler_label = tk.StringVar(value="Régua: valores do painel no primeiro ajuste")
        ttk.Label(priors, textvariable=self.ruler_label, foreground="#666666").grid(row=1, column=0, columnspan=5,
                                                                                   sticky=tk.W)
        ttk.Button(priors, text="Painel → régua", command=self.reset_ruler).grid(row=1, column=5, sticky=tk.E)

        solve = ttk.Frame(tab)
        solve.pack(fill=tk.X, pady=(6, 0))
        ttk.Button(solve, text="Otimizar ToF", command=self.optimize).pack(side=tk.LEFT)
        self.apply_button = ttk.Button(solve, text="Aplicar ao painel", command=self.apply_to_panel, state=tk.DISABLED)
        self.apply_button.pack(side=tk.LEFT, padx=8)

        self.report = ScrolledText(tab, wrap=tk.NONE, font=("Consolas", 9), height=14, state=tk.DISABLED,
                                   relief=tk.FLAT, background="#fafafa")
        self.report.tag_configure("warn", foreground="#b9770e")
        self.report.pack(fill=tk.BOTH, expand=True, pady=(6, 0))

    def update_buttons(self, connected: bool) -> None:
        if not connected:
            self.cancel_countdown()
        self.capture_button.config(state=tk.NORMAL if connected else tk.DISABLED)

    def write_report(self, text: str) -> None:
        self.report.config(state=tk.NORMAL)
        self.report.delete("1.0", tk.END)
        for line in text.splitlines():
            self.report.insert(tk.END, line + "\n", "warn" if line.startswith("Aviso") else ())
        self.report.config(state=tk.DISABLED)

    # ------------------------------------------------------------ Tabuleiro

    def read_spec(self) -> ch.BoardSpec | None:
        try:
            values = {k: float(v.get().replace(",", ".")) for k, v in self.board_vars.items()}
            spec = ch.BoardSpec(squares_x=int(values["squares_x"]), squares_y=int(values["squares_y"]),
                                square_mm=values["square_mm"], marker_mm=values["marker_mm"],
                                dictionary=self.dictionary.get(), plane_extra_mm=values["plane_extra_mm"])
        except ValueError:
            messagebox.showerror("ChArUco", "Valores do tabuleiro inválidos.")
            return None
        if spec.squares_x < 3 or spec.squares_y < 3 or not 0 < spec.marker_mm < spec.square_mm:
            messagebox.showerror("ChArUco", "O tabuleiro precisa de 3x3 quadrados ou mais e marcador menor que o quadrado.")
            return None
        return spec

    def show_spec(self, spec: ch.BoardSpec) -> None:
        for key, var in self.board_vars.items():
            var.set(f"{getattr(spec, key):g}")
        self.dictionary.set(spec.dictionary)

    def apply_spec(self) -> None:
        spec = self.read_spec()
        if spec is None:
            return
        self.spec = spec
        if self.session:
            self.session.spec = spec
            self.session.save_index()
            self.detect_all()

    def generate_board(self) -> None:
        spec = self.read_spec()
        if spec is None:
            return
        path = filedialog.asksaveasfilename(title="Salvar tabuleiro para imprimir", initialdir=self.results_dir,
                                            initialfile=f"charuco_{spec.squares_x}x{spec.squares_y}_{spec.square_mm:g}mm.pdf",
                                            defaultextension=".pdf", filetypes=[("PDF", "*.pdf"), ("PNG", "*.png")])
        if not path:
            return
        try:
            ch.save_board_page(spec, Path(path))
        except (ValueError, OSError) as error:
            messagebox.showerror("ChArUco", str(error))
            return
        messagebox.showinfo("ChArUco", f"Tabuleiro salvo em {path}.\n\nImprima em 100% (tamanho real, sem ajustar à "
                            "página) e meça o lado do quadrado na folha.")

    # ------------------------------------------------------------ Sessão

    def ensure_session(self) -> ch.Session:
        if self.session is None:
            self.session = ch.Session.new(self.results_dir, self.spec, board=self.board)
            self.session_label.set(f"Sessão: {self.session.folder}")
        return self.session

    def new_session(self) -> None:
        if self.session and self.session.poses and not messagebox.askyesno(
                "ChArUco", "Começar uma sessão nova? A atual continua salva em disco."):
            return
        self.session = None
        self.detections.clear()
        self.board_poses.clear()
        self.intrinsics_info = self.result = self.ruler = None
        self.intrinsics = self.board_intrinsics  # a sessão nova parte dos intrínsecos da placa, se houver
        self.current = self.current_frame = None
        self.session_label.set("Sem sessão (a primeira pose cria uma)")
        self.ruler_label.set("Régua: valores do painel no primeiro ajuste")
        self.apply_button.config(state=tk.DISABLED)
        self.write_report("")
        self.show_intrinsics_source()
        self.app.set_intrinsics_mode(self.intrinsics if self.use_intrinsics.get() else None, self.board)
        self.refresh_list()

    def open_session(self) -> None:
        initial = self.results_dir if self.results_dir.exists() else self.results_dir.parent
        folder = filedialog.askdirectory(title=f"Abrir sessão ChArUco da placa {self.board}", initialdir=initial)
        if not folder:
            return
        try:
            session = ch.Session.load(Path(folder))
        except (OSError, ValueError, KeyError) as error:
            messagebox.showerror("ChArUco", f"Não foi possível abrir a sessão:\n{error}")
            return
        if session.board != self.board:
            question = (f"A sessão é da placa {session.board}. Usar mesmo assim como placa {self.board}?"
                        if session.board else
                        f"A sessão não diz de que placa é (feita na v1). Usar como placa {self.board}?")
            if not messagebox.askyesno("ChArUco", question):
                return
            session.board = self.board
        self.new_session_state(session)
        self.detect_all()

    def new_session_state(self, session: ch.Session) -> None:
        self.session = session
        self.spec = session.spec
        self.show_spec(session.spec)
        self.session_label.set(f"Sessão: {session.folder} ({len(session.poses)} poses)")
        self.detections.clear()
        self.board_poses.clear()
        self.result = None
        self.intrinsics = (geo.Intrinsics.from_dict(session.intrinsics) if session.intrinsics
                           else self.board_intrinsics)
        self.intrinsics_info = None
        self.ruler = ext.Priors(**session.priors) if session.priors else None
        self.show_ruler()
        self.show_intrinsics_source()
        self.app.set_intrinsics_mode(self.intrinsics if self.use_intrinsics.get() else None, self.board)

    # ------------------------------------------------------------ Trabalho em segundo plano

    def run_background(self, label: str, work, kind: str) -> None:
        if self.working:
            messagebox.showinfo("ChArUco", "Aguarde o cálculo em andamento.")
            return
        self.working = True
        self.app.set_status(f"[{self.board}] {label}...")
        post = self.app.poster(self.board)

        def thread():
            try:
                post("charuco_done", (kind, work()))
            except (ValueError, np.linalg.LinAlgError, OSError) as error:
                post("charuco_error", f"{label}: {error}")
            except Exception as error:  # cv2.error e afins
                post("charuco_error", f"{label}: {type(error).__name__}: {error}")

        threading.Thread(target=thread, daemon=True).start()

    def handle_event(self, kind: str, payload) -> None:
        if kind == "charuco_pose":
            self.on_pose(*payload)
            return
        self.working = False
        if kind == "charuco_error":
            self.app.on_command_error(payload, self.board)
            return
        what, value = payload
        if what == "detect":
            self.detections = value
            self.recompute_poses()
            self.app.set_status(f"[{self.board}] {sum(d is not None for d in value.values())} de {len(value)} "
                                "poses com o tabuleiro")
        elif what == "intrinsics":
            self.on_intrinsics(value)
        elif what == "extrinsic":
            self.on_extrinsic(value)

    # ------------------------------------------------------------ Poses

    def on_capture_click(self) -> None:
        if self.countdown_job is not None:
            self.cancel_countdown()
        elif self.use_timer.get():
            self.countdown_left = POSE_TIMER_S
            self.tick_countdown()
        else:
            self.capture_pose()

    def tick_countdown(self) -> None:
        if self.countdown_left <= 0:
            self.countdown_job = None
            self.capture_button.config(text="Capturar pose")
            self.capture_pose()
            return
        self.capture_button.config(text=f"Capturando em {self.countdown_left} s (cancelar)")
        self.app.set_status(f"[{self.board}] Pose ChArUco em {self.countdown_left} s...")
        self.countdown_left -= 1
        self.countdown_job = self.tab.after(1000, self.tick_countdown)

    def cancel_countdown(self) -> None:
        if self.countdown_job is None:
            return
        self.tab.after_cancel(self.countdown_job)
        self.countdown_job = None
        self.capture_button.config(text="Capturar pose")
        self.app.set_status("Captura cancelada")

    def capture_pose(self) -> None:
        spec = self.spec

        def worker(link, post):
            frame = capture_full(link, POSE_TIMEOUT_S, POSE_TOF_SAMPLES)
            post("charuco_pose", (frame, ch.detect(frame.image, spec)))

        self.app.run_command(f"CAPTURE_FULL {POSE_TOF_SAMPLES} (pose ChArUco)", worker, board=self.board)

    def on_pose(self, frame: Frame, detection: ch.Detection | None) -> None:
        session = self.ensure_session()
        record = ch.PoseRecord.from_frame(session.next_name(), frame)
        session.poses.append(record)
        try:
            session.save_pose(record)
        except OSError as error:
            self.app.on_command_error(f"Não foi possível salvar a pose: {error}", self.board)
        self.detections[record.name] = detection
        self.board_poses[record.name] = self.compute_pose(detection)
        self.session_label.set(f"Sessão: {session.folder} ({len(session.poses)} poses)")
        message = (f"{record.name}: {detection.count} cantos" if detection else
                   f"{record.name}: tabuleiro não encontrado (a pose fica salva, mas não entra no ajuste)")
        self.app.append_app_log(f"Pose ChArUco {message}; {frame.describe()}", self.board)
        self.show_pose(record.name, frame)
        self.refresh_list(select=record.name)

    def remove_pose(self) -> None:
        if not self.session or not self.tree.selection():
            return
        name = self.tree.selection()[0]
        self.session.remove_pose(name)
        self.detections.pop(name, None)
        self.board_poses.pop(name, None)
        if self.current == name:
            self.current = self.current_frame = None
            self.app.schedule_redraw()
        self.refresh_list()

    def record(self, name: str) -> ch.PoseRecord | None:
        return next((p for p in self.session.poses if p.name == name), None) if self.session else None

    def on_select(self) -> None:
        if not self.tree.selection():
            return
        name = self.tree.selection()[0]
        if name == self.current:
            return
        record = self.record(name)
        if record is None:
            return
        frame = Frame(record.rgb(), record.jpeg, geo.REF_W, geo.REF_H, (0, 0, geo.SENSOR_W, geo.SENSOR_H), 0,
                      record.distance_mm, record.target_status, record.tof_samples, record.tof_std_mm,
                      record.tof_n_valid)
        self.show_pose(name, frame)

    def show_pose(self, name: str, frame: Frame) -> None:
        self.current = name
        self.current_frame = frame
        self.app.show_frame(frame, self.board)

    def detect_all(self) -> None:
        if not self.session:
            return
        poses, spec = list(self.session.poses), self.spec
        self.run_background("Detectando o tabuleiro nas poses",
                            lambda: {p.name: ch.detect(p.rgb(), spec) for p in poses}, "detect")

    def pose_intrinsics(self) -> geo.Intrinsics:
        if self.intrinsics is not None and self.use_intrinsics.get():
            return self.intrinsics
        hfov = self.app.board_hfov(self.board)
        return self.intrinsics if self.intrinsics is not None else nominal_intrinsics(hfov)

    def compute_pose(self, detection: ch.Detection | None) -> ch.BoardPose | None:
        return ch.board_pose(detection, self.pose_intrinsics(), self.spec) if detection else None

    def recompute_poses(self) -> None:
        self.board_poses = {name: self.compute_pose(det) for name, det in self.detections.items()}
        self.refresh_list()
        self.app.schedule_redraw()

    def usable_count(self, name: str) -> int:
        pose, record, model = self.board_poses.get(name), self.record(name), self.slot.model
        if pose is None or record is None or model is None:
            return 0
        params = self.slot.params
        valid = geo.valid_mask(geo.apply_flips(record.target_status, params.vflip, params.hflip))
        return int((ch.usable_zones(model, pose) & valid).sum())

    def refresh_list(self, select: str | None = None) -> None:
        residuals = {p.name: p.rms_after_mm for p in self.result.poses} if self.result else {}
        self.tree.delete(*self.tree.get_children())
        for record in (self.session.poses if self.session else []):
            det, pose = self.detections.get(record.name), self.board_poses.get(record.name)
            values = (det.count if det else "—", self.usable_count(record.name) if pose else "—",
                      f"{pose.distance_m:.2f}" if pose else "—",
                      f"{pose.tilt_deg[0]:+.0f} / {pose.tilt_deg[1]:+.0f}" if pose else "—",
                      f"{residuals[record.name]:.1f}" if record.name in residuals else "")
            self.tree.insert("", tk.END, iid=record.name, text=record.name, values=values)
        if select and self.tree.exists(select):
            self.tree.selection_set(select)
            self.tree.see(select)
        self.update_coverage()

    def update_coverage(self) -> None:
        poses = [p for p in self.board_poses.values() if p is not None]
        if not poses:
            self.coverage.set("Cobertura: nenhuma pose com o tabuleiro ainda.")
            return
        tilts = np.array([p.tilt_deg for p in poses])
        dist = np.array([p.distance_m for p in poses])
        t = ext.MIN_TILT_DEG
        checks = {"frontais": int((np.abs(tilts) < 10).all(axis=1).sum()),
                  "dir. afastado": int((tilts[:, 0] >= t).sum()), "esq. afastado": int((tilts[:, 0] <= -t).sum()),
                  "baixo afastado": int((tilts[:, 1] >= t).sum()), "cima afastado": int((tilts[:, 1] <= -t).sum())}
        missing = [k for k, v in checks.items() if v == 0]
        text = (f"Cobertura: {len(poses)} poses, {dist.min():.2f}–{dist.max():.2f} m; "
                + ", ".join(f"{k} {v}" for k, v in checks.items()))
        if missing:
            text += ".  Falta: " + ", ".join(missing) + "."
        if dist.max() > 0.40:
            text += "  Poses acima de 0,40 m têm poucas zonas sobre a folha A4."
        self.coverage.set(text)

    def use_board_distance(self) -> None:
        pose = self.board_poses.get(self.current) if self.current else None
        if pose is None or self.slot.model is None:
            messagebox.showinfo("ChArUco", "Mostre uma pose com o tabuleiro detectado (capture ou escolha na lista).")
            return
        self.app.ensure_active(self.board)
        depth = geo.axis_plane_depth(self.slot.model, pose.normal, pose.d)
        if depth is None:
            messagebox.showwarning("ChArUco", "O eixo do ToF não cruza o tabuleiro desta pose.")
            return
        self.app.distance.set(depth * 1000)
        self.app.append_app_log(f"D = {depth * 1000:.0f} mm (plano do tabuleiro de {self.current} no eixo do ToF)",
                                self.board)

    # ------------------------------------------------------------ Câmera

    def detection_list(self) -> list:
        return [self.detections.get(p.name) for p in self.session.poses] if self.session else []

    def calibrate_camera(self) -> None:
        detections = self.detection_list()
        if sum(d is not None for d in detections) < ch.MIN_VIEWS_INTRINSICS:
            messagebox.showinfo("ChArUco", f"São precisas ao menos {ch.MIN_VIEWS_INTRINSICS} poses com o tabuleiro "
                                "detectado (ideal 10 ou mais, com inclinações e cobrindo a imagem).")
            return
        hfov = self.app.board_hfov(self.board)
        self.run_background("Calibrando a câmera", lambda: ch.calibrate_intrinsics(detections, hfov), "intrinsics")

    def on_intrinsics(self, result: ch.IntrinsicsResult) -> None:
        self.intrinsics = result.intrinsics
        self.intrinsics_info = result.to_dict()
        self.show_intrinsics_source()
        self.session.intrinsics = result.intrinsics.to_dict()
        self.session.save_index()
        i = result.intrinsics
        names = [self.session.poses[k].name for k in result.rejected]
        text = (f"Câmera da placa {self.board} (1600x1200): fx = fy = {i.fx:.1f} ± {result.std['fx']:.1f} px  (HFoV {i.hfov_deg:.2f}°)\n"
                f"  centro óptico cx = {i.cx:.1f} ± {result.std['cx']:.1f}, cy = {i.cy:.1f} ± {result.std['cy']:.1f} "
                f"(o centro da imagem é 799,5 / 599,5)\n"
                f"  k1 = {i.dist[0]:.4f}, k2 = {i.dist[1]:.4f}; RMS {i.rms_px:.3f} px em {len(result.used)} poses")
        if names:
            text += f"\nAviso: poses descartadas por erro de reprojeção alto: {', '.join(names)}"
        if i.rms_px > 0.5:
            text += "\nAviso: RMS acima de 0,5 px: confira se a folha está plana e o tamanho do quadrado."
        self.write_report(text)
        self.app.append_app_log(text.splitlines()[0], self.board)
        self.on_intrinsics_toggle()
        self.app.rig.on_intrinsics_changed()

    def active_intrinsics(self) -> dict | None:
        if self.intrinsics is not None and self.use_intrinsics.get():
            return self.intrinsics.to_dict()
        return None

    def on_intrinsics_toggle(self) -> None:
        self.app.set_intrinsics_mode(self.intrinsics if self.use_intrinsics.get() else None, self.board)
        if self.detections:
            self.recompute_poses()

    # ------------------------------------------------------------ ToF

    def read_sigmas(self) -> dict | None:
        try:
            values = {k: float(v.get().replace(",", ".")) for k, v in self.sigma_vars.items()}
        except ValueError:
            messagebox.showerror("ChArUco", "Incertezas das priores inválidas.")
            return None
        if min(values.values()) <= 0:
            messagebox.showerror("ChArUco", "As incertezas precisam ser positivas.")
            return None
        return values

    def show_ruler(self) -> None:
        if self.ruler is None:
            self.ruler_label.set("Régua: valores do painel no primeiro ajuste")
        else:
            r = self.ruler
            self.ruler_label.set(f"Régua: dx {r.dx_mm:+.1f}, dy {r.dy_mm:+.1f}, dz {r.dz_mm:+.1f} mm; "
                                 f"FoV {r.tof_fov_deg:.1f}°")

    def reset_ruler(self) -> None:
        params = self.slot.params
        if params is None:
            return
        self.ruler = ext.Priors(dx_mm=params.dx_mm, dy_mm=params.dy_mm, dz_mm=params.dz_mm,
                                tof_fov_deg=params.tof_fov_deg)
        self.show_ruler()

    def optimize(self) -> None:
        if not self.session or not self.session.poses:
            messagebox.showinfo("ChArUco", "Capture as poses do tabuleiro primeiro.")
            return
        sigmas = self.read_sigmas()
        if sigmas is None:
            return
        if self.ruler is None:
            self.reset_ruler()
        if self.intrinsics is None and not messagebox.askyesno(
                "ChArUco", "A câmera ainda não foi calibrada; usar o modelo nominal (HFoV do painel)?"):
            return
        priors = ext.Priors(**{**self.ruler.to_dict(), **sigmas})
        self.ruler = priors
        self.session.priors = priors.to_dict()
        self.session.save_index()
        intr = self.pose_intrinsics()
        poses, detections, spec = list(self.session.poses), self.detection_list(), self.spec

        def work():
            observations = ext.build_observations(poses, detections, intr, spec)
            return ext.solve(observations, priors, intr)

        self.run_background("Otimizando o ToF", work, "extrinsic")

    def on_extrinsic(self, result: ext.ExtrinsicResult) -> None:
        self.result = result
        self.write_report(ext.format_report(result))
        self.apply_button.config(state=tk.NORMAL)
        self.refresh_list(select=self.current)
        v = result.values
        self.app.append_app_log(f"ToF otimizado: dx {v['dx_mm']:+.1f} dy {v['dy_mm']:+.1f} dz {v['dz_mm']:+.1f} mm, "
                                f"yaw {v['yaw_deg']:+.2f}° pitch {v['pitch_deg']:+.2f}° roll {v['roll_deg']:+.2f}°, "
                                f"FoV {v['tof_fov_deg']:.2f}°, flips {int(result.vflip)}/{int(result.hflip)}",
                                self.board)

    def apply_to_panel(self) -> None:
        if self.result is None:
            return
        self.app.ensure_active(self.board)
        self.app.vflip.set(self.result.vflip)
        self.app.hflip.set(self.result.hflip)
        self.app.set_panel_values(self.result.values, self.board)
        self.app.append_app_log("Valores do ajuste ChArUco aplicados ao painel (a régua fica guardada como prior)",
                                self.board)

    # ------------------------------------------------------------ Sobreposição e exportação

    def overlay_artists(self, ax, model: geo.Model) -> list:
        """Cantos detectados e pegadas das zonas usáveis, quando a imagem mostrada é uma pose da sessão."""
        if self.current is None or self.slot.full_frame is not self.current_frame:
            return []
        artists = []
        det, pose = self.detections.get(self.current), self.board_poses.get(self.current)
        if det is not None:
            artists.append(ax.scatter(det.corners[:, 0] + 0.5, det.corners[:, 1] + 0.5, s=90, marker="+",
                                      c=GREEN, linewidths=1.8, zorder=7))
        if pose is not None:
            camera = model.camera
            outline = camera.project(pose.outline_cam())
            artists.append(ax.add_patch(Polygon(outline, closed=True, fill=False, edgecolor=GREEN, linewidth=1.2,
                                                linestyle="--", zorder=6)))
            nodes = camera.project(ch.zone_footprints(model, pose) @ pose.R.T + pose.t)
            usable = ch.usable_zones(model, pose)
            record = self.record(self.current)
            if record is not None:
                usable &= geo.valid_mask(geo.apply_flips(record.target_status, self.slot.params.vflip,
                                                         self.slot.params.hflip))
            polygons = [np.array([nodes[r, c], nodes[r, c + 1], nodes[r + 1, c + 1], nodes[r + 1, c]])
                        for r in range(8) for c in range(8) if usable[r, c]]
            if polygons:
                artists.append(ax.add_collection(PolyCollection(polygons, facecolors=GREEN, edgecolors=GREEN,
                                                                alpha=0.18, linewidths=0.8, zorder=3)))
        return artists

    def export_dict(self) -> dict | None:
        if self.session is None:
            return None
        return {
            "board_name": self.board,
            "session": str(self.session.folder),
            "board": self.spec.to_dict(),
            "poses": len(self.session.poses),
            "intrinsics": self.intrinsics.to_dict() if self.intrinsics else None,
            "intrinsics_calibration": self.intrinsics_info,
            "intrinsics_used": self.active_intrinsics() is not None,
            "ruler_priors": self.ruler.to_dict() if self.ruler else None,
            "extrinsic": self.result.to_dict() if self.result else None,
        }
