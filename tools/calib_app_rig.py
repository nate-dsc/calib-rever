"""Aba Rig do app de calibração: pose de B no referencial de A (T_A←B) e gravação da calibração nas placas.

Procedimento em app_v2/CALIB_RIG_SPEC.md §4.2: o tabuleiro ChArUco, parado, visto pelas duas câmeras ao mesmo
tempo; uma pose relativa por posição; média robusta e refino conjunto (calib_rig.py). Aqui só há interface.
Os pares ficam em results/rig_<data>/ (calib_rig.RigSession).

"Aplicar nas placas…" (também usado pela aba Resultado, para uma placa só) monta a calibração de cada placa
(campos do bloco CALIB, §3.1) a partir do que foi calibrado nesta sessão (janela e flips do ToF, intrínsecos,
pose) e do que a placa usa hoje (INFO), mostra o que muda e grava na NVS da placa (CALIB_SET): o calib_v2 e o
app_v2 passam a usá-la sem recompilar. O app não lê nem grava o board_config.h: salva em results/<placa>/ uma
cópia do bloco CALIB, para atualizar o do repositório, e o rig.json (§3.2) na pasta da sessão do rig.
"""

from __future__ import annotations

import threading
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

import calib_charuco as ch
import calib_geometry as geo
import calib_rig as rig
from calib_app_charuco import nominal_intrinsics
from calib_protocol import ProtocolError, calib_blob_from_defines, calib_set, capture_full_pair

BOARDS = rig.BOARDS
PAIR_TIMEOUT_S = 20.0
PAIR_TIMER_S = 5
LIVE_WIDTH = 800
LIVE_REFRESH_MS = 200
GREEN = "#39d353"
RED = "#ff3b30"


# ---------------------------------------------------------------- Calibração da placa (defines) <-> valores


intrinsics_from_defines = geo.intrinsics_from_defines


def crop_from_defines(d: dict) -> dict:
    return {"ref_width": d["CROP_REF_WIDTH"], "ref_height": d["CROP_REF_HEIGHT"], "ref_x": d["CROP_REF_X"],
            "ref_y": d["CROP_REF_Y"], "ref_size": d["CROP_REF_SIZE"]}


def flips_from_defines(d: dict) -> dict:
    return {"camera_vflip": d["CAMERA_VFLIP"], "camera_hflip": d["CAMERA_HFLIP"],
            "l5cx_vflip": d["L5CX_VFLIP"], "l5cx_hflip": d["L5CX_HFLIP"]}


def pose_from_defines(d: dict):
    if not d.get("BOARD_HAS_POSE"):
        return None
    return np.reshape(np.asarray(d["BOARD_POSE_R"], float), (3, 3)), np.asarray(d["BOARD_POSE_T_M"], float)


def today_calib_id() -> int:
    return int(datetime.now().strftime("%Y%m%d"))


# ---------------------------------------------------------------- Aba


class RigPanel:
    def __init__(self, notebook: ttk.Notebook, app, results_dir: Path):
        self.app = app
        self.results_dir = results_dir
        self.session: rig.RigSession | None = None
        self.pairs: dict[str, rig.RigPair] = {}
        self.result: rig.RigResult | None = None
        self.result_intrinsics: dict[str, geo.Intrinsics] | None = None
        self.intrinsics_signature: tuple | None = None  # valores dos intrínsecos com que as poses foram calculadas
        self.working = False
        self.countdown_job: str | None = None
        self.countdown_left = 0
        self.viewer: PairViewer | None = None
        self.live: LiveWindow | None = None
        self.build(notebook)

    # ------------------------------------------------------------ Interface

    def build(self, notebook: ttk.Notebook) -> None:
        tab = ttk.Frame(notebook, padding=6)
        notebook.add(tab, text="Rig (A↔B)")
        self.tab = tab
        ttk.Label(tab, text="Pose de B no referencial de A (T_A←B)", font=("Segoe UI", 10, "bold")).pack(anchor=tk.W)

        status = ttk.LabelFrame(tab, text="Pré-requisitos", padding=4)
        status.pack(fill=tk.X, pady=(4, 0))
        self.board_status = {}
        for board in BOARDS:
            var = tk.StringVar(value="")
            ttk.Label(status, textvariable=var, wraplength=460, justify=tk.LEFT).pack(anchor=tk.W)
            self.board_status[board] = var
        self.allow_nominal = tk.BooleanVar(value=False)
        ttk.Checkbutton(status, text="Sem intrínsecos, usar o modelo nominal (não recomendado)",
                        variable=self.allow_nominal, command=self.on_intrinsics_changed).pack(anchor=tk.W)
        self.spec_label = tk.StringVar(value="")
        ttk.Label(status, textvariable=self.spec_label, foreground="#666666").pack(anchor=tk.W)

        capture = ttk.Frame(tab)
        capture.pack(fill=tk.X, pady=(6, 0))
        self.capture_button = ttk.Button(capture, text="Capturar par", command=self.on_capture_click,
                                         state=tk.DISABLED)
        self.capture_button.pack(side=tk.LEFT)
        self.use_timer = tk.BooleanVar(value=True)
        ttk.Checkbutton(capture, text=f"Timer {PAIR_TIMER_S} s", variable=self.use_timer).pack(side=tk.LEFT, padx=4)
        self.repeat = tk.BooleanVar(value=True)
        ttk.Checkbutton(capture, text="Duas fotos por posição (tabuleiro mexeu?)",
                        variable=self.repeat).pack(side=tk.LEFT, padx=4)

        tools = ttk.Frame(tab)
        tools.pack(fill=tk.X, pady=(4, 0))
        self.live_button = ttk.Button(tools, text="Ao vivo A+B", command=self.toggle_live, state=tk.DISABLED)
        self.live_button.pack(side=tk.LEFT)
        ttk.Button(tools, text="Ver par", command=self.show_viewer).pack(side=tk.LEFT, padx=4)
        ttk.Button(tools, text="Remover par", command=self.remove_pair).pack(side=tk.LEFT, padx=4)
        ttk.Button(tools, text="Nova sessão", command=self.new_session).pack(side=tk.LEFT, padx=4)
        ttk.Button(tools, text="Abrir sessão…", command=self.open_session).pack(side=tk.LEFT)
        self.session_label = tk.StringVar(value="Sem sessão (o primeiro par cria uma)")
        ttk.Label(tab, textvariable=self.session_label, foreground="#666666").pack(anchor=tk.W)

        columns = ("cantos", "rms", "mov", "dist", "incl", "yaw", "t", "uso")
        self.tree = ttk.Treeview(tab, columns=columns, height=8, selectmode="browse")
        self.tree.heading("#0", text="par")
        self.tree.column("#0", width=62, stretch=False)
        for key, title, width in (("cantos", "cantos A/B", 70), ("rms", "rms A/B px", 78), ("mov", "mexeu mm", 62),
                                  ("dist", "dist. m", 50), ("incl", "incl. °", 60), ("yaw", "yaw °", 52),
                                  ("t", "|t| mm", 52), ("uso", "situação", 150)):
            self.tree.heading(key, text=title)
            self.tree.column(key, width=width, anchor=tk.E if key != "uso" else tk.W, stretch=key == "uso")
        self.tree.pack(fill=tk.X, pady=(4, 0))
        self.tree.bind("<<TreeviewSelect>>", lambda _: self.on_select())
        self.tree.bind("<Double-1>", lambda _: self.show_viewer())
        self.coverage = tk.StringVar(value="")
        ttk.Label(tab, textvariable=self.coverage, wraplength=460, justify=tk.LEFT).pack(anchor=tk.W)

        solve = ttk.Frame(tab)
        solve.pack(fill=tk.X, pady=(6, 0))
        self.solve_button = ttk.Button(solve, text="Calcular pose", command=self.compute)
        self.solve_button.pack(side=tk.LEFT)
        self.refine = tk.BooleanVar(value=True)
        ttk.Checkbutton(solve, text="Refino conjunto", variable=self.refine).pack(side=tk.LEFT, padx=4)
        ttk.Button(solve, text="Aplicar nas placas…",
                   command=lambda: self.open_apply_dialog(BOARDS)).pack(side=tk.LEFT, padx=(8, 0))
        ttk.Button(solve, text="Salvar rig.json…", command=self.save_rig_only).pack(side=tk.LEFT, padx=4)

        self.report = ScrolledText(tab, wrap=tk.NONE, font=("Consolas", 9), height=12, state=tk.DISABLED,
                                   relief=tk.FLAT, background="#fafafa")
        self.report.tag_configure("warn", foreground="#b9770e")
        self.report.tag_configure("error", foreground="#c0392b")
        self.report.tag_configure("ok", foreground="#1e8449")
        self.report.pack(fill=tk.BOTH, expand=True, pady=(6, 0))
        self.refresh_status()

    def write_report(self, text: str) -> None:
        self.report.config(state=tk.NORMAL)
        self.report.delete("1.0", tk.END)
        for line in text.splitlines():
            tag = ("warn" if line.startswith("Aviso") else "error" if line.startswith("Fora do aceite")
                   else "ok" if line.startswith("Dentro do aceite") else ())
            self.report.insert(tk.END, line + "\n", tag)
        self.report.config(state=tk.DISABLED)

    def spec(self) -> ch.BoardSpec:
        return self.session.spec if self.session else self.app.slots["A"].charuco.spec

    def owns_stream(self, board: str) -> bool:
        return (self.live is not None and self.live.readers.get(board) is not None
                and self.live.readers.get(board) is self.app.slots[board].stream)

    def update_buttons(self) -> None:
        both_idle = all(s.idle for s in self.app.slots.values())
        self.capture_button.config(state=tk.NORMAL if both_idle and not self.working else tk.DISABLED)
        self.live_button.config(text="Parar ao vivo" if self.live else "Ao vivo A+B",
                                state=tk.NORMAL if self.live or both_idle else tk.DISABLED)
        self.refresh_status()

    # ------------------------------------------------------------ Intrínsecos

    def intrinsics_for(self, board: str) -> tuple[geo.Intrinsics | None, str]:
        """Intrínsecos usados no rig: os da sessão ChArUco da placa; senão os que a placa informa (INFO)."""
        slot = self.app.slots[board]
        charuco = slot.charuco
        i = charuco.calibrated_intrinsics
        if i is not None and charuco.use_intrinsics.get():
            return i, f"sessão ChArUco (fx {i.fx:.1f}, RMS {i.rms_px:.2f} px)"
        from_board = intrinsics_from_defines(slot.calib_defines)
        if from_board is not None:
            return from_board, f"{from_board.source} (fx {from_board.fx:.1f})"
        if self.allow_nominal.get():
            return nominal_intrinsics(self.app.board_hfov(board)), "modelo nominal (HFoV do painel)"
        if not slot.calib_defines:
            return None, "placa sem INFO: conecte para usar os intrínsecos dela, ou calibre na aba ChArUco"
        return None, "sem intrínsecos: calibre na aba ChArUco"

    def current_intrinsics(self) -> dict[str, geo.Intrinsics]:
        out = {}
        for board in BOARDS:
            intr, _ = self.intrinsics_for(board)
            if intr is not None:
                out[board] = intr
        return out

    def refresh_status(self) -> None:
        for board in BOARDS:
            slot = self.app.slots[board]
            conn = ("ocupada" if slot.busy else "ao vivo" if slot.stream else "conectada") if slot.connected \
                else "desconectada"
            _, source = self.intrinsics_for(board)
            self.board_status[board].set(f"{board}: {conn} · intrínsecos: {source}")
        spec = self.spec()
        self.spec_label.set(f"Tabuleiro: {spec.squares_x}x{spec.squares_y}, quadrado {spec.square_mm:g} mm, "
                            f"{spec.dictionary}" + ("" if self.session else " (da aba ChArUco da placa A)"))

    def current_signature(self) -> tuple:
        """Só os valores dos intrínsecos em uso (sem o rótulo, que muda com o calib_id), por placa."""
        intr = self.current_intrinsics()
        return tuple((b, tuple(round(float(v), 4) for v in (i.fx, i.fy, i.cx, i.cy, *i.dist)) if (i := intr.get(b))
                      else None) for b in BOARDS)

    def on_board_info(self) -> None:
        """Uma placa mandou INFO (conexão ou depois do "Aplicar"): recalcula as poses só se os intrínsecos em uso
        mudaram de valor; senão só atualiza o estado (o resultado continua valendo)."""
        if self.current_signature() != self.intrinsics_signature:
            self.on_intrinsics_changed()
        else:
            self.refresh_status()

    def on_intrinsics_changed(self) -> None:
        """Intrínsecos novos: as poses do tabuleiro mudam e o resultado anterior deixa de valer."""
        self.intrinsics_signature = self.current_signature()
        intr, spec = self.current_intrinsics(), self.spec()
        for pair in self.pairs.values():
            pair.update_poses(intr, spec)
        if self.result is not None:
            self.result = None
            self.write_report("Intrínsecos mudaram: clique em \"Calcular pose\" de novo.")
        self.refresh_list(select=self.selected())
        self.refresh_status()

    # ------------------------------------------------------------ Sessão

    def ensure_session(self) -> rig.RigSession:
        if self.session is None:
            self.session = rig.RigSession.new(self.results_dir, self.spec())
            self.session_label.set(f"Sessão: {self.session.folder}")
        return self.session

    def new_session(self) -> None:
        if self.session and self.session.records and not messagebox.askyesno(
                "Rig", "Começar uma sessão nova? A atual continua salva em disco."):
            return
        self.session = None
        self.pairs.clear()
        self.result = self.result_intrinsics = None
        self.session_label.set("Sem sessão (o primeiro par cria uma)")
        self.write_report("")
        self.refresh_list()
        self.refresh_status()

    def open_session(self) -> None:
        folder = filedialog.askdirectory(title="Abrir sessão do rig", initialdir=self.results_dir)
        if not folder:
            return
        try:
            session = rig.RigSession.load(Path(folder))
        except (OSError, ValueError, KeyError) as error:
            messagebox.showerror("Rig", f"Não foi possível abrir a sessão:\n{error}")
            return
        self.session = session
        self.pairs.clear()
        self.result = self.result_intrinsics = None
        self.session_label.set(f"Sessão: {session.folder} ({len(session.records)} pares)")
        saved = session.result
        if saved:
            q = saved.get("quality", {})
            e = saved.get("euler_deg", {})
            self.write_report(f"Resultado salvo na sessão: yaw {e.get('yaw', 0):+.3f}°, pitch {e.get('pitch', 0):+.3f}°, "
                              f"roll {e.get('roll', 0):+.3f}°; {q.get('n_poses')} posições.\n"
                              "Clique em \"Calcular pose\" para recalcular com os intrínsecos atuais.")
        records, spec = list(session.records), session.spec
        self.refresh_status()
        self.run_background("Detectando o tabuleiro nos pares",
                            lambda: {r.name: r.detect(spec) for r in records}, "detect")

    def record(self, name: str) -> rig.RigRecord | None:
        return next((r for r in self.session.records if r.name == name), None) if self.session else None

    def selected(self) -> str | None:
        selection = self.tree.selection()
        return selection[0] if selection else None

    def remove_pair(self) -> None:
        name = self.selected()
        if not self.session or not name:
            return
        self.session.remove_record(name)
        self.pairs.pop(name, None)
        self.result = None
        self.refresh_list()

    # ------------------------------------------------------------ Trabalho em segundo plano

    def run_background(self, label: str, work, kind: str) -> None:
        if self.working:
            messagebox.showinfo("Rig", "Aguarde o cálculo em andamento.")
            return
        self.working = True
        self.app.set_status(f"[rig] {label}...")
        post = self.app.poster(None)

        def thread():
            try:
                post("rig_done", (kind, work()))
            except (ValueError, np.linalg.LinAlgError, OSError) as error:
                post("rig_error", f"{label}: {error}")
            except Exception as error:  # cv2.error e afins
                post("rig_error", f"{label}: {type(error).__name__}: {error}")

        threading.Thread(target=thread, daemon=True).start()
        self.update_buttons()

    def handle_event(self, kind: str, payload, board: str | None) -> None:
        if kind == "rig_pair":
            self.on_pair(*payload)
            return
        if kind == "rig_live_end":
            if self.live is not None:
                self.live.on_end(board, *payload)
            else:
                self.app.finish_stream(board, payload[0])  # janela já fechada: só devolve a porta
            return
        self.working = False
        self.update_buttons()
        if kind == "rig_error":
            self.app.on_command_error(payload)
            return
        what, value = payload
        if what == "detect":
            intr, spec = self.current_intrinsics(), self.spec()
            for pair in value.values():
                pair.update_poses(intr, spec)
            self.pairs = value
            self.refresh_list()
            self.app.set_status(f"[rig] {len(value)} pares carregados")
        elif what == "solve":
            self.on_result(*value)

    # ------------------------------------------------------------ Captura

    def on_capture_click(self) -> None:
        if self.countdown_job is not None:
            self.cancel_countdown()
        elif self.use_timer.get():
            self.countdown_left = PAIR_TIMER_S
            self.tick_countdown()
        else:
            self.capture_pair()

    def tick_countdown(self) -> None:
        if self.countdown_left <= 0:
            self.countdown_job = None
            self.capture_button.config(text="Capturar par")
            self.capture_pair()
            return
        self.capture_button.config(text=f"Capturando em {self.countdown_left} s (cancelar)")
        self.app.set_status(f"[rig] Par em {self.countdown_left} s: deixe o tabuleiro parado...")
        self.countdown_left -= 1
        self.countdown_job = self.tab.after(1000, self.tick_countdown)

    def cancel_countdown(self) -> None:
        if self.countdown_job is None:
            return
        self.tab.after_cancel(self.countdown_job)
        self.countdown_job = None
        self.capture_button.config(text="Capturar par")
        self.app.set_status("[rig] Captura cancelada")

    def capture_pair(self) -> None:
        if self.live is not None:
            messagebox.showinfo("Rig", "Pare o ao vivo antes de capturar.")
            return
        spec, repeat = self.spec(), self.repeat.get()

        def capture(links):
            result = capture_full_pair(links, PAIR_TIMEOUT_S)
            if not result.complete:
                raise ProtocolError("; ".join(f"placa {b}: {e}" for b, e in sorted(result.errors.items())))
            return result

        def worker(links, post):
            first = capture(links)
            second = capture(links) if repeat else None
            dets = {b: ch.detect(f.image, spec) for b, f in first.frames.items()}
            reps = {b: ch.detect(f.image, spec) for b, f in second.frames.items()} if second else {}
            post("rig_pair", (first, second, dets, reps))

        if not self.app.run_pair_command("CAPTURE_FULL nas duas placas (par do rig)", worker):
            messagebox.showinfo("Rig", "As duas placas precisam estar conectadas e livres.")

    def on_pair(self, first, second, dets: dict, reps: dict) -> None:
        session = self.ensure_session()
        name = session.next_name()
        record = rig.RigRecord(name, {b: f.jpeg for b, f in first.frames.items()},
                               {b: f.jpeg for b, f in second.frames.items()} if second else {})
        for b, f in first.frames.items():
            record.images[(b, False)] = f.image
        if second:
            for b, f in second.frames.items():
                record.images[(b, True)] = f.image
        session.records.append(record)
        try:
            session.save_record(record)
        except OSError as error:
            self.app.on_command_error(f"Não foi possível salvar o par: {error}")
        pair = rig.RigPair(name, dets, reps)
        pair.update_poses(self.current_intrinsics(), self.spec())
        self.pairs[name] = pair
        self.result = None
        self.session_label.set(f"Sessão: {session.folder} ({len(session.records)} pares)")
        reasons = rig.pair_rejections(pair, self.spec())
        motion = pair.motion_mm(self.spec())
        moved = ", ".join(f"{b} {m:.2f} mm" for b, m in motion.items() if m is not None)
        summary = (f"{name}: cantos A {pair.corners('A')}, B {pair.corners('B')}"
                   + (f"; mexeu {moved}" if moved else "") + f"; envios a {first.send_skew_ms:.0f} ms")
        self.app.append_app_log(summary + "; " + rig.describe_pair(reasons, rig.pair_warnings(pair, self.spec())))
        self.app.set_status(f"[rig] {summary}")
        self.refresh_list(select=name)
        if self.viewer is not None:
            self.viewer.show(name)

    # ------------------------------------------------------------ Lista

    def refresh_list(self, select: str | None = None) -> None:
        spec = self.spec()
        reports = {p.name: p for p in self.result.pairs} if self.result else {}
        self.tree.delete(*self.tree.get_children())
        for record in (self.session.records if self.session else []):
            pair = self.pairs.get(record.name)
            if pair is None:
                self.tree.insert("", tk.END, iid=record.name, text=record.name, values=("…",) * 7 + ("detectando",))
                continue
            pose_A = pair.poses.get("A")
            rms = "/".join(f"{pair.poses[b].rms_px:.2f}" if pair.poses.get(b) else "—" for b in BOARDS)
            motion = [m for m in pair.motion_mm(spec).values() if m is not None]
            rel = pair.relative()
            report = reports.get(record.name)
            warnings = rig.pair_warnings(pair, spec)
            if report is not None:
                status = (rig.describe_pair([], warnings, "usado") if report.used
                          else "; ".join(report.reasons))
            else:
                reasons = rig.pair_rejections(pair, spec)
                status = "; ".join(reasons) if reasons else rig.describe_pair([], warnings)
            values = (f"{pair.corners('A')}/{pair.corners('B')}", rms,
                      f"{max(motion):.2f}" if motion else "—",
                      f"{pose_A.distance_m:.2f}" if pose_A else "—",
                      f"{pose_A.tilt_deg[0]:+.0f}/{pose_A.tilt_deg[1]:+.0f}" if pose_A else "—",
                      f"{rig.euler_deg(rel[0])['yaw']:+.2f}" if rel else "—",
                      f"{np.linalg.norm(rel[1]) * 1000:.1f}" if rel else "—",
                      status)
            self.tree.insert("", tk.END, iid=record.name, text=record.name, values=values)
        if select and self.tree.exists(select):
            self.tree.selection_set(select)
            self.tree.see(select)
        valid = [p for p in self.pairs.values() if not rig.pair_rejections(p, spec)]
        warnings = rig.coverage_warnings(valid) if valid else ["Nenhum par válido ainda."]
        self.coverage.set(f"{len(valid)} pares válidos de {len(self.pairs)}. " + " ".join(warnings))

    def on_select(self) -> None:
        name = self.selected()
        if name and self.viewer is not None:
            self.viewer.show(name)

    # ------------------------------------------------------------ Cálculo

    def compute(self) -> None:
        if not self.session or not self.pairs:
            messagebox.showinfo("Rig", "Capture os pares do tabuleiro primeiro.")
            return
        intr = self.current_intrinsics()
        missing = [b for b in BOARDS if b not in intr]
        if missing:
            messagebox.showerror("Rig", f"Sem intrínsecos da placa {', '.join(missing)}: calibre na aba ChArUco, "
                                 "ou marque \"usar o modelo nominal\".")
            return
        spec = self.spec()
        pairs = [self.pairs[r.name] for r in self.session.records if r.name in self.pairs]
        for pair in pairs:
            pair.update_poses(intr, spec)
        refine = self.refine.get()
        self.run_background("Calculando a pose do rig",
                            lambda: (rig.solve_rig(pairs, intr, spec, refine), intr), "solve")

    def on_result(self, result: rig.RigResult, intr: dict) -> None:
        self.result = result
        self.result_intrinsics = intr
        violations = rig.acceptance(result)
        text = rig.format_report(result)
        sources = "; ".join(f"{b}: {intr[b].source or 'calibrados'}" for b in BOARDS)
        text += f"\nIntrínsecos usados: {sources}"
        if not violations:
            text += "\nDentro do aceite (CALIB_RIG_SPEC.md §5). Valide depois com uma parede no app de captura (§4.3)."
        self.write_report(text)
        if self.session:
            self.session.result = result.to_dict()
            self.session.intrinsics = {b: i.to_dict() for b, i in intr.items()}
            try:
                self.session.save_index()
            except OSError as error:
                self.app.on_command_error(f"Não foi possível salvar a sessão: {error}")
        self.refresh_list(select=self.selected())
        self.app.append_app_log("Rig: " + text.splitlines()[0])
        if self.viewer is not None and self.selected():
            self.viewer.show(self.selected())

    # ------------------------------------------------------------ Visualização

    def show_viewer(self) -> None:
        name = self.selected()
        if not name:
            if not self.session or not self.session.records:
                messagebox.showinfo("Rig", "Nenhum par para mostrar.")
                return
            name = self.session.records[-1].name
        if self.viewer is None:
            self.viewer = PairViewer(self)
        self.viewer.show(name)

    def toggle_live(self) -> None:
        if self.live is not None:
            self.live.stop()
        else:
            self.live = LiveWindow(self)
            self.live.start()  # em falha, a janela para o que abriu e se fecha sozinha (LiveWindow.finish)
        self.app.update_buttons()

    def close(self) -> None:
        if self.live is not None:
            self.live.stop()
        if self.viewer is not None:
            self.viewer.window.destroy()

    # ------------------------------------------------------------ Calibração nas placas e rig.json

    def plan_board(self, board: str, use_crop: bool, use_intr: bool, use_pose: bool) -> dict:
        """Calibração nova de uma placa: o calibrado nesta sessão onde marcado, o que a placa usa hoje (INFO) no
        resto. Já valida e monta o blob da NVS (ProtocolError se inválida)."""
        slot = self.app.slots[board]
        info, cur = slot.board_info, slot.calib_defines
        if info is None or not cur:
            raise ValueError("placa sem INFO: conecte para ler a calibração em uso")
        sources = []

        crop, flips = crop_from_defines(cur), flips_from_defines(cur)
        if use_crop:
            result, params = slot.result, slot.params
            crop = {"ref_width": geo.REF_W, "ref_height": geo.REF_H, "ref_x": result.crop_x, "ref_y": result.crop_y,
                    "ref_size": result.crop_size}
            flips = dict(flips, l5cx_vflip=int(params.vflip), l5cx_hflip=int(params.hflip))
            sources.append("janela e flips do ToF do painel")
        intr = slot.charuco.calibrated_intrinsics if use_intr else intrinsics_from_defines(cur)
        if use_intr:
            sources.append("intrínsecos da sessão ChArUco")
        reference = board == "A"
        pose = None
        if not reference:
            pose = (self.result.R, self.result.t) if use_pose else pose_from_defines(cur)
            if use_pose:
                sources.append("pose do rig")
        comment = geo.pose_comment(*pose) if pose is not None else None

        values = geo.calib_block_values(crop, flips, intr, pose, int(cur.get("BOARD_CALIB_ID", 0)), reference)
        changes = geo.calib_changes(cur, values)
        if changes:
            values["BOARD_CALIB_ID"] = today_calib_id()
            changes = geo.calib_changes(cur, values)
        blob = calib_blob_from_defines({**values, "BOARD_ID": info.board_id})
        return {"board": board, "changes": changes, "values": values, "crop": crop, "flips": flips,
                "intrinsics": intr, "pose": pose, "comment": comment, "sources": sources, "blob": blob,
                "calib_id_before": info.calib_id}

    def open_apply_dialog(self, boards) -> None:
        missing = [b for b in boards if self.app.slots[b].board_info is None]
        if missing:
            messagebox.showerror("Aplicar", "Conecte " + ", ".join(f"a placa {b}" for b in missing) + ": a "
                                 "calibração atual vem do INFO da placa, e a nova vai para a NVS dela.")
            return
        ApplyDialog(self, tuple(boards))

    def rig_document(self, plans: dict[str, dict]) -> dict:
        """rig.json (§3.2) com a pose calculada; as placas sem plano entram com a calibração que usam (INFO)."""
        boards = {}
        for board in BOARDS:
            plan = plans.get(board)
            if plan is not None:
                intr, crop, flips, calib_id = (plan["intrinsics"], plan["crop"], plan["flips"],
                                               plan["values"]["BOARD_CALIB_ID"])
            else:
                cur = self.app.slots[board].calib_defines
                if not cur:
                    raise ValueError(f"placa {board} sem INFO: conecte para gravar o rig.json")
                intr = (self.result_intrinsics or {}).get(board) or intrinsics_from_defines(cur)
                crop, flips, calib_id = crop_from_defines(cur), flips_from_defines(cur), cur.get("BOARD_CALIB_ID", 0)
            boards[board] = rig.board_entry(calib_id, intr, crop, flips)
        doc = rig.rig_dict(self.result.R, self.result.t, self.result.quality_dict(), boards)
        if self.session:
            doc["session"] = str(self.session.folder)
        doc["intrinsics_used"] = {b: i.to_dict() for b, i in (self.result_intrinsics or {}).items()}
        return doc

    def save_rig_only(self) -> None:
        if self.result is None:
            messagebox.showinfo("Rig", "Calcule a pose primeiro.")
            return
        try:
            document = self.rig_document({})
        except ValueError as error:
            messagebox.showerror("Rig", str(error))
            return
        initial = self.session.folder if self.session else self.results_dir
        path = filedialog.asksaveasfilename(title="Salvar rig.json", initialdir=initial, initialfile="rig.json",
                                            defaultextension=".json", filetypes=[("JSON", "*.json")])
        if not path:
            return
        try:
            rig.save_rig(path, document)
        except OSError as error:
            messagebox.showerror("Rig", f"Falha ao salvar:\n{error}")
            return
        self.app.append_app_log(f"rig.json salvo em {path}")
        messagebox.showinfo("Rig", f"Salvo em {path}.\n\nNo app de captura: \"Carregar pose…\" ou "
                            "capture.py --rig, sem regravar as placas.")


def save_calib_block(folder: Path, board: str, plan: dict, board_id: int) -> Path:
    """Cópia da calibração enviada: o bloco CALIB pronto para substituir o do board_config.h do repositório."""
    calib_id = plan["values"]["BOARD_CALIB_ID"]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"calib_{board}_{calib_id}_{datetime.now():%Y%m%d_%H%M%S}.h"
    header = (f"/* Calibração da placa {board} (board_id {board_id}), gerada pelo app de calibração em "
              f"{datetime.now().isoformat(timespec='seconds')}.\n"
              f" * Origem: {', '.join(plan['sources']) or 'calibração que a placa já usava'}.\n"
              f" * Enviada para a NVS da placa (CALIB_SET). Para o app_v2 compilar com ela (e para a placa voltar a ela\n"
              f" * se a NVS for apagada), substitua o bloco BEGIN CALIB ... END CALIB de app_v2/boards/{board}/board_config.h\n"
              f" * por este (os comentários de cada define ficam como estão no arquivo).\n"
              f" * Blob da NVS: {plan['blob'].hex()}\n */\n\n")
    path.write_text(header + geo.calib_block_text(plan["values"], plan["comment"]), encoding="utf-8")
    return path


class ApplyDialog:
    """Escolhe o que muda em cada placa, mostra a diferença para a calibração em uso, grava na NVS (CALIB_SET) e
    salva a cópia do bloco CALIB e o rig.json."""

    def __init__(self, panel: RigPanel, boards: tuple):
        self.panel = panel
        self.app = panel.app
        self.boards = boards
        self.window = tk.Toplevel(self.app.root)
        self.window.title("Aplicar nas placas (NVS)")
        self.window.geometry("900x720")
        self.window.transient(self.app.root)
        self.options: dict[str, dict[str, tk.BooleanVar]] = {}
        self.plans: dict[str, dict] = {}

        body = ttk.Frame(self.window, padding=10)
        body.pack(fill=tk.BOTH, expand=True)
        ttk.Label(body, text="Marque o que foi calibrado nesta sessão. O que não for marcado continua com o valor que a "
                  "placa usa hoje. A calibração vai para a NVS da placa (vale no calib_v2 e no app_v2, sem "
                  "recompilar); uma cópia do bloco CALIB fica em results/<placa>/ para atualizar o board_config.h "
                  "do repositório.", wraplength=860).pack(anchor=tk.W)
        for board in boards:
            self.build_board(body, board)

        self.rig_var = tk.BooleanVar(value=False)
        self.rig_check = ttk.Checkbutton(body, text="Gravar também o rig.json (pasta da sessão do rig)",
                                         variable=self.rig_var)
        self.rig_check.pack(anchor=tk.W, pady=(6, 0))
        self.accept_var = tk.BooleanVar(value=False)
        self.accept_check = ttk.Checkbutton(body, text="Aplicar mesmo fora dos critérios de aceite",
                                            variable=self.accept_var, command=self.refresh)
        self.diff = ScrolledText(body, wrap=tk.NONE, font=("Consolas", 9), height=18)
        self.diff.tag_configure("title", font=("Consolas", 9, "bold"))
        self.diff.tag_configure("error", foreground="#c0392b")
        self.diff.tag_configure("muted", foreground="#777777")
        self.diff.pack(fill=tk.BOTH, expand=True, pady=(6, 0))
        self.accept_check.pack(anchor=tk.W, pady=(4, 0))
        buttons = ttk.Frame(body)
        buttons.pack(fill=tk.X, pady=(8, 0))
        self.apply_button = ttk.Button(buttons, text="Gravar nas placas", command=self.apply)
        self.apply_button.pack(side=tk.RIGHT)
        ttk.Button(buttons, text="Cancelar", command=self.window.destroy).pack(side=tk.RIGHT, padx=8)
        self.refresh()

    def build_board(self, parent, board: str) -> None:
        slot = self.app.slots[board]
        info = slot.board_info
        source = {"nvs": "NVS", "firmware": "compilada no firmware"}.get(info.calib_source, "?") if info else "?"
        frame = ttk.LabelFrame(parent, text=f"Placa {board} — calibração {info.calib_id if info else '?'} em uso "
                               f"({source})", padding=6)
        frame.pack(fill=tk.X, pady=(8, 0))
        opts = {}
        result, params = slot.result, slot.params
        crop_ok = result is not None and result.ok and params is not None
        text = (f"Janela X={result.crop_x} Y={result.crop_y} lado={result.crop_size} e flips do ToF "
                f"{int(params.vflip)}/{int(params.hflip)}, calculados no painel" if crop_ok
                else "Janela e flips do ToF: nada calculado no painel")
        if crop_ok and slot.full_frame is None:
            text += " (sem captura de campo completo nesta sessão: confira antes de marcar)"
        opts["crop"] = self.option(frame, text, crop_ok, crop_ok and slot.full_frame is not None)
        intr = slot.charuco.calibrated_intrinsics  # os da placa não contam: ela já os tem
        opts["intr"] = self.option(frame, f"Intrínsecos da sessão ChArUco: fx {intr.fx:.2f}, cx {intr.cx:.1f}, "
                                          f"cy {intr.cy:.1f}, k1 {intr.dist[0]:.4f}, RMS {intr.rms_px:.2f} px"
                                   if intr else "Intrínsecos: nenhuma calibração ChArUco nesta sessão (ficam os da "
                                                "placa)",
                                   intr is not None, intr is not None)
        if board == "A":
            ttk.Label(frame, text="Pose: identidade (A é o referencial do rig)", foreground="#666666").pack(anchor=tk.W)
            opts["pose"] = tk.BooleanVar(value=False)
        else:
            res = self.panel.result
            if res is not None:
                e, t = res.euler_deg, res.t_mm
                label = (f"Pose do rig: yaw {e['yaw']:+.3f}°, pitch {e['pitch']:+.3f}°, roll {e['roll']:+.3f}°; "
                         f"t = ({t[0]:.1f}, {t[1]:.1f}, {t[2]:.1f}) mm")
            else:
                label = "Pose do rig: não calculada nesta sessão (aba Rig, \"Calcular pose\")"
            opts["pose"] = self.option(frame, label, res is not None, res is not None)
        self.options[board] = opts

    def nvs_blocker(self, board: str) -> str | None:
        """Por que a calibração não pode ir para a NVS da placa agora (None = pode)."""
        slot = self.app.slots[board]
        if slot.data_link is None or slot.board_info is None:
            return "não conectada"
        if not slot.board_info.calib_store:
            return "firmware sem CALIB_SET (regrave o calib_v2)"
        if not slot.idle:
            return "ocupada (pare o ao vivo ou espere a captura)"
        return None

    def option(self, parent, text: str, enabled: bool, default: bool) -> tk.BooleanVar:
        var = tk.BooleanVar(value=default)
        ttk.Checkbutton(parent, text=text, variable=var, command=self.refresh,
                        state=tk.NORMAL if enabled else tk.DISABLED).pack(anchor=tk.W)
        return var

    def refresh(self) -> None:
        self.diff.config(state=tk.NORMAL)
        self.diff.delete("1.0", tk.END)
        self.plans = {}
        blocked = False
        for board in self.boards:
            o = self.options[board]
            try:
                plan = self.panel.plan_board(board, o["crop"].get(), o["intr"].get(), o["pose"].get())
            except (ValueError, KeyError, ProtocolError) as error:
                self.diff.insert(tk.END, f"Placa {board}: {error}\n\n", "error")
                blocked = True
                continue
            self.plans[board] = plan
            new_id = plan["values"]["BOARD_CALIB_ID"]
            self.diff.insert(tk.END, f"Placa {board}: calibração {plan['calib_id_before']}"
                             + (f" → {new_id}" if plan["changes"] else "") + "\n", "title")
            if not plan["changes"]:
                self.diff.insert(tk.END, "  sem mudanças (a placa já usa estes valores)\n", "muted")
            for name, old, new in plan["changes"]:
                self.diff.insert(tk.END, f"  {name:<22} {old}\n  {'':<22} → {new}\n")
            if plan["changes"] and plan["comment"]:
                self.diff.insert(tk.END, f"  {plan['comment']}\n", "muted")
            blocker = self.nvs_blocker(board)
            if plan["changes"] and blocker:
                self.diff.insert(tk.END, f"  Não dá para gravar agora: {blocker}\n", "error")
                blocked = True
            self.diff.insert(tk.END, "\n")
        pose_chosen = "B" in self.plans and self.options["B"]["pose"].get()
        self.rig_check.config(state=tk.NORMAL if pose_chosen else tk.DISABLED)
        if pose_chosen and not self.rig_var.get():
            self.rig_var.set(True)
        violations = rig.acceptance(self.panel.result) if pose_chosen else []
        if violations:
            self.diff.insert(tk.END, "Fora dos critérios de aceite (CALIB_RIG_SPEC.md §5):\n", "error")
            for v in violations:
                self.diff.insert(tk.END, f"  {v}\n", "error")
            blocked |= not self.accept_var.get()
        self.diff.config(state=tk.DISABLED)
        has_changes = any(p["changes"] for p in self.plans.values())
        self.apply_button.config(state=tk.NORMAL if has_changes and not blocked else tk.DISABLED)

    def apply(self) -> None:
        self.refresh()
        if str(self.apply_button.cget("state")) == tk.DISABLED:
            return
        to_send = {b: p for b, p in self.plans.items() if p["changes"]}
        copies = {}
        for board, plan in to_send.items():
            try:
                copies[board] = save_calib_block(self.panel.results_dir / board, board, plan,
                                                 self.app.slots[board].board_info.board_id)
            except OSError as error:
                messagebox.showerror("Aplicar", f"Falha ao salvar a cópia do bloco CALIB da placa {board}:\n{error}"
                                     "\n\nNada foi gravado nas placas.", parent=self.window)
                return
            self.app.append_app_log(f"Bloco CALIB {plan['values']['BOARD_CALIB_ID']} salvo em {copies[board]}", board)
        rig_path = None
        if self.rig_var.get() and self.panel.result is not None:
            folder = self.panel.session.folder if self.panel.session else self.panel.results_dir
            rig_path = folder / "rig.json"
            try:
                folder.mkdir(parents=True, exist_ok=True)
                rig.save_rig(rig_path, self.panel.rig_document(self.plans))
            except (OSError, ValueError) as error:
                messagebox.showerror("Aplicar", f"Falha ao gravar o rig.json:\n{error}", parent=self.window)
                rig_path = None
            else:
                self.app.append_app_log(f"rig.json salvo em {rig_path}")
        sent = self.send_to_nvs(to_send)
        self.window.destroy()
        self.app.update_result_text()
        self.panel.refresh_status()
        ports = {b: (s.widgets["log"].get().split(" ")[0] or "COMx") for b, s in self.app.slots.items()}

        def port(b: str) -> str:
            return ports[b] if ports[b] != "(nenhuma)" else "COMx"

        failed = [b for b in to_send if b not in sent]
        lines = []
        if sent:
            lines.append(f"Calibração enviada para a NVS de {', '.join(f'placa {b}' for b in sent)}; a confirmação "
                         "aparece no log e no estado da placa (\"calibração N (NVS)\").")
        if failed:
            lines.append(f"Não enviada para {', '.join(f'placa {b}' for b in failed)}: veja o log e use \"Aplicar\" "
                         "de novo.")
        lines.append("Cópias do bloco CALIB (para atualizar app_v2/boards/<placa>/board_config.h no repositório):\n"
                     + "\n".join(f"   {copies[b]}" for b in copies))
        if rig_path:
            lines.append(f"rig.json: {rig_path}")
        lines.append("Próximos passos:\n"
                     "1. Para voltar ao app_v2, grave o firmware de sempre (na pasta app_v2, pela UART); a gravação não "
                     "apaga a NVS, e a placa continua com esta calibração:\n"
                     + "\n".join(f"   .\\build.ps1 flash -Board {b} -Port {port(b)}" for b in sent or to_send)
                     + "\n2. Valide com uma parede a ~0,5 m no app de captura: \"Colorir por placa\" e ICP "
                     "(CALIB_RIG_SPEC.md §4.3).")
        messagebox.showinfo("Aplicar", "\n\n".join(lines))

    def send_to_nvs(self, plans: dict[str, dict]) -> list[str]:
        """CALIB_SET com o blob de cada placa; devolve as placas com envio iniciado (o INFO de depois confirma)."""
        sent = []
        for board, plan in plans.items():
            def worker(link, post, blob=plan["blob"]):
                post("info_ok", calib_set(link, blob).raw)  # o INFO de depois atualiza a calibração da placa

            if self.app.run_command("CALIB_SET", worker, board=board):
                sent.append(board)
                self.app.append_app_log(f"CALIB_SET da calibração {plan['values']['BOARD_CALIB_ID']} enviado", board)
            else:
                self.app.on_command_error("NVS: a placa está ocupada; envie de novo pelo Aplicar", board)
        return sent


class PairViewer:
    """Janela com as duas imagens de um par: cantos detectados e, com a pose calculada, os previstos em B."""

    def __init__(self, panel: RigPanel):
        self.panel = panel
        self.window = tk.Toplevel(panel.app.root)
        self.window.title("Conferência do par")
        self.window.geometry("1400x620")
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.figure = Figure(figsize=(14, 6), constrained_layout=True)
        self.axes = {b: self.figure.add_subplot(1, 2, k + 1) for k, b in enumerate(BOARDS)}
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.window)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.info = tk.StringVar(value="")
        ttk.Label(self.window, textvariable=self.info, font=("Consolas", 9), padding=6).pack(fill=tk.X)

    def close(self) -> None:
        self.panel.viewer = None
        self.window.destroy()

    def show(self, name: str) -> None:
        panel = self.panel
        record, pair = panel.record(name), panel.pairs.get(name)
        if record is None:
            return
        result = panel.result
        lines = [name]
        for board, ax in self.axes.items():
            ax.clear()
            ax.set_axis_off()
            image = record.rgb(board)
            if image is None:
                ax.set_title(f"Placa {board}: sem imagem")
                continue
            h, w = image.shape[:2]
            ax.imshow(image, extent=(-0.5, w - 0.5, h - 0.5, -0.5))  # convenção do OpenCV: centro do pixel em i
            det = pair.detections.get(board) if pair else None
            title = f"Placa {board}: {det.count if det else 0} cantos"
            if det is not None:
                ax.scatter(det.corners[:, 0], det.corners[:, 1], s=70, marker="+", c=GREEN, linewidths=1.5)
            if board == "B" and result is not None and pair is not None:
                predicted = rig.predicted_corners_B(pair, result.R, result.t,
                                                    panel.result_intrinsics["B"])
                if predicted is not None and det is not None:
                    ax.scatter(predicted[:, 0], predicted[:, 1], s=40, facecolors="none", edgecolors=RED,
                               linewidths=1.2)
                    err = np.linalg.norm(predicted - det.corners, axis=1)
                    title += f"; previstos por A e T_A←B: erro RMS {np.sqrt(np.mean(err ** 2)):.2f} px"
                    lines.append(f"B: erro máximo {err.max():.2f} px (verde = detectado, vermelho = previsto)")
            ax.set_title(title, fontsize=10)
            ax.set_xlim(-0.5, w - 0.5)
            ax.set_ylim(h - 0.5, -0.5)
        if pair is not None:
            reasons = rig.pair_rejections(pair, panel.spec())
            lines.append(rig.describe_pair(reasons, rig.pair_warnings(pair, panel.spec())))
        self.info.set("   |   ".join(lines))
        self.canvas.draw_idle()
        self.window.lift()


class LiveWindow:
    """As duas câmeras ao vivo (800x600), com a contagem de cantos do tabuleiro em cada uma, para posicionar."""

    def __init__(self, panel: RigPanel):
        self.panel = panel
        self.app = panel.app
        self.readers: dict = {}
        self.latest: dict = {}
        self.shown: dict = {}
        self.ended: set = set()
        self.stopping = False
        self.capture_after = False  # "Parar e capturar": captura o par quando as duas placas terminarem o stream
        self.failed = False         # alguma placa terminou o stream com erro: não captura
        self.spec = panel.spec()
        self.window = tk.Toplevel(self.app.root)
        self.window.title("Ao vivo: placas A e B")
        self.window.geometry("1400x600")
        self.window.protocol("WM_DELETE_WINDOW", self.stop)
        self.figure = Figure(figsize=(14, 5.6), constrained_layout=True)
        self.axes, self.artists = {}, {}
        for k, board in enumerate(BOARDS):
            ax = self.figure.add_subplot(1, 2, k + 1)
            ax.set_axis_off()
            self.artists[board] = ax.imshow(np.full((600, 800, 3), 40, np.uint8))
            ax.set_title(f"Placa {board}: ajustando a câmera...", fontsize=11)
            self.axes[board] = ax
        bottom = ttk.Frame(self.window, padding=6)
        bottom.pack(side=tk.BOTTOM, fill=tk.X)
        self.capture_button = ttk.Button(bottom, text="Parar e capturar par (espaço)", command=self.stop_and_capture)
        self.capture_button.pack(side=tk.RIGHT)
        ttk.Label(bottom, text="Posicione o tabuleiro para as duas verem a maior parte dos cantos e deixe-o parado; "
                  "\"Parar e capturar par\" fecha o ao vivo e captura na hora.").pack(side=tk.LEFT, fill=tk.X)
        self.window.bind("<space>", lambda _: self.stop_and_capture())
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.window)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def start(self) -> bool:
        for board in BOARDS:
            reader = self.app.begin_stream(board, LIVE_WIDTH, self.image_handler(board), lambda _: None,
                                           "rig_live_end")
            if reader is None:
                messagebox.showerror("Rig", f"A placa {board} não está conectada e livre.", parent=self.window)
                self.stop()
                return False
            self.readers[board] = reader
        self.window.after(LIVE_REFRESH_MS, self.tick)
        return True

    def image_handler(self, board: str):
        spec = self.spec

        def on_image(item) -> None:  # thread de decodificação do stream
            det = ch.detect(item.image, spec)
            self.latest[board] = (item.frame_id, item.image, det)

        return on_image

    def tick(self) -> None:
        if self.stopping:
            return
        changed = False
        for board, (frame_id, image, det) in list(self.latest.items()):
            if self.shown.get(board) == frame_id:
                continue
            self.shown[board] = frame_id
            artist, ax = self.artists[board], self.axes[board]
            artist.set_data(image)
            for coll in list(ax.collections):
                coll.remove()
            if det is not None:
                ax.scatter(det.corners[:, 0], det.corners[:, 1], s=30, marker="+", c=GREEN, linewidths=1.2)
            count = det.count if det else 0
            ok = count >= rig.MIN_CORNERS
            ax.set_title(f"Placa {board}: {count} cantos" + ("" if ok else f" (mínimo {rig.MIN_CORNERS})"),
                         fontsize=11, color="#1e8449" if ok else "#c0392b")
            changed = True
        if changed:
            self.canvas.draw_idle()
        self.window.after(LIVE_REFRESH_MS, self.tick)

    def stop_and_capture(self) -> None:
        if self.stopping:
            return
        self.capture_after = True
        self.capture_button.config(state=tk.DISABLED, text="Parando o ao vivo...")
        self.app.set_status("[rig] Parando o ao vivo para capturar o par: deixe o tabuleiro parado...")
        self.stop()

    def stop(self) -> None:
        if self.stopping:
            return
        self.stopping = True
        for board, reader in self.readers.items():
            if board not in self.ended:
                self.app.stop_stream_of(board)
        if not self.readers or len(self.ended) == len(self.readers):
            self.finish()

    def on_end(self, board: str, reader, end, error) -> None:
        self.ended.add(board)
        self.app.finish_stream(board, reader)
        if error:
            self.failed = True
            self.app.on_command_error(f"Ao vivo: {error}", board)
        if not self.stopping:
            self.stop()  # uma placa caiu: para a outra também
        elif len(self.ended) == len(self.readers):
            self.finish()

    def finish(self) -> None:
        try:
            self.window.destroy()
        except tk.TclError:
            pass
        if self.panel.live is self:
            self.panel.live = None
        self.app.update_buttons()
        if self.capture_after:
            if self.failed:
                self.app.set_status("[rig] Par não capturado: o ao vivo terminou com erro")
            else:
                # Sem contagem regressiva: o tabuleiro já está posicionado e parado
                self.app.root.after_idle(self.panel.capture_pair)
