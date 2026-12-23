from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

try:
    import tkinter as tk
    from tkinter import filedialog, ttk
except ImportError:
    tk = filedialog = ttk = None

import numpy as np

from .game_jobs import execute_job, preview_job
from .game_logic import LAYOUTS, MODES, GameSession, trajectory_position
from .model import Shot, State, load_config, write_json
from .planner import perturb_physics
from .pockets import perturb_table

BALL_COLOURS = {
    "white": "#f4f5e9",
    "red": "#ee5056",
    "yellow": "#ffd255",
    "green": "#49bc7d",
    "brown": "#a77450",
    "blue": "#4e9df5",
    "pink": "#f1a0d3",
    "black": "#162028",
}
COLOUR_NAMES = {
    "red": "红球",
    "yellow": "黄球",
    "green": "绿球",
    "brown": "棕球",
    "blue": "蓝球",
    "pink": "粉球",
    "black": "黑球",
    "white": "白球",
}


class SnookerGame:
    def __init__(
        self,
        root,
        config=None,
        mode="human_ai",
        layout="breakoff",
        seed=42,
        checkpoint=None,
        device="cpu",
    ):
        self.root, self.seed = root, seed
        self.checkpoint, self.device = checkpoint, device
        self.table, self.physics, self.uncertainty, _ = load_config(config)
        self.configured_table = self.table
        self.executor = ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"))
        self.future, self.pending = None, None
        self.busy, self.animating, self._syncing = False, False, False
        self.ideal_paths, self.actual_paths = {}, {}
        self.display_state, self.history_record = None, None
        self.drag_ball = None
        root.title("Snooker AI · 物理仿真与轨迹对照")
        root.geometry("1280x960")
        root.minsize(1020, 760)
        root.configure(bg="#111e27")
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.configure_styles()
        self.mode_var, self.layout_var = (
            tk.StringVar(value=MODES[mode]),
            tk.StringVar(value=LAYOUTS[layout]),
        )
        self.angle_var, self.speed_var = tk.DoubleVar(value=90), tk.DoubleVar(value=1.0)
        self.side_var, self.top_var = tk.DoubleVar(value=0), tk.DoubleVar(value=0)
        self.elevation_var = tk.DoubleVar(value=3)
        self.target_var = tk.StringVar()
        self.decision_var = tk.StringVar()
        self.noise_var, self.auto_var, self.edit_var = (
            tk.BooleanVar(value=True),
            tk.BooleanVar(value=True),
            tk.BooleanVar(value=False),
        )
        self.animation_speed = tk.DoubleVar(value=3.0)
        self.history_var = tk.StringVar(value="当前球局")
        self.status_var = tk.StringVar()
        self.model_var = tk.StringVar(
            value=f"AI 策略：{Path(checkpoint).name}" if checkpoint else "AI 策略：物理搜索基线"
        )
        self.score_var, self.turn_var, self.comparison_var = (
            tk.StringVar(),
            tk.StringVar(),
            tk.StringVar(),
        )
        self.build_ui()
        self.new_game()
        root.after(60, self.poll_worker)

    def configure_styles(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TFrame", background="#111e27")
        style.configure("Card.TFrame", background="#1c303c")
        style.configure(
            "TLabel", background="#1c303c", foreground="#e7f0f3", font=("Microsoft YaHei UI", 10)
        )
        style.configure(
            "Title.TLabel",
            background="#111e27",
            foreground="#e7f0f3",
            font=("Microsoft YaHei UI", 20, "bold"),
        )
        style.configure("Small.TLabel", foreground="#abc3ce", font=("Microsoft YaHei UI", 9))
        style.configure("TButton", font=("Microsoft YaHei UI", 10), padding=7)
        style.configure(
            "Accent.TButton",
            background="#66d8ae",
            foreground="#112c23",
            font=("Microsoft YaHei UI", 11, "bold"),
        )
        style.configure(
            "TCheckbutton",
            background="#1c303c",
            foreground="#e7f0f3",
            font=("Microsoft YaHei UI", 9),
        )
        style.configure("TCombobox", padding=4, font=("Microsoft YaHei UI", 10))

    def build_ui(self):
        header = ttk.Frame(self.root)
        header.pack(fill="x", padx=24, pady=(17, 12))
        ttk.Label(header, text="SNOOKER AI  /  物理仿真球桌", style="Title.TLabel").pack(
            side="left"
        )
        ttk.Label(
            header,
            text="研究版本 · AI 强度尚未经职业评估",
            background="#111e27",
            foreground="#aac1cb",
        ).pack(side="right")
        content = ttk.Frame(self.root)
        content.pack(fill="both", expand=True, padx=20, pady=(0, 10))
        left = ttk.Frame(content, style="Card.TFrame")
        left.pack(side="left", fill="both", expand=True, padx=(0, 14))
        self.canvas = tk.Canvas(left, bg="#142732", highlightthickness=0, width=720, height=800)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _: self.draw())
        self.canvas.bind("<ButtonPress-1>", self.mouse_down)
        self.canvas.bind("<ButtonRelease-1>", self.mouse_up)
        ttk.Label(
            left,
            text="蓝色虚线：出杆前的理想路径    橙色实线：出杆后的实际仿真路径",
            foreground="#9ce4f6",
        ).pack(pady=5)
        ttk.Label(
            left, textvariable=self.comparison_var, style="Small.TLabel", wraplength=680
        ).pack(padx=12, pady=(0, 10))
        panel_outer = ttk.Frame(content, style="Card.TFrame", width=385)
        panel_outer.pack(side="right", fill="y")
        panel_outer.pack_propagate(False)
        panel_scroll = tk.Canvas(panel_outer, bg="#1c303c", highlightthickness=0, width=365)
        scrollbar = ttk.Scrollbar(panel_outer, orient="vertical", command=panel_scroll.yview)
        scrollbar.pack(side="right", fill="y")
        panel_scroll.pack(side="left", fill="both", expand=True)
        panel_scroll.configure(yscrollcommand=scrollbar.set)
        panel = ttk.Frame(panel_scroll, style="Card.TFrame", padding=16)
        window = panel_scroll.create_window(0, 0, window=panel, anchor="nw", width=365)
        panel.bind(
            "<Configure>", lambda _: panel_scroll.configure(scrollregion=panel_scroll.bbox("all"))
        )
        panel_scroll.bind(
            "<Configure>", lambda event: panel_scroll.itemconfigure(window, width=event.width)
        )
        self.root.bind_all(
            "<MouseWheel>",
            lambda event: (
                panel_scroll.yview_scroll(-int(event.delta / 120), "units")
                if str(event.widget).startswith(str(panel_scroll))
                else None
            ),
        )
        ttk.Label(panel, text="对局模式").pack(anchor="w")
        mode_box = ttk.Combobox(
            panel, state="readonly", textvariable=self.mode_var, values=list(MODES.values())
        )
        mode_box.pack(fill="x", pady=(3, 8))
        mode_box.bind("<<ComboboxSelected>>", lambda _: self.new_game())
        layout_box = ttk.Combobox(
            panel, state="readonly", textvariable=self.layout_var, values=list(LAYOUTS.values())
        )
        layout_box.pack(fill="x")
        layout_box.bind("<<ComboboxSelected>>", lambda _: self.new_game())
        row = ttk.Frame(panel, style="Card.TFrame")
        row.pack(fill="x", pady=8)
        ttk.Button(row, text="重新开始", command=self.new_game).pack(
            side="left", fill="x", expand=True, padx=(0, 6)
        )
        ttk.Button(row, text="保存本局", command=self.save_game).pack(
            side="left", fill="x", expand=True
        )
        model_row = ttk.Frame(panel, style="Card.TFrame")
        model_row.pack(fill="x", pady=(0, 4))
        self.load_model_button = ttk.Button(model_row, text="载入训练模型", command=self.load_model)
        self.load_model_button.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self.baseline_button = ttk.Button(
            model_row, text="使用搜索基线", command=lambda: self.set_model(None)
        )
        self.baseline_button.pack(side="left", fill="x", expand=True)
        ttk.Label(panel, textvariable=self.model_var, style="Small.TLabel", wraplength=320).pack(
            anchor="w"
        )
        ttk.Label(panel, textvariable=self.score_var, font=("Microsoft YaHei UI", 16, "bold")).pack(
            anchor="w", pady=(8, 3)
        )
        ttk.Label(panel, textvariable=self.turn_var, foreground="#66d8ae").pack(
            anchor="w", pady=(0, 8)
        )
        ttk.Separator(panel).pack(fill="x", pady=6)
        ttk.Label(panel, text="犯规后选择 / 重置黑球选择").pack(anchor="w")
        self.decision_box = ttk.Combobox(panel, textvariable=self.decision_var, state="disabled")
        self.decision_box.pack(fill="x", pady=(3, 6))
        self.decision_box.bind("<<ComboboxSelected>>", lambda _: self.controls_changed())
        ttk.Label(panel, text="目标球 / 彩球提名").pack(anchor="w")
        self.target_box = ttk.Combobox(panel, textvariable=self.target_var, state="readonly")
        self.target_box.pack(fill="x", pady=(3, 6))
        self.target_box.bind("<<ComboboxSelected>>", self.target_changed)
        self.scales = []
        for title, variable, lo, hi, resolution in (
            ("瞄准角度 φ（度）", self.angle_var, 0, 359.99, 0.01),
            ("球杆速度（m/s）", self.speed_var, 0.08, self.physics.max_cue_speed, 0.01),
            ("侧塞 a：负=右，正=左", self.side_var, -0.65, 0.65, 0.01),
            ("高低杆 b：负=低杆，正=高杆", self.top_var, -0.65, 0.65, 0.01),
        ):
            ttk.Label(panel, text=title, style="Small.TLabel").pack(anchor="w")
            scale = tk.Scale(
                panel,
                variable=variable,
                from_=lo,
                to=hi,
                resolution=resolution,
                orient="horizontal",
                bg="#1c303c",
                fg="#e7f0f3",
                troughcolor="#34515f",
                highlightthickness=0,
                length=300,
                sliderlength=18,
                bd=0,
                command=lambda _value: self.controls_changed(),
            )
            scale.pack(fill="x", pady=(0, 3))
            self.scales.append(scale)
        elevation_row = ttk.Frame(panel, style="Card.TFrame")
        elevation_row.pack(fill="x", pady=(2, 3))
        ttk.Label(elevation_row, text="抬杆角度（度）", style="Small.TLabel").pack(side="left")
        elevation_control = ttk.Spinbox(
            elevation_row,
            from_=0,
            to=self.physics.max_elevation_deg,
            increment=0.5,
            width=8,
            textvariable=self.elevation_var,
        )
        elevation_control.pack(side="right")
        self.elevation_var.trace_add("write", lambda *_: self.controls_changed())
        self.scales.append(elevation_control)
        buttons = ttk.Frame(panel, style="Card.TFrame")
        buttons.pack(fill="x", pady=(8, 5))
        self.preview_button = ttk.Button(buttons, text="规划 / 预演", command=self.request_preview)
        self.preview_button.pack(side="left", fill="x", expand=True, padx=(0, 5))
        self.hint_button = ttk.Button(
            buttons, text="AI 建议", command=lambda: self.request_preview(ai_hint=True)
        )
        self.hint_button.pack(side="left", fill="x", expand=True)
        self.fire_button = ttk.Button(
            panel, text="出 杆", style="Accent.TButton", command=self.fire
        )
        self.fire_button.pack(fill="x", pady=(3, 9))
        ttk.Checkbutton(panel, text="加入执行误差与球桌参数扰动", variable=self.noise_var).pack(
            anchor="w"
        )
        ttk.Checkbutton(
            panel,
            text="AI 自动出杆（先预览 1.8 秒）",
            variable=self.auto_var,
            command=self.auto_changed,
        ).pack(anchor="w", pady=3)
        self.edit_check = ttk.Checkbutton(
            panel, text="自由摆球：拖动任意球（练习模式）", variable=self.edit_var
        )
        self.edit_check.pack(anchor="w", pady=(0, 5))
        ttk.Label(panel, text="历史杆：保留每一杆的理想 / 实际路径", style="Small.TLabel").pack(
            anchor="w", pady=(8, 3)
        )
        self.history_box = ttk.Combobox(
            panel, state="readonly", textvariable=self.history_var, values=["当前球局"]
        )
        self.history_box.pack(fill="x")
        self.history_box.bind("<<ComboboxSelected>>", self.select_history)
        ttk.Label(panel, text="回放速度", style="Small.TLabel").pack(anchor="w", pady=(7, 0))
        ttk.Combobox(
            panel, state="readonly", textvariable=self.animation_speed, values=[1, 2, 3, 5, 10]
        ).pack(fill="x")
        ttk.Label(
            panel,
            text="点球桌调整瞄准；手中球时 Shift + 点击 D 区摆白球。\n修改参数后必须重新预演，才能出杆。",
            style="Small.TLabel",
            wraplength=320,
        ).pack(anchor="w", pady=10)
        ttk.Label(
            self.root,
            textvariable=self.status_var,
            background="#111e27",
            foreground="#abc3ce",
            wraplength=1200,
        ).pack(fill="x", padx=24, pady=(0, 12))

    def new_game(self):
        if self.future:
            self.future.cancel()
        self.future, self.pending, self.busy, self.animating = None, None, False, False
        mode = next(k for k, v in MODES.items() if v == self.mode_var.get())
        layout = next(k for k, v in LAYOUTS.items() if v == self.layout_var.get())
        physical_rng = np.random.default_rng(self.seed)
        self.actual_physics = perturb_physics(self.physics, self.uncertainty, physical_rng)
        self.actual_table = perturb_table(self.configured_table, self.uncertainty, physical_rng)
        self.table = self.actual_table
        self.session = GameSession(mode, layout, self.table, self.physics)
        self.ideal_paths, self.actual_paths, self.history_record = {}, {}, None
        self.display_state = self.session.state
        self.history_var.set("当前球局")
        self.history_box["values"] = ["当前球局"]
        self.edit_var.set(False)
        self.comparison_var.set("每一杆先显示理想路径，再执行击球。实际路径将叠加在同一张球桌上。")
        self.refresh_controls()
        self.status_var.set("点击球桌瞄准并点击“规划 / 预演”，或使用“AI 建议”。")
        self.draw()
        if not self.session.human_turn:
            self.request_preview()

    def refresh_controls(self):
        state = self.session.state
        if self.session.mode == "practice":
            self.score_var.set(f"练习得分  {sum(state.scores)}")
        else:
            right_name = "AI" if self.session.mode == "human_ai" else "AI 2"
            self.score_var.set(
                f"{'玩家' if self.session.mode == 'human_ai' else 'AI 1'}  {state.scores[0]}  :  {state.scores[1]}  {right_name}"
            )
        actor = (
            "玩家练习"
            if self.session.mode == "practice"
            else (
                "玩家"
                if self.session.human_turn
                else "AI"
                if self.session.mode == "human_ai"
                else f"AI {state.player + 1}"
            )
        )
        phase = {
            "red": "红球",
            "colour": "任选彩球",
            "clearance": COLOUR_NAMES[state.clearance_on],
            "respotted_black": "重置黑球",
            "finished": "本局结束",
        }[state.phase]
        self.turn_var.set(
            f"{actor} · 第 {state.stroke + 1} 杆 · 目标：{phase}"
            if state.phase != "finished"
            else "本局结束，请查看对照或重新开始"
        )
        valid_targets = list(self.session.targets)
        choices = list(state.pending_choices)
        self.decision_box["values"] = choices
        if self.decision_var.get() not in choices:
            self.decision_var.set(choices[0] if choices else "")
        self.target_box["values"] = valid_targets
        if self.target_var.get() not in valid_targets:
            self.target_var.set(valid_targets[0] if valid_targets else "")
        idle = (
            not self.busy
            and not self.animating
            and state.phase != "finished"
            and self.history_record is None
        )
        manual = idle and self.session.human_turn
        self.decision_box.configure(state="readonly" if manual and choices else "disabled")
        for scale in self.scales:
            scale.configure(state="normal" if manual else "disabled")
        self.target_box.configure(state="readonly" if manual else "disabled")
        self.preview_button.configure(state="normal" if idle else "disabled")
        self.hint_button.configure(state="normal" if manual else "disabled")
        self.fire_button.configure(state="normal" if idle and self.session.preview else "disabled")
        self.edit_check.configure(
            state="normal" if manual and self.session.mode == "practice" else "disabled"
        )
        self.load_model_button.configure(
            state="normal" if not self.busy and not self.animating else "disabled"
        )
        self.baseline_button.configure(
            state="normal" if not self.busy and not self.animating else "disabled"
        )

    def controls_changed(self):
        if self._syncing or not hasattr(self, "session") or self.busy or self.animating:
            return
        self.session.invalidate()
        self.ideal_paths, self.actual_paths = {}, {}
        self.display_state = self.session.state
        self.comparison_var.set("参数已改变。请重新预演，让理想路径与本杆参数一致。")
        self.refresh_controls()
        self.draw()

    def target_changed(self, _event=None):
        self.session.choose_practice_target(self.target_var.get())
        self.controls_changed()

    def request_preview(self, ai_hint=False):
        if self.busy or self.animating or self.session.state.phase == "finished":
            return
        self.history_record = None
        self.history_var.set("当前球局")
        manual = self.session.human_turn and not ai_hint
        self.session.choose_practice_target(self.target_var.get())
        shot = None
        if manual:
            try:
                elevation = self.elevation_var.get()
            except tk.TclError:
                self.status_var.set("请输入有效的抬杆角度。")
                return
            state = self.session.state
            a = Shot(
                self.angle_var.get(),
                self.speed_var.get(),
                self.side_var.get(),
                self.top_var.get(),
                elevation_deg=elevation,
                target_id=self.target_var.get(),
                cue_position=(state.cue.x, state.cue.y) if state.cue_in_hand else None,
                decision=self.decision_var.get() if state.pending_choices else None,
            )
            a = a.with_vector(a.vector(), self.physics)
            shot = asdict(a)
        self.busy = True
        self.session.invalidate()
        self.ideal_paths, self.actual_paths = {}, {}
        self.status_var.set(
            "正在计算理想轨迹与走位…" if manual else "AI 正在搜索进攻、防守、走位与误差风险…"
        )
        self.pending = ("preview", self.session, self.session.revision)
        self.future = self.executor.submit(
            preview_job,
            self.session.state.to_dict(),
            asdict(self.table),
            asdict(self.physics),
            asdict(self.uncertainty),
            self.seed + self.session.state.stroke,
            shot,
            self.checkpoint,
            self.device,
        )
        self.refresh_controls()
        self.draw()

    def poll_worker(self):
        if self.future and self.future.done():
            future, pending = self.future, self.pending
            self.future, self.pending, self.busy = None, None, False
            kind, session, revision = pending
            if session is self.session and revision == session.revision:
                try:
                    result = future.result()
                    if kind == "preview":
                        self.preview_ready(revision, result)
                    else:
                        self.start_animation(result)
                except Exception as error:
                    self.status_var.set(f"本杆计算失败，未生成实际路径：{error}")
                    self.refresh_controls()
        self.root.after(60, self.poll_worker)

    def preview_ready(self, revision, plan):
        if not self.session.accept_preview(revision, plan):
            return
        self._syncing = True
        shot = plan["shot"]
        self.angle_var.set(shot["phi_deg"] % 360)
        self.speed_var.set(shot["cue_speed_mps"])
        self.side_var.set(shot["side"])
        self.top_var.set(shot["top"])
        self.elevation_var.set(shot.get("elevation_deg", 0))
        self.target_var.set(shot["target_id"])
        self.root.update_idletasks()
        self._syncing = False
        self.ideal_paths = plan["nominal"]["trajectories"]
        self.display_state = State.from_dict(plan["input_state"])
        n = plan["nominal"]
        dest = n["cue_destination_m"]
        destination = f"({dest[0]:.3f}, {dest[1]:.3f}) m" if dest else "母球落袋"
        self.comparison_var.set(
            f"理想预演：预计得分 {n['points']}，犯规罚分 {n['foul_points']}；母球终点 {destination}；"
            f"抬杆 {shot.get('elevation_deg', 0):.1f}°。"
        )
        self.status_var.set("蓝色虚线为本杆理想路径，已经显示。可以出杆；修改参数须重新预演。")
        self.refresh_controls()
        self.draw()
        self.schedule_auto_fire()

    def schedule_auto_fire(self):
        if self.auto_var.get() and not self.session.human_turn and self.session.preview:
            session, revision = self.session, self.session.revision
            self.root.after(
                1800,
                lambda: (
                    self.fire()
                    if session is self.session
                    and revision == session.revision
                    and self.auto_var.get()
                    and not self.busy
                    and not self.animating
                    else None
                ),
            )

    def auto_changed(self):
        if self.auto_var.get():
            if self.session.preview:
                self.schedule_auto_fire()
            elif not self.session.human_turn and not self.busy and not self.animating:
                self.request_preview()

    def fire(self):
        if self.busy or self.animating or self.history_record is not None:
            return
        try:
            shot = self.session.action_to_execute()
        except ValueError as error:
            self.status_var.set(str(error))
            return
        self.busy = True
        self.pending = ("actual", self.session, self.session.revision)
        self.future = self.executor.submit(
            execute_job,
            self.session.state.to_dict(),
            asdict(shot),
            asdict(self.table),
            asdict(self.physics),
            asdict(self.uncertainty),
            self.seed + 1009 * (self.session.state.stroke + 1),
            self.noise_var.get(),
            {"physics": asdict(self.actual_physics), "table": asdict(self.actual_table)},
        )
        self.status_var.set("正在执行本杆并计算实际轨迹；理想路径保留作为参照…")
        self.refresh_controls()

    def start_animation(self, actual):
        self.animating = True
        self.actual_paths = actual["outcome"]["trajectories"]
        self.animation_actual = actual
        self.animation_base = self.display_state
        self.animation_started = time.perf_counter()
        self.animation_revision = self.session.revision
        self.animation_token = object()
        self.status_var.set("橙色实线正在显示实际轨迹，蓝色虚线保留为理想路径。")
        self.refresh_controls()
        self.animate(self.animation_token)

    def animate(self, token):
        if (
            not self.animating
            or self.animation_revision != self.session.revision
            or token is not self.animation_token
        ):
            return
        elapsed = (time.perf_counter() - self.animation_started) * self.animation_speed.get()
        duration = self.animation_actual["outcome"]["duration"]
        self.draw(animation_time=min(elapsed, duration))
        if elapsed < duration:
            self.root.after(20, lambda: self.animate(token))
            return
        actual = self.animation_actual
        ideal = self.session.preview
        self.session.finish_stroke(actual)
        self.animating = False
        self.display_state = self.session.state
        self.history_box["values"] = ["当前球局"] + [
            f"第 {r['number']} 杆对照" for r in self.session.history
        ]
        self.describe_comparison(ideal, actual)
        self.refresh_controls()
        self.draw()
        if (
            self.session.state.phase != "finished"
            and not self.session.human_turn
            and self.auto_var.get()
        ):
            self.root.after(
                1000,
                lambda: (
                    self.request_preview()
                    if self.history_record is None and self.auto_var.get()
                    else None
                ),
            )
        else:
            self.status_var.set("本杆理想 / 实际路径已保留。可查看历史杆，或调整参数规划下一杆。")

    def describe_comparison(self, ideal, actual):
        expected = ideal["nominal"]["cue_destination_m"]
        observed = actual["outcome"]["final_positions"].get("cue")
        deviation = (
            f"母球终点偏差 {1000 * np.linalg.norm(np.asarray(expected) - observed):.1f} mm"
            if expected and observed
            else "母球落袋结果请查看球桌与得分"
        )
        self.comparison_var.set(
            f"理想得分 {ideal['nominal']['points']} / 实际得分 {actual['points']}；实际罚分 {actual['foul_points']}。{deviation}。"
        )

    def select_history(self, _event=None):
        if self.busy or self.animating:
            self.history_var.set("当前球局")
            return
        index = self.history_box.current()
        if index <= 0:
            self.history_record = None
            self.display_state = self.session.state
            if self.session.preview:
                self.ideal_paths = self.session.preview["nominal"]["trajectories"]
                self.actual_paths = {}
            self.refresh_controls()
            self.draw()
            return
        self.history_record = self.session.history[index - 1]
        record = self.history_record
        self.display_state = State.from_dict(record["actual"]["next_state"])
        self.ideal_paths = record["ideal"]["nominal"]["trajectories"]
        self.actual_paths = record["actual"]["outcome"]["trajectories"]
        self.describe_comparison(record["ideal"], record["actual"])
        self.status_var.set("正在回看历史杆；选择“当前球局”继续。")
        self.refresh_controls()
        self.draw()

    def transform(self):
        width, height = max(self.canvas.winfo_width(), 200), max(self.canvas.winfo_height(), 300)
        scale = min((width - 90) / self.table.width, (height - 72) / self.table.length)
        return (
            scale,
            (width - self.table.width * scale) / 2,
            (height + self.table.length * scale) / 2,
        )

    def pixel_xy(self, x, y):
        scale, x0, y0 = self.transform()
        return x0 + x * scale, y0 - y * scale

    def world_xy(self, event):
        scale, x0, y0 = self.transform()
        return ((event.x - x0) / scale, (y0 - event.y) / scale)

    def draw(self, animation_time=None):
        if not hasattr(self, "session") or self.display_state is None:
            return
        canvas, t = self.canvas, self.table
        canvas.delete("all")
        scale, x0, y0 = self.transform()
        right, top = self.pixel_xy(t.width, t.length)
        canvas.create_rectangle(
            x0 - 22, top - 22, right + 22, y0 + 22, fill="#65503d", outline="#89705a", width=2
        )
        canvas.create_rectangle(x0, top, right, y0, fill="#14694f", outline="#55a389", width=2)
        bx, by = self.pixel_xy(0, t.baulk_y)
        canvas.create_line(bx, by, right, by, fill="#7fb99d")
        cx, cy = self.pixel_xy(t.width / 2, t.baulk_y)
        radius = t.d_radius * scale
        canvas.create_arc(
            cx - radius,
            cy - radius,
            cx + radius,
            cy + radius,
            start=180,
            extent=180,
            style="arc",
            outline="#7fb99d",
        )
        for name, xy in t.spots.items():
            x, y = self.pixel_xy(*xy)
            canvas.create_oval(x - 1.5, y - 1.5, x + 1.5, y + 1.5, fill="#a2c7ae", outline="")
        from .table_geometry import render_geometry

        geometry = render_geometry(t)
        for pocket in geometry["pockets"]:
            name, xy = pocket["id"], pocket["center"]
            x, y = self.pixel_xy(*xy)
            pr = pocket["radius"] * scale
            canvas.create_oval(x - pr, y - pr, x + pr, y + pr, fill="#091610", outline="")
            canvas.create_text(
                x + (-25 if name.startswith("l") else 25),
                y,
                text=name,
                fill="#93b3bf",
                font=("Consolas", 9),
            )
        for jaw in geometry["circular"]:
            x, y = self.pixel_xy(*jaw["center"])
            pr = jaw["radius"] * scale
            canvas.create_oval(
                x - pr, y - pr, x + pr, y + pr, fill="#24644e", outline="#a8c8ad", width=1
            )
        for segment in geometry["linear"]:
            canvas.create_line(
                *self.pixel_xy(*segment["p1"]),
                *self.pixel_xy(*segment["p2"]),
                fill="#a8c8ad",
                width=2,
            )
        for paths, colour, dashed in (
            (self.ideal_paths, "#72dcff", True),
            (self.actual_paths, "#ffbc67", False),
        ):
            for ball, path in paths.items():
                if (
                    len(path) < 2
                    or max(np.hypot(p[1] - path[0][1], p[2] - path[0][2]) for p in path) < 0.0001
                ):
                    continue
                if animation_time is not None and not dashed:
                    visible = [p for p in path if p[0] <= animation_time]
                    position = trajectory_position(path, animation_time)
                    if position:
                        visible.append([animation_time, *position])
                else:
                    visible = path
                if len(visible) > 1:
                    coordinates = [v for p in visible for v in self.pixel_xy(p[1], p[2])]
                    options = {"fill": colour, "width": 3 if ball == "cue" else 1.7}
                    if dashed:
                        options["dash"] = (7, 5)
                    canvas.create_line(*coordinates, **options)
        state = self.animation_base if animation_time is not None else self.display_state
        for b in state.balls:
            xy = (b.x, b.y)
            if animation_time is not None and b.id in self.actual_paths:
                path = self.actual_paths[b.id]
                if path:
                    if b.id in self.animation_actual["outcome"][
                        "potted"
                    ] and animation_time >= next(
                        (
                            e["time"]
                            for e in self.animation_actual["outcome"].get("events", ())
                            if e["type"] == "ball_pocket" and e["ids"][0] == b.id
                        ),
                        path[-1][0],
                    ):
                        continue
                    xy = trajectory_position(path, animation_time)
            x, y = self.pixel_xy(*xy)
            r = self.physics.radius * scale
            canvas.create_oval(
                x - r,
                y - r,
                x + r,
                y + r,
                fill=BALL_COLOURS[b.colour],
                outline="#ecf8f0" if b.id == self.target_var.get() else "#0a3024",
                width=2,
            )
            canvas.create_oval(
                x - r * 0.35,
                y - r * 0.45,
                x,
                y - r * 0.1,
                fill="#ffffff" if b.colour == "white" else "#d9e5d5",
                outline="",
            )
        if self.session.state.cue_in_hand and self.history_record is None:
            canvas.create_text(
                x0,
                y0 + 42,
                text="手中球：Shift + 点击 D 区摆白球",
                anchor="w",
                fill="#a5dcbe",
                font=("Microsoft YaHei UI", 10),
            )

    def mouse_down(self, event):
        if self.busy or self.animating or not self.session.human_turn or self.history_record:
            return
        xy = self.world_xy(event)
        if self.session.mode == "practice" and self.edit_var.get():
            ball = min(
                self.session.state.balls, key=lambda b: np.linalg.norm(b.xy - np.asarray(xy))
            )
            self.drag_ball = ball.id if np.linalg.norm(ball.xy - np.asarray(xy)) < 0.10 else None
            return
        if event.state & 0x1 and self.session.state.cue_in_hand:
            try:
                self.session.move_ball("cue", xy)
                self.controls_changed()
            except ValueError as error:
                self.status_var.set(str(error))
            return
        cue = self.session.state.cue
        phi = math.degrees(math.atan2(xy[1] - cue.y, xy[0] - cue.x)) % 360
        self.angle_var.set(phi)
        self.controls_changed()

    def mouse_up(self, event):
        if self.drag_ball:
            try:
                self.session.move_ball(self.drag_ball, self.world_xy(event))
                self.controls_changed()
                self.status_var.set("球位已更新。请重新预演。")
            except ValueError as error:
                self.status_var.set(f"不能这样摆球：{error}")
            self.drag_ball = None

    def save_game(self):
        path = filedialog.asksaveasfilename(
            parent=self.root,
            title="保存本局与逐杆路径对照",
            initialdir=str(Path.cwd()),
            initialfile="snooker_game.json",
            defaultextension=".json",
            filetypes=[("JSON", "*.json")],
        )
        if path:
            data = self.session.to_dict()
            data.update(
                planner_checkpoint=self.checkpoint,
                seed=self.seed,
                actual_physics=asdict(self.actual_physics),
                actual_table=asdict(self.actual_table),
                uncertainty=asdict(self.uncertainty),
            )
            write_json(path, data)
            self.status_var.set(f"已保存：{path}")

    def load_model(self):
        path = filedialog.askopenfilename(
            parent=self.root,
            title="选择远程训练完成的模型",
            initialdir=str(Path.cwd()),
            filetypes=[("PyTorch checkpoint", "*.pt *.pth")],
        )
        if path:
            self.set_model(path)

    def set_model(self, checkpoint):
        if self.busy or self.animating:
            return
        self.checkpoint = checkpoint
        self.model_var.set(
            f"AI 策略：{Path(checkpoint).name}" if checkpoint else "AI 策略：物理搜索基线"
        )
        self.controls_changed()
        self.status_var.set("AI 策略已切换，下一次规划时载入。")
        if not self.session.human_turn and self.auto_var.get():
            self.request_preview()

    def close(self):
        self.animating = False
        if self.future:
            self.future.cancel()
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(
        description="桌面斯诺克游戏：三种模式，每杆理想 / 实际轨迹对照"
    )
    parser.add_argument("--mode", choices=list(MODES), default="human_ai")
    parser.add_argument("--layout", choices=list(LAYOUTS), default="breakoff")
    parser.add_argument("--config")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint")
    parser.add_argument("--shot-proposal-checkpoint", help="Separate learned shot proposal model (.pt)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--legacy", action="store_true", help="使用旧版 Tk 界面")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if args.legacy and args.shot_proposal_checkpoint:
        parser.error("--shot-proposal-checkpoint requires the browser game")
    if not args.legacy:
        from .game_server import serve

        serve(args)
        return
    if tk is None:
        parser.error("旧界面需要 tkinter；删除 --legacy 即可使用浏览器界面")
    root = tk.Tk()
    SnookerGame(root, args.config, args.mode, args.layout, args.seed, args.checkpoint, args.device)
    root.mainloop()


if __name__ == "__main__":
    mp.freeze_support()
    main()
