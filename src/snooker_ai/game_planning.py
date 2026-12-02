"""Interactive search settings and a persistent, independently cancellable worker."""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import queue
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from uuid import uuid4


@dataclass(frozen=True)
class PlanningSettings:
    profile: str = "standard"
    first_seconds: float = 3.0
    total_seconds: float = 15.0
    phased: bool = True

    def __post_init__(self):
        if self.profile not in ("fast", "standard", "deep"):
            raise ValueError("请选择快速、标准或深度搜索档位")
        if not isinstance(self.phased, bool):
            raise ValueError("分阶段搜索必须为布尔值")
        for value in (self.first_seconds, self.total_seconds):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError("思考时间必须是有限数值")
        if not 1 <= self.first_seconds <= 10:
            raise ValueError("首个方案目标时间应为 1–10 秒")
        if not self.first_seconds <= self.total_seconds <= 120:
            raise ValueError("总思考时限不得小于首方案时间，且不得超过 120 秒")

    def search_config(self, base):
        values = {
            "fast": dict(max_candidates=12, cem_iterations=0, population=8, elites=4,
                         robust_top_k=3, robust_samples=3, response_depth=0,
                         response_candidates=2, continuation_top_k=1, continuation_candidates=2),
            "standard": dict(max_candidates=24, cem_iterations=1, population=12, elites=4,
                             robust_top_k=3, robust_samples=4, response_depth=1,
                             response_candidates=4, continuation_top_k=1, continuation_candidates=2),
            "deep": dict(max_candidates=48, cem_iterations=2, population=24, elites=6,
                         robust_top_k=5, robust_samples=8, response_depth=1,
                         response_candidates=6, continuation_top_k=2, continuation_candidates=3),
        }[self.profile]
        return replace(base, **values)

    def to_dict(self):
        return asdict(self)


def load_settings(path):
    try:
        return PlanningSettings(**json.loads(Path(path).read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError):
        return PlanningSettings()


def save_settings(path, settings):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    try:
        temporary.write_text(json.dumps(settings.to_dict(), ensure_ascii=False), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def warm_physics_job():
    from .model import Ball, Shot, State
    from .physics import PooltoolSimulator

    state = State((Ball("cue", "white", 0.889, 1.8), Ball("red1", "red", 0.889, 2.3)))
    PooltoolSimulator().simulate(state, Shot(90, 1.8, elevation_deg=2, target_id="red1"))
    return os.getpid()


def _worker_main(commands, events, cancelled, spool):
    from .game_jobs import ignore_worker_interrupt

    ignore_worker_interrupt()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    try:
        warm_physics_job()
        events.put({"kind": "ready"})
    except Exception as error:
        events.put({"kind": "warmup_error", "error": f"{type(error).__name__}: {error}"})
    while True:
        command = commands.get()
        if command is None:
            return
        identity = command["id"]
        try:
            if command["kind"] == "load":
                from .game_jobs import load_model_job

                model = load_model_job(command["checkpoint"], command["device"])
                import torch

                torch.set_num_threads(1)
                events.put({"id": identity, "kind": "loaded", "model": model})
            else:
                from .progressive_planner import progressive_plan
                from .planning_budget import PlanningStopped

                def publish(message):
                    # Keep queue messages small and atomic. Terminating a worker
                    # while it sends a large trajectory must not block HTTP reads.
                    path = None
                    if "plan" in message:
                        path = Path(spool) / (uuid4().hex + ".json")
                        temporary = path.with_suffix(".tmp")
                        temporary.write_text(json.dumps(message["plan"], allow_nan=False), encoding="utf-8")
                        os.replace(temporary, path)
                        message = {k: v for k, v in message.items() if k != "plan"}
                        message["plan_file"] = str(path)
                    while not cancelled.is_set():
                        try:
                            events.put(dict(message, id=identity), timeout=0.05)
                            return
                        except queue.Full:
                            continue
                    if path is not None:
                        path.unlink(missing_ok=True)
                    raise PlanningStopped("cancelled")

                result = progressive_plan(command["payload"], publish, cancelled)
                events.put(dict(result, id=identity, kind="done"))
        except Exception as error:
            events.put({"id": identity, "kind": "error", "error": f"{type(error).__name__}: {error}"})


class PlanningWorker:
    """Own only our child process; discard its queues whenever it is terminated."""

    def __init__(self, *, worker_target=_worker_main, spool_root=None):
        self.context = mp.get_context("spawn")
        self.worker_target = worker_target
        self.process = self.commands = self.events = self.cancelled = None
        self.spool = None
        self.spool_root = Path(spool_root or Path.cwd()/"work"/"planning_cache").resolve()
        self.timer = None
        self.active = None
        self.messages = []
        self.lock = threading.RLock()
        self.closed = False
        self.ready = False
        self.last_model = None

    def ensure_started(self):
        with self.lock:
            if self.closed:
                raise RuntimeError("规划服务已关闭")
            if self.process is not None and self.process.is_alive():
                return
            self._dispose()
            self.commands, self.events = self.context.Queue(), self.context.Queue(maxsize=16)
            self.cancelled = self.context.Event()
            self.spool_root.mkdir(parents=True, exist_ok=True)
            self.spool = tempfile.TemporaryDirectory(prefix="worker-", dir=self.spool_root,
                                                     ignore_cleanup_errors=True)
            if not Path(self.spool.name).resolve().is_relative_to(self.spool_root):
                raise RuntimeError("Unexpected planning temporary directory")
            self.process = self.context.Process(
                target=self.worker_target,
                args=(self.commands, self.events, self.cancelled, self.spool.name), daemon=True
            )
            self.process.start()
            self.ready = False

    def _dispose(self):
        if self.process is not None:
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(0.15)
                if self.process.is_alive():
                    self.process.kill()
                    self.process.join()
            else:
                self.process.join(0)
            self.process.close()
        for channel in (self.commands, self.events):
            if channel is not None:
                channel.cancel_join_thread()
                channel.close()
        self.process = self.commands = self.events = self.cancelled = None
        if self.spool is not None:
            self.spool.cleanup()
            self.spool = None

    def _drain(self):
        if self.events is None:
            return
        for _ in range(64):
            try:
                message = self.events.get_nowait()
            except queue.Empty:
                break
            except (EOFError, OSError):
                if self.active:
                    self.messages.append({"id": self.active, "kind": "error", "error": "规划进程通信中断"})
                    self.active = None
                break
            if "plan_file" in message:
                path = Path(message.pop("plan_file")).resolve()
                if not path.is_relative_to(Path(self.spool.name).resolve()):
                    raise ValueError("Unexpected planning result path")
                message["plan"] = json.loads(path.read_text(encoding="utf-8"))
                path.unlink()
            if message["kind"] == "ready":
                self.ready = True
            else:
                self.messages.append(message)
            if message.get("id") == self.active and message["kind"] in ("done", "error"):
                self.active = None
                if self.timer:
                    self.timer.cancel()
                    self.timer = None

    def poll(self):
        with self.lock:
            self._drain()
            if self.active and self.process is not None and not self.process.is_alive():
                self.messages.append({"id": self.active, "kind": "error", "error": "规划进程意外退出"})
                self.active = None
            messages, self.messages = self.messages, []
            return messages

    def start(self, payload):
        self.cancel()
        with self.lock:
            self.ensure_started()
            self.cancelled.clear()
            identity = uuid4().hex
            self.active = identity
            self.commands.put({"id": identity, "kind": "plan", "payload": payload})
            if payload["deadline"] is not None:
                delay = max(0.001, payload["deadline"] - time.monotonic())
                self.timer = threading.Timer(delay, self._expire, args=(identity,))
                self.timer.daemon = True
                self.timer.start()
            return identity

    def _expire(self, identity):
        with self.lock:
            self._drain()
            if self.active != identity:
                return
            self.active = None
            self._dispose()
            self.messages.append({"id": identity, "kind": "done", "reason": "deadline", "hard_stop": True})
            # Prepare the next click immediately; do not charge a fresh process
            # import/JIT to the next stroke's first-option target.
            if not self.closed:
                self.ensure_started()
                if self.last_model:
                    self.preload_model(*self.last_model)

    def cancel(self):
        with self.lock:
            self._drain()
            if self.timer:
                self.timer.cancel()
                self.timer = None
            if not self.active:
                return
            identity = self.active
            self.cancelled.set()
        until = time.monotonic() + 0.08
        while time.monotonic() < until:
            with self.lock:
                self._drain()
                if self.active != identity:
                    return
            time.sleep(0.005)
        with self.lock:
            if self.active == identity:
                self.active = None
                self._dispose()

    def load_model(self, checkpoint, device="cpu", timeout=30):
        self.cancel()
        with self.lock:
            self.ensure_started()
            identity = uuid4().hex
            self.commands.put({"id": identity, "kind": "load", "checkpoint": checkpoint, "device": device})
        until = time.monotonic() + timeout
        while time.monotonic() < until:
            for message in self.poll():
                if message.get("id") != identity:
                    continue
                if message["kind"] == "loaded":
                    self.last_model = (checkpoint, device)
                    return message["model"]
                if message["kind"] == "error":
                    raise ValueError(message["error"])
            time.sleep(0.01)
        with self.lock:
            self._dispose()
        raise ValueError("推理进程载入模型超时，原模型设置保持不变")

    def preload_model(self, checkpoint, device="cpu"):
        with self.lock:
            self.ensure_started()
            self.last_model = (checkpoint, device)
            self.commands.put({"id": uuid4().hex, "kind": "load", "checkpoint": checkpoint, "device": device})

    def close(self):
        with self.lock:
            self.closed = True
            self.active = None
            if self.timer:
                self.timer.cancel()
                self.timer = None
            if self.process is not None and self.process.is_alive():
                self.cancelled.set()
                self.commands.put(None)
                self.process.join(0.2)
            self._dispose()
