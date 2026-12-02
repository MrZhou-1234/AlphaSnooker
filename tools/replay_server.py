"""Replay evaluation frames with the game's own Three.js table.

Run with the same Python as the V5 game, for example:
    python tools/replay_server.py tools/frame_0002.json
"""
from __future__ import annotations

import argparse
import json
import math
import mimetypes
import os
import sys
import threading
import webbrowser
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit


class Replay:
    def __init__(self, frame, project):
        self.project = Path(project).resolve()
        sys.path.insert(0, str(self.project / "src"))
        self.lock = threading.RLock()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="replay")
        self.jobs = OrderedDict()
        self.revision = 0
        self.load(frame, "")

    def load(self, frame, filename):
        if not isinstance(frame, dict) or not isinstance(frame.get("strokes"), list):
            raise ValueError("请选择带 strokes 列表的评测 frame JSON。")
        if not frame["strokes"]:
            raise ValueError("这份记录没有击球数据。")
        if not all(isinstance(row, dict) for row in frame["strokes"]):
            raise ValueError("strokes 中存在无效记录。")
        if any("before" in row and "actual" in row for row in frame["strokes"]):
            frame = {**frame, "strokes": [normalize_game_stroke(row) for row in frame["strokes"]]}
        if not frame.get("initial_state") and not any(s.get("state_before") for s in frame["strokes"]):
            raise ValueError("记录缺少球位。评测时需开启 --record-states。")
        with self.lock:
            self.frame = frame
            self.filename = Path(filename).name
            self.revision += 1
            for job in self.jobs.values():
                job.cancel()
            self.jobs.clear()

    def metadata(self):
        from snooker_ai.game_table_mesh import pocket_surfaces
        from snooker_ai.match_metrics import METRIC_VERSION
        from snooker_ai.model import TableConfig, physics_from_dict
        from snooker_ai.table_geometry import render_geometry

        with self.lock:
            frame, revision, filename = self.frame, self.revision, self.filename
        table = TableConfig(**frame.get("table", {}))
        physics = physics_from_dict(frame.get("physics", {}))
        geometry = render_geometry(table)
        geometry["surfaces"] = pocket_surfaces(table, geometry)
        # The identical geometry and local assets are used by the game.
        return dict(revision=revision, filename=filename, table=asdict(table),
                    physics=asdict(physics), geometry=geometry,
                    result=frame.get("result", {}), game_metrics=frame.get("game_metrics"),
                    shot_metric_version=METRIC_VERSION,
                    strokes=len(frame["strokes"]))

    def poll(self, index, revision):
        with self.lock:
            if revision != self.revision:
                raise ValueError("回放文件已切换，请重新加载。")
            if not 0 <= index < len(self.frame["strokes"]):
                raise ValueError("杆号超出记录范围。")
            job = self.jobs.get(index)
            if job is None:
                job = self.executor.submit(reconstruct, self.frame, index)
                self.jobs[index] = job
                for old in list(self.jobs):
                    if len(self.jobs) <= 8:
                        break
                    if old != index and self.jobs[old].done():
                        self.jobs.pop(old)
            self.jobs.move_to_end(index)
        if not job.done():
            return 202, dict(status="building", index=index)
        return 200, job.result()


def physical_paths(outcome):
    return outcome and (outcome.get("trajectories") or outcome.get("trajectories_3d"))


def normalize_game_stroke(row):
    if "before" not in row or "actual" not in row:
        return row
    actual = row["actual"]
    ideal = row.get("ideal", {})
    return {
        **row, "state_before": row["before"], "state_after": actual.get("next_state"),
        "player": row["before"].get("player"), "shot": actual.get("executed_shot"),
        "nominal": {**ideal.get("nominal", {}), "shot": ideal.get("shot")},
        "points": actual.get("points"), "foul_points": actual.get("foul_points"),
        "foul_reasons": actual.get("foul_reasons", []),
        "actual_physics": actual.get("physics"), "shot_metrics": actual.get("shot_metrics"),
    }


def recorded_stroke_metrics(frame, row, state, after, intended, executed, table, physics):
    from snooker_ai.match_metrics import METRIC_VERSION, stroke_metrics
    from snooker_ai.model import State, UncertaintyConfig

    actual = row.get("actual", {})
    detail = row.get("shot_metrics") or actual.get("shot_metrics") or {}
    if detail.get("version") == METRIC_VERSION and "labels" in detail:
        return detail
    if row.get("points") is None or row.get("foul_points") is None:
        return None
    # Stored adjudication and post-shot layout are authoritative for historical labels.
    successor = State.from_dict(after) if after else None
    transition = SimpleNamespace(state=successor, points=row["points"], foul_points=row["foul_points"])
    outcome = SimpleNamespace(potted=bool(row["points"]))
    uncertainty = UncertaintyConfig(**(actual.get("uncertainty") or frame.get("uncertainty", {})))
    return stroke_metrics(state, intended, executed, outcome, transition, table, physics, uncertainty)


def reconstruct(frame, index):
    """Replay executed controls without drawing fresh noise or invoking a policy."""
    from snooker_ai.model import Shot, State, TableConfig, physics_from_dict
    from snooker_ai.physics import PooltoolSimulator, apply_placement
    from snooker_ai.rules import adjudicate

    row = frame["strokes"][index]
    before = row.get("state_before") or (frame.get("initial_state") if index == 0
                                         else frame["strokes"][index - 1].get("state_after"))
    if not before:
        raise ValueError("该杆缺少出杆前球位，无法恢复运动。")
    after = row.get("state_after") or (frame["strokes"][index + 1].get("state_before")
                                      if index + 1 < len(frame["strokes"]) else None)
    actual = row.get("actual", {})
    shot_data = actual.get("executed_shot") or row.get("executed_shot") or row.get("shot")
    if not shot_data:
        raise ValueError("该杆缺少实际出杆参数，只能查看球位。")
    shot = Shot(**shot_data)
    state = State.from_dict(before)
    nominal = row.get("nominal") or {}
    nominal_shot = nominal.get("shot") or shot_data
    result = dict(index=index, before=before, after=after or before, shot=shot_data,
                  nominal_shot=nominal_shot, player=row.get("player", state.player),
                  policy=row.get("policy", ""), points=row.get("points", 0),
                  foul_points=row.get("foul_points", 0), foul_reasons=row.get("foul_reasons", []),
                  ideal=None, comparison=None)
    if shot.decision:
        return dict(result, status="decision", source="recorded_states", actual=None,
                    note="裁判决定或复位，直接展示记录中的球位变化。")

    table = TableConfig(**(actual.get("table") or frame.get("table", {})))
    physics_data = row.get("actual_physics") or frame.get("actual_physics") or frame.get("physics", {})
    physics = physics_from_dict(physics_data)
    result["shot_metrics"] = recorded_stroke_metrics(
        frame, row, state, after, Shot(**nominal_shot), shot, table, physics
    )
    placed = apply_placement(state, shot, table, physics)
    result["before"] = placed.to_dict()
    stored = actual.get("outcome") or row.get("outcome")
    if physical_paths(stored):
        result.update(actual=stored, source="recorded_trajectory", note="使用文件保存的逐时刻运动轨迹。")
    else:
        simulator = PooltoolSimulator(table, physics)
        outcome = simulator.simulate(state, shot, trajectories=True, execution=True, trajectory_dt=0.02)
        result.update(actual=asdict(outcome), source="physics_reconstruction",
                      note="使用记录的实际杆法重新进行物理仿真。")
        if after:
            transition = adjudicate(state, shot, outcome, table, physics,
                                    intended_shot=Shot(**nominal_shot))
            predicted = {b.id: (b.x, b.y) for b in transition.state.balls}
            recorded = {b["id"]: (b["x"], b["y"]) for b in after["balls"]}
            common = predicted.keys() & recorded.keys()
            max_error = max((math.dist(predicted[i], recorded[i]) for i in common), default=0.0)
            mismatch = sorted(predicted.keys() ^ recorded.keys())
            matching = not mismatch and max_error <= 0.0005 and transition.points == row.get("points", 0) \
                and transition.foul_points == row.get("foul_points", 0)
            result["comparison"] = dict(matches=matching, max_position_error_mm=max_error * 1000,
                                        ball_set_difference=mismatch,
                                        points=transition.points, foul_points=transition.foul_points)
            if not matching:
                result["note"] += " 重建与原记录存在差异，结算后会展示原记录球位。"
        fixed = frame.get("uncertainty", {}).get("fixed_world") \
            or row.get("execution_constraints", {}).get("fixed_world")
        if not frame.get("physics") or (not fixed and not row.get("actual_physics") and not frame.get("actual_physics")):
            result["note"] += " 原记录未完整保存实际物理环境，轨迹仅作近似重建。"
    try:
        if physical_paths(nominal):
            result["ideal"] = nominal
        elif nominal.get("shot"):
            ideal_physics = physics_from_dict(frame.get("physics", {}))
            ideal = PooltoolSimulator(table, ideal_physics).simulate(
                state, Shot(**nominal_shot), trajectories=True, trajectory_dt=0.02)
            result["ideal"] = asdict(ideal)
    except (ValueError, RuntimeError) as exc:
        result["ideal_warning"] = str(exc)
    return dict(result, status="ready")


def make_handler(replay, ui):
    class Handler(BaseHTTPRequestHandler):
        def send(self, status, body, content_type="application/json; charset=utf-8"):
            if not isinstance(body, bytes):
                body = json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def do_GET(self):
            url = urlsplit(self.path)
            try:
                if url.path in ("/", "/index.html", "/replay_frame.html"):
                    return self.send(200, (ui / "replay_frame.html").read_bytes(), "text/html; charset=utf-8")
                if url.path == "/health":
                    return self.send(200, b"ok", "text/plain")
                if url.path == "/api/meta":
                    return self.send(200, replay.metadata())
                if url.path == "/api/stroke":
                    query = parse_qs(url.query)
                    status, body = replay.poll(int(query["index"][0]), int(query["revision"][0]))
                    return self.send(status, body)
                if url.path == "/frame.json":
                    with replay.lock:
                        return self.send(200, replay.frame)
                if url.path in ("/replay.js", "/replay.css"):
                    path = ui / url.path[1:]
                elif url.path.startswith("/assets/"):
                    base = (replay.project / "src/snooker_ai/web").resolve()
                    path = (base / url.path.removeprefix("/assets/")).resolve()
                    if not path.is_relative_to(base):
                        return self.send(404, dict(error="文件不存在。"))
                else:
                    return self.send(404, dict(error="文件不存在。"))
                mime = "text/javascript" if path.suffix == ".js" else mimetypes.guess_type(path.name)[0]
                return self.send(200, path.read_bytes(), mime or "application/octet-stream")
            except (ValueError, KeyError, IndexError) as exc:
                self.send(400, dict(error=str(exc)))
            except Exception as exc:
                message = f"{type(exc).__name__}: {exc}"
                if isinstance(exc, ModuleNotFoundError):
                    message += "；请使用项目的回放启动器或已安装物理依赖的 Python。"
                self.send(500, dict(error=message))

        def do_POST(self):
            if self.path != "/api/frame":
                return self.send(404, dict(error="接口不存在。"))
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 64 * 1024 * 1024:
                    raise ValueError("文件大小需在 64 MB 以内。")
                data = json.loads(self.rfile.read(length).decode("utf-8-sig"))
                replay.load(data["frame"], data.get("filename", ""))
                self.send(200, dict(revision=replay.revision))
            except (ValueError, KeyError) as exc:
                self.send(400, dict(error=str(exc)))

        def log_message(self, fmt, *args):
            pass
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frame", nargs="?", help="评测生成的 frame_*.json")
    parser.add_argument("--port", type=int, default=8768)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args()
    frame_path = Path(args.frame).resolve() if args.frame else None
    if frame_path is None:
        options = sorted(Path(__file__).parent.glob("frame_*.json"))
        frame_path = options[0] if options else None
    if frame_path is None or not frame_path.is_file():
        raise SystemExit("请指定 frame JSON，或把 frame_*.json 放在 tools 文件夹。")
    if not (3, 10) <= sys.version_info[:2] < (3, 14):
        raise SystemExit(f"回放需要 Python 3.10–3.13。当前为 {sys.version.split()[0]}。请使用项目的回放启动器。")
    print("正在加载回放球桌和物理环境…", flush=True)
    replay = None
    try:
        try:
            frame = json.loads(frame_path.read_text(encoding="utf-8-sig"))
            project = args.project_root.resolve()
            os.chdir(project)
            replay = Replay(frame, project)
            replay.filename = frame_path.name
            replay.metadata()
        except (ImportError, RuntimeError, OSError, TypeError, ValueError) as exc:
            raise SystemExit(
                f"无法加载回放球桌。\nPython: {sys.executable}\n{type(exc).__name__}: {exc}"
            ) from None
        try:
            server = ThreadingHTTPServer(
                ("127.0.0.1", args.port), make_handler(replay, Path(__file__).resolve().parent)
            )
        except OSError as exc:
            raise SystemExit(f"端口 {args.port} 无法使用，可加 --port 0：{exc}") from None
        with server:
            url = f"http://127.0.0.1:{server.server_address[1]}/"
            print(f"Snooker replay | {frame_path.name} | {url}\nPython: {sys.executable}", flush=True)
            if not args.no_browser:
                webbrowser.open(url)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if replay is not None:
            replay.executor.shutdown(wait=False, cancel_futures=True)


if __name__ == "__main__":
    main()
