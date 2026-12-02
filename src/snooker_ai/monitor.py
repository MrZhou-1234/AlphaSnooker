"""Read-only browser viewer for a shared Slurm run directory; no GPU imports."""

from __future__ import annotations

import argparse
import json
import re
import time
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

ACTOR_PATTERN = re.compile(r"rank_[0-9]+/actor_[0-9]+\Z")


@lru_cache(maxsize=12)
def recorded_surfaces(table_json, geometry_json):
    # Derive visible surfaces from the geometry stored with this shot, including
    # old recordings. This does not load the physics engine or alter run files.
    from types import SimpleNamespace

    from .game_table_mesh import pocket_surfaces

    return pocket_surfaces(SimpleNamespace(**json.loads(table_json)), json.loads(geometry_json))


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def read_jsonl_page(path, cursor=0, limit=100):
    """Byte cursor never advances beyond an incomplete append, including UTF-8."""
    if cursor < 0 or not 1 <= limit <= 200:
        raise ValueError("Invalid cursor or page size")
    rows = []
    try:
        with Path(path).open("rb") as stream:
            stream.seek(0, 2)
            size = stream.tell()
            if cursor > size:
                cursor = 0  # A fresh run replaced this index.
            stream.seek(cursor)
            for _ in range(limit):
                line = stream.readline()
                if not line or not line.endswith(b"\n"):
                    break
                rows.append(json.loads(line))
                cursor = stream.tell()
    except FileNotFoundError:
        pass
    return {"rows": rows, "next_cursor": cursor}


def tail_metrics(path, count=60):
    try:
        with Path(path).open("rb") as stream:
            stream.seek(0, 2)
            start = max(0, stream.tell() - 131072)
            stream.seek(start)
            if start:
                stream.readline()
            lines = stream.read().splitlines(keepends=True)
        return [json.loads(line) for line in lines[-count:] if line.endswith(b"\n")]
    except FileNotFoundError:
        return []


class RunReader:
    def __init__(self, directory):
        self.root = Path(directory).resolve()

    def actor_root(self, actor):
        if not ACTOR_PATTERN.fullmatch(actor):
            raise ValueError("Invalid actor")
        path = (self.root / "shots" / actor).resolve()
        if not path.is_relative_to((self.root / "shots").resolve()):
            raise ValueError("Actor path escaped the run")
        return path

    def status(self):
        actors = []
        for path in sorted((self.root / "shots").glob("rank_*/actor_*/status.json")):
            actor = path.parent.relative_to(self.root / "shots").as_posix()
            if ACTOR_PATTERN.fullmatch(actor):
                actors.append(
                    {"id": actor, **read_json(self.actor_root(actor) / "status.json", {})}
                )
        return {
            "run": self.root.name,
            "config": read_json(self.root / "run_config.json", {}),
            "metrics": tail_metrics(self.root / "metrics.jsonl"),
            "actors": actors,
            "failure": read_json(self.root / "failure.json"),
            "server_time": time.time(),
        }

    def page(self, actor, cursor, limit):
        return read_jsonl_page(self.actor_root(actor) / "index.jsonl", cursor, limit)

    def shot(self, actor, sequence):
        if sequence < 1:
            raise ValueError("Invalid shot number")
        record = read_json(self.actor_root(actor) / f"{sequence:09d}.json")
        if record and record.get("geometry") and record.get("table"):
            geometry = record["geometry"]
            physical = {key: geometry[key] for key in ("linear", "circular", "pockets")}
            geometry["surfaces"] = recorded_surfaces(
                json.dumps(record["table"], sort_keys=True), json.dumps(physical, sort_keys=True)
            )
        return record


def make_handler(reader):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def send_content(self, status, body, mime):
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, status, data):
            self.send_content(
                status,
                json.dumps(data, ensure_ascii=False, allow_nan=False).encode(),
                "application/json; charset=utf-8",
            )

        def do_GET(self):
            url = urlsplit(self.path)
            query = parse_qs(url.query)
            try:
                if url.path in ("/", "/monitor.js", "/monitor.css"):
                    asset = {
                        "/": ("monitor.html", "text/html"),
                        "/monitor.js": ("monitor.js", "text/javascript"),
                        "/monitor.css": ("monitor.css", "text/css"),
                    }[url.path]
                    self.send_content(
                        200,
                        files("snooker_ai").joinpath("web", asset[0]).read_bytes(),
                        asset[1] + "; charset=utf-8",
                    )
                elif url.path == "/api/status":
                    self.send_json(200, reader.status())
                elif url.path == "/api/shots":
                    self.send_json(
                        200,
                        reader.page(
                            query["actor"][0],
                            int(query.get("cursor", ["0"])[0]),
                            int(query.get("limit", ["100"])[0]),
                        ),
                    )
                elif url.path == "/api/shot":
                    shot = reader.shot(query["actor"][0], int(query["sequence"][0]))
                    self.send_json(
                        200 if shot else 404, shot or {"error": "Trajectory not recorded yet"}
                    )
                else:
                    self.send_json(404, {"error": "Unknown endpoint"})
            except (ValueError, KeyError) as error:
                self.send_json(400, {"error": str(error)})
            except (OSError, json.JSONDecodeError) as error:
                self.send_json(503, {"error": f"Run files temporarily unavailable: {error}"})

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="Run folder on shared storage")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not 0 < args.port < 65536:
        parser.error("Invalid port")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(RunReader(args.run)))
    print(f"Viewer: http://127.0.0.1:{args.port}  Run: {Path(args.run).resolve()}", flush=True)
    print("Forward this port in VS Code Remote-SSH. Ctrl+C stops only the viewer.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
