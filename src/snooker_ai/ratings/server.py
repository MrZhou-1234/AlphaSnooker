"""Loopback-only dashboard. Polling is alive only while this process runs."""

from __future__ import annotations

import csv
import io
import json
import re
import secrets
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .ai import leaderboard, scan_reports
from .details import sync_details
from .http import CachedHTTP
from .pro import professional_board, sync_professionals
from .store import utc_now

WEB_ROOT = Path(__file__).resolve().parent.parent / "web"


class Dashboard:
    def __init__(self, store, runs, *, interval=21600, auto=True):
        if interval < 900:
            raise ValueError("Update interval must be >=900 seconds")
        self.store, self.runs = store, Path(runs).resolve()
        self.client = CachedHTTP(store.path.parent / "http_cache", store)
        self.settings = store.get("dashboard_settings", {"interval": interval, "auto": auto})
        if not auto:
            self.settings = {**self.settings,'auto':False}
        self.token = secrets.token_urlsafe(32)
        self.lock = threading.RLock()
        self.jobs = {kind: {"running": False} for kind in ('pro','ai','details')}
        self.boards = {}
        self.stop = threading.Event()
        self.threads = []

    def pro_board(self, season=None, mode='outcome'):
        sync = self.store.get("pro_sync", {})
        key = (season, mode, sync.get("checked"), self.store.get('detail_sync',{}).get('checked'))
        with self.lock:
            if key not in self.boards:
                self.boards[key] = professional_board(self.store, season, mode)
            return self.boards[key]

    def start(self, kind, *, force=False):
        if kind not in self.jobs:
            raise ValueError("Unknown update task")
        with self.lock:
            if self.jobs[kind]["running"]:
                return {"started": False, "reason": "already_running"}
            self.jobs[kind] = {"running": True, "started": utc_now(), "message": "准备更新"}

        def progress(**value):
            with self.lock:
                self.jobs[kind].update(value)

        def work():
            try:
                if kind == "pro":
                    result = sync_professionals(self.store, self.client, progress=progress, force=force)
                    with self.lock:
                        self.boards.clear()
                elif kind == 'details':
                    result = sync_details(self.store,self.client,limit=40,
                                          progress=progress,stop=self.stop,force=force)
                    if result['added']:
                        with self.lock:
                            self.boards.clear()
                else:
                    result = scan_reports(self.store, self.runs)
                    if result["added"]:
                        with self.store.connect() as db:
                            protocols = [row[0] for row in db.execute("SELECT DISTINCT protocol_id FROM ai_reports")]
                        for protocol in protocols:
                            board = leaderboard(self.store, protocol)
                            self.store.put(f"ai_board:{protocol}", board)
                progress(result=result, finished=utc_now(), message="更新完成")
            except Exception as error:
                progress(error=f"{type(error).__name__}: {error}", finished=utc_now(), message="更新失败，保留已有数据")
            finally:
                progress(running=False)

        thread = threading.Thread(target=work, name=f"ratings-{kind}", daemon=True)
        self.threads.append(thread)
        thread.start()
        return {"started": True}

    def status(self):
        with self.lock:
            return {"jobs": json.loads(json.dumps(self.jobs)), "settings": dict(self.settings),
                    "csrf_token": self.token, "updated": utc_now(),
                    "database": str(self.store.path), "runs": str(self.runs)}

    def ai_board(self, protocol=None):
        with self.store.connect() as db:
            rows = list(db.execute("SELECT DISTINCT protocol_id FROM ai_reports"))
        if not rows:
            return {"protocols": [], "players": [], "matrix": [], "protocol_id": None}
        # The selected default may change when a verified full league appears.
        protocols, boards = [], []
        for row in rows:
            board = self.store.get(f"ai_board:{row[0]}")
            if board is None:
                board = leaderboard(self.store, row[0])
                self.store.put(f"ai_board:{row[0]}", board)
            boards.append(board)
            protocols.extend(p for p in board.get("protocols", []) if p["id"] == row[0])
        if protocol:
            result = next((board for board in boards if board["protocol_id"] == protocol), None)
            if result is None:
                raise ValueError("Unknown rating protocol")
            return {**result, "protocols": protocols}
        result = max(boards, key=lambda b: (not b["protocol"].get("legacy_unverified", False),
                      b["protocol"].get("stage") == "full", sum(p["games"] for p in b["players"])))
        return {**result, "protocols": protocols}

    def scheduler(self):
        last_pro, last_ai, last_details = 0.0, 0.0, 0.0
        while not self.stop.is_set():
            now = time.monotonic()
            if now-last_ai >= 60:
                self.start("ai")
                last_ai = now
            with self.lock:
                settings = dict(self.settings)
            if settings["auto"] and now-last_pro >= settings["interval"]:
                self.start("pro")
                last_pro = now
            if settings['auto'] and now-last_details >= 90:
                with self.lock:
                    busy = self.jobs['pro']['running'] or self.jobs['details']['running']
                if not busy:
                    self.start('details')
                    last_details = now
            self.stop.wait(1)


def make_handler(controller):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send(self, code, body, content_type="application/json; charset=utf-8"):
            if not isinstance(body, bytes):
                body = json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' https://images.gc.wstservices.co.uk data:; style-src 'self'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def valid_host(self):
            allowed = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
            return self.headers.get("Host", "") in allowed

        def do_GET(self):
            if not self.valid_host():
                return self.send(403, {"error": "仅允许 localhost 访问"})
            split = urlsplit(self.path)
            query = parse_qs(split.query)
            try:
                if split.path in ("/", "/ratings.css", "/ratings.js"):
                    name = "ratings.html" if split.path == "/" else split.path[1:]
                    content_type = {".html": "text/html", ".css": "text/css", ".js": "text/javascript"}[Path(name).suffix]
                    return self.send(200, (WEB_ROOT / name).read_bytes(), content_type + "; charset=utf-8")
                if split.path == "/api/status":
                    return self.send(200, controller.status())
                if split.path.startswith("/portraits/"):
                    name = split.path.removeprefix("/portraits/")
                    if not re.fullmatch(r"[a-f0-9]{64}\.(?:png|jpg|jpeg|webp)", name):
                        return self.send(404, {"error": "Portrait not found"})
                    image = controller.store.path.parent / "portraits" / name
                    if not image.is_file():
                        return self.send(404, {"error": "Portrait not found"})
                    content_type = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                                    ".webp": "image/webp"}[image.suffix]
                    return self.send(200, image.read_bytes(), content_type)
                if split.path == "/api/sources":
                    return self.send(200, {"sources": controller.store.sources(),
                                           "sync": controller.store.get("pro_sync", {}),
                                           "details":controller.store.get('detail_sync',{})})
                season = query.get("season", [None])[0]
                season = int(season) if season not in (None, "", "all") else None
                if split.path in ("/api/pro", "/api/player", "/api/export"):
                    board = controller.pro_board(season,query.get('mode',['outcome'])[0])
                    if split.path == "/api/player":
                        player_id = query.get("id", [""])[0]
                        player = next((p for p in board["players"] if p["id"] == player_id), None)
                        return self.send(200 if player else 404, player or {"error": "球员不存在"})
                    if split.path == "/api/export":
                        if query.get("arena", ["pro"])[0] == "ai":
                            board = controller.ai_board(query.get("protocol", [None])[0])
                        stream = io.StringIO()
                        writer = csv.writer(stream)
                        writer.writerow(["name", "elo", "wins", "losses", "draws", "games", "unit", "id",
                                         'mode','frames_won','frames_lost','detail_matches','fifty_plus',
                                         'centuries','points_per_frame'])
                        for p in board["players"]:
                            name = p["name"]
                            if name.startswith(("=", "+", "-", "@")):
                                name = "'" + name
                            writer.writerow([name, p.get("rating"), p.get("wins", 0), p.get("losses", 0),
                                             p.get("draws", 0), p.get("games", 0), board["unit"], p["id"],
                                             board.get('mode','ai'),p.get('frames_won'),p.get('frames_lost'),
                                             (p.get('performance') or {}).get('covered_matches'),
                                             (p.get('performance') or {}).get('fifty_plus') if (p.get('performance') or {}).get('covered_matches') else None,
                                             (p.get('performance') or {}).get('centuries') if (p.get('performance') or {}).get('covered_matches') else None,
                                             (p.get('performance') or {}).get('points_per_frame')])
                        return self.send(200, ("\ufeff" + stream.getvalue()).encode("utf-8"), "text/csv; charset=utf-8")
                    rows = [{k: v for k, v in p.items() if k != "matches"} for p in board["players"]]
                    return self.send(200, {**board, "players": rows})
                if split.path == "/api/ai":
                    return self.send(200, controller.ai_board(query.get("protocol", [None])[0]))
                return self.send(404, {"error": "Not found"})
            except (ValueError, KeyError, TypeError) as error:
                return self.send(400, {"error": str(error)})
            except Exception as error:
                return self.send(500, {"error": f"{type(error).__name__}: {error}"})

        def do_POST(self):
            if not self.valid_host():
                return self.send(403, {"error": "Invalid Host"})
            origin = self.headers.get("Origin")
            if origin and origin != f"http://{self.headers['Host']}":
                return self.send(403, {"error": "Cross-origin mutation denied"})
            if not secrets.compare_digest(self.headers.get("X-Ratings-Token", ""), controller.token):
                return self.send(403, {"error": "Missing local session token"})
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 <= length <= 4096:
                    raise ValueError("Request too large")
                data = json.loads(self.rfile.read(length) or b"{}")
                if self.path == "/api/sync":
                    return self.send(202, controller.start("pro", force=bool(data.get("force", False))))
                if self.path == "/api/import-ai":
                    return self.send(202, controller.start("ai"))
                if self.path == '/api/details':
                    return self.send(202, controller.start('details',force=bool(data.get('force',False))))
                if self.path == "/api/settings":
                    interval = int(data.get("interval", controller.settings["interval"]))
                    auto = data.get("auto", controller.settings["auto"])
                    if not 900 <= interval <= 604800 or not isinstance(auto, bool):
                        raise ValueError("Invalid polling settings")
                    with controller.lock:
                        controller.settings = {"interval": interval, "auto": auto}
                        controller.store.put("dashboard_settings", controller.settings)
                    return self.send(200, controller.status())
                return self.send(404, {"error": "Not found"})
            except (ValueError, TypeError, json.JSONDecodeError) as error:
                return self.send(400, {"error": str(error)})

    return Handler


def serve(store, args):
    if not 1 <= args.port <= 65535:
        raise ValueError("Invalid local port")
    controller = Dashboard(store, args.runs, interval=args.interval, auto=args.auto_sync)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(controller))
    thread = threading.Thread(target=controller.scheduler, name="ratings-scheduler", daemon=True)
    thread.start()
    address = f"http://localhost:{server.server_port}"
    print(f"斯诺克 Elo 观察台：{address}", flush=True)
    print(f"数据库：{store.path}；Ctrl+C 停止服务及自动采集。", flush=True)
    if args.open:
        webbrowser.open(address)
    try:
        server.serve_forever(poll_interval=0.3)
    except KeyboardInterrupt:
        pass
    finally:
        controller.stop.set()
        server.server_close()
        thread.join(timeout=2)
