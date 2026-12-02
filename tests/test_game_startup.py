import json
import threading
from http.server import ThreadingHTTPServer
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from snooker_ai import game_server


def test_physical_geometry_is_ready_before_status_polling(monkeypatch):
    real_render = game_server.render_geometry
    calls = []

    def render(table):
        calls.append(table)
        return real_render(table)

    monkeypatch.setattr(game_server, "render_geometry", render)
    game = game_server.GameController()
    try:
        first, second = game.status(), game.status()
        assert len(calls) == 1
        assert first["geometry"] is second["geometry"]
        assert len(first["geometry"]["pockets"]) == 6
        assert first["geometry"]["circular"] and first["geometry"]["slate_triangles"]
        assert len(first["state"]["balls"]) == 22
    finally:
        game.close()


def test_missing_physics_stops_before_browser_or_workers(monkeypatch):
    def missing_engine(table):
        raise ModuleNotFoundError("No module named 'pooltool'")

    def unexpected(*args, **kwargs):
        pytest.fail("Browser, worker pool or HTTP listener opened before physics was ready")

    monkeypatch.setattr(game_server, "render_geometry", missing_engine)
    monkeypatch.setattr(game_server, "ProcessPoolExecutor", unexpected)
    monkeypatch.setattr(game_server, "ThreadingHTTPServer", unexpected)
    monkeypatch.setattr(game_server.webbrowser, "open", unexpected)
    args = SimpleNamespace(
        config=None, mode="human_ai", layout="breakoff", seed=42, checkpoint=None, device="cpu"
    )
    with pytest.raises(SystemExit) as caught:
        game_server.serve(args)
    message = str(caught.value)
    assert "pooltool" in message and "SNOOKER_PYTHON" in message
    assert game_server.sys.executable in message


def test_api_reports_service_errors_as_json_instead_of_disconnecting():
    def unavailable(*args):
        raise RuntimeError("physics environment unavailable")

    controller = SimpleNamespace(lock=threading.RLock(), status=unavailable, command=unavailable)
    server = ThreadingHTTPServer(("127.0.0.1", 0), game_server.handler(controller))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"
    try:
        for request in (
            Request(url + "/api/status"),
            Request(url + "/api/preview", data=b"{}", headers={"Content-Type": "application/json"}),
        ):
            with pytest.raises(HTTPError) as caught:
                urlopen(request, timeout=5)
            with caught.value as response:
                assert response.code == 503
                assert response.headers.get_content_type() == "application/json"
                assert json.load(response)["error"] == "RuntimeError: physics environment unavailable"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
