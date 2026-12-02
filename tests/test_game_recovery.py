import copy
from concurrent.futures import Future
from dataclasses import asdict, replace

import pytest

from snooker_ai import game_server
from snooker_ai.model import Shot, TableConfig


class Worker:
    def __init__(self):
        self.ready, self.process = True, None
        self.messages, self.payloads = [], []

    def start(self, payload):
        self.payloads.append(payload)
        return f"job-{len(self.payloads)}"

    def poll(self):
        result, self.messages = self.messages, []
        return result

    def ensure_started(self):
        pass

    def cancel(self):
        pass

    def close(self):
        pass


class Executor:
    def __init__(self, **kwargs):
        self.calls = []

    def submit(self, *args):
        self.calls.append(args)
        return Future()

    def shutdown(self, **kwargs):
        pass


@pytest.fixture(scope="module")
def geometry():
    table = TableConfig()
    g = game_server.render_geometry(table)
    g["surfaces"] = game_server.pocket_surfaces(table, g)
    return g


@pytest.fixture
def game(tmp_path, monkeypatch, geometry):
    monkeypatch.setattr(game_server, "render_geometry", lambda *_: geometry)
    monkeypatch.setattr(game_server, "pocket_surfaces", lambda *_: geometry["surfaces"])
    monkeypatch.setattr(game_server, "PlanningWorker", Worker)
    monkeypatch.setattr(game_server, "ProcessPoolExecutor", Executor)
    game = game_server.GameController(mode="ai_ai", layout="attack", settings_path=tmp_path/"settings.json")
    try:
        yield game
    finally:
        game.close()


def done(game, reason="deadline", kind="done"):
    game.planner_worker.messages.append({"kind": kind, "id": game.planning_job,
                                         "reason": reason, "error": "bad model"})
    return game.status()


def option(game, allowed, speed=1):
    cue = game.session.state.cue
    return {"shot": asdict(Shot(0, speed, target_id="red1")),
            "automatic_eligible": allowed, "executable_recommendation": True,
            "nominal": {"points": 0, "foul_points": 0,
                        "trajectories": {"cue": [[0, cue.x, cue.y], [1, cue.x+.1, cue.y]]}},
            "robustness": {"samples": 4, "robust_score": speed, "foul_or_failure_rate": 0}}


def test_autoplay_retries_once_with_correct_seat_and_model(game):
    game.ai_checkpoints = ["PPO.pt", "DQN10.pt"]
    game.ai_model_infos = [{"sha256": "ppo"}, {"sha256": "q"}]
    game.session.state = replace(game.session.state, player=1)
    before = game.session.state.to_dict()
    game.command("preview", {"automatic": True})
    first = copy.deepcopy(game.planner_worker.payloads[0])
    status = done(game)
    second = game.planner_worker.payloads[1]
    assert status["planning"]["attempt"] == 1 and status["planning"]["running"]
    assert second["state"] == before == first["state"]
    assert second["checkpoint"] == "DQN10.pt" and second["checkpoint_sha256"] == "q"
    assert second["recovery"] and second["seed"] != first["seed"]
    assert second["settings"]["total_seconds"] == first["settings"]["total_seconds"]
    done(game)
    assert len(game.planner_worker.payloads) == 2 and not game.planning["running"]


def test_manual_recommendation_does_not_silently_extend_its_budget(game):
    game.command("preview", {})
    status = done(game)
    assert not status["planning"]["running"] and len(game.planner_worker.payloads) == 1


def test_retry_waits_for_worker_warmup_then_starts_a_fresh_budget(game):
    game.command("preview", {"automatic": True})
    game.planner_worker.ready = False
    status = done(game)
    assert status["planning"]["phase"] == "recovery_warmup"
    assert len(game.planner_worker.payloads) == 1
    game.planner_worker.ready = True
    assert game.status()["planning"]["attempt"] == 1
    assert len(game.planner_worker.payloads) == 2


def test_stop_during_retry_warmup_prevents_late_restart(game):
    game.command("preview", {"automatic": True})
    game.planner_worker.ready = False
    done(game)
    game.command("stop_planning", {})
    game.planner_worker.ready = True
    assert not game.status()["planning"]["running"]
    assert len(game.planner_worker.payloads) == 1


def test_model_error_is_not_hidden_by_an_automatic_retry(game):
    game.command("preview", {"automatic": True})
    status = done(game, kind="error")
    assert status["error"] == "bad model"
    assert len(game.planner_worker.payloads) == 1


def test_risky_initial_option_is_visible_but_not_preferred_or_automatically_fired(game):
    game.command("preview", {})
    risky = option(game, False, 99)
    risky["thinking"] = {"simple_verified": True}
    game._append_option(risky)
    status = game.status()
    assert status["preview"] is risky and status["preferred_recommendation"] is None
    with pytest.raises(ValueError, match="自动出杆"):
        game.command("fire", {"automatic": True})
    assert not game.executor.calls
    reliable = option(game, True, 1)
    game._append_option(reliable)
    assert game.status()["preferred_recommendation"] == 1
    assert game.session.preview is risky  # displaying another option never changes the user's selection


def test_only_unsafe_options_trigger_the_same_bounded_recovery(game):
    game.command("preview", {"automatic": True})
    game._append_option(option(game, False))
    status = done(game)
    assert status["planning"]["attempt"] == 1 and status["preview"] is None
    assert len(game.planner_worker.payloads) == 2


@pytest.mark.parametrize("next_player", [0, 1])
def test_next_stroke_does_not_inherit_the_previous_search_completed_status(game, next_player):
    game.command("preview", {"automatic": True})
    game._append_option(option(game, True))
    assert done(game, "completed")["planning"]["phase"] == "completed"
    game.command("fire", {"automatic": True})
    game.future.set_result({"next_state": replace(game.session.state, player=next_player).to_dict()})
    status = game.status()
    assert status["planning"]["phase"] == "idle" and status["preview"] is None
    assert status["history_count"] == 1
    game.command("preview", {"automatic": True})
    assert game.planner_worker.payloads[-1]["state"]["player"] == next_player


@pytest.mark.parametrize("action,data", [("new", {"mode": "ai_ai", "layout": "attack"}),
    ("model", {"path": "", "player": 1}), ("search", {"directed_safety": False})])
def test_new_game_or_settings_changes_reset_exhausted_planning_status(game, action, data):
    game.command("preview", {})
    assert done(game)["planning"]["phase"] == "deadline"
    assert game.command(action, data)["planning"]["phase"] == "idle"
