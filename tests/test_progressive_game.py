import json
import threading
import time
from concurrent.futures import Future
from dataclasses import asdict, replace

import pytest

from snooker_ai import game_server
from snooker_ai.game_planning import PlanningSettings, PlanningWorker, load_settings, save_settings
from snooker_ai.model import PhysicsConfig, SearchConfig, Shot, TableConfig, UncertaintyConfig
from snooker_ai.planner import Planner
from snooker_ai.planning_budget import PlanningBudget, PlanningStopped
from snooker_ai.progressive_planner import progressive_plan, shot_key
from snooker_ai.scenarios import example_states


@pytest.mark.parametrize("values", [
    {"profile": "unknown"}, {"first_seconds": 0}, {"first_seconds": 11},
    {"first_seconds": True}, {"first_seconds": float("nan")}, {"total_seconds": float("inf")},
    {"total_seconds": 2}, {"total_seconds": 121}, {"phased": "false"},
])
def test_invalid_thinking_settings_rejected(values):
    with pytest.raises(ValueError):
        PlanningSettings(**values)


def test_profiles_preserve_tactical_flags_and_settings_roundtrip(tmp_path):
    base = replace(SearchConfig.quick(), directed_safety=True, simple_attack_priority=True)
    profiles = [PlanningSettings(profile=name).search_config(base) for name in ("fast", "standard", "deep")]
    assert [s.max_candidates for s in profiles] == [12, 24, 48]
    assert [s.robust_samples for s in profiles] == [3, 4, 8]
    assert all(s.directed_safety and s.simple_attack_priority for s in profiles)
    path = tmp_path/"settings.json"
    settings = PlanningSettings("deep", 2, 18, False)
    save_settings(path, settings)
    assert load_settings(path) == settings
    assert not list(tmp_path.glob("*.tmp"))
    path.write_text("invalid")
    assert load_settings(path) == PlanningSettings()


def test_expired_interactive_budget_does_not_run_any_physics():
    planner = Planner(budget=PlanningBudget(time.monotonic()-1))
    with pytest.raises(PlanningStopped, match="deadline"):
        planner.evaluate(example_states()["attack"], Shot(0, .8, target_id="red1"))
    assert planner.simulator.calls == 0
    with pytest.raises(PlanningStopped):
        planner.plan(example_states()["attack"])


class FakeWorker:
    def __init__(self):
        self.messages, self.payloads = [], []
        self.cancellations = 0
        self.ready = True
        self.process = None

    def start(self, payload):
        self.payloads.append(payload)
        return "job-"+str(len(self.payloads))

    def poll(self):
        result, self.messages = self.messages, []
        return result

    def cancel(self):
        self.cancellations += 1

    def ensure_started(self):
        pass

    def close(self):
        pass


@pytest.fixture
def game(tmp_path, monkeypatch):
    monkeypatch.setattr(game_server, "PlanningWorker", FakeWorker)
    controller = game_server.GameController(layout="attack", settings_path=tmp_path/"settings.json")
    try:
        yield controller
    finally:
        controller.close()


def option(game, phi=0, speed=.8, samples=0):
    state = game.session.state
    return {"shot": asdict(Shot(phi, speed, target_id="red1")),
            "input_state": state.to_dict(), "executable_recommendation": True,
            "nominal": {"trajectories": {"cue": [[0, state.cue.x, state.cue.y], [.2, state.cue.x+.1, state.cue.y]]},
                        "points": 0, "foul_points": 0},
            "robustness": {"samples": samples, "robust_score": speed},
            "thinking": {"stage": "verified" if samples else "initial", "label": "test"}}


def send(game, kind="option", **values):
    game.planner_worker.messages.append(dict(values, kind=kind, id=game.planning_job))


def test_options_arrive_while_planning_and_selection_is_stable(game):
    status = game.command("preview", {})
    assert status["planning"]["running"] and not status["busy"] and status["preview"] is None
    first, second, third = option(game), option(game, 1), option(game, 2)
    send(game, plan=first, elapsed=.2)
    status = game.status()
    assert status["planning"]["running"] and status["preview"] is first
    assert status["planning"]["first_option_seconds"] == .2
    send(game, plan=second, elapsed=.3)
    game.status()
    cancellations = game.planner_worker.cancellations
    game.command("recommendation", {"index": 1})
    assert game.planner_worker.cancellations == cancellations
    send(game, plan=third, elapsed=.4)
    status = game.status()
    assert [o["index"] for o in status["recommendations"]] == [0, 1, 2]
    assert status["selected_recommendation"] == 1 and status["preview"] is second


def test_risk_refinement_updates_in_place_without_duplicate_or_selection_jump(game):
    game.command("preview", {})
    first = option(game)
    send(game, plan=first, elapsed=.1)
    game.status()
    checked = option(game, samples=4)
    send(game, plan=checked, elapsed=.3)
    status = game.status()
    assert len(status["recommendations"]) == 1 and status["selected_recommendation"] == 0
    assert status["preview"] is checked
    send(game, plan=first, elapsed=.4)
    assert game.status()["preview"] is checked


def test_small_parameter_changes_are_new_options_and_never_replace_a_chosen_stroke(game):
    game.command("preview", {})
    first = option(game)
    send(game, plan=first, elapsed=.1)
    game.status()
    different = option(game, phi=.0001)
    send(game, plan=different, elapsed=.2)
    status = game.status()
    assert len(status["recommendations"]) == 2 and status["preview"]["shot"] == first["shot"]


def test_known_high_foul_risk_is_not_preferred_only_because_it_was_checked(game):
    game.command("preview", {})
    send(game, plan=option(game), elapsed=.1)
    risky = option(game, 1, 2, samples=4)
    risky["robustness"]["foul_or_failure_rate"] = 1.0
    send(game, plan=risky, elapsed=.2)
    assert game.status()["preferred_recommendation"] == 0


def test_expected_polling_client_disconnect_does_not_raise():
    handler = game_server.handler(None)

    def disconnected():
        raise ConnectionAbortedError("browser closed")

    client = type("Client", (), {})()
    client.send_response = lambda *_: None
    client.send_header = lambda *_: None
    client.end_headers = disconnected
    handler.respond(client, 200, {"ok": True})


def test_stop_and_deadline_keep_existing_preview_and_options(game):
    game.command("preview", {})
    first = option(game)
    send(game, plan=first, elapsed=.1)
    send(game, "done", reason="deadline", hard_stop=True)
    status = game.status()
    assert not status["planning"]["running"] and status["planning"]["phase"] == "deadline"
    assert status["preview"] is first and len(status["recommendations"]) == 1
    assert game.command("stop_planning", {})["preview"] is first


def test_replaced_game_discards_old_messages_even_when_revision_restarts(game):
    game.command("preview", {})
    identity = game.planning_job
    old = option(game)
    game.command("new", {"mode": "practice", "layout": "attack"})
    game.planner_worker.messages.append({"id": identity, "kind": "option", "plan": old, "elapsed": 1})
    status = game.status()
    assert status["preview"] is None and not status["recommendations"]


def test_fire_cancels_search_and_executes_exact_selected_shot(game):
    game.command("preview", {})
    send(game, plan=option(game), elapsed=.1)
    chosen = option(game, 20, .9)
    send(game, plan=chosen, elapsed=.2)
    game.status()
    game.command("recommendation", {"index": 1})
    old_job = game.planning_job
    game.executor.shutdown(wait=False, cancel_futures=True)
    submitted = []

    class Executor:
        def submit(self, *args):
            submitted.append(args)
            return Future()

        def shutdown(self, **kwargs):
            pass

    game.executor = Executor()
    status = game.command("fire", {"noise": False})
    assert status["busy"] and not status["planning"]["running"]
    assert submitted[0][0].__name__ == "execute_job" and submitted[0][2] == chosen["shot"]
    game.planner_worker.messages.append({"id": old_job, "kind": "option", "plan": option(game, 30), "elapsed": 2})
    assert game.status()["preview"] is chosen


def test_settings_save_does_not_interrupt_current_search_or_clear_options(game):
    game.command("preview", {})
    send(game, plan=option(game), elapsed=.1)
    game.status()
    identity = game.planning_job
    settings = dict(profile="deep", first_seconds=2, total_seconds=20, phased=False)
    status = game.command("planning_settings", settings)
    assert status["planning"]["running"] and game.planning_job == identity
    assert len(status["recommendations"]) == 1
    assert json.loads(game.settings_path.read_text()) == settings
    assert game.planner_worker.payloads[0]["settings"]["profile"] == "standard"
    with pytest.raises(ValueError):
        game.command("planning_settings", dict(settings, total_seconds=1))
    assert game.planning_settings.to_dict() == settings


def stalled_worker(commands, events, cancelled, spool):
    events.put({"kind": "ready"})
    command = commands.get()
    events.put({"kind": "progress", "id": command["id"], "phase": "stalled"})
    while True:
        time.sleep(10)


def test_watchdog_stops_a_blocked_worker_without_status_polling(tmp_path):
    worker = PlanningWorker(worker_target=stalled_worker, spool_root=tmp_path/"worker-results")
    try:
        worker.ensure_started()
        until = time.monotonic()+20
        while not worker.ready and time.monotonic() < until:
            worker.poll()
            time.sleep(.02)
        assert worker.ready
        previous_pid = worker.process.pid
        identity = worker.start({"deadline": time.monotonic()+.35})
        # No HTTP/status polling triggers this cancellation.
        time.sleep(1.0)
        assert worker.active is None and worker.process.pid != previous_pid
        assert any(m.get("id") == identity and m.get("hard_stop") for m in worker.poll())
    finally:
        worker.close()
    assert not list((tmp_path/"worker-results").iterdir())


@pytest.mark.integration
@pytest.mark.parametrize("layout", ["attack", "breakoff", "safety"])
def test_real_fast_plan_streams_legal_physical_options_within_budget(layout):
    from snooker_ai.game_planning import warm_physics_job

    warm_physics_job()
    started = time.monotonic()
    payload = dict(state=example_states()[layout].to_dict(), table=asdict(TableConfig()),
                   physics=asdict(PhysicsConfig()), uncertainty=asdict(UncertaintyConfig()),
                   search=asdict(replace(SearchConfig.quick(), simple_attack_priority=True)),
                   settings=PlanningSettings("fast", 3, 5).to_dict(), seed=42,
                   checkpoint=None, device="cpu", started=started, deadline=started+5)
    messages = []
    result = progressive_plan(payload, messages.append, threading.Event())
    options = [message for message in messages if message["kind"] == "option"]
    assert options and options[0]["elapsed"] < 3
    assert result["reason"] in ("completed", "deadline")
    assert time.monotonic()-started < 6
    for message in options:
        plan = message["plan"]
        assert plan["executable_recommendation"] and not plan["nominal"]["foul_points"]
        assert plan["nominal"]["trajectories"]["cue"]
    assert len({shot_key(message["plan"]["shot"]) for message in options}) >= 2
