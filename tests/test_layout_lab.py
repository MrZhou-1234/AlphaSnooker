from dataclasses import asdict
import threading
import time

import pytest

from snooker_ai.game_logic import GameSession
from snooker_ai.game_planning import PlanningSettings, PlanningWorker
from snooker_ai.model import SearchConfig, UncertaintyConfig
from snooker_ai import progressive_planner


def test_layout_draft_and_standard_clearance():
    game = GameSession("layout_lab", best_of=3)
    assert game.human_turn and not game.state.cue_in_hand and game.best_of == 1
    assert game.layout_status()["red_count"] == 15
    with pytest.raises(ValueError, match="15"):
        game.layout_add("red", (0.95, 1.04))
    game.layout_reset("empty")
    assert set(game.state.by_id) == {"cue"}
    with pytest.raises(ValueError, match="活球"):
        game.require_plannable()
    with pytest.raises(ValueError, match="母球"):
        game.layout_remove("cue")
    game.layout_add("pink", (0.9, 3.0))
    assert game.state.clearance_on == "pink" and not game.layout_status()["can_plan"]
    game.layout_add("black", (0.9, 3.3))
    game.layout_context(player=1, scores=[55, 47])
    game.require_plannable()
    assert game.state.player == 1 and game.state.scores == (55, 47)
    assert game.state.legal_ids == ("pink",)
    previous = game.state
    with pytest.raises(ValueError, match="Overlapping"):
        game.move_ball("pink", (0.9, 3.3))
    with pytest.raises(ValueError, match="1 颗"):
        game.layout_add("pink", (1.1, 3.0))
    assert game.state is previous
    game.layout_remove("pink")
    assert game.state.legal_ids == ("black",)
    game.require_plannable()


def test_layout_red_stages_offer_reason_for_incomplete_table():
    game = GameSession("layout_lab")
    game.layout_remove("brown")
    assert not game.layout_status()["can_plan"]
    assert "补齐彩球" in game.layout_status()["plan_error"]
    game.layout_add("brown", (0.95, 1.04))
    game.layout_context(phase="colour")
    assert game.state.legal_ids and "red1" not in game.state.legal_ids
    game.require_plannable()
    with pytest.raises(ValueError, match="移除红球"):
        game.layout_context(phase="clearance")


def test_unlimited_planning_exceeds_regular_pass_count_and_can_cancel(monkeypatch):
    game = GameSession("layout_lab")
    cancelled = threading.Event()
    plans = []

    class Planner:
        def __init__(self, table, physics, uncertainty, search, policy, budget):
            self.seed = search.seed

        def plan(self, state):
            plans.append(self.seed)
            return {"executable_recommendation": False}

    def publish(message):
        if message.get("phase") == "search" and len(plans) == 6:
            cancelled.set()

    monkeypatch.setattr(progressive_planner, "Planner", Planner)
    monkeypatch.setattr(progressive_planner, "seed_shots", lambda *args: ())
    payload = dict(state=game.state.to_dict(), table=asdict(game.table), physics=asdict(game.physics),
                   uncertainty=asdict(UncertaintyConfig()), search=asdict(SearchConfig.quick()),
                   seed=41, settings=PlanningSettings("fast").to_dict(),
                   started=time.monotonic() - 121, deadline=None)
    result = progressive_planner.progressive_plan(payload, publish, cancelled)
    assert result["reason"] == "cancelled" and len(set(plans)) >= 6


def test_unlimited_worker_does_not_construct_deadline_timer(monkeypatch, tmp_path):
    worker = PlanningWorker(spool_root=tmp_path)
    commands = []
    worker.commands = type("Commands", (), {"put": staticmethod(commands.append)})()
    worker.cancelled = threading.Event()
    monkeypatch.setattr(worker, "ensure_started", lambda: None)
    identity = worker.start({"deadline": None})
    assert worker.active == identity and worker.timer is None
    assert commands[0]["payload"]["deadline"] is None
