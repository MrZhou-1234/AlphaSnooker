import time
from types import SimpleNamespace

import pytest

from snooker_ai.model import SearchConfig
from snooker_ai.planning_budget import (
    PlanningBudget,
    PlanningStopped,
    budget_scope,
    planning_stage,
    consume_physics_call,
)
from snooker_ai.safety import defense_evidence_status, prefer_no_leak


def test_shared_physics_call_budget_and_telemetry():
    budget = PlanningBudget(time.monotonic() + 5, max_physics_calls=2)
    with budget_scope(budget):
        with planning_stage("nominal"):
            consume_physics_call()
        with planning_stage("reply_review"):
            consume_physics_call()
            with pytest.raises(PlanningStopped, match="physics_call_budget"):
                consume_physics_call()
    snap = budget.snapshot()
    assert snap["total_calls"] == 3
    assert snap["blocked_calls"] == 1
    assert snap["stage_calls"]["nominal"] == 1
    assert snap["stage_calls"]["reply_review"] == 2
    assert snap["exhausted_stage"] == "reply_review"
    assert snap["stage_seconds"]["nominal"] >= 0


def test_stage_limit_is_independent_of_global_budget():
    budget = PlanningBudget(
        time.monotonic() + 5,
        max_physics_calls=10,
        stage_limits={"reply_review": 1},
    )
    with budget_scope(budget):
        with planning_stage("reply_review"):
            consume_physics_call()
            with pytest.raises(PlanningStopped, match="physics_stage_budget"):
                consume_physics_call()
    snap = budget.snapshot()
    assert snap["stage_limit_hits"]["reply_review"] == 1
    assert snap["exhausted_stage"] == "reply_review"


def test_first_legal_stage_is_recorded_once():
    budget = PlanningBudget(time.monotonic() + 5)
    with budget_scope(budget):
        with planning_stage("candidate_search"):
            budget.mark_first_legal()
        with planning_stage("execution_screen"):
            budget.mark_first_legal()
    assert budget.snapshot()["first_legal_stage"] == "candidate_search"


def test_defense_evidence_three_states():
    assert defense_evidence_status({"physical_reply": {"scoring": True}}) == "confirmed_leak"
    assert defense_evidence_status({"physical_reply": {"scoring": False}}) == "confirmed_no_leak"
    assert defense_evidence_status({"physical_reply": {"scoring": None}}) == "unknown"
    assert defense_evidence_status({}) == "unknown"


def test_search_config_budget_defaults_preserve_behavior():
    search = SearchConfig()
    assert search.physics_call_budget == 0
    assert search.physics_stage_limits == {}


def _defense(evidence=None):
    defense = {"opponent_attack_available": False}
    if evidence is not None:
        defense["physical_reply"] = {"scoring": evidence}
    return SimpleNamespace(
        shot=SimpleNamespace(intent="safety"),
        transition=SimpleNamespace(foul_points=0, points=0),
        tactics={"defense": defense},
    )


def test_prefer_no_leak_uses_confirmed_evidence():
    leak = _defense(True)
    unknown = _defense(None)
    safe = _defense(False)
    attack = SimpleNamespace(
        shot=SimpleNamespace(intent="attack"),
        transition=SimpleNamespace(foul_points=0, points=1),
        tactics={},
    )
    kept = prefer_no_leak([leak, unknown, safe, attack])
    assert leak not in kept
    assert unknown in kept
    assert safe in kept
    assert attack in kept
