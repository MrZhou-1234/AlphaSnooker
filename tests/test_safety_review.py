"""Regression checks for the bounded single-defense review."""

from dataclasses import replace
from types import SimpleNamespace as NS

import pytest

from snooker_ai import safety_review as review
from snooker_ai.model import (
    Ball,
    PhysicsConfig,
    SearchConfig,
    Shot,
    State,
    TableConfig,
    UncertaintyConfig,
)
from snooker_ai.physics import SimulationFailure
from snooker_ai.planner import Planner
from snooker_ai.planning_budget import PlanningBudget, PlanningStopped, budget_scope
from snooker_ai.tactical_planning import search_options


def planner(cap=80):
    return Planner(
        TableConfig(),
        PhysicsConfig(),
        UncertaintyConfig(fixed_world=True),
        SearchConfig(escape_risk_screen=True, safety_review_budget=cap),
    )


def two_red(gap=0.16):
    return State(
        (
            Ball("cue", "white", 0.36, 1.7845),
            Ball("red1", "red", 0.93, 1.7845),
            Ball("red2", "red", 0.93 + gap, 1.7845),
        ),
        stroke=16,
    )


def trapped():
    return State(
        tuple(
            Ball(k, "white" if k == "cue" else "red" if k == "red10" else k, x, y)
            for k, x, y in [
                ("yellow", 1.1585850906806208, 0.5858668471046538),
                ("green", 0.5006681912111692, 1.1081965978158717),
                ("brown", 0.889, 0.737),
                ("red10", 0.04835059145122491, 1.5216432468860084),
                ("cue", 1.0464233904627624, 0.6547185658932425),
                ("black", 1.181, 0.737),
                ("blue", 0.02870954134938064, 1.0094366369908871),
                ("pink", 0.889, 3.245),
            ]
        ),
        stroke=34,
    )


def parent(p, s):
    return p.evaluate(
        s,
        Shot(
            246.67438514466332,
            1.22822502584531,
            side=0.2,
            target_id="red10",
            intent="escape",
            technique="1_rail_escape_feedback",
        ),
    )


def test_budget_opt_in_and_forwarding():
    assert SearchConfig().safety_review_budget == 0
    assert (
        search_options(SearchConfig(safety_review_budget=72))["safety_review_budget"]
        == 72
    )
    for n in [-1, 129, True, 4.5]:
        with pytest.raises(ValueError):
            SearchConfig(safety_review_budget=n)


@pytest.mark.integration
@pytest.mark.parametrize("gap", [0.054, 0.16, 0.33])
def test_near_and_separated_plant_is_confirmed_by_physics(gap):
    p = planner()
    result = review.probe_reply(p, two_red(gap), 4)
    assert result["scoring"] is True and result["shot"]["intent"] == "plant"
    assert result["first"] == ["red1"] and result["potted"] == ["red2"]
    assert 1 <= result["attempts"] <= 4


@pytest.mark.integration
def test_one_rail_not_misclassified_as_safe():
    p = planner()
    s = trapped()
    c = parent(p, s)
    assert c.tactics["defense"]["opponent_reply_threat"] == 0
    result = review.probe_reply(p, c.transition.state, 2)
    assert result["scoring"] and result["banked"]
    assert result["shot"]["intent"] == "bank" and result["potted"] == ["red10"]


def test_unknown_is_never_a_scoring_or_safe_label():
    p = planner()

    def fail(*args, **kw):
        raise SimulationFailure("test")

    p.simulator = NS(simulate=fail)
    assert review.probe_reply(p, two_red(), 0)["scoring"] is None
    info = review.probe_reply(p, two_red(), 1)
    assert info["errors"] == info["attempts"] == 1 and info["scoring"] is None
    assert review.probe_reply(p, replace(two_red(), free_ball=True), 4)["attempts"] == 0


def test_disabled_mixed_goal_and_referee_do_not_change_actions():
    p = planner()
    s = trapped()
    original = [parent(p, s)]
    for st, seq, kw in [
        (s, original * 2, {}),
        (s, original, {"noise": False}),
        (s, original, {"goal": (0.8, 0.9)}),
        (replace(s, stroke=0), original, {}),
        (replace(s, cue_in_hand=True), original, {}),
        (replace(s, free_ball=True), original, {}),
        (replace(s, pending_choices=("accept",)), original, {}),
    ]:
        selected, info = review.review_defense(p, st, seq, seq, **kw)
        assert selected is seq and not info["calls"] and not info["changed"]
    attack = NS(
        shot=Shot(0, 1, target_id="red1", intent="attack"),
        transition=NS(points=1, foul_points=0),
    )
    assert review.review_defense(p, s, [], [attack])[1]["calls"] == 0
    assert review.review_defense(planner(0), s, [], original)[0] is original


@pytest.mark.integration
def test_review_exhaustion_returns_original_and_respects_external_budget():
    p = planner(4)
    s = trapped()
    c = parent(p, s)
    with budget_scope(PlanningBudget(float("inf"))) as budget:
        result, info = review.review_defense(p, s, [], [c])
        assert result == [c] and not info["changed"]
        assert 0 < budget.snapshot()["total_calls"] <= info["calls"] <= 4
    with budget_scope(PlanningBudget(float("inf"), max_physics_calls=1)) as budget:
        with pytest.raises(PlanningStopped, match="physics_call_budget"):
            review.review_defense(planner(), s, [], [c])
        assert budget.snapshot()["blocked_calls"] == 1


@pytest.mark.integration
def test_adjustment_has_independent_confirmation_and_no_observer_leak():
    p = planner()
    s = trapped()
    c = parent(p, s)
    p.on_candidate = lambda *args: pytest.fail("unverified option was published")
    with budget_scope(PlanningBudget(float("inf"))) as budget:
        result, info = review.review_defense(p, s, [], [c])
    assert info["changed"] and info["source"] == "new"
    assert (
        budget.snapshot()["total_calls"]
        <= info["calls"]
        <= p.search.safety_review_budget
    )
    assert (
        info["confirmation"]["samples"] == 32 and info["confirmation"]["legal_any"] == 1
    )
    assert info["confirmation"]["simulation_error"] == 0
    assert result[0].shot != c.shot and review._handover(s, result[0])
    assert result[0].tactics["reviewed_defense"]["reply_evidence"] == "unknown"


@pytest.mark.parametrize(
    "status",
    [
        "rejected_observed",
        "duplicate_control_budget_excluded",
        "unconfirmed_budget_excluded",
    ],
)
def test_excluded_escape_cannot_be_reinstated(monkeypatch, status):
    from snooker_ai import escape_control, placement

    p = planner()
    c = NS(
        transition=NS(foul_points=0),
        tactics={
            "escape_control": {
                "rails": 1,
                "quality": 4.0,
                "legal_any": 1.0,
                "mean_reply_attack_prior": 0.0,
                "simulation_error": 0,
            },
            "execution_screen": {"decision": status},
        },
    )
    selected = NS(tactics={})
    monkeypatch.setattr(
        placement, "ensure_hand_evidence", lambda p, s, rows, *args, **kw: rows
    )
    monkeypatch.setattr(
        placement, "prefer_in_hand_attacks", lambda rows, *args, **kw: rows
    )
    monkeypatch.setattr(
        escape_control, "ensure_escape_evidence", lambda p, s, rows, *args, **kw: rows
    )
    assert p.apply_preferences(two_red(), [selected], pool=[c, selected]) == [selected]
