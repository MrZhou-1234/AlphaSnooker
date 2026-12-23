"""Regression tests for the optional paired defensive veto."""

from dataclasses import replace

import pytest

from snooker_ai import safety_review as review
from snooker_ai.model import Ball, Shot, State, load_config
from snooker_ai.physics import SimulationFailure
from snooker_ai.planner import Planner
from snooker_ai.planning_budget import PlanningBudget, PlanningStopped, budget_scope


def long_escape():
    from pathlib import Path

    t, p, u, g = load_config(
        Path(__file__).resolve().parents[1] / "configs/game_v5_safety_review.json"
    )
    planner = Planner(t, p, u, replace(g, seed=831753141))
    colours = dict(t.spots)
    colours["brown"] = (0.7004326917357308, 0.9195710691556337)
    balls = [Ball(k, k, *map(float, xy)) for k, xy in colours.items()]
    balls.extend(
        [
            Ball("red1", "red", 1.008995064135695, 2.3549948362936637),
            Ball("cue", "white", 0.7731463405263798, 0.7726841928645904),
        ]
    )
    s = State(tuple(balls), scores=(42, 39), player=1, stroke=21)
    a = Shot(
        82.06935966280301,
        0.9805600138704484,
        side=-0.37,
        top=-0.03,
        elevation_deg=10.0,
        target_id="red1",
        intent="escape",
        technique="swerve_safe_margin",
        contact_sequence=("red1",),
    )
    return planner, s, a, replace(a, cue_speed_mps=1.0543656063123101)


@pytest.mark.integration
def test_lost_cover_long_013():
    planner, s, a, b = long_escape()
    with budget_scope(PlanningBudget(float("inf"))) as meter:
        out = review.compare_defenses(planner, s, a, b, 22)
    assert out["reason"] == "lost_cover"
    assert out["original"]["snookers"] == 3
    assert out["alternative"]["snookers"] < 3
    assert len(out["pairs"]) == 3
    assert meter.snapshot()["total_calls"] <= out["calls"] <= 22


@pytest.mark.integration
def test_same_shot_never_wins_due_to_new_noise():
    planner, s, a, _ = long_escape()
    out = review.compare_defenses(planner, s, a, a, 24)
    assert len(out["pairs"]) == 4
    assert all(pair["original"] == pair["alternative"] for pair in out["pairs"])
    assert out["reason"] != "accepted"


@pytest.mark.integration
def test_paired_budget_never_overrides_global_stop():
    planner, s, a, b = long_escape()
    out = review.compare_defenses(planner, s, a, b, 11)
    assert out["reason"] == "insufficient_pair_budget"
    assert out["calls"] == 0
    short = review.compare_defenses(planner, s, a, b, 17)
    assert short["probe_limit"] == 1 and len(short["pairs"]) == 4 and short["calls"] <= 17
    with budget_scope(PlanningBudget(float("inf"), max_physics_calls=1)):
        with pytest.raises(PlanningStopped):
            review.compare_defenses(planner, s, a, b, 24)


def test_failed_execution_is_unknown(monkeypatch):
    planner, s, a, b = long_escape()

    def fail(*args, **kwargs):
        raise SimulationFailure("injected")

    monkeypatch.setattr(planner.simulator, "simulate", fail)
    out = review.compare_defenses(planner, s, a, b, 24)
    assert out["reason"] == "unknown_pair"
    assert not out["pairs"]


def decision(before, after, pairs=None):
    empty = {
        "snookers": 0,
        "blocked_centre": 0,
        "own_points": 0,
        "exposed": 0,
        "pots_found": 0,
        "easy": 0,
        "fouls": 0,
        "unsupported": 0,
    }
    return review._paired_decision(
        {
            "original": {**empty, **before},
            "alternative": {**empty, **after},
            "pairs": pairs or [{"original": {}, "alternative": {}} for _ in range(4)],
        }
    )


@pytest.mark.parametrize(
    ("after", "reason"),
    [
        ({"fouls": 1}, "alternative_foul"),
        ({"easy": 1}, "more_easy_replies"),
        ({"pots_found": 4}, "more_scoring_replies"),
        ({"unsupported": 1}, "unverified_leave"),
        ({"exposed": 3}, "frequent_exposure"),
        ({"exposed": 1, "pots_found": 1}, "accepted"),
    ],
)
def test_veto_conditions(after, reason):
    assert decision({"exposed": 3, "pots_found": 3}, after) == reason


def test_same_risk_needs_evidence_of_improved_cover():
    assert decision({}, {}) == "no_paired_gain"
    improved = [{"original": {}, "alternative": {}, "more_separation": True} for _ in range(4)]
    assert decision({}, {}, improved) == "accepted"
    improved[0]["more_separation"] = False
    assert decision({}, {}, improved) == "no_paired_gain"
    assert decision({}, {"blocked_centre": 2, "snookers": 2}) == "accepted"


def test_own_pot_only_protects_the_same_trial():
    before = {"snookers": 2, "exposed": 2}
    after = {"own_points": 1}
    pairs = [
        {"original": {"snookers": int(i < 2)}, "alternative": {"own_points": int(i == 2)}}
        for i in range(4)
    ]
    assert decision(before, after, pairs) == "lost_cover"
    pairs[1]["alternative"], pairs[2]["alternative"] = (
        pairs[2]["alternative"],
        pairs[1]["alternative"],
    )
    assert decision(before, after, pairs) == "accepted"
