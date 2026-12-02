import json
import threading
import time
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from snooker_ai.cueing import make_executable
from snooker_ai.game_shot_quality import annotate_plan, continuation_profile, recommendation_rank
from snooker_ai.model import (
    Ball,
    PhysicsConfig,
    SearchConfig,
    Shot,
    State,
    TableConfig,
    UncertaintyConfig,
)
from snooker_ai.physics import PooltoolSimulator
from snooker_ai.planner import Planner
from snooker_ai.planning_budget import (
    PlanningBudget,
    PlanningStopped,
    budget_scope,
    check_planning_budget,
)
from snooker_ai.progressive_planner import candidate_preview, seed_shots, verify_option
from snooker_ai.route_quality import route_diagnostics
from snooker_ai.rules import adjudicate

T, P, U = TableConfig(), PhysicsConfig(), UncertaintyConfig()


def collision(side="left", velocity=(.7, 1.6)):
    return {"type": "ball_linear_cushion", "ids": ["red1", "rail"], "time": .2,
            "cushion_side": side, "velocity_before_mps": velocity, "position_m": [.02625, .4]}


def events(contact, pocket="lb"):
    return [{"type": "ball_ball", "ids": ["cue", "red1"], "time": .1}, contact,
            {"type": "ball_pocket", "ids": ["red1", pocket], "time": .3}]


def option(contact=None, samples=12, rate=1.0, foul=0.0):
    return {"shot": asdict(Shot(20, 1, target_id="red1", pocket_id="lb", intent="bank")),
            "nominal": {"points": 1, "foul_points": 0,
                        "events": events(contact or collision())},
            "robustness": {"samples": samples, "legal_scoring_rate": rate,
                           "foul_or_failure_rate": foul},
            "executable_recommendation": True}


@pytest.mark.parametrize("pocket,side", [("lb", "left"), ("lb", "bottom"),
    ("rb", "right"), ("rb", "bottom"), ("lt", "left"), ("lt", "top"),
    ("rt", "right"), ("rt", "top")])
def test_corner_adjacent_rail_is_identified_for_all_four_corners(pocket, side):
    outcome = SimpleNamespace(events=events(collision(side), pocket))
    route = route_diagnostics(outcome, "red1")
    assert route["same_side_cushion_before_corner_pot"]
    assert route["same_side_contact_speed_mps"] > .45


def test_ordinary_bank_and_middle_pocket_are_not_confused_with_adjacent_corner_route():
    for pocket in ("lb", "rc"):
        route = route_diagnostics(SimpleNamespace(events=events(collision("right"), pocket)), "red1")
        assert not route["same_side_cushion_before_corner_pot"]


def test_contact_after_pot_or_by_another_ball_does_not_trigger_route_guard():
    contact = collision()
    contact["time"] = .4
    route = route_diagnostics(SimpleNamespace(events=events(contact)), "red1")
    assert not route["same_side_cushion_before_corner_pot"]
    contact["time"], contact["ids"] = .2, ["cue", "rail"]
    route = route_diagnostics(SimpleNamespace(events=events(contact)), "red1")
    assert not route["same_side_cushion_before_corner_pot"]


def test_corner_jaw_on_the_adjacent_rail_also_requires_careful_verification():
    contact = collision()
    contact.update(type="ball_circular_cushion", cushion_corner="lb")
    plan = annotate_plan(option(contact), None, T, P, U)
    route=plan["tactical_decision"]["selected"]["nominal_route"]
    assert route["target_jaw_before_pot"]
    assert not route["same_side_cushion_before_corner_pot"]
    assert not route["target_rail_before_pot"]


def test_a_plant_checks_the_potted_ball_not_just_the_nominated_first_contact():
    plan = option()
    plan["shot"].update(target_id="red2", intent="plant")
    plan["nominal"]["events"][0]["ids"] = ["cue", "red2"]
    annotate_plan(plan, None, T, P, U)
    assert not plan["tactical_decision"]["selected"]["nominal_route"]["target_potted"]
    assert plan["tactical_decision"]["selected"]["potted_routes"]["red1"]["same_side_cushion_before_corner_pot"]
    assert not plan["automatic_eligible"]


def test_fast_or_steep_adjacent_corner_route_is_not_auto_eligible_even_after_lucky_pots():
    plan = annotate_plan(option(), None, T, P, U)
    assert not plan["automatic_eligible"]
    assert "same_side_corner_contact_outside_conservative_envelope" in plan["automatic_rejection_reasons"]


@pytest.mark.parametrize("samples,rate,foul,allowed", [(2, 1, 0, False), (12, .5, 0, False),
    (12, 1, .1, False), (12, 1, 0, True)])
def test_slow_graze_needs_stronger_execution_evidence(samples, rate, foul, allowed):
    plan = annotate_plan(option(collision(velocity=(.01, -.15)), samples, rate, foul), None, T, P, U)
    assert plan["automatic_eligible"] is allowed


def test_ordinary_verified_bank_remains_available():
    plan = annotate_plan(option(collision("right"), samples=4, rate=.75), None, T, P, U)
    assert plan["automatic_eligible"]


def test_equal_pot_values_prefer_comfortable_next_shot_but_keep_learned_value_relevant():
    comfortable = {"robustness": {"samples": 4, "foul_or_failure_rate": 0, "robust_score": 3},
                   "tactical_decision": {"selected": {"position": {"comfort_score": .9}}}}
    awkward = {"robustness": {"samples": 4, "foul_or_failure_rate": 0, "robust_score": 3},
               "tactical_decision": {"selected": {"position": {"comfort_score": .1}}}}
    assert recommendation_rank(comfortable) > recommendation_rank(awkward)
    awkward["robustness"]["robust_score"] = 10
    assert recommendation_rank(awkward) > recommendation_rank(comfortable)


def test_position_profile_penalizes_long_and_cramped_following_strokes():
    black = Ball("black", "black", .889, 3.245)
    def profile(x, y):
        state = State((Ball("cue", "white", x, y), black), phase="clearance", clearance_on="black")
        return continuation_profile(state, T, P, U)
    normal, long, cramped = profile(.889, 2.3), profile(1.7, .12), profile(.889, 3.185)
    assert normal["comfort_score"] > long["comfort_score"]
    assert normal["comfort_score"] > cramped["comfort_score"]
    assert normal["options"][0]["cue_distance_m"] > .2


def simple_state():
    return State((Ball("cue", "white", .85, T.length/2),
                  Ball("red1", "red", 1.25, T.length/2), Ball("black", "black", .889, 2.9)))


def test_first_attack_proposals_cover_draw_follow_and_both_sides():
    budget = PlanningBudget(time.monotonic()+30)
    generator = seed_shots(simple_state(), T, P, True, budget)
    first = [next(generator) for _ in range(5)]
    assert {shot.intent for shot in first} == {"attack"}
    assert any(shot.top < 0 for shot in first) and any(shot.top > 0 for shot in first)
    assert any(shot.side < 0 for shot in first) and any(shot.side > 0 for shot in first)
    assert first[3].phi_deg != first[0].phi_deg  # side-spin squirt compensation
    for shot in first:
        shot.validate(P)


@pytest.mark.integration
def test_real_cushion_events_supply_contact_geometry_and_velocity():
    state = State((Ball("cue", "white", .8, 1), Ball("red1", "red", .5, 2.7)))
    shot = make_executable(state, Shot(0, 1.3, target_id="red1"), T, P)
    outcome = PooltoolSimulator().simulate(state, shot)
    contacts = [e for e in outcome.events if "linear_cushion" in e["type"]]
    assert contacts and contacts[0]["cushion_side"] == "right"
    assert contacts[0]["position_m"][0] == pytest.approx(T.width-P.radius, abs=1e-6)
    assert contacts[0]["velocity_before_mps"][0] > 0


@pytest.mark.integration
def test_spin_proposals_are_physically_evaluated_and_move_the_cue_differently():
    state = simple_state()
    planner = Planner(search=replace(SearchConfig.quick(), robust_samples=2),
                      budget=PlanningBudget(time.monotonic()+30))
    budget = PlanningBudget(time.monotonic()+30)
    generator = seed_shots(state, T, P, True, budget)
    results = []
    for _ in range(5):
        candidate, plan = candidate_preview(planner, state, next(generator))
        if candidate:
            results.append((candidate, plan))
    assert len(results) >= 3
    assert any(c.shot.top > 0 for c, _ in results)
    assert any(c.shot.top < 0 for c, _ in results)
    assert any(c.shot.side for c, _ in results)
    landings = [plan["nominal"]["cue_destination_m"] for _, plan in results]
    assert max(p[0] for p in landings)-min(p[0] for p in landings) > .03
    assert all(not plan["automatic_eligible"] for _, plan in results)  # early previews await execution checks


@pytest.mark.integration
def test_risk_refinement_keeps_network_estimate_and_reports_next_shot_quality():
    planner = Planner(search=replace(SearchConfig.quick(), robust_samples=2),
                      budget=PlanningBudget(time.monotonic()+30))
    state = simple_state()
    centre = next(seed_shots(state, T, P, True, PlanningBudget(time.monotonic()+30)))
    candidate, plan = candidate_preview(planner, state, centre)
    assert candidate is not None
    baseline = verify_option(planner, state, candidate, plan, 123)
    candidate.tactics["learned_value_bonus"] = 2.5
    learned = verify_option(planner, state, candidate, plan, 123)
    assert learned["robustness"]["robust_score"]-baseline["robustness"]["robust_score"] == pytest.approx(2.5)
    assert "mean_next_comfort_given_score" in learned["tactical_decision"]["selected"]
    assert learned["tactical_decision"]["selected"]["position"]["options"]
    assert learned["automatic_eligible"]


@pytest.mark.integration
def test_legal_underhit_is_not_relabelled_as_a_useful_attack():
    state = State((Ball("cue", "white", 1.2, T.length/2),
                  Ball("red1", "red", 1.36, T.length/2), Ball("black", "black", .5, 2.9)))
    shot = Shot(0, .30, target_id="red1", pocket_id="rc", intent="attack")
    shot = make_executable(state, shot, T, P)
    planner = Planner(budget=PlanningBudget(time.monotonic()+30))
    outcome = planner.simulator.simulate(state, shot)
    tr = adjudicate(state, shot, outcome, T, P)
    assert not tr.points and not tr.foul_points
    candidate, plan = candidate_preview(planner, state, shot)
    assert candidate is None and plan is None


@pytest.mark.integration
def test_real_same_side_corner_nominal_pot_cannot_bypass_autoplay_guard():
    fixture = json.loads((Path(__file__).parent/"fixtures/same_side_corner.json").read_text())
    state = State.from_dict(fixture["state"])
    planner = Planner(search=replace(SearchConfig.quick(), robust_samples=2),
                      budget=PlanningBudget(time.monotonic()+30))
    slow, _ = candidate_preview(planner, state, Shot(**fixture["slow_shot"]))
    assert slow.transition.points == 1 and slow.tactics["nominal_route"]["same_side_slow_graze"]
    fast, plan = candidate_preview(planner, state, Shot(**fixture["fast_shot"]))
    assert fast.transition.points == 1  # physics still accepts the nominal pot
    assert not fast.tactics["nominal_route"]["same_side_slow_graze"]
    checked = verify_option(planner, state, fast, plan, 123)
    assert checked["robustness"]["samples"] == 12
    assert not checked["automatic_eligible"]


def test_cue_geometry_loops_obey_cancellation_without_leaking_into_offline_search(monkeypatch):
    from snooker_ai import cueing

    cancelled = threading.Event()
    count = [0]
    def blocked(*_):
        count[0] += 1
        if count[0] == 3:
            cancelled.set()
        return SimpleNamespace(feasible=False)
    monkeypatch.setattr(cueing, "assess_cueing", blocked)
    with pytest.raises(PlanningStopped, match="cancelled"):
        with budget_scope(PlanningBudget(time.monotonic()+30, cancelled)):
            make_executable(simple_state(), Shot(0, 1), T, P)
    assert count[0] == 3
    check_planning_budget()  # returning/raising restores the unbounded offline scope
