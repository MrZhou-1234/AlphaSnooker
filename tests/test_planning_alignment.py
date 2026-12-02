"""Shared training/game candidate quality, compatibility and bounded search."""
import json
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from snooker_ai.cueing import make_executable
from snooker_ai.game_shot_quality import annotate_plan
from snooker_ai.geometry import _proposals_one
from snooker_ai.model import (
    Ball,
    Outcome,
    PhysicsConfig,
    SearchConfig,
    Shot,
    State,
    TableConfig,
    UncertaintyConfig,
)
from snooker_ai.planner import Candidate, Planner
from snooker_ai.quality_screen import screen_candidate_quality
from snooker_ai.route_quality import route_diagnostics
from snooker_ai.shot_quality import (
    CORNER_SAMPLES,
    PLANNING_VERSION,
    reserve_defense_candidates,
    reserve_spin_candidates,
    transition_position_bonus,
)
from snooker_ai.shot_seeds import spin_variations

T, P, U = TableConfig(), PhysicsConfig(), UncertaintyConfig()


def state():
    return State((Ball("cue", "white", .85, T.length/2),
                  Ball("red1", "red", 1.25, T.length/2), Ball("black", "black", .889, 2.9)))


def candidate(*, velocity=None, side="left", value=1, scoring=1, target="red1", pocket="lb"):
    events = [{"type": "ball_ball", "ids": ["cue", target], "time": .1}]
    if velocity is not None:
        events.append({"type": "ball_linear_cushion", "ids": ["red1", "rail"], "time": .2,
                       "cushion_side": side, "velocity_before_mps": velocity})
    if scoring:
        events.append({"type": "ball_pocket", "ids": ["red1", pocket], "time": .3})
    outcome = Outcome({}, events=events)
    after = replace(state(), phase="colour")
    transition = SimpleNamespace(points=scoring, foul_points=0, kept_turn=bool(scoring), state=after)
    return Candidate(Shot(0, 1, target_id=target, pocket_id=pocket,
                          intent="bank" if velocity else "attack" if scoring else "safety"),
                     outcome, transition, value,
                     tactics={"nominal_route": route_diagnostics(outcome, target)})


def planner():
    return Planner(search=SearchConfig(cem_iterations=0, directed_safety=False,
                                      simple_attack_priority=False))


@pytest.mark.parametrize("risk_k", [0, 2])
@pytest.mark.parametrize("noise", [False, True])
def test_fast_adjacent_rail_pot_is_removed_before_network_selection(monkeypatch, risk_k, noise):
    p = planner()
    suspect, safe = candidate(velocity=(.03, -.9), value=10), candidate(scoring=0)
    monkeypatch.setattr(p, "candidates", lambda s: [suspect, safe])
    choices = p.policy_candidates(state(), 8, risk_top_k=risk_k, risk_samples=0, noise=noise)
    assert choices == [safe]
    assert not suspect.tactics["quality_screen"]["eligible"]
    assert p.last_candidate_diagnostics["quality_corner_simulations"] == 0
    assert p.last_candidate_diagnostics["planning_version"] == PLANNING_VERSION


@pytest.mark.parametrize("success_rate,foul_rate,eligible", [(1, 0, True), (.75, 0, False), (1, .01, False)])
def test_slow_corner_route_uses_same_threshold_as_game(monkeypatch, success_rate, foul_rate, eligible):
    import snooker_ai.quality_screen as screen

    c, safe, p = candidate(velocity=(.01, -.15)), candidate(scoring=0), planner()
    risk = {"samples": CORNER_SAMPLES, "legal_scoring_rate": success_rate,
            "foul_or_failure_rate": foul_rate, "simulation_failures": 0}
    monkeypatch.setattr(screen, "_corner_trials", lambda *args: risk)
    selected = screen_candidate_quality(p, state(), [c, safe])
    plan = {"shot": asdict(c.shot), "nominal": {"points": 1, "foul_points": 0,
            "events": c.outcome.events}, "robustness": risk}
    annotate_plan(plan, state(), T, P, U)
    assert (c in selected) == plan["automatic_eligible"] == eligible
    assert p.last_candidate_diagnostics["quality_corner_simulations"] == CORNER_SAMPLES


def test_corner_checks_have_global_per_decision_cap(monkeypatch):
    import snooker_ai.quality_screen as screen

    calls = []
    def trials(*args):
        calls.append(args)
        return {"samples": CORNER_SAMPLES, "legal_scoring_rate": 1,
                "foul_or_failure_rate": 0, "simulation_failures": 0}
    monkeypatch.setattr(screen, "_corner_trials", trials)
    options = [candidate(velocity=(.01, -.15), value=i) for i in range(6)]
    p = planner()
    selected = screen_candidate_quality(p, state(), options)
    assert len(calls) == len(selected) == 2
    assert p.last_candidate_diagnostics["quality_corner_simulations"] == 24
    assert len(p.last_candidate_diagnostics["quality_corner_reasons"]) == 4


def test_cross_table_bank_is_retained_without_adjacent_corner_gate():
    c, p = candidate(velocity=(.5, .1), side="right"), planner()
    assert screen_candidate_quality(p, state(), [c], noise=False) == [c]
    assert "quality_screen" not in c.tactics


def test_a_plant_checks_actual_potted_second_red():
    c, safe, p = candidate(velocity=(.03, -.9), target="red2"), candidate(scoring=0), planner()
    assert not c.tactics["nominal_route"]["target_potted"]
    assert screen_candidate_quality(p, state(), [c, safe]) == [safe]
    assert c.tactics["potted_routes"]["red1"]["same_side_cushion_before_corner_pot"]


def test_no_noise_is_not_treated_as_noisy_corner_evidence():
    c, safe, p = candidate(velocity=(.01, -.15)), candidate(scoring=0), planner()
    assert screen_candidate_quality(p, state(), [c, safe], noise=False) == [safe]
    assert c.tactics["quality_screen"]["samples"] == 0


def test_rejected_route_is_not_restored_when_no_alternative_exists(monkeypatch):
    import snooker_ai.quality_screen as screen

    c, p = candidate(velocity=(.1, -1)), planner()
    monkeypatch.setattr(screen, "generate_candidates", lambda *args: [])
    recovered = screen_candidate_quality(p, state(), [c])
    assert recovered and all(item is not c for item in recovered)
    assert all(not screen.candidate_corner_routes(item) for item in recovered)
    assert not c.tactics["quality_screen"]["eligible"]


def test_spin_variations_do_not_compensate_a_side_spin_parent_twice():
    base = Shot(20, 1, target_id="red1")
    first = list(spin_variations(base, P, offsets=(0,)))
    assert first[2].side < 0 and first[3].side > 0
    repeated = list(spin_variations(first[2], P, offsets=(0,)))
    assert repeated[0].phi_deg == pytest.approx(base.phi_deg)
    assert repeated[2].phi_deg == pytest.approx(first[2].phi_deg)


def test_candidate_slate_reserves_spin_options_without_removing_only_defense():
    centres = [candidate(value=10-i*.1) for i in range(5)]
    defense = candidate(scoring=0, value=3)
    variants = []
    for top, side in ((-.35, 0), (.35, 0), (.1, -.25), (.1, .25)):
        c = candidate(value=9)
        c.shot = replace(c.shot, top=top, side=side)
        variants.append(c)
    selected = reserve_spin_candidates([*centres, *variants, defense], [*centres, defense])
    assert any(c is defense for c in selected)
    assert any(c is centres[0] for c in selected)
    assert all(any(c is v for c in selected) for v in variants)


def test_defensive_draw_does_not_hide_scoring_draw_when_slate_is_defense_heavy():
    centre=candidate(value=1)
    draw=candidate(value=.9);draw.shot=replace(draw.shot,top=-.35)
    defenses=[candidate(scoring=0,value=5-i*.1) for i in range(5)]
    for defense in defenses:
        defense.shot=replace(defense.shot,top=-.4)
    selected=reserve_spin_candidates([*defenses,centre,draw],[*defenses,centre])
    assert any(c is draw for c in selected)
    assert any(c is centre for c in selected)
    assert any(c is defenses[0] for c in selected)
    assert any(not c.transition.points for c in selected)
    assert len(selected)==6


def test_candidate_slate_reserves_distinct_defensive_landing_regions():
    attacks = [candidate(value=10-i) for i in range(6)]
    defenses = []
    for x, y in ((.1, .2), (1.6, .2), (.12, .21)):
        c = candidate(value=1, scoring=0)
        c.transition.state = replace(state(), balls=tuple(
            replace(b, x=x, y=y) if b.id == "cue" else b for b in state().balls))
        c.tactics["defense"] = {"defensive_separation_value": 3}
        defenses.append(c)
    selected = reserve_defense_candidates([*attacks, *defenses], attacks)
    assert any(c is defenses[0] for c in selected)
    assert any(c is defenses[1] for c in selected)
    assert any(c is attacks[0] for c in selected)


def test_position_prior_is_bounded_and_not_awarded_after_a_turn_change():
    before = state()
    good = State((Ball("cue", "white", .889, 2.3), Ball("black", "black", .889, 3.245)),
                 phase="clearance", clearance_on="black")
    bad = replace(good, balls=(Ball("cue", "white", .889, 3.185), good.by_id["black"]))
    tr = SimpleNamespace(points=1, foul_points=0, kept_turn=True, state=good)
    high = transition_position_bonus(before, tr, T, P, U)
    tr.state = bad
    low = transition_position_bonus(before, tr, T, P, U)
    assert -1 <= low < high <= 1
    tr.state = replace(good, player=1)
    assert transition_position_bonus(before, tr, T, P, U) == 0


def test_defaults_and_opt_outs_align_training_and_search():
    from snooker_ai.train import parser as ppo_parser
    from snooker_ai.train_q import parser as q_parser

    assert SearchConfig().directed_safety and SearchConfig().simple_attack_priority
    for parser in (ppo_parser(), q_parser()):
        args = parser.parse_args([])
        assert args.directed_safety and args.simple_attack_priority
        args = parser.parse_args(["--no-directed-safety", "--no-simple-attack-priority"])
        assert not args.directed_safety and not args.simple_attack_priority


@pytest.mark.integration
def test_physical_nominal_corner_pot_is_rejected_before_training_policy(monkeypatch):
    data = json.loads((Path(__file__).parent/"fixtures/same_side_corner.json").read_text())
    s, p = State.from_dict(data["state"]), planner()
    c = p.evaluate(s, Shot(**data["fast_shot"]))
    assert c is not None and c.transition.points
    assert c.tactics["nominal_route"]["same_side_cushion_before_corner_pot"]
    safe = p.evaluate(s, Shot(267, .3, target_id="red1", intent="safety"))
    assert safe is not None and not safe.transition.foul_points
    monkeypatch.setattr(p, "candidates", lambda _: [c, safe])
    selected = p.policy_candidates(s, 8, risk_top_k=0)
    assert c not in selected


@pytest.mark.integration
def test_training_proposals_share_sufficient_speed_and_compensated_spin():
    p, s = planner(), state()
    shots, _, _ = _proposals_one(s, T, P)
    direct = [a for a in shots if a.target_id == "red1" and a.pocket_id == "rc"]
    assert direct and max(a.cue_speed_mps for a in direct) > 1
    executable = [a for shot in direct if (a := make_executable(s, shot, T, P)) is not None]
    results = [p.evaluate(s, a) for a in executable]
    pots = [c for c in results if c and c.transition.points and not c.transition.foul_points]
    assert any(c.shot.side < 0 for c in pots) and any(c.shot.side > 0 for c in pots)
    assert any(c.shot.top < 0 for c in pots) and any(c.shot.top > 0 for c in pots)
    assert any("position" in c.tactics for c in pots)


@pytest.mark.integration
def test_training_observation_uses_common_planner_with_current_feature_shape():
    from snooker_ai.environment import SelfPlayEnv
    from snooker_ai.features import CANDIDATE_DIM, FEATURE_VERSION

    env = SelfPlayEnv(stage="one_red", max_candidates=12, search_iterations=0,
                      domain_randomization=False)
    env.state = state()
    obs = env.prepare()
    assert obs["candidates"].shape == (12, CANDIDATE_DIM)
    assert FEATURE_VERSION == 4
    assert env.candidate_diagnostics["planning_version"] == PLANNING_VERSION
    assert 0 < env.candidate_diagnostics["directed_safety_evaluated"] <= 24
    assert env.candidate_diagnostics["spin_refinement_simulations"] <= 8
    assert np.isfinite(obs["candidates"]).all()
    assert any(c.tactics.get("position") for c in env.candidates)


@pytest.mark.integration
def test_reply_probes_also_pass_through_common_route_gate():
    p = planner()
    options = p.reply_candidates(state(), 12)
    assert options and p.last_candidate_diagnostics["planning_version"] == PLANNING_VERSION
    assert all(c.tactics.get("quality_screen", {}).get("eligible", True) for c in options)


@pytest.mark.integration
def test_full_search_rechecks_corner_evidence_and_does_not_restore_failed_finalist(monkeypatch):
    import snooker_ai.planner as planning
    import snooker_ai.quality_screen as screen
    from snooker_ai.physics import SimulationFailure

    data = json.loads((Path(__file__).parent/"fixtures/same_side_corner.json").read_text())
    s, p = State.from_dict(data["state"]), planner()
    p.search = replace(p.search, response_depth=0, robust_top_k=1, robust_samples=1)
    c = p.evaluate(s, Shot(**data["slow_shot"]))
    assert c is not None and c.transition.points
    monkeypatch.setattr(p, "candidates", lambda *args: [c])
    monkeypatch.setattr(screen, "_corner_trials", lambda *args: {
        "samples": 12, "legal_scoring_rate": 1, "foul_or_failure_rate": 0,
        "simulation_failures": 0})
    # The separate final check sees a different execution; it must reject its
    # failed finalist instead of restoring it just to produce a recommendation.
    monkeypatch.setattr(planning, "sample_execution_shot", lambda *args, **kwargs:
        (Shot(90, .3, target_id="red1", elevation_deg=5), {}))
    with pytest.raises(SimulationFailure, match="Finalists failed"):
        p.plan(s)
