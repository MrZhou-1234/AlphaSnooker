"""No empty action mask after conservative route rejection; retain honest outcomes."""
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from snooker_ai.cueing import make_executable
from snooker_ai.environment import SelfPlayEnv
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
from snooker_ai.physics import PooltoolSimulator, SimulationFailure
from snooker_ai.planner import Candidate, Planner
from snooker_ai.planning_budget import PlanningBudget, PlanningStopped
from snooker_ai.quality_screen import (
    RECOVERY_REVISION,
    RECOVERY_TOTAL_LIMIT,
    _balanced_recovery,
    candidate_corner_routes,
    screen_candidate_quality,
)

T, P = TableConfig(), PhysicsConfig()


def state():
    return State((Ball("cue", "white", .85, T.length/2), Ball("red1", "red", 1.25, T.length/2),
                  Ball("black", "black", .889, 2.9)))


def blocked_candidate():
    route = {"same_side_cushion_before_corner_pot": True, "same_side_slow_graze": False}
    return Candidate(Shot(0, 1, target_id="red1", pocket_id="rb", intent="bank"), Outcome({}),
        SimpleNamespace(points=1, foul_points=0), 10,
        tactics={"nominal_route": route, "potted_routes": {"red1": route}})


def fake_result(shot, foul=0):
    return Candidate(shot, Outcome({}), SimpleNamespace(points=0, foul_points=foul),
                     -float(foul), tactics={"nominal_route": {}})


def test_recovery_interleaves_tactical_families():
    shots = [Shot(i, .5, intent="attack") for i in range(80)]
    escape = Shot(90, .6, intent="escape")
    ordered = list(_balanced_recovery([*shots, escape]))
    assert ordered[0] is escape and set(ordered) == set([*shots, escape])


def test_late_legal_escape_is_not_starved_by_a_long_attack_prefix(monkeypatch):
    import snooker_ai.quality_screen as screen

    p = Planner()
    attacks = [Shot(1+i, .6, target_id="red1", intent="attack") for i in range(80)]
    escape = Shot(203, 1.2, target_id="red1", intent="escape")
    monkeypatch.setattr(screen, "generate_candidates", lambda *args: [*attacks, escape])
    monkeypatch.setattr(screen, "make_executable", lambda s, a, *args: a)
    monkeypatch.setattr(p, "evaluate", lambda s, a: fake_result(a, 0 if a is escape else 4))
    result = screen_candidate_quality(p, state(), [blocked_candidate()])
    assert result and all(c.shot is escape for c in result)
    assert p.last_candidate_diagnostics["quality_recovery_simulations"] <= 24
    assert not p.last_candidate_diagnostics["foul_fallback"]


def test_exhausted_search_returns_a_real_simulated_foul_not_a_rejected_pot(monkeypatch):
    import snooker_ai.quality_screen as screen

    p, banned = Planner(), blocked_candidate()
    attempts = [Shot(11, .3, target_id="red1"), Shot(12, .3, target_id="red1")]
    monkeypatch.setattr(screen, "generate_candidates", lambda *args: attempts)
    monkeypatch.setattr(screen, "_contact_attempts", lambda *args: [])
    monkeypatch.setattr(screen, "make_executable", lambda s, a, *args: a)
    monkeypatch.setattr(p, "evaluate", lambda s, a: fake_result(a, 7 if a is attempts[0] else 4))
    result = screen_candidate_quality(p, state(), [banned])
    assert len(result) == 1 and result[0].transition.foul_points == 4
    assert result[0].shot is attempts[1] and result[0] is not banned
    assert result[0].tactics["quality_recovery"]["legal"] is False
    assert p.last_candidate_diagnostics["quality_foul_fallback"]
    assert p.last_candidate_diagnostics["quality_recovery_exhausted"]
    assert p.last_candidate_diagnostics["foul_fallback"]
    assert p.last_candidate_diagnostics["quality_nominal_legal_candidates"] == 1


def test_numerical_failures_are_never_fabricated_as_rule_fouls(monkeypatch):
    import snooker_ai.quality_screen as screen

    p = Planner()
    attempts = [Shot(11, .3, target_id="red1")]
    monkeypatch.setattr(screen, "generate_candidates", lambda *args: attempts)
    monkeypatch.setattr(screen, "_contact_attempts", lambda *args: [])
    monkeypatch.setattr(screen, "make_executable", lambda s, a, *args: a)
    monkeypatch.setattr(p, "evaluate", lambda *args: None)
    with pytest.raises(SimulationFailure, match="physically executable recovery attempt"):
        screen_candidate_quality(p, state(), [blocked_candidate()])
    assert p.last_candidate_diagnostics["quality_recovery_failed_simulations"] == 1
    assert not p.last_candidate_diagnostics["quality_foul_fallback"]


def test_exhausted_recovery_is_bounded_and_counters_do_not_leak_to_next_position(monkeypatch):
    import snooker_ai.quality_screen as screen

    p = Planner()
    attempts = [Shot(i+1, .3, target_id="red1") for i in range(200)]
    monkeypatch.setattr(screen, "generate_candidates", lambda *args: attempts)
    monkeypatch.setattr(screen, "make_executable", lambda s, a, *args: a)
    monkeypatch.setattr(p, "evaluate", lambda s, a: fake_result(a, 4))
    result = screen_candidate_quality(p, state(), [blocked_candidate()])
    assert result and p.last_candidate_diagnostics["foul_fallback"]
    assert p.last_candidate_diagnostics["quality_recovery_simulations"] <= RECOVERY_TOTAL_LIMIT
    safe = fake_result(Shot(30, .6, target_id="red1"))
    assert screen_candidate_quality(p, state(), [safe]) == [safe]
    assert not p.last_candidate_diagnostics["quality_foul_fallback"]
    assert not p.last_candidate_diagnostics["quality_recovery_exhausted"]
    assert p.last_candidate_diagnostics["quality_recovery_simulations"] == 0


def test_interactive_deadline_is_not_swallowed_by_recovery(monkeypatch):
    import snooker_ai.quality_screen as screen

    p = Planner(budget=PlanningBudget(time.monotonic()-1))
    monkeypatch.setattr(screen, "generate_candidates", lambda *args: [Shot(12, .3)])
    with pytest.raises(PlanningStopped, match="deadline"):
        screen_candidate_quality(p, state(), [blocked_candidate()])


def test_failure_record_retains_exact_observation_and_search_rng(tmp_path, monkeypatch):
    uncertainty = UncertaintyConfig(position_std_m=0.0005)
    env = SelfPlayEnv(
        seed=6024,
        diagnostics_dir=tmp_path,
        search_iterations=0,
        uncertainty=uncertainty,
    )
    env.state = state()
    expected_rng = env.planner.rng.bit_generator.state
    def fail(observed, *args, **kwargs):
        env.planner.rng.random(7)
        raise SimulationFailure("forced test failure")
    monkeypatch.setattr(env.planner, "policy_candidates", fail)
    with pytest.raises(SimulationFailure):
        env.prepare()
    path = env.save_failure("forced test failure")
    saved = json.loads(Path(path).read_text())
    observed = State.from_dict(saved["planning_observation"])
    assert saved["planner_rng_state_before_search"] == expected_rng
    assert observed != env.state
    assert saved["search"]["seed"] == 6024
    assert saved["uncertainty"]["position_std_m"] == uncertainty.position_std_m


@pytest.mark.parametrize("known_legal", [0, 1])
def test_finite_search_does_not_assert_a_legal_escape_is_impossible(known_legal, monkeypatch):
    s = state()
    env = SelfPlayEnv(domain_randomization=False, search_iterations=0)
    env.state = s
    shot = make_executable(s, Shot(90, .2, target_id="red1", intent="escape"), T, P)
    env.candidates = [fake_result(shot, 4)]
    env.candidate_diagnostics = {"quality_nominal_legal_candidates": known_legal}
    outcome = Outcome({b.id: (b.x, b.y) for b in s.balls})
    env.actual_simulator = SimpleNamespace(physics=P, simulate=lambda *args, **kwargs: outcome)
    monkeypatch.setattr(env, "prepare", lambda: {})
    _, _, _, _, info = env.step(0)
    assert info["foul_points"] == 4
    if known_legal:
        assert outcome.referee_facts["legal_attempt_exists"] is True
    else:
        assert "legal_attempt_exists" not in outcome.referee_facts


def fixture():
    return json.loads((Path(__file__).parent/"fixtures/quality_gate_worker6024.json").read_text())


@pytest.mark.integration
def test_nearby_failed_observation_recovers_a_real_legal_escape():
    data = fixture()
    s = State.from_dict(data["reproduction"]["observed_state"])
    table = TableConfig(**data["table"])
    p = Planner(table, P, search=SearchConfig(seed=data["reproduction"]["search_seed"],
        max_candidates=32, population=32, elites=8, cem_iterations=1,
        robust_top_k=1, robust_samples=1, response_candidates=4, response_depth=0))
    choices = p.policy_candidates(s, 32, risk_top_k=2, risk_samples=2)
    assert choices and all(not c.transition.foul_points for c in choices)
    # New constructive skills can solve this former failure before recovery.
    # Either route must remain a real legal action after the shared gate.
    assert (p.last_candidate_diagnostics["quality_recovery_legal"] > 0
            or any(row["legal"] > 0 for row in
                   p.last_candidate_diagnostics.get("skill_families", {}).values()))
    assert p.last_candidate_diagnostics["quality_recovery_simulations"] <= RECOVERY_TOTAL_LIMIT
    assert p.last_candidate_diagnostics["quality_recovery_revision"] == RECOVERY_REVISION
    assert not p.last_candidate_diagnostics["foul_fallback"]
    selected = choices[0]
    actual = PooltoolSimulator(table, P).simulate(s, selected.shot)
    assert actual.first_contacts == ("red8",)
    assert not candidate_corner_routes(selected)


@pytest.mark.integration
def test_environment_can_encode_and_step_after_quality_recovery():
    data = fixture()
    env = SelfPlayEnv(seed=data["reproduction"]["search_seed"], stage="full", max_candidates=32,
                      table=TableConfig(**data["table"]), domain_randomization=False, search_iterations=1)
    env.state = State.from_dict(data["reproduction"]["observed_state"])
    env.actual_simulator = PooltoolSimulator(env.observed_table, env.physics)
    observed = env.prepare()
    assert observed["candidate_mask"].any()
    next_obs, reward, terminated, truncated, info = env.step(0)
    assert not info["foul_points"] and np.isfinite(reward)
    assert not terminated and not truncated and next_obs["candidate_mask"].any()
