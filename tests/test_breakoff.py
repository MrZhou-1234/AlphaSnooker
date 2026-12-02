"""Physical opening coverage and signed potential shaping, without GPU training."""
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from snooker_ai.breakoff import (
    BreakoffStats,
    augment_breakoff,
    breakoff_quality,
    breakoff_result,
    breakoff_seeds,
    is_breakoff,
    opening_potential,
    opening_shaping,
    reserve_breakoff_candidates,
)
from snooker_ai.model import PhysicsConfig, SearchConfig, TableConfig, UncertaintyConfig
from snooker_ai.planner import Planner, perturb_state, sample_execution_shot
from snooker_ai.planning_budget import PlanningBudget, PlanningStopped
from snooker_ai.rules import adjudicate
from snooker_ai.scenarios import curriculum_state, initial_rack, practice_state

T, P, U = TableConfig(), PhysicsConfig(), UncertaintyConfig()


@pytest.fixture(scope="module")
def opening_candidates():
    planner = Planner(T, P, U, replace(SearchConfig.quick(), cem_iterations=0,
                                      directed_safety=False, response_depth=0))
    state = initial_rack(T, P)
    candidates, diagnostic = augment_breakoff(planner, state)
    return planner, state, candidates, diagnostic


def test_detector_distinguishes_rack_from_practice_and_later_shots():
    state = initial_rack(T, P)
    assert is_breakoff(state, T, P)
    assert is_breakoff(perturb_state(state, T, P, U, np.random.default_rng(71)), T, P)
    assert is_breakoff(curriculum_state(np.random.default_rng(3), "six_red_match"), T, P)
    assert not is_breakoff(replace(state, stroke=1), T, P)
    assert not is_breakoff(replace(state, pending_choices=("accept",)), T, P)
    assert not is_breakoff(practice_state(np.random.default_rng(9), 15), T, P)


def test_seed_placements_use_both_sides_of_d_and_obey_locked_cue():
    state = initial_rack(T, P)
    shots = list(breakoff_seeds(state, T, P))
    assert any(a.cue_position[0] < T.width / 2 for a in shots)
    assert any(a.cue_position[0] > T.width / 2 for a in shots)
    assert all(T.in_d(a.cue_position) for a in shots)
    assert all(a.target_id in state.on_ids for a in shots)
    assert any(a.side for a in shots)
    locked = list(breakoff_seeds(replace(state, cue_in_hand=False), T, P))
    assert locked and all(a.cue_position is None for a in locked)


def test_bounded_physics_finds_real_baulk_returns_with_correct_first_contact(opening_candidates):
    _, _, candidates, diagnostic = opening_candidates
    assert diagnostic["breakoff_nominal_simulations"] + diagnostic["breakoff_risk_simulations"] <= 40
    assert diagnostic["breakoff_risk_simulations"] == 12
    returns = [c for c in candidates if c.tactics["breakoff"]["legal_baulk_return"]]
    assert returns
    assert any(c.shot.cue_position[0] < T.width / 2 for c in returns)
    assert any(c.shot.cue_position[0] > T.width / 2 for c in returns)
    for candidate in returns:
        assert candidate.outcome.first_contacts[0] in candidate.transition.state.on_ids
        assert candidate.transition.state.cue.y <= T.baulk_y
        assert candidate.tactics["breakoff"]["opponent_nearest_on_distance_m"] > 2
        assert tuple(candidate.outcome.final_positions["cue"]) == tuple(candidate.transition.state.cue.xy)
        assert candidate.transition.foul_points == 0


def test_good_returns_survive_policy_shortlisting_even_with_old_disabled_safety(opening_candidates):
    planner, state, _, _ = opening_candidates
    choices = planner.policy_candidates(state, 8, risk_top_k=0, risk_samples=0)
    assert any(c.tactics.get("breakoff", {}).get("legal_baulk_return") for c in choices)
    # Opening candidates remain valid with the expanded tactical schema.
    from snooker_ai.features import CANDIDATE_DIM, FEATURE_VERSION, encode
    observation = encode(state, choices, T, P, 8)
    assert CANDIDATE_DIM == 90 and FEATURE_VERSION == 4
    assert observation["candidates"].shape == (8, CANDIDATE_DIM)


def test_return_reservation_keeps_highest_action_and_exposes_good_safety(opening_candidates):
    _, _, candidates, _ = opening_candidates
    good = max((c for c in candidates if c.tactics["breakoff"]["legal_baulk_return"]),
               key=lambda c: c.tactics["breakoff"]["quality"])
    ordinary = [SimpleNamespace(value=100+i, tactics={}) for i in range(4)]
    chosen = reserve_breakoff_candidates([*ordinary, good], ordinary)
    assert any(c is good for c in chosen)
    assert any(c is ordinary[0] for c in chosen) and len(chosen) == 4


def test_baulk_without_reply_difficulty_is_not_a_good_safety():
    common = {"cue_in_baulk": True, "opponent_nearest_on_distance_m": 2.6,
              "defensive_separation_value": 3.2}
    safe = breakoff_quality(dict(common, opponent_attack_prior=.05), T)
    hanging = breakoff_quality(dict(common, opponent_attack_prior=.95), T)
    close = breakoff_quality(dict(common, opponent_attack_prior=.05,
                                 opponent_nearest_on_distance_m=.2,
                                 defensive_separation_value=.2), T)
    assert safe > .7 and hanging < .01 and close < .15
    shallow = breakoff_quality(dict(common, opponent_attack_prior=.05, cue_baulk_depth_m=.01), T)
    assert safe > shallow + .3
    assert breakoff_quality(dict(common, opponent_attack_prior=.05, opponent_easy_direct_pot=True), T) == 0


def test_foul_opening_never_counts_as_success_or_receives_opening_quality(opening_candidates):
    _, state, candidates, _ = opening_candidates
    good = next(c for c in candidates if c.tactics["breakoff"]["legal_baulk_return"])
    bad = SimpleNamespace(state=good.transition.state, foul_points=4, points=0)
    result = breakoff_result(state, bad, T, P, U)
    assert result["foul"] and not result["legal_baulk_return"] and result["quality"] == 0


def test_opening_reward_is_antisymmetric_and_telescopes_at_terminal(opening_candidates):
    _, initial, candidates, _ = opening_candidates
    safe_return = max(
        (c for c in candidates if c.tactics["breakoff"]["legal_baulk_return"]),
        key=lambda c: c.tactics["breakoff"]["quality"],
    )
    next_state = safe_return.transition.state
    assert opening_potential(initial, T, P, U) == 0
    assert -.12 <= opening_potential(next_state, T, P, U) < 0
    gamma = .995
    first = opening_shaping(initial, next_state, T, P, U, gamma)
    assert first > .05
    # A state potential is paid back on the following transition, rather than
    # changing a frame's discounted return or rewarding endless safety loops.
    terminal = replace(next_state, stroke=9, phase="finished", winner=0)
    second = opening_shaping(next_state, terminal, T, P, U, gamma)
    assert first + gamma * -second == pytest.approx(0)
    assert opening_potential(terminal, T, P, U) == 0
    assert opening_potential(replace(next_state, stroke=25), T, P, U) == opening_potential(next_state, T, P, U)
    for state in (replace(next_state, cue_in_hand=True), replace(next_state, scores=(4, 0))):
        assert opening_potential(state, T, P, U) == 0


def test_same_player_shaping_and_empty_update_stats(opening_candidates):
    _, _, candidates, _ = opening_candidates
    state = next(c.transition.state for c in candidates if c.tactics["breakoff"]["legal_baulk_return"])
    after = replace(state, stroke=2)
    reward = opening_shaping(state, after, T, P, U, .995)
    assert reward == pytest.approx(.995 * opening_potential(after, T, P, U)
                                 - opening_potential(state, T, P, U))
    counter = BreakoffStats()
    assert counter.report(counter.counts)["breakoff_return_rate"] is None
    counter.observe({})
    counter.observe({"breakoff": {"legal_baulk_return": True, "foul": False,
                                  "legal_defense": True, "opponent_attack_prior": .1}})
    counter.observe({"breakoff": {"legal_baulk_return": False, "foul": True,
                                  "legal_defense": False}})
    row = counter.report(counter.counts)
    assert row["breakoff_attempts"] == 2 and row["breakoff_return_rate"] == .5
    assert row["breakoff_mean_opponent_attack_prior"] == .1


def test_breakoff_respects_interactive_deadline():
    planner = Planner(budget=PlanningBudget(time.monotonic()-1))
    with pytest.raises(PlanningStopped):
        augment_breakoff(planner, initial_rack())


def test_first_progressive_game_seed_is_a_physically_valid_opening():
    from snooker_ai.progressive_planner import candidate_preview, seed_shots

    state = initial_rack()
    budget = PlanningBudget(time.monotonic()+30)
    planner = Planner(budget=budget)
    shot = next(seed_shots(state, T, P, True, budget))
    candidate, plan = candidate_preview(planner, state, shot)
    assert candidate is not None and candidate.tactics["breakoff"]["legal_baulk_return"]
    assert plan["executable_recommendation"] and plan["nominal"]["foul_points"] == 0


def test_independent_execution_noise_retains_legal_return_routes(opening_candidates):
    planner, state, candidates, _ = opening_candidates
    candidate = max((c for c in candidates if c.tactics["breakoff"].get("execution_screen")),
                    key=lambda c: c.value)
    legal = returns = 0
    for seed in range(19021, 19029):
        rng = np.random.default_rng(seed)
        executed, _ = sample_execution_shot(candidate.shot, state, T, P, U, rng)
        outcome = planner.simulator.simulate(state, executed, execution=True)
        tr = adjudicate(state, executed, outcome, T, P)
        legal += not bool(tr.foul_points)
        returns += bool(not tr.foul_points and tr.state.cue.y < T.baulk_y)
    # This fixed stress set checks availability, not a calibrated 75% success
    # guarantee from eight samples. Every tested opening must remain legal.
    assert legal == 8 and returns >= 4


def test_training_environment_emits_actual_breakoff_result_and_shaping(opening_candidates, monkeypatch):
    from snooker_ai.environment import SelfPlayEnv

    planner, state, candidates, diagnostic = opening_candidates
    candidate = max((c for c in candidates if c.tactics["breakoff"].get("execution_screen")),
                    key=lambda c: c.value)
    env = SelfPlayEnv(domain_randomization=False, directed_safety=False)
    env.state, env.candidates = state, [candidate]
    env.observed_table, env.actual_simulator = T, planner.simulator
    env.candidate_diagnostics = diagnostic
    monkeypatch.setattr(env, "prepare", lambda: None)
    _, reward, terminal, truncated, info = env.step(0)
    assert not terminal and not truncated
    assert info["breakoff"]["legal_baulk_return"]
    assert info["opening_shaping_reward"] == pytest.approx(info["reward_detail"]["components"]["opening"])
    assert reward == pytest.approx(sum(info["reward_detail"]["components"].values()))
    assert reward > .05 and info["points"] == info["foul_points"] == 0
