from dataclasses import replace
from types import SimpleNamespace

import pytest

from snooker_ai.attack_priority import (
    policy_simple_attacks,
    reserve_simple_attack,
    simple_attack,
    verified_simple_row,
)
from snooker_ai.model import PhysicsConfig, SearchConfig, Shot
from snooker_ai.scenarios import example_states

P = PhysicsConfig()


def unobstructed_state():
    state = example_states()["attack"]
    # The stock example has blue immediately behind the cue and needs a high
    # elevation. Move blue off that cue line to test a genuinely easy stroke.
    return replace(state, balls=tuple(
        replace(ball, y=1.25) if ball.id == "blue" else ball for ball in state.balls
    ))


def easy_candidate():
    before = example_states()["attack"]
    after = replace(before, phase="colour")
    return before, SimpleNamespace(
        shot=Shot(0, 0.8, target_id="red1", pocket_id="rc", intent="attack"),
        transition=SimpleNamespace(points=1, foul_points=0, state=after),
        value=1.0,
        tactics={
            "nominal_route": {"target_potted": True},
            "pocket_difficulty": {
                "cue_distance_m": 0.3, "object_distance_m": 0.5,
                "cut_cos": 0.98, "direct_route_available": True,
            },
            "attack_success_prior": 0.96,
            "cueing_multiplier": 1.1,
            "next_pot_success_prior": 0.70,
        },
    )


@pytest.mark.parametrize("change", [
    "jaw", "bank", "cue_first_rail", "too_close", "long_pocket", "thin_cut",
    "poor_position", "low_prior", "difficult_cueing", "large_spin", "nominal_foul",
])
def test_apparently_easy_pots_are_not_automatically_safe(change):
    before, candidate = easy_candidate()
    assert simple_attack(candidate, before, P)
    if change == "jaw":
        candidate.tactics["nominal_route"]["target_jaw_before_pot"] = True
    elif change == "bank":
        candidate.tactics["nominal_route"]["target_cushion_before_pot"] = True
    elif change == "cue_first_rail":
        candidate.tactics["nominal_route"]["cue_cushion_before_first_ball"] = True
    elif change == "too_close":
        candidate.tactics["pocket_difficulty"]["cue_distance_m"] = 0.07
    elif change == "long_pocket":
        candidate.tactics["pocket_difficulty"]["object_distance_m"] = 2.0
    elif change == "thin_cut":
        candidate.tactics["pocket_difficulty"]["cut_cos"] = 0.4
    elif change == "poor_position":
        candidate.tactics["next_pot_success_prior"] = 0.1
    elif change == "low_prior":
        candidate.tactics["attack_success_prior"] = 0.6
    elif change == "difficult_cueing":
        candidate.tactics["cueing_multiplier"] = 2.5
    elif change == "large_spin":
        candidate.shot = replace(candidate.shot, side=0.6)
    else:
        candidate.transition.foul_points = 4
    assert not simple_attack(candidate, before, P)


def test_needed_snooker_comeback_does_not_force_pot_remaining_balls():
    before, candidate = easy_candidate()
    assert not simple_attack(candidate, replace(before, scores=(0, 200)), P)


def test_reservation_keeps_budget_and_existing_order_when_no_simple_attack():
    before, candidate = easy_candidate()
    safety = SimpleNamespace(shot=replace(candidate.shot, intent="safety"),
                             transition=SimpleNamespace(points=0, foul_points=0), tactics={})
    assert reserve_simple_attack([safety, candidate], [safety], before, P) == [candidate]
    assert reserve_simple_attack([safety], [safety], before, P) == [safety]


def test_noisy_failure_or_scratches_cancel_simple_pot_priority():
    before, candidate = easy_candidate()
    row = {"candidate": candidate, "samples": 4, "simulation_failures": 0,
           "foul_or_failure_rate": 0.0, "legal_scoring_rate": 1.0,
           "tactics": {"effective_scoring_estimate": 0.96,
                       "mean_next_pot_prior_given_score": 0.7}}
    assert verified_simple_row(row, before, P)
    assert not verified_simple_row({**row, "foul_or_failure_rate": 0.25}, before, P)
    assert not verified_simple_row({**row, "legal_scoring_rate": 0.75}, before, P)
    assert not verified_simple_row({**row, "simulation_failures": 1}, before, P)
    assert not verified_simple_row({**row, "samples": 1}, before, P)


def test_optional_training_preference_requires_existing_execution_evidence():
    before, candidate = easy_candidate()
    safety = SimpleNamespace(shot=replace(candidate.shot, intent="safety"),
                             transition=SimpleNamespace(points=0, foul_points=0), tactics={})
    choices = [safety, candidate]
    assert policy_simple_attacks(choices, before, P, noise=True) is choices
    candidate.tactics["policy_risk_screen"] = {
        "screened": True, "samples": 2, "successes": 2,
        "foul_samples": 0, "failed_simulations": 0,
    }
    assert policy_simple_attacks(choices, before, P, noise=True) == [candidate]


def test_training_and_local_game_share_priority_defaults_and_support_opt_out():
    from snooker_ai.environment import SelfPlayEnv
    from snooker_ai.game_server import GameController
    from snooker_ai.train import parser

    assert SearchConfig().simple_attack_priority
    assert parser().parse_args([]).simple_attack_priority
    assert parser().parse_args(["--simple-attack-priority"]).simple_attack_priority
    assert not parser().parse_args(["--no-simple-attack-priority"]).simple_attack_priority
    assert SelfPlayEnv().planner.search.simple_attack_priority
    assert not SelfPlayEnv(simple_attack_priority=False).planner.search.simple_attack_priority
    assert SelfPlayEnv(simple_attack_priority=True).planner.search.simple_attack_priority
    game = GameController(layout="attack")
    try:
        assert game.search.simple_attack_priority
    finally:
        game.close()


@pytest.mark.integration
def test_real_simple_pot_beats_inflated_defense_without_more_rollout_budget(monkeypatch):
    from snooker_ai import planner as module
    from snooker_ai.model import TableConfig, UncertaintyConfig

    old_value = module.value_of_transition

    def biased_value(before, transition, *args, **kwargs):
        return old_value(before, transition, *args, **kwargs) + (
            50 if not transition.points and not transition.foul_points else 0
        )

    monkeypatch.setattr(module, "value_of_transition", biased_value)
    search = replace(SearchConfig.quick(), seed=42, response_depth=0,
                     continuation_top_k=1, continuation_candidates=2, simple_attack_priority=False)
    state = unobstructed_state()
    old = module.Planner(TableConfig(), P, UncertaintyConfig(), search).plan(state)
    new = module.Planner(TableConfig(), P, UncertaintyConfig(),
                         replace(search, simple_attack_priority=True)).plan(state)
    assert not old["nominal"]["points"]
    assert new["nominal"]["points"] and not new["nominal"]["foul_points"]
    assert new["tactical_decision"]["simple_attack_priority"]["applied"]
    assert new["budget"]["uncertainty_simulations"] <= old["budget"]["uncertainty_simulations"]


@pytest.mark.integration
def test_training_candidate_slate_contains_only_simple_pots_when_priority_applies():
    from snooker_ai.model import TableConfig, UncertaintyConfig
    from snooker_ai.planner import Planner

    search = replace(SearchConfig.quick(), seed=42, response_depth=0,
                     continuation_top_k=1, continuation_candidates=2,
                     simple_attack_priority=True)
    planner = Planner(TableConfig(), P, UncertaintyConfig(), search)
    state = unobstructed_state()
    choices = planner.policy_candidates(state, 24, risk_top_k=2, risk_samples=2)
    assert choices and all(simple_attack(c, state, P) for c in choices)
    assert planner.last_candidate_diagnostics["simple_attack_priority"]["applied"]


def test_small_lucky_sample_cannot_override_larger_failed_execution_screen():
    before,candidate=easy_candidate()
    candidate.tactics['policy_risk_screen']={'screened':True,'samples':2,'successes':2,'foul_samples':0,'failed_simulations':0}
    candidate.tactics['execution_screen']={'samples':8,'legal_score':.5,'foul':0,'simulation_error':0}
    safety=SimpleNamespace(shot=replace(candidate.shot,intent='safety'),transition=SimpleNamespace(points=0,foul_points=0),tactics={})
    choices=[candidate,safety]
    assert policy_simple_attacks(choices,before,P,True) is choices
