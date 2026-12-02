from types import SimpleNamespace

import numpy as np
import pytest

from snooker_ai.cueing import ExecutionBlocked, assess_cueing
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
from snooker_ai.planner import Planner, sample_execution_shot, shortlist_candidates
from snooker_ai.rules import adjudicate, foul_category
from snooker_ai.scenarios import example_states

T, P = TableConfig(), PhysicsConfig()


def fake_candidate(points=0, foul=0):
    return SimpleNamespace(transition=SimpleNamespace(points=points, foul_points=foul))


def test_shortlist_removes_known_fouls_even_if_their_value_was_high():
    foul, attack, safety = fake_candidate(foul=4), fake_candidate(points=7), fake_candidate()
    selected = shortlist_candidates([foul, attack, safety], 2)
    assert selected == [attack, safety]


def test_shortlist_preserves_attack_and_safety_when_fouls_occupy_the_top_slots():
    bad = fake_candidate(foul=4)
    attack, safety = fake_candidate(points=1), fake_candidate()
    assert shortlist_candidates([bad, bad, attack, safety], 2) == [attack, safety]


def test_all_foul_shortlist_remains_available_as_an_explicit_fallback():
    candidates = [fake_candidate(foul=4), fake_candidate(foul=7)]
    assert shortlist_candidates(candidates, 2) == candidates


@pytest.mark.integration
def test_planner_filters_nominal_fouls_in_real_curriculum_candidates():
    from snooker_ai.environment import SelfPlayEnv

    env = SelfPlayEnv(seed=42, stage="one_red", search_iterations=1)
    env.reset()
    assert env.candidates
    assert all(not candidate.transition.foul_points for candidate in env.candidates)
    assert env.candidate_diagnostics["filtered_nominal_fouls"] > 0
    assert not env.candidate_diagnostics["foul_fallback"]


def test_recovery_search_is_attempted_before_an_all_foul_fallback(monkeypatch):
    import snooker_ai.planner as planning

    state = example_states()["attack"]
    planner = Planner(
        search=SearchConfig(max_candidates=4, cem_iterations=0, population=4, elites=2,
                            directed_safety=False, skill_budget=0, tactical_trials=0,
                            reply_probe_budget=0)
    )
    budgets = []

    def generate(_state, _table, _physics, budget):
        budgets.append(budget)
        return [Shot(0, 0.5 if budget == 4 else 0.6, target_id="red1")]

    def evaluate(_state, shot, _goal=None):
        safe = shot.cue_speed_mps == 0.6
        return SimpleNamespace(
            shot=shot,
            value=1 if safe else -4,
            transition=SimpleNamespace(points=0, foul_points=0 if safe else 4, kept_turn=False, state=state),
        )

    monkeypatch.setattr(planning, "generate_candidates", generate)
    monkeypatch.setattr(planner, "evaluate", evaluate)
    candidates = planner.candidates(state)
    assert budgets == [4, 128]
    assert len(candidates) == 1 and not candidates[0].transition.foul_points
    assert planner.last_candidate_diagnostics["recovery_search"]


@pytest.mark.integration
def test_rail_intersection_is_blocked_execution_not_a_rules_foul():
    state = State((Ball("cue", "white", P.radius + 0.003, 1.4), Ball("red1", "red", 0.7, 1.4)))
    shot = Shot(0, 0.6, top=-0.5, target_id="red1")
    with pytest.raises(ExecutionBlocked, match="support"):
        PooltoolSimulator().simulate(state, shot, execution=True)


def test_support_sampler_adjusts_elevation_without_aiming_away_a_ball_mishit(monkeypatch):
    import snooker_ai.planner as planning

    state = State((Ball("cue", "white", 0.889, 1.0), Ball("red1", "red", 0.889, 1.5)))
    shot = Shot(90, 0.7, top=-0.2, target_id="red1")
    monkeypatch.setattr(planning, "perturb_shot", lambda *args: shot)
    executed, constraints = sample_execution_shot(
        shot, state, T, P, UncertaintyConfig(execution_model="legacy"), np.random.default_rng(1)
    )
    assert constraints["support_adjusted"]
    assert constraints["support_resamples"] == 16
    assert executed.elevation_deg > shot.elevation_deg
    assert (executed.phi_deg, executed.side, executed.top, executed.target_id) == (
        shot.phi_deg,
        shot.side,
        shot.top,
        shot.target_id,
    )
    assert assess_cueing(state, executed, T, P).support_clearance_m >= 0


@pytest.mark.integration
def test_equipment_ball_contact_still_fouls_without_fake_no_contact_reason():
    state = State(
        (
            Ball("cue", "white", 0.889, 1.7),
            Ball("red1", "red", 0.889, 2.2),
            Ball("black", "black", 0.889, 1.45),
        )
    )
    shot = Shot(90, 0.6, elevation_deg=3, target_id="red1")
    executed, _ = sample_execution_shot(
        shot, state, T, P, UncertaintyConfig(), np.random.default_rng(1), noise=False
    )
    result = PooltoolSimulator().simulate(state, executed, execution=True)
    transition = adjudicate(state, executed, result)
    assert transition.foul_points == 7
    assert transition.reasons == ("cue_obstruction:ball:black",)
    assert foul_category(transition.reasons) == "cue_contact"


def test_primary_categories_count_one_fouled_stroke_once():
    assert (
        foul_category(("no_object_contact", "cue_pocketed_or_off_table"))
        == "cue_pocketed_or_off_table"
    )
    assert foul_category(()) is None


def test_legal_contact_without_pot_is_only_a_turn_change():
    from snooker_ai.model import Outcome

    state = example_states()["attack"]
    transition = adjudicate(
        state,
        Shot(0, 0.6, target_id="red1"),
        Outcome({b.id: (b.x, b.y) for b in state.balls}, first_contacts=("red1",)),
    )
    assert not transition.foul_points and not transition.reasons
    assert transition.state.player != state.player
