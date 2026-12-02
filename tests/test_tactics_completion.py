from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import pytest

from snooker_ai.cueing import make_executable
from snooker_ai.model import Ball, Outcome, PhysicsConfig, SearchConfig, Shot, State, TableConfig
from snooker_ai.planner import Candidate, Planner
from snooker_ai.position_play import contact_sequence, position_zones, zone_profile
from snooker_ai.skill_scenarios import SKILLS, skill_state
from snooker_ai.stroke_control import contact_motion, solve_contact_spin
from snooker_ai.tactical_planning import assess_branches, search_options
from snooker_ai.tactical_routes import bank_seeds, combination_seeds, escape_routes, rail_route

T, P = TableConfig(), PhysicsConfig()


@pytest.mark.parametrize("name", SKILLS)
def test_skill_inputs_and_mirrors_are_legal(name):
    a = skill_state(name)
    b = skill_state(name, mirror=True)
    a.validate(T, P)
    b.validate(T, P)
    assert all(np.isclose(a.by_id[i].x + b.by_id[i].x, T.width) for i in a.by_id)


def test_unfolded_order_is_validated_and_blocked_routes_are_excluded():
    points = rail_route(np.array((0.5, 1.0)), np.array((0.8, 2.0)), (0,), T, P.radius)
    assert points is not None and points[1][0] == pytest.approx(P.radius)
    state = State(
        (
            Ball("cue", "white", 0.5, 1.0),
            Ball("red1", "red", 0.8, 2.0),
            Ball("blue", "blue", 0.65, 1.5),
        )
    )
    rows = escape_routes(state, T, P, max_rails=2)
    assert all(row[0] > 0 for row in rows)
    assert any(row[0] == 1 for row in rows)


def test_combination_retains_two_and_three_ball_contact_objectives():
    shots = list(combination_seeds(skill_state("plant_3"), T, P))
    assert any(len(s.contact_sequence) == 3 for s in shots)
    # In the three-ball line, the first red physically blocks a two-ball route.
    assert any(
        len(s.contact_sequence) == 2 for s in combination_seeds(skill_state("plant_2"), T, P)
    )
    shot = next(s for s in shots if len(s.contact_sequence) == 3)
    assert Shot(**asdict(shot)) == shot
    json_form = asdict(shot)
    json_form["contact_sequence"] = list(shot.contact_sequence)
    assert hash(Shot(**json_form)) == hash(shot)


def test_contact_order_requires_actual_collisions_and_final_pot():
    shot = Shot(0, 1, target_id="red1", intent="plant", contact_sequence=("red1", "red2", "red3"))
    events = [
        {"type": "ball_ball", "ids": pair, "time": i}
        for i, pair in enumerate([("cue", "red1"), ("red1", "red2"), ("red2", "red3")])
    ]
    assert contact_sequence(Outcome({}, potted=("red3",), events=events), shot)["verified"]
    assert not contact_sequence(Outcome({}, events=events), shot)["verified"]
    assert not contact_sequence(Outcome({}, potted=("red3",), events=events[::-1]), shot)[
        "verified"
    ]


def test_contact_spin_uses_omega_at_impact_not_initial_tip():
    event = {
        "type": "ball_ball",
        "ids": ["cue", "red1"],
        "time": 0.3,
        "balls": {
            "cue": {
                "position_m": [0.5, 1.0, P.radius],
                "velocity_before_mps": [0.0, 1.0, 0.0],
                "omega_before_rps": [-1 / P.radius, 0.0, 0.0],
                "velocity_after_mps": [0.0, 0.2, 0.0],
            }
        },
    }
    result = contact_motion(Outcome({}, initial_cue_omega=[0, 0, 0], events=[event]), P.radius)
    assert result["spin_ratio"] == pytest.approx(1.0)


def test_region_alignment_and_nearby_landings_are_scored_continuously():
    state = State(
        (Ball("cue", "white", 0.5, 1.2), Ball("black", "black", 0.9, 2.3)),
        phase="clearance",
        clearance_on="black",
    )
    zone = position_zones(state, T, P)[0]
    centre = np.array(zone["centre"])
    axis = np.array(zone["axis"])
    state = replace(
        state,
        balls=tuple(
            replace(b, x=centre[0], y=centre[1]) if b.id == "cue" else b for b in state.balls
        ),
    )
    along = Outcome(
        {"cue": tuple(centre)},
        trajectories={"cue": [[0, *(centre - 0.15 * axis)], [1, *centre], [2, *centre]]},
    )
    profile = zone_profile(state, along, T, P)
    assert profile["inside"] and profile["zone_score"] > 0.95
    offset = replace(
        state, balls=tuple(replace(b, x=b.x + 0.02) if b.id == "cue" else b for b in state.balls)
    )
    assert zone_profile(offset, along, T, P)["zone_score"] > 0.5


def test_tactical_config_does_not_forward_puct():
    options = search_options(SearchConfig(tree_simulations=32, skill_budget=7))
    assert options["skill_budget"] == 7
    assert "tree_simulations" not in options and "tree_depth" not in options


def test_high_elevation_requires_3d_backend_and_preserves_speed_gate():
    with pytest.raises(ValueError):
        PhysicsConfig(max_elevation_deg=60)
    physics = PhysicsConfig(backend="mujoco", max_elevation_deg=75)
    Shot(90, 1.0, side=0.4, elevation_deg=65).validate(physics)
    with pytest.raises(ValueError):
        Shot(90, 3.0, elevation_deg=65).validate(physics)


@pytest.mark.parametrize("algorithm", ["ppo", "candidate_double_q"])
def test_v3_checkpoint_migration_preserves_weights_and_zeros_new_inputs(algorithm):
    torch = pytest.importorskip("torch")
    from snooker_ai.network import CandidateActorCritic, CandidateQNetwork, load_compatible_weights

    cls = CandidateActorCritic if algorithm == "ppo" else CandidateQNetwork
    old = cls(32, 1)
    weights = {k: v.clone() for k, v in old.state_dict().items()}
    weights["context.0.weight"] = weights["context.0.weight"][:, :64]
    weights["candidate.0.weight"] = weights["candidate.0.weight"][:, :70]
    new = cls(32, 1)
    report = load_compatible_weights(
        new, {"algorithm": algorithm, "model": weights, "feature_version": 3}
    )
    assert report["optimizer_reset_required"]
    assert torch.equal(new.context[0].weight[:, :64], weights["context.0.weight"])
    assert not torch.count_nonzero(new.context[0].weight[:, 64:])
    assert not torch.count_nonzero(new.candidate[0].weight[:, 70:])
    assert torch.equal(new.critic[0].weight, old.critic[0].weight)


def test_match_context_reaches_observation_and_serialization():
    from snooker_ai.features import encode

    state = replace(skill_state("stun"), match_frames=(4, 2), match_best_of=9)
    state = State.from_dict(state.to_dict())
    obs = encode(state, [], T, P, 1)
    assert obs["global"][32] == pytest.approx(0.8)
    assert tuple(obs["global"][34:36]) == (1, 0)
    from snooker_ai.rules import adjudicate

    outcome = Outcome({b.id: (b.x, b.y) for b in state.balls}, first_contacts=("red1",))
    after = adjudicate(state, Shot(90, 0.3, target_id="red1"), outcome, T, P).state
    assert after.match_frames == (4, 2) and after.match_best_of == 9


def test_unknown_miss_branch_is_not_called_two_way(monkeypatch):
    import snooker_ai.tactical_planning as module
    from snooker_ai.model import UncertaintyConfig

    before = skill_state("stun")
    after = replace(before, phase="colour")
    fake = SimpleNamespace(simulate=lambda *args, **kwargs: Outcome({}))
    monkeypatch.setattr(module, "PooltoolSimulator", lambda *args: fake)
    monkeypatch.setattr(
        module, "adjudicate", lambda *args: SimpleNamespace(foul_points=0, points=1, state=after)
    )
    # Leave all geometry/pose perturbation real; only force the branch result.
    planner = Planner(uncertainty=UncertaintyConfig(position_std_m=0, aim_std_deg=0, tip_std=0))
    shot = make_executable(before, Shot(45, 0.8, target_id="red1", intent="attack"), T, P)
    candidate = Candidate(shot, Outcome({}), None, 0)
    report = assess_branches(planner, before, candidate, 3, 42)
    assert report["scoring"] == 3
    assert report["miss_opponent_attack_prior"] is None
    assert not report["two_way_supported"]


@pytest.mark.integration
def test_real_inverse_stun_has_near_zero_spin_at_object_contact():
    state = State((Ball("cue", "white", 0.889, 1.5), Ball("red1", "red", 0.889, 2.0)))
    planner = Planner(search=SearchConfig(skill_budget=0, tactical_trials=0, reply_probe_budget=0))
    shot = make_executable(state, Shot(90, 1.4, target_id="red1"), T, P)
    parent = planner.evaluate(state, shot)
    assert parent is not None
    centre = contact_motion(parent.outcome, P.radius)
    refined, attempts = solve_contact_spin(planner, state, parent, budget=12)
    verified = [c for c in refined if c.tactics.get("stroke_control", {}).get("verified")]
    assert attempts <= 12 and verified
    stun = next(c for c in verified if c.shot.technique == "stun")
    assert abs(contact_motion(stun.outcome, P.radius)["spin_ratio"]) < 0.06
    assert abs(stun.shot.top) > 0.01 and centre["spin_ratio"] > 0.3


@pytest.mark.integration
def test_real_shared_policy_slate_contains_tactical_diagnostics_and_features():
    from snooker_ai.features import encode, CANDIDATE_DIM

    state = skill_state("pink_black")
    planner = Planner(
        search=SearchConfig(
            max_candidates=8,
            population=8,
            elites=4,
            cem_iterations=0,
            skill_budget=8,
            tactical_trials=2,
            tactical_top_k=1,
            reply_probe_budget=2,
            continuation_top_k=1,
            continuation_depth=1,
            continuation_candidates=4,
        )
    )
    candidates = planner.policy_candidates(state, 8, risk_top_k=0, risk_samples=0)
    assert candidates and planner.last_candidate_diagnostics["skill_simulations"] <= 8
    assert any("contact_sequence" in c.tactics for c in candidates)
    obs = encode(state, candidates, T, P, 8)
    assert obs["candidates"].shape == (8, CANDIDATE_DIM) and np.isfinite(obs["candidates"]).all()


def test_multi_bank_is_explicitly_constructed():
    state = State((Ball("cue", "white", 0.5, 1.2), Ball("red1", "red", 1.0, 2.0)))
    shots = list(bank_seeds(state, T, P))
    assert shots and all(
        s.intent == "multi_bank" and s.technique in ("2_rail_bank", "3_rail_bank") for s in shots
    )


@pytest.mark.integration
@pytest.mark.parametrize("name", ["plant_2", "plant_3", "squeeze_plant"])
def test_real_combination_seeds_complete_the_collision_chain(name):
    from snooker_ai.skill_metrics import skill_result

    state = skill_state(name)
    planner = Planner()
    successful = []
    for proposal in combination_seeds(state, T, P):
        shot = make_executable(state, proposal, T, P)
        if shot is None:
            continue
        candidate = planner.evaluate(state, shot)
        if candidate is not None:
            successful.append(
                skill_result(
                    name,
                    state,
                    shot,
                    candidate.outcome,
                    candidate.transition,
                    T,
                    P,
                    planner.uncertainty,
                )["success"]
            )
    assert any(successful)


@pytest.mark.integration
def test_shared_search_finds_a_real_curve_around_partial_obstruction():
    from snooker_ai.skill_metrics import skill_result

    state = skill_state("swerve")
    planner = Planner(
        search=SearchConfig(
            max_candidates=16, population=16, elites=4, cem_iterations=0, continuation_top_k=1
        )
    )
    candidates = planner.candidates(state)
    curves = [c for c in candidates if c.shot.technique == "swerve"]
    assert any(
        skill_result("swerve", state, c.shot, c.outcome, c.transition, T, P, planner.uncertainty)[
            "success"
        ]
        for c in curves
    )
    assert planner.last_candidate_diagnostics["skill_simulations"] <= 24


def test_continuation_stops_without_recovery_or_fabricated_scoring(monkeypatch):
    import snooker_ai.tactical_planning as module
    from snooker_ai.quality_screen import screen_candidate_quality

    state = skill_state("stun")
    planner = Planner()
    monkeypatch.setattr(module, "generate_candidates", lambda *args: [])
    root = SimpleNamespace(transition=SimpleNamespace(state=state))
    line, count = module.continuation_lines(planner, root)
    assert count == 0 and line["depth_reached"] == 0 and line["sequence_value"] == 0
    assert screen_candidate_quality(planner, state, [], noise=False, recover=False) == []


@pytest.mark.integration
def test_shared_budget_can_pot_and_contact_the_specified_second_red():
    state = skill_state("develop_cannon")
    planner = Planner(
        search=SearchConfig(
            max_candidates=16, population=16, elites=4, cem_iterations=0, continuation_top_k=1
        )
    )
    candidates = planner.candidates(state)
    successful = [
        c
        for c in candidates
        if c.shot.technique == "develop_cannon"
        and c.transition.points
        and not c.transition.foul_points
        and c.tactics["contact_sequence"]["verified"]
    ]
    assert successful
    assert any(c.shot.contact_sequence == ("red1", "red2") for c in successful)
    assert planner.last_candidate_diagnostics["skill_simulations"] <= 24


def test_two_way_autoplay_needs_observed_pot_and_safe_miss_branches():
    from snooker_ai.game_shot_quality import annotate_plan
    from snooker_ai.model import UncertaintyConfig

    state = skill_state("two_way")
    plan = {
        "shot": asdict(Shot(90, 1, target_id="red1", intent="attack", technique="two_way")),
        "nominal": {"points": 0, "foul_points": 0},
        "robustness": {"samples": 4, "legal_scoring_rate": 0.5, "foul_or_failure_rate": 0},
        "tactical_decision": {"selected": {"branches": {"two_way_supported": True}}},
    }
    assert annotate_plan(plan, state, T, P, UncertaintyConfig())["automatic_eligible"]
    plan["tactical_decision"]["selected"]["branches"]["two_way_supported"] = False
    assert not annotate_plan(plan, state, T, P, UncertaintyConfig())["automatic_eligible"]
