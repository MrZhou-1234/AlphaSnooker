from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import pytest

from snooker_ai.cueing import CueingError, assess_cueing, make_executable, rail_gap
from snooker_ai.game_jobs import preview_job
from snooker_ai.geometry import effective_pocket_width, generate_candidates, position_metrics
from snooker_ai.model import Ball, PhysicsConfig, Shot, State, TableConfig, UncertaintyConfig
from snooker_ai.physics import PooltoolSimulator
from snooker_ai.planner import perturb_shot
from snooker_ai.pockets import ShelfPocketResolver, pocket_entry
from snooker_ai.rules import adjudicate
from snooker_ai.scenarios import curriculum_state

T, P = TableConfig(), PhysicsConfig()


def rear_snooker():
    return State(
        (
            Ball("cue", "white", 0.889, 1.7),
            Ball("red1", "red", 0.889, 2.2),
            Ball("black", "black", 0.889, 1.45),
        )
    )


def test_rear_obstruction_requires_elevation_and_can_be_overcome():
    state = rear_snooker()
    flat = Shot(90, 0.7, target_id="red1")
    assert not assess_cueing(state, flat, T, P).feasible
    raised = make_executable(state, flat, T, P)
    assert raised is not None and raised.elevation_deg > 5
    assert assess_cueing(state, raised, T, P).feasible
    unobstructed = replace(state, balls=state.balls[:2])
    assert make_executable(unobstructed, flat, T, P).elevation_deg < raised.elevation_deg


def test_frozen_cue_rejects_unavailable_draw_but_allows_high_contact():
    state = State((Ball("cue", "white", P.radius + 0.003, 1.4), Ball("red1", "red", 0.7, 1.4)))
    draw = Shot(0, 0.6, top=-0.5, target_id="red1")
    assert make_executable(state, draw, T, P) is None
    high = make_executable(state, replace(draw, top=0.4), T, P)
    assert high is not None
    assert assess_cueing(state, high, T, P).feasible


@pytest.mark.parametrize("kind", ["rear", "cue_rail", "object_rail"])
def test_generated_actions_are_executable_in_difficult_positions(kind):
    state = rear_snooker()
    if kind == "cue_rail":
        state = State((Ball("cue", "white", P.radius + 0.002, 1.4), Ball("red1", "red", 0.7, 1.4)))
    elif kind == "object_rail":
        state = State((Ball("cue", "white", 0.8, 1.0), Ball("red1", "red", P.radius + 0.001, 1.5)))
    actions = generate_candidates(state, T, P, 18)
    assert actions
    for shot in actions:
        shot.validate(P)
        assert assess_cueing(state, shot, T, P).feasible


@pytest.mark.integration
def test_manual_preview_blocks_obstructed_stroke_before_drawing():
    with pytest.raises(CueingError, match="black"):
        preview_job(
            rear_snooker().to_dict(),
            asdict(T),
            asdict(P),
            asdict(UncertaintyConfig()),
            3,
            asdict(Shot(90, 0.6, target_id="red1")),
        )


@pytest.mark.integration
def test_execution_obstruction_is_foul_and_not_an_actor_crash():
    state = rear_snooker()
    shot = Shot(90, 0.6, target_id="red1")
    result = PooltoolSimulator().simulate(state, shot, execution=True)
    tr = adjudicate(state, shot, result, T, P)
    assert tr.foul_points == 7
    assert "cue_obstruction:ball:black" in tr.reasons
    assert tr.state.player != state.player
    assert tr.state.cue.xy.tolist() == state.cue.xy.tolist()


@pytest.mark.integration
def test_close_but_not_touching_ball_remains_playable():
    state = State(
        (
            Ball("cue", "white", 0.889, 1.7),
            Ball("red1", "red", 0.889, 1.7 + 2 * P.radius + 0.000004),
        )
    )
    shot = make_executable(state, Shot(90, 0.6, target_id="red1"), T, P)
    result = PooltoolSimulator().simulate(state, shot)
    assert result.first_contacts == ("red1",)


@pytest.mark.integration
def test_pocket_parameter_calibration_uses_pot_and_miss_labels(tmp_path):
    from snooker_ai.calibrate import calibrate
    from snooker_ai.model import SearchConfig, write_json
    from snooker_ai.planner import Planner
    from snooker_ai.scenarios import example_states

    state = example_states()["attack"]
    candidate = Planner(
        search=SearchConfig(max_candidates=6, cem_iterations=0, population=4, elites=2)
    ).candidates(state)[0]
    dataset = tmp_path / "pot_trials.json"
    write_json(
        dataset,
        {
            "trials": [
                {
                    "state": state.to_dict(),
                    "shot": asdict(candidate.shot),
                    "observed_potted": list(candidate.outcome.potted),
                }
            ]
        },
    )
    report = calibrate(
        dataset, tmp_path / "fit.json", parameters=["side_pocket_width"], max_evaluations=10
    )
    assert report["optimizer"] == "differential_evolution"
    assert report["after_mean_squared_residual"] <= report["before_mean_squared_residual"]
    assert report["after_coordinate_rmse_m"] is None


def test_restricted_stroke_has_larger_execution_error_with_same_random_draw():
    state = rear_snooker()
    clear = replace(state, balls=state.balls[:2])
    shot = make_executable(state, Shot(90, 0.7, target_id="red1"), T, P)
    base = replace(shot, elevation_deg=2)
    uncertainty = UncertaintyConfig()
    difficult = perturb_shot(shot, P, uncertainty, np.random.default_rng(31), state, T)
    easy = perturb_shot(base, P, uncertainty, np.random.default_rng(31), clear, T)
    assert abs(difficult.phi_deg - shot.phi_deg) > abs(easy.phi_deg - base.phi_deg)


def test_side_pocket_aperture_shrinks_at_shallow_entry_angle():
    square = effective_pocket_width(np.array((0.8, T.length / 2)), "lc", T, P.radius)
    shallow = effective_pocket_width(np.array((0.8, T.length / 2 + 1.0)), "lc", T, P.radius)
    assert 0 <= shallow < square


def test_position_evaluation_prefers_accessible_angle_over_long_thin_ball():
    straight = State(
        (Ball("cue", "white", 0.9, T.length / 2), Ball("red1", "red", 1.35, T.length / 2))
    )
    thin = replace(straight, balls=(Ball("cue", "white", 1.34, 0.4), straight.balls[1]))
    good, bad = position_metrics(straight, T, P), position_metrics(thin, T, P)
    assert good["quality"] > bad["quality"]
    assert good["tolerance_rad"] > bad["tolerance_rad"]


def shelf_fixture(speed):
    pocket = SimpleNamespace(
        id="lc",
        radius=T.side_pocket_radius,
        center=np.array((-T.side_pocket_depth, T.length / 2, 0.0)),
    )
    xy = pocket.center[:2] + (pocket.radius, 0)
    rvw = np.array([(*xy, P.radius), (-0.4 * speed, np.sqrt(0.84) * speed, 0), (0, 0, 0)])
    return pocket, rvw


def test_grazing_pocket_entry_depends_on_speed_and_shelf_drop():
    pocket, slow = shelf_fixture(0.08)
    _, fast = shelf_fixture(2.0)
    gentle = pocket_entry(slow, pocket, T, P.radius, P.gravity, P.sliding_friction)
    hard = pocket_entry(fast, pocket, T, P.radius, P.gravity, P.sliding_friction)
    assert gentle.returns_to_table and hard.returns_to_table
    assert gentle.accepted and not hard.accepted


@pytest.mark.integration
def test_lip_rejection_remains_in_play_and_does_not_create_energy():
    sim = PooltoolSimulator()
    pt = sim.pt
    pocket, rvw = shelf_fixture(2.0)
    actual_pocket = sim.table.pockets[pocket.id].copy()
    ball = pt.Ball.create("red1", xy=rvw[0, :2], R=P.radius, m=P.mass)
    from pooltool.objects.ball.datatypes import BallState

    ball.state = BallState(rvw.copy(), pt.constants.sliding)
    resolver = ShelfPocketResolver(T)
    before_energy = float(np.dot(rvw[1], rvw[1]))
    resolved, pocket_after = resolver.resolve(ball, actual_pocket)
    after = resolved.state.rvw
    after_energy = float(
        np.dot(after[1], after[1]) + 0.4 * P.radius**2 * np.dot(after[2], after[2])
    )
    assert resolved.state.s != pt.constants.pocketed
    assert "red1" not in pocket_after.contains
    assert after_energy <= before_energy + 1e-8
    assert not resolver.interactions[0]["accepted"]
    assert after[1, 0] > 0


def test_deep_central_pocket_entry_not_rejected_for_speed_alone():
    pocket, rvw = shelf_fixture(4.0)
    rvw[1] = (-4, 0, 0)
    decision = pocket_entry(rvw, pocket, T, P.radius, P.gravity, P.sliding_friction)
    assert not decision.returns_to_table and decision.accepted


@pytest.mark.integration
@pytest.mark.parametrize("spin, expected_pot", [(0, False), (80, True)])
def test_real_event_loop_handles_spin_sensitive_pocket_boundary(spin, expected_pot):
    sim = PooltoolSimulator()
    pt = sim.pt
    from pooltool.objects.ball.datatypes import BallState

    ball = pt.Ball.create("red1", xy=(0.03, T.length / 2 - 0.08), R=P.radius, m=P.mass)
    direction = np.array((-np.sqrt(0.5), np.sqrt(0.5), 0.0))
    ball.state = BallState(
        np.array((ball.xyz, 2 * direction, (0.0, 0.0, spin))), pt.constants.sliding
    )
    cue = pt.Ball.create("cue", xy=(1.0, 0.5), R=P.radius, m=P.mass)
    system = pt.System(
        cue=pt.Cue(cue_ball_id="cue", V0=0),
        table=sim.table.copy(),
        balls={"cue": cue, "red1": ball},
    )
    pt.simulate(system, engine=sim.engine, inplace=True, max_events=2000, t_final=40)
    assert (system.balls["red1"].state.s == pt.constants.pocketed) == expected_pot
    assert any(e["accepted"] == expected_pot for e in sim.pocket_resolver.interactions)
    assert np.linalg.norm(system.balls["red1"].state.rvw[1:]) < 1e-7
    if not expected_pot:
        assert system.balls["red1"].xyz[0] > 0.5
    assert len(system.events) < 2000


def test_difficult_curriculum_includes_close_rails_and_rear_obstacles():
    close = behind = 0
    for seed in range(40):
        state = curriculum_state(np.random.default_rng(seed), "difficult")
        state.validate(T, P)
        close += any(rail_gap(b.xy, T, P.radius) < 0.04 for b in state.balls)
        behind += np.linalg.norm(state.cue.xy - state.by_id["blue"].xy) < 0.2
    assert close > 10 and behind > 3
