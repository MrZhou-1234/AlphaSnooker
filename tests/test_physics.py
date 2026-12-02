from dataclasses import replace

import numpy as np
import pytest

from snooker_ai.cueing import make_executable
from snooker_ai.geometry import generate_candidates
from snooker_ai.model import Ball, PhysicsConfig, SearchConfig, Shot, State, TableConfig
from snooker_ai.physics import PooltoolSimulator, SimulationFailure
from snooker_ai.planner import Planner
from snooker_ai.scenarios import example_states


def test_dense_rack_uncertainty_remains_physical():
    from snooker_ai.model import TableConfig, UncertaintyConfig
    from snooker_ai.planner import perturb_state
    from snooker_ai.scenarios import initial_rack

    t, p = TableConfig(), PhysicsConfig()
    state = initial_rack(t, p)
    uncertainty = UncertaintyConfig(position_std_m=0.0005)
    sampled = perturb_state(state, t, p, uncertainty, np.random.default_rng(3))
    sampled.validate(t, p)
    assert any(b.x != original.x for b, original in zip(sampled.balls, state.balls))


def test_input_validation():
    state = example_states()["attack"]
    with pytest.raises(ValueError, match="Overlapping"):
        replace(
            state, balls=(*state.balls, Ball("red2", "red", state.cue.x, state.cue.y))
        ).validate()
    with pytest.raises(ValueError):
        replace(
            state,
            balls=tuple(replace(b, x=float("nan")) if b.id == "cue" else b for b in state.balls),
        ).validate()
    with pytest.raises(ValueError):
        Shot(0, 1, side=0.6, top=0.6).validate()
    with pytest.raises(ValueError):
        Shot(0, 1, elevation_deg=45).validate()
    with pytest.raises(ValueError, match="Referee"):
        replace(state, referee_required="free_ball").validate()


def test_candidate_diversity_and_placement():
    from snooker_ai.model import TableConfig

    t, p = TableConfig(), PhysicsConfig()
    s = example_states()["in_hand"]
    candidates = generate_candidates(s, t, p, 48)
    assert len(candidates) == 48
    assert len({a.intent for a in candidates}) >= 3
    assert len({a.cue_position for a in candidates}) > 1
    assert all(t.in_d(a.cue_position) for a in candidates)
    for a in candidates:
        a.validate(p)


@pytest.mark.integration
def test_actual_collision_and_spin():
    state = State((Ball("cue", "white", 0.889, 1), Ball("red1", "red", 0.889, 1.5)))
    sim = PooltoolSimulator()
    center_shot = make_executable(
        state, Shot(90, 0.8, target_id="red1"), TableConfig(), PhysicsConfig()
    )
    draw_shot = make_executable(
        state, Shot(90, 0.8, top=-0.5, target_id="red1"), TableConfig(), PhysicsConfig()
    )
    center = sim.simulate(state, center_shot, trajectories=True)
    draw = sim.simulate(state, draw_shot)
    assert center.first_contacts == ("red1",)
    assert center.initial_cue_velocity[1] > 0.8  # cue speed is not ball speed
    assert np.linalg.norm(draw.initial_cue_omega) > 1
    assert abs(center.final_positions["cue"][1] - draw.final_positions["cue"][1]) > 0.01
    assert center.trajectories["cue"][0][0] == 0
    assert all(
        a[0] <= b[0] for a, b in zip(center.trajectories["cue"], center.trajectories["cue"][1:])
    )


@pytest.mark.integration
def test_full_rack_breakoff_finishes():
    from snooker_ai.scenarios import initial_rack

    state = initial_rack()
    placement = (1.10, 0.63)
    delta = state.by_id["red15"].xy - np.asarray(placement)
    phi = float(np.degrees(np.arctan2(delta[1], delta[0])))
    shot = Shot(phi, 1.8, top=0.35, target_id="red15", cue_position=placement)
    shot = make_executable(state, shot, TableConfig(), PhysicsConfig())
    result = PooltoolSimulator().simulate(state, shot)
    assert result.first_contacts and result.first_contacts[0].startswith("red")
    assert result.duration > 0 and result.final_positions.get("cue")


@pytest.mark.integration
def test_truncated_shot_is_rejected():
    s = example_states()["attack"]
    sim = PooltoolSimulator(physics=replace(PhysicsConfig(), max_events=1))
    with pytest.raises(SimulationFailure, match="budget"):
        sim.simulate(
            s, make_executable(s, Shot(0, 1, target_id="red1"), TableConfig(), sim.physics)
        )


@pytest.mark.integration
def test_plan_simple_pot():
    search = SearchConfig(
        max_candidates=18,
        population=8,
        elites=3,
        cem_iterations=1,
        robust_top_k=2,
        robust_samples=3,
        response_candidates=3,
    )
    result = Planner(search=search).plan(example_states()["attack"], tactic="attack")
    assert result["nominal"]["points"] == 1
    assert result["nominal"]["foul_points"] == 0
    assert result["robustness"]["legal_scoring_rate"] >= 2 / 3
    assert result["nominal"]["trajectories"]["cue"]
    assert result["shot"]["pocket_id"] == "rc"
    assert result["executable_recommendation"]
    assert (
        result["execution"]["cue_speed_mps"]
        != result["execution"]["predicted_initial_ball_speed_mps"]
    )


@pytest.mark.integration
def test_calibration_recovers_rolling_friction(tmp_path):
    from snooker_ai.calibrate import calibrate
    from snooker_ai.model import write_json

    s = State((Ball("cue", "white", 0.3, 0.3), Ball("red1", "red", 1.2, 3)))
    truth = replace(PhysicsConfig(), rolling_friction=0.014)
    sim = PooltoolSimulator(physics=truth)
    trials = []
    from dataclasses import asdict

    for speed in (0.22, 0.32, 0.45):
        a = make_executable(s, Shot(35, speed, target_id="red1"), TableConfig(), truth)
        out = sim.simulate(s, a)
        trials.append(
            {
                "state": s.to_dict(),
                "shot": asdict(a),
                "observed_final_positions": {"cue": out.final_positions["cue"]},
            }
        )
    write_json(tmp_path / "trials.json", {"trials": trials})
    report = calibrate(
        tmp_path / "trials.json",
        tmp_path / "fitted.json",
        parameters=["rolling_friction"],
        max_evaluations=30,
    )
    fitted = report["parameters"]["rolling_friction"]["after"]
    assert abs(fitted - truth.rolling_friction) < 1e-4
    assert report["after_coordinate_rmse_m"] < 1e-4
