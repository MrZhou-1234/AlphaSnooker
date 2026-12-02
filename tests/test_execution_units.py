import json
from dataclasses import replace

import numpy as np
import pytest

from snooker_ai.execution_units import error_record, launch_speed, perturb_controls
from snooker_ai.model import (
    Ball,
    PhysicsConfig,
    Shot,
    State,
    TableConfig,
    UncertaintyConfig,
)
from snooker_ai.planner import perturb_physics, perturb_shot, perturb_state, sample_execution_shot
from snooker_ai.pockets import perturb_table

T, P, U = TableConfig(), PhysicsConfig(), UncertaintyConfig()


def test_fixed_world_has_no_seed_dependent_equipment_or_friction():
    # Even stale legacy sigma fields cannot randomize the canonical fixed world.
    u = replace(U, friction_relative_std=0.5, restitution_std=0.5, pocket_geometry_relative_std=0.5)
    for seed in range(10):
        rng = np.random.default_rng(seed)
        before = json.dumps(rng.bit_generator.state)
        assert perturb_physics(P, u, rng) is P
        assert perturb_table(T, u, rng) is T
        assert json.dumps(rng.bit_generator.state) == before


def test_optional_random_world_must_be_explicit():
    u = replace(U, fixed_world=False)
    assert perturb_physics(P, u, np.random.default_rng(1)) != P
    assert perturb_table(T, u, np.random.default_rng(1)) != T


def test_exact_simulation_state_not_jittered_by_default():
    state = State((Ball("cue", "white", 0.5, 1.0), Ball("red1", "red", 1.0, 1.0)))
    assert perturb_state(state, T, P, U, np.random.default_rng(0)) is state


@pytest.mark.parametrize("phi", [0.0, 359.999, 180.0])
@pytest.mark.parametrize("speed", [0.05, 0.5, 2.0, 5.0])
def test_hard_limits_hold_for_tail_draws_and_restricted_stances(phi, speed):
    shot = Shot(phi, speed, side=0.30, top=-0.25, elevation_deg=3, target_id="red1")

    class Tail:
        def normal(self, size):
            return np.array([1e9, -1e9, 1e9, -1e9, 1e9])

    for multiplier in (1.0, 4.0, 20.0):
        result = perturb_controls(shot, P, U, Tail(), multiplier)
        e = error_record(shot, result, P, U)
        assert abs(e["aim_error_arcmin"]) <= 1 + 1e-9
        assert e["tip_error_mm"] <= 0.5 + 1e-10
        assert abs(e["ball_launch_error_cms"]) <= 3 + 1e-9
        result.validate(P)


def test_all_three_limits_hold_over_independent_samples():
    shot = Shot(359.99, 1.2, side=0.1, top=-0.2, elevation_deg=2, target_id="red1")
    records = []
    rng = np.random.default_rng(20261102)
    for _ in range(2000):
        executed = perturb_controls(shot, P, U, rng)
        records.append(error_record(shot, executed, P, U))
    assert max(abs(e["aim_error_arcmin"]) for e in records) <= 1 + 1e-9
    assert max(e["tip_error_mm"] for e in records) <= 0.5 + 1e-9
    assert max(abs(e["ball_launch_error_cms"]) for e in records) <= 3 + 1e-9
    # Radial magnitude follows a Rayleigh distribution for two independent
    # 0.1-mm axes; its standard deviation is about 0.0655 mm.
    assert 0.05 < np.std([e["tip_error_mm"] for e in records]) < 0.08
    assert 0.85 < np.std([e["ball_launch_error_cms"] for e in records]) < 1.15


@pytest.mark.parametrize(
    "side,top,elevation", [(0, 0, 0), (0.3, 0.2, 3), (-0.4, -0.3, 7), (0, 0.6, 1)]
)
def test_ball_speed_units_agree_with_actual_pooltool_strike(side, top, elevation):
    from snooker_ai.physics import PooltoolSimulator

    state = State((Ball("cue", "white", 0.6, 1.1), Ball("red1", "red", 1.3, 1.1)))
    shot = Shot(0, 1.0, side=side, top=top, elevation_deg=elevation, target_id="red1")
    # For the analytic strike comparison, keep only the cue in the backstroke
    # corridor; target is in front and cannot obstruct the shaft.
    from snooker_ai.cueing import make_executable

    shot = make_executable(state, shot, T, P)
    assert shot is not None
    executed, log = sample_execution_shot(shot, state, T, P, U, np.random.default_rng(123))
    outcome = PooltoolSimulator(T, P).simulate(state, executed, execution=True)
    measured = float(np.linalg.norm(outcome.initial_cue_velocity[:2]))
    assert measured == pytest.approx(launch_speed(executed, P), abs=1e-10)
    assert abs(measured - launch_speed(shot, P)) <= 0.03 + 1e-10
    assert abs(log["aim_error_arcmin"]) <= 1 + 1e-9


def test_same_seed_reproduces_controls_without_changing_physics():
    shot = Shot(30, 1.0, target_id="red1")
    assert perturb_shot(shot, P, U, np.random.default_rng(23)) == perturb_shot(
        shot, P, U, np.random.default_rng(23)
    )
    assert perturb_shot(shot, P, U, np.random.default_rng(23)) != perturb_shot(
        shot, P, U, np.random.default_rng(24)
    )


def test_legacy_covariance_requires_explicit_legacy_units():
    with pytest.raises(ValueError, match="incompatible units"):
        UncertaintyConfig(execution_bias=(1, 0, 0, 0, 0))
    assert UncertaintyConfig(execution_model="legacy", execution_bias=(1, 0, 0, 0, 0))


def test_mujoco_cannot_silently_use_pooltool_velocity_conversion():
    with pytest.raises(ValueError, match="calibrated launch map"):
        launch_speed(Shot(0, 1), replace(P, backend="mujoco"))


def test_one_arcminute_is_a_hard_max_not_a_category():
    assert U.aim_max_arcmin / 60 == pytest.approx(1 / 60)
    with pytest.raises(ValueError, match="one arcminute"):
        replace(U, aim_max_arcmin=2.0)
