import json
from dataclasses import asdict, replace

import numpy as np
import pytest

from snooker_ai.cueing import make_executable
from snooker_ai.environment import SelfPlayEnv
from snooker_ai.model import Ball, PhysicsConfig, Shot, State, TableConfig, UncertaintyConfig
from snooker_ai.physics import PooltoolSimulator
from snooker_ai.planner import perturb_state
from snooker_ai.rules import adjudicate
from snooker_ai.table_geometry import ball_position_allowed, ball_position_issue

T, P = TableConfig(), PhysicsConfig()


def brown_mouth_state():
    balls = [Ball(c, c, *(T.spots[c] if c != "brown" else (0.1, T.length / 2))) for c in T.spots]
    return State(tuple(balls + [Ball("cue", "white", 0.18, T.length / 2)]), phase="colour")


@pytest.mark.integration
def test_reproduce_unpotted_brown_at_middle_pocket_and_continue_training():
    state = brown_mouth_state()
    shot = make_executable(state, Shot(180, 0.16981132075471697, target_id="brown"), T, P)
    result = PooltoolSimulator().simulate(state, shot)
    x, y = result.final_positions["brown"]
    assert "brown" not in result.potted
    assert 0 < x < P.radius - 1e-6  # The old inset-rectangle check rejected this.
    assert y == pytest.approx(T.length / 2)
    transition = adjudicate(state, shot, result, T, P)
    transition.state.validate(T, P)
    env = SelfPlayEnv(seed=3, max_candidates=6, search_iterations=0, domain_randomization=False)
    env.state = transition.state
    observation = env.prepare()
    assert observation["candidate_mask"].any()
    assert env.state.by_id["brown"].x == x  # No clamping or relocation of the ball.


@pytest.mark.parametrize("xy", [(0.02, T.length / 2), (T.width - 0.02, T.length / 2)])
def test_middle_pocket_mouth_can_contain_valid_centres_outside_inset_rectangle(xy):
    assert ball_position_allowed(xy, T, P.radius)


@pytest.mark.parametrize(
    "xy",
    [
        (-0.001, 1.0),
        (T.width + 0.001, 1.0),
        (0.01, 0.8),
        (0.01, T.length / 2 - 0.10),
        (0.015, T.length / 2),
        (float("nan"), 1.0),
    ],
)
def test_genuine_outside_cushion_jaw_and_capture_region_still_rejected(xy):
    assert ball_position_issue(xy, T, P.radius) is not None


def test_position_error_identifies_ball_coordinates_and_geometric_obstacle():
    state = State(
        (Ball("cue", "white", 0.8, 1.0), Ball("brown", "brown", 0.01, 0.8)), phase="colour"
    )
    with pytest.raises(ValueError, match=r"brown at x=0.01, y=0.8: intersects cushion"):
        state.validate(T, P)


def test_uncertainty_sampling_respects_pocket_geometry_without_freezing_the_ball():
    state = State(
        (Ball("cue", "white", 0.8, 1.0), Ball("brown", "brown", 0.02, T.length / 2)), phase="colour"
    )
    rng = np.random.default_rng(4)
    uncertainty = UncertaintyConfig(position_std_m=0.0005)
    positions = []
    for _ in range(16):
        sampled = perturb_state(state, T, P, uncertainty, rng)
        sampled.validate(T, P)
        positions.append(sampled.by_id["brown"].xy)
    assert np.std(np.asarray(positions)[:, 0]) > 0.0001


def test_episode_geometry_is_shared_between_truth_perception_and_planning():
    env = SelfPlayEnv(seed=9, max_candidates=6, search_iterations=0)
    env.reset()
    assert env.observed_table == env.actual_simulator.table_config == env.planner.table
    assert env.planner.simulator.table_config == env.observed_table


def test_failure_diagnostic_preserves_problematic_coordinates_and_shot(tmp_path):
    env = SelfPlayEnv(seed=9, max_candidates=6, search_iterations=0, diagnostics_dir=str(tmp_path))
    env.reset()
    env.last_before = env.state
    env.last_nominal_shot = env.last_executed_shot = env.candidates[0].shot
    env.state = replace(
        env.state,
        balls=tuple(replace(b, x=-0.5) if b.id == "brown" else b for b in env.state.balls),
    )
    diagnostic = env.save_failure("original traceback")
    data = json.loads(open(diagnostic, encoding="utf-8").read())
    assert next(b for b in data["state"]["balls"] if b["id"] == "brown")["x"] == -0.5
    assert data["traceback"] == "original traceback"
    assert data["executed_shot"] == json.loads(json.dumps(asdict(env.last_executed_shot)))
