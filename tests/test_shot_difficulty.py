import json
import math
from dataclasses import replace

import numpy as np
import pytest

from snooker_ai.cueing import assess_cueing
from snooker_ai.model import Ball, Outcome, PhysicsConfig, Shot, State, TableConfig
from snooker_ai.shot_difficulty import (
    DifficultyWeights,
    classify_band,
    estimate_shot_difficulty,
    score_features,
)


def test_score_is_monotone_in_difficulty_features():
    base = {
        "cue_distance_m": 0.6,
        "object_distance_m": 0.6,
        "cut_angle_deg": 5,
        "blocked": 0,
        "cue_cushion": 0,
        "restricted": 0,
        "elevation_deg": 0,
        "pocket_angle_deg": 0,
    }
    q0 = score_features(base, DifficultyWeights())
    for key, value in (
        ("cue_distance_m", 2.0),
        ("object_distance_m", 2.0),
        ("cut_angle_deg", 60),
        ("blocked", 1),
        ("cue_cushion", 1),
        ("restricted", 1),
        ("elevation_deg", 20),
    ):
        q = score_features(dict(base, **{key: value}), DifficultyWeights())
        assert q < q0, (key, q, q0)


def test_bands():
    assert (
        classify_band(
            {
                "has_target": True,
                "cue_distance_m": 0.6,
                "object_distance_m": 0.6,
                "cut_angle_deg": 5,
            },
            0.95,
        )
        == "easy"
    )
    assert (
        classify_band(
            {
                "has_target": True,
                "cue_distance_m": 2.2,
                "object_distance_m": 1.8,
                "cut_angle_deg": 50,
            },
            0.5,
        )
        == "hard"
    )
    assert classify_band({"has_target": False}, 0.5) == "escape"


def test_estimate_without_target_is_escape():
    state = State(balls=(Ball("cue", "white", 0.3, 1.0),))
    shot = Shot(0.0, 1.0)
    result = estimate_shot_difficulty(state, shot, TableConfig(), PhysicsConfig())
    assert result.band == "escape"
    assert result.success_probability is None
    assert result.heuristic_success_score is None
    assert result.difficulty is None
    assert result.objective == "unspecified"


@pytest.mark.parametrize(
    "pocket_id,axis",
    [
        ("lc", (-1, 0)),
        ("rc", (1, 0)),
        ("lb", (-1, -1)),
        ("rb", (1, -1)),
        ("lt", (-1, 1)),
        ("rt", (1, 1)),
    ],
)
def test_real_pocket_axis_has_zero_angle_for_square_entry(pocket_id, axis):
    table, physics = TableConfig(), PhysicsConfig()
    axis = np.array(axis) / np.linalg.norm(axis)
    target = np.array(table.pockets[pocket_id]) - 0.6 * axis
    cue = target - 0.7 * axis
    state = State((Ball("cue", "white", *cue), Ball("red1", "red", *target)))
    shot = Shot(
        math.degrees(math.atan2(axis[1], axis[0])) % 360,
        1,
        target_id="red1",
        pocket_id=pocket_id,
        elevation_deg=5,
    )
    result = estimate_shot_difficulty(state, shot, table, physics)
    assert result.features["pocket_angle_deg"] == pytest.approx(0, abs=1e-5)
    assert result.features["cut_angle_deg"] == pytest.approx(0, abs=1e-5)
    assert result.success_probability is None
    assert result.calibrated is False
    assert result.difficulty == pytest.approx(1 - result.heuristic_success_score)


def test_cut_angle_and_pocket_entry_angle_are_independent():
    table, physics = TableConfig(), PhysicsConfig()
    target = np.array((1.25, table.length / 2))
    shot = Shot(0, 1, target_id="red1", pocket_id="rc", elevation_deg=5)
    straight = State((Ball("cue", "white", 0.6, target[1]), Ball("red1", "red", *target)))
    cut = replace(
        straight, balls=(replace(straight.cue, y=target[1] - 0.3), straight.by_id["red1"])
    )
    a, b = [estimate_shot_difficulty(s, shot, table, physics) for s in (straight, cut)]
    assert a.features["cut_angle_deg"] < b.features["cut_angle_deg"]
    assert a.features["pocket_angle_deg"] == b.features["pocket_angle_deg"] == 0


def test_rear_obstacle_changes_real_cueing_difficulty():
    table, physics = TableConfig(), PhysicsConfig()
    clear = State((Ball("cue", "white", 0.8, 1.1), Ball("red1", "red", 0.8, 2)))
    blocked = replace(clear, balls=clear.balls + (Ball("red2", "red", 0.8, 0.95),))
    shot = Shot(90, 1, target_id="red1", pocket_id="rt", elevation_deg=3)
    assert assess_cueing(clear, shot, table, physics).feasible
    assert not assess_cueing(blocked, shot, table, physics).feasible
    first, second = [estimate_shot_difficulty(s, shot, table, physics) for s in (clear, blocked)]
    assert second.features["cueing_obstacle"] == "ball:red2"
    assert second.features["restricted"] > first.features["restricted"]
    assert second.heuristic_success_score == 0 < first.heuristic_success_score


def test_in_hand_uses_placed_ball_and_contact_point():
    table, physics = TableConfig(), PhysicsConfig()
    state = State((Ball("cue", "white", 0.3, 1.0), Ball("red1", "red", 1.2, 1.8)), cue_in_hand=True)
    shot = Shot(65, 1, target_id="red1", pocket_id="rt", cue_position=(0.8, 0.6), elevation_deg=5)
    placed = replace(state, balls=(replace(state.cue, x=0.8, y=0.6), state.by_id["red1"]))
    first = estimate_shot_difficulty(state, shot, table, physics)
    second = estimate_shot_difficulty(placed, shot, table, physics)
    assert first.features == second.features
    outgoing = np.array(table.pockets["rt"]) - state.by_id["red1"].xy
    ghost = state.by_id["red1"].xy - 2 * physics.radius * outgoing / np.linalg.norm(outgoing)
    assert first.features["cue_distance_m"] == pytest.approx(
        np.linalg.norm(ghost - shot.cue_position)
    )


@pytest.mark.parametrize("intent", ["escape", "multi_escape", "safety"])
def test_no_pocket_is_contact_objective_not_easy_pot(intent):
    table, physics = TableConfig(), PhysicsConfig()
    state = State((Ball("cue", "white", 0.65, 1.7845), Ball("red1", "red", 1.25, 1.7845)))
    result = estimate_shot_difficulty(
        state, Shot(0, 1, target_id="red1", intent=intent, elevation_deg=5), table, physics
    )
    assert result.objective == "legal_contact"
    assert result.band == "escape"
    assert result.features["object_distance_m"] is None
    assert result.features["pocket_angle_deg"] is None
    assert result.success_probability is None
    assert 0 <= result.heuristic_success_score <= 1
    json.dumps(result.to_dict(), allow_nan=False)


def test_event_and_trajectory_route_lengths_stop_at_hit_and_pot():
    table, physics = TableConfig(), PhysicsConfig()
    state = State((Ball("cue", "white", 0.4, 0.6), Ball("red1", "red", 1.2, 2)))
    contact = {
        "type": "ball_ball",
        "ids": ["cue", "red1"],
        "time": 0.2,
        "balls": {
            "cue": {"position_m": [1.16, 1.96], "velocity_before_mps": [0.5, 0.5]},
            "red1": {"position_m": [1.2, 2], "velocity_after_mps": [0.5, 0.3]},
        },
    }
    outcome = Outcome(
        {},
        potted=("red1",),
        duration=0.7,
        events=[contact, {"type": "ball_pocket", "ids": ["red1", "rt"], "time": 0.5}],
        trajectories={
            "cue": [[0, 0.4, 0.6], [0.1, 0.02625, 0.9], [0.2, 1.16, 1.96], [0.6, -10, -10]],
            "red1": [
                [0, 1.2, 2],
                [0.2, 1.2, 2],
                [0.3, 1.7, 2.3],
                [0.5, 1.76, 3.5],
                [0.6, -10, -10],
            ],
        },
    )
    shot = Shot(90, 1, target_id="red1", pocket_id="rt", intent="bank", elevation_deg=5)
    result = estimate_shot_difficulty(state, shot, table, physics, outcome=outcome)
    expected_cue = np.linalg.norm(np.array([0.4, 0.6]) - [0.02625, 0.9]) + np.linalg.norm(
        np.array([0.02625, 0.9]) - [1.16, 1.96]
    )
    expected_target = np.linalg.norm(np.array([1.2, 2]) - [1.7, 2.3]) + np.linalg.norm(
        np.array([1.7, 2.3]) - [1.76, 3.5]
    )
    assert result.features["cue_distance_m"] == pytest.approx(expected_cue)
    assert result.features["object_distance_m"] == pytest.approx(expected_target)
    expected_angle = math.degrees(math.acos(1.26 / (math.hypot(0.06, 1.2) * math.sqrt(2))))
    assert result.features["pocket_angle_deg"] == pytest.approx(expected_angle)
    assert result.features["cue_distance_source"] == "trajectory_polyline"


def test_legacy_empty_route_and_missing_entry_are_explicit_proxies():
    table, physics = TableConfig(), PhysicsConfig()
    state = State((Ball("cue", "white", 0.6, 1.5), Ball("red1", "red", 1.2, 1.5)))
    shot = Shot(0, 1, target_id="red1", pocket_id="rt", intent="bank", elevation_deg=5)
    outcome = Outcome(
        {},
        potted=("red1",),
        duration=0.5,
        events=[
            {
                "type": "ball_linear_cushion",
                "ids": ["red1", "rail"],
                "time": 0.3,
                "position_m": [1.7, 2.3],
            },
            {"type": "ball_pocket", "ids": ["red1", "rt"], "time": 0.5},
        ],
    )
    result = estimate_shot_difficulty(state, shot, table, physics, outcome=outcome)
    assert result.features["object_distance_source"].endswith("pocket_centre_proxy")
    assert result.features["cue_distance_source"] == "route_unknown_direct_lower_bound"
    json.dumps(result.to_dict(), allow_nan=False)


def test_metadata_reads_real_collision_kinematics():
    from snooker_ai.physics import PooltoolSimulator

    table, physics = TableConfig(), PhysicsConfig()
    state = State(
        (Ball("cue", "white", 0.6, table.length / 2), Ball("red1", "red", 1.2, table.length / 2))
    )
    shot = Shot(0, 0.9, target_id="red1", pocket_id="rc", top=0.18, elevation_deg=3)
    outcome = PooltoolSimulator(table, physics).simulate(state, shot, trajectories=True)
    assert outcome.first_contacts == ("red1",)
    result = estimate_shot_difficulty(state, shot, table, physics, outcome=outcome)
    assert result.features["cue_distance_m"] == pytest.approx(0.6 - 2 * physics.radius, abs=0.002)
    assert result.features["pocket_angle_deg"] == pytest.approx(0, abs=0.1)
    assert result.features["object_distance_source"] == "trajectory_polyline"


def test_underhit_does_not_become_zero_distance_easy_pot():
    table, physics = TableConfig(), PhysicsConfig()
    state = State(
        (Ball("cue", "white", 0.6, table.length / 2), Ball("red1", "red", 1.2, table.length / 2))
    )
    outcome = Outcome({"cue": (0.7, table.length / 2), "red1": (1.3, table.length / 2)}, duration=1)
    shot = Shot(0, 0.1, target_id="red1", pocket_id="rc", elevation_deg=3)
    result = estimate_shot_difficulty(state, shot, table, physics, outcome=outcome)
    assert result.features["object_observed_polyline_m"] == pytest.approx(0.1)
    assert result.features["object_distance_m"] == pytest.approx(table.pockets["rc"][0] - 1.2)
    assert result.features["object_distance_source"].endswith("remaining_pocket_proxy")


def test_unobserved_complex_route_has_unknown_score():
    table, physics = TableConfig(), PhysicsConfig()
    state = State((Ball("cue", "white", 0.6, 1.5), Ball("red1", "red", 1.2, 1.5)))
    shot = Shot(0, 1, target_id="red1", pocket_id="rt", intent="bank", elevation_deg=5)
    result = estimate_shot_difficulty(state, shot, table, physics)
    assert result.heuristic_success_score is None
    assert result.features["pocket_angle_deg"] is None
    assert result.features["unavailable_reason"] == "unobserved_complex_route"


def test_decision_and_legacy_sparse_events_are_safe_json():
    table, physics = TableConfig(), PhysicsConfig()
    state = State((Ball("cue", "white", 0.6, 1.5), Ball("red1", "red", 1.2, 1.5)))
    decision = Shot(0, 0.1, decision="concede")
    result = estimate_shot_difficulty(state, decision, table, physics)
    assert result.objective == "decision"
    assert result.heuristic_success_score is None
    malformed = Outcome({}, events=[None, {"type": "ball_ball", "ids": None, "balls": None}])
    attack = Shot(0, 1, target_id="red1", pocket_id="rc", elevation_deg=3)
    json.dumps(
        estimate_shot_difficulty(state, attack, table, physics, outcome=malformed).to_dict(),
        allow_nan=False,
    )
