from snooker_ai.cushion_shots import cushion_rest_shots, is_cue_on_cushion
from snooker_ai.model import Ball, PhysicsConfig, State, TableConfig

import math
from dataclasses import replace

import numpy as np
import pytest

from snooker_ai.cueing import assess_cueing


def test_cushion_seeds_only_near_rail():
    table = TableConfig()
    physics = PhysicsConfig()
    r = physics.radius
    frozen = State(
        balls=(
            Ball("cue", "white", r + 0.001, 1.2),
            Ball("red1", "red", 0.8, 2.0),
        )
    )
    assert is_cue_on_cushion(frozen, table, physics)
    shots = cushion_rest_shots(frozen, table, physics)
    assert shots
    assert all(s.intent == "safety" for s in shots)
    assert all(s.elevation_deg > 0 for s in shots)
    assert all(s.top > 0 for s in shots)

    normal = State(
        balls=(
            Ball("cue", "white", 0.4, 1.2),
            Ball("red1", "red", 0.8, 2.0),
        )
    )
    assert not is_cue_on_cushion(normal, table, physics)
    assert cushion_rest_shots(normal, table, physics) == []


def test_visible_near_target_has_priority_over_input_order():
    table, physics = TableConfig(), PhysicsConfig()
    state = State(
        (
            Ball("cue", "white", physics.radius + 0.001, 1.7),
            Ball("red_far", "red", 1.5, 2.8),
            Ball("red_near", "red", 0.5, 1.9),
        )
    )
    shots = cushion_rest_shots(state, table, physics, max_shots=1)
    assert len(shots) == 1
    assert shots[0].target_id == "red_near"
    assert assess_cueing(state, shots[0], table, physics).feasible


def test_blocked_targets_are_left_to_escape_search():
    table, physics = TableConfig(), PhysicsConfig()
    state = State(
        (
            Ball("cue", "white", physics.radius + 0.001, 1.7),
            Ball("red_far", "red", 1.2, 1.7),
            Ball("blue", "blue", 0.4, 1.7),
            Ball("red_clear", "red", 0.7, 2.3),
        )
    )
    shots = cushion_rest_shots(state, table, physics)
    assert shots
    assert all(s.target_id == "red_clear" for s in shots)
    assert cushion_rest_shots(state, table, physics, max_shots=0) == []
    assert cushion_rest_shots(replace(state, cue_in_hand=True), table, physics) == []


@pytest.mark.parametrize("target", [(0.5, 0.8), (0.4, 3.1)])
def test_seed_contact_aperture_and_distance_speed_reach_target(target):
    from snooker_ai.physics import PooltoolSimulator

    table, physics = TableConfig(), PhysicsConfig()
    state = State((Ball("cue", "white", physics.radius + 0.001, 0.4), Ball("red1", "red", *target)))
    shots = cushion_rest_shots(state, table, physics)
    assert shots
    distance = np.linalg.norm(state.by_id["red1"].xy - state.cue.xy)
    base = math.degrees(math.atan2(target[1] - 0.4, target[0] - state.cue.x))
    for shot in shots:
        difference = abs((shot.phi_deg - base + 180) % 360 - 180)
        assert difference <= 0.36 * math.degrees(math.asin(2 * physics.radius / distance)) + 1e-8
        assert assess_cueing(state, shot, table, physics).feasible
        shot.validate(physics)
    if distance > 2:
        assert shots[0].cue_speed_mps > 0.55
    outcome = PooltoolSimulator(table, physics).simulate(state, shots[0])
    assert outcome.first_contacts == ("red1",)
