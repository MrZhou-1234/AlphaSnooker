"""Geometric independence and constructive constraints of the Phase2 stress data."""
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from snooker_ai.cueing import assess_cueing, make_executable
from snooker_ai.cushion_shots import is_cue_on_cushion
from snooker_ai.geometry import angle, path_clear
from snooker_ai.model import PhysicsConfig, Shot, State, TableConfig
from snooker_ai.phase2_validation_data import build_dataset, geometry_hash
from snooker_ai.recording import atomic_json
from snooker_ai.robustness_data import GROUPS, load_dataset
from snooker_ai.snookers import snooker_assessment
from snooker_ai.tactical_routes import clear_segments


@pytest.fixture(scope="module")
def balanced():
    return build_dataset(count_per_tag=20, seed=20261031)


def test_balanced_160_unique_physical_layouts_not_score_or_id_copies(balanced):
    assert len(balanced["cases"]) == 160
    assert Counter(tag for case in balanced["cases"] for tag in case["tags"]) == dict.fromkeys(GROUPS, 20)
    states = [State.from_dict(case["state"]) for case in balanced["cases"]]
    keys = {geometry_hash(state) for state in states}
    assert len(keys) == 160
    for state in states:
        state.validate(TableConfig(), PhysicsConfig())
    first = states[0]
    changed = replace(first, scores=(999, 0), player=1,
                      balls=tuple(replace(b, id="renamed_"+b.id) for b in first.balls))
    assert geometry_hash(first) == geometry_hash(changed)


def test_twenty_kick_cases_are_actually_blocked_with_constructive_escape_routes(balanced):
    cases = [case for case in balanced["cases"] if case["tags"] == ["cue-cushion-first"]]
    table, physics = TableConfig(), PhysicsConfig()
    cue_xy, target_xy, fractions = [], [], []
    mirror_patterns = set()
    for case in cases:
        state = State.from_dict(case["state"])
        annotations = case["case_annotations"]
        target = state.by_id["red1"]
        assert annotations["ensure_direct_blocked"]
        assert not path_clear(state, state.cue.xy, target.xy, {"cue","red1"}, physics.radius)
        assert not snooker_assessment(state, table, physics).full_ball_available
        points = [np.array(point) for point in annotations["geometric_escape_route"]]
        assert len(points) == 3
        assert np.allclose(points[0], state.cue.xy) and np.allclose(points[-1], target.xy)
        assert clear_segments(state, points, {"cue","red1"}, physics.radius)
        cue_xy.append(state.cue.xy)
        target_xy.append(target.xy)
        fractions.append(annotations["blocker_fraction"])
        mirror_patterns.add((annotations["mirror_x"], annotations["mirror_y"]))
    assert len(mirror_patterns) == 4
    assert np.ptp(np.array(cue_xy)[:,0]) > .8
    assert np.ptp(np.array(cue_xy)[:,1]) > 1.5
    assert np.ptp(np.array(target_xy)[:,1]) > 1.5
    assert max(fractions)-min(fractions) > .25


def test_twenty_near_cushion_cases_have_real_shaft_constraint_and_seed_trigger(balanced):
    cases = [case for case in balanced["cases"] if case["tags"] == ["safety/escape"]]
    table, physics = TableConfig(), PhysicsConfig()
    rails = Counter()
    for case in cases:
        state = State.from_dict(case["state"])
        notes = case["case_annotations"]
        assert notes["near_cushion"] and notes["rest_or_backhand_restricted"]
        assert is_cue_on_cushion(state, table, physics)
        assert not state.cue_in_hand
        target = state.by_id["red1"]
        assert path_clear(state, state.cue.xy, target.xy, {"cue","red1"}, physics.radius)
        flat = Shot(angle(target.xy-state.cue.xy), .7, target_id="red1", intent="safety", elevation_deg=0)
        assert not assess_cueing(state, flat, table, physics).feasible
        raised = make_executable(state, flat, table, physics)
        assert raised is not None and raised.elevation_deg > 0
        assert assess_cueing(state, raised, table, physics).feasible
        rails[notes["rail_index"]] += 1
    assert rails == {0:5, 1:5, 2:5, 3:5}


def test_bank_and_jaw_have_distinct_approach_geometry_not_five_discrete_layouts(balanced):
    for tag in ("bank", "jaw-sensitive"):
        cases = [case for case in balanced["cases"] if case["tags"] == [tag]]
        coordinates = []
        for case in cases:
            state = State.from_dict(case["state"])
            notes = case["case_annotations"]
            coordinates.append(state.by_id[notes["target_id"]].xy)
            if tag == "bank":
                route = notes["object_route"]
                assert len(route) == 3 and notes["object_rail_count"] == 1
                assert np.allclose(route[-1], TableConfig().pockets[notes["pocket_id"]])
            else:
                assert notes["jaw_sensitive_geometry"]
                assert .70 < notes["approach_alignment"] < 1
        assert len({tuple(row) for row in coordinates}) == 20
        assert np.ptp(np.array(coordinates)[:,0]) > .2 * TableConfig().width


def test_full_and_in_hand_states_preserve_rules_and_fifteen_reds(balanced):
    full = [case for case in balanced["cases"] if case["tags"] == ["full"]]
    assert all(len(State.from_dict(case["state"]).reds) == 15 for case in full)
    assert sum(case["case_annotations"]["opening_rack"] for case in full) == 1
    in_hand = [State.from_dict(case["state"]) for case in balanced["cases"] if case["tags"] == ["in-hand"]]
    assert all(state.cue_in_hand and state.hand_area == "d" for state in in_hand)


def test_dataset_roundtrip_and_seed_reproducibility(tmp_path, balanced):
    target = tmp_path/"states.json"
    atomic_json(target, balanced)
    loaded = load_dataset(target)
    assert len(loaded["cases"]) == 160
    smaller = build_dataset(2, 20261031)
    assert smaller == build_dataset(2, 20261031)
    assert [case["case_annotations"]["geometry_sha256_without_scores_or_ids"] for case in smaller["cases"]] == [case["case_annotations"]["geometry_sha256_without_scores_or_ids"] for case in balanced["cases"][:16]]
    assert build_dataset(1, 20261101)["cases"][0]["state"] != smaller["cases"][0]["state"]


def test_invalid_budget_rejected():
    with pytest.raises(ValueError, match="positive"):
        build_dataset(0)
