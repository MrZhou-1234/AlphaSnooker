import json
from dataclasses import replace

import pytest

from snooker_ai.model import Ball, PhysicsConfig, SearchConfig, Shot, State, TableConfig, UncertaintyConfig
from snooker_ai.planner import Planner
from snooker_ai.shot_difficulty import estimate_shot_difficulty
from snooker_ai.tactical_planning import search_options


def diagnostic_planner(path=None):
    planner = Planner.__new__(Planner)
    planner.search = SearchConfig(difficulty_calibration_path=path)
    planner.table, planner.physics, planner.uncertainty = TableConfig(), PhysicsConfig(), UncertaintyConfig()
    planner._difficulty_domains = {}
    return planner


def nominal(planner):
    state = State((Ball("cue", "white", .65, planner.table.length/2),
                   Ball("red1", "red", 1.25, planner.table.length/2)))
    shot = Shot(0, .85, target_id="red1", pocket_id="rc", intent="attack")
    return state, shot, estimate_shot_difficulty(state, shot, planner.table, planner.physics)


def test_uncalibrated_default_never_claims_a_probability():
    planner = diagnostic_planner()
    state, shot, result = nominal(planner)
    actual = planner.calibrated_difficulty(state, shot, {}, result)
    assert actual is result and actual.success_probability is None and not actual.calibrated


@pytest.mark.parametrize("contents", ["invalid json", json.dumps({"models": {}, "domain_hash": "wrong"})])
def test_unavailable_or_out_of_scope_calibration_preserves_heuristic(tmp_path, contents):
    path = tmp_path / "calibration.json"
    path.write_text(contents)
    planner = diagnostic_planner(str(path))
    state, shot, result = nominal(planner)
    actual = planner.calibrated_difficulty(state, shot, {}, result)
    assert actual.success_probability is None and not actual.calibrated
    assert actual.heuristic_success_score == result.heuristic_success_score
    assert actual.features["calibration_status"] in {"unavailable", "not_ready_or_out_of_scope"}


def test_new_screen_budgets_and_calibration_path_survive_training_forwarding():
    config = SearchConfig(escape_risk_screen=True, escape_risk_samples=12,
                          escape_risk_top_k=9, difficulty_calibration_path="models/difficulty.json")
    actual = SearchConfig(**search_options(config))
    assert actual.escape_risk_screen and actual.escape_risk_samples == 12
    assert actual.escape_risk_top_k == 9 and actual.difficulty_calibration_path == config.difficulty_calibration_path
    assert actual.tree_simulations == 0


def test_invalid_screen_budget_and_artifact_path_rejected():
    for change in ({"escape_risk_samples":0}, {"escape_risk_top_k":0}, {"difficulty_calibration_path":5}):
        with pytest.raises(ValueError):
            replace(SearchConfig(), **change)
