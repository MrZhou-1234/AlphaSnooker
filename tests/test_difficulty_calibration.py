"""Synthetic statistical checks; these tests do not establish simulator strength."""

import copy
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from snooker_ai.difficulty_calibration import (
    FEATURE_SCHEMA,
    FEATURE_NAMES,
    Gates,
    _metrics,
    calibrate_result,
    evaluate,
    fit,
    make_domain,
    nominal_row,
    normalized_features,
    probability,
    split_groups,
)
from snooker_ai.model import PhysicsConfig, Shot, TableConfig, UncertaintyConfig
from snooker_ai.shot_difficulty import DifficultyResult


@pytest.fixture(scope="module")
def domain():
    return make_domain(TableConfig(), PhysicsConfig(), UncertaintyConfig())


def records(domain, cases=60):
    data = []
    for case in range(cases):
        for objective in ("legal_pot", "legal_contact"):
            for candidate, score in (("easy", 0.9), ("hard", 0.1)):
                difficulty = DifficultyResult(
                    None,
                    1 - score,
                    "medium",
                    {
                        "cue_distance_m": 0.5 if score > 0.5 else 2.0,
                        "object_distance_m": 0.5 if objective == "legal_pot" else None,
                        "cut_angle_deg": 10 if objective == "legal_pot" else None,
                        "pocket_angle_deg": 0 if objective == "legal_pot" else None,
                        "cue_position_m": [0.8, 1.0],
                        "cue_distance_source": "event_polyline",
                        "object_distance_source": "trajectory_polyline",
                        "blocked": 0,
                        "cue_cushion": 0,
                        "restricted": 0,
                    },
                    score,
                    objective,
                )
                shot = Shot(
                    30,
                    1.0,
                    side=0.1,
                    top=0.2,
                    elevation_deg=3,
                    target_id="red1",
                    pocket_id="rt" if objective == "legal_pot" else None,
                    intent="attack" if objective == "legal_pot" else "escape",
                )
                base = nominal_row(f"case-{case}", candidate, objective, difficulty, shot, domain)
                for trial in range(10):
                    success = trial < (9 if score > 0.5 else 1)
                    row = copy.deepcopy(base)
                    row["execution"] = {
                        "points": int(success and objective == "legal_pot"),
                        "foul_points": 0 if success else 4,
                        "first_contacts": ["red1"] if success else [],
                        "simulation_error": False,
                    }
                    data.append(row)
    return data


@pytest.fixture(scope="module")
def fitted(domain):
    data = records(domain)
    return fit(data, domain, bootstrap=200), data


def test_domain_contains_exact_physics_noise_feature_and_code_hashes(domain):
    assert domain["feature_schema"] == FEATURE_SCHEMA
    assert "uncertainty" in domain and "physics" in domain
    assert "shot_difficulty.py" in domain["code_hashes"]
    assert "difficulty_calibration.py" in domain["code_hashes"]
    assert domain == json.loads(json.dumps(domain))


def test_group_split_is_deterministic_disjoint_and_complete():
    groups = [f"g{i}" for i in range(60)]
    split = split_groups(groups, 123)
    assert split == split_groups(groups[::-1], 123)
    assert split != split_groups(groups, 124)
    a, b, c = [set(split[key]) for key in ("train", "calibration", "holdout")]
    assert not a & b and not a & c and not b & c
    assert a | b | c == set(groups)


def test_ready_requires_separate_models_and_heldout_baseline_improvement(fitted, domain):
    artifact, data = fitted
    assert artifact["status"] == "ready"
    assert len(artifact["feature_names"]) == len(FEATURE_NAMES)
    for model in artifact["models"].values():
        assert model["status"] == "ready"
        assert model["platt_scale"] >= 0
        report = model["holdout"]
        assert report["brier_improvement_case_bootstrap95"][0] > 0
        assert report["model"]["logloss"] < report["constant_baseline"]["logloss"]
        assert report["model"]["ece"] < 0.1
    assert 0 < probability(artifact, data[0], domain) < 1
    json.dumps(artifact, allow_nan=False)


def test_too_few_cases_never_expose_probability(domain):
    data = records(domain, cases=8)
    artifact = fit(data, domain, bootstrap=200)
    assert artifact["status"] == "not_ready"
    assert probability(artifact, data[0], domain) is None
    assert "insufficient_holdout_cases" in artifact["models"]["legal_pot"]["reasons"]
    with pytest.raises(ValueError, match="ten independent"):
        Gates(min_holdout_cases=2)


def test_domain_change_and_feature_extrapolation_fail_closed(fitted, domain):
    artifact, data = fitted
    other = copy.deepcopy(domain)
    other["physics"]["rolling_friction"] *= 2
    assert probability(artifact, data[0], other) is None
    changed = copy.deepcopy(data[0])
    changed["shot"]["cue_speed_mps"] = 2.0
    assert probability(artifact, changed, domain) is None
    changed["shot"]["cue_speed_mps"] = float("nan")
    assert probability(artifact, changed, domain) is None


def test_grouped_validation_rejects_train_case_and_never_changes_model(fitted, domain):
    artifact, data = fitted
    before = json.dumps(artifact, sort_keys=True)
    with pytest.raises(ValueError, match="training/calibration"):
        evaluate(artifact, data, domain, bootstrap=200)
    holdout = set(artifact["split_groups"]["holdout"])
    rows = [r for r in data if r["group_id"] in holdout]
    report = evaluate(artifact, rows, domain, bootstrap=200)
    assert report["reports"]["legal_pot"]["cases"] == len(holdout)
    assert json.dumps(artifact, sort_keys=True) == before


def test_raw_labels_cannot_be_replaced_and_trials_must_share_nominal_features(domain):
    data = records(domain, cases=2)
    altered = copy.deepcopy(data)
    altered[0]["label"] = 0
    with pytest.raises(ValueError, match="contradicts raw"):
        fit(altered, domain, bootstrap=200)
    altered = copy.deepcopy(data)
    altered[1]["shot"]["side"] += 0.1
    with pytest.raises(ValueError, match="features changed"):
        fit(altered, domain, bootstrap=200)
    altered = copy.deepcopy(data)
    altered[1]["group_id"] = "another_group"
    with pytest.raises(ValueError, match="multiple groups"):
        fit(altered, domain, bootstrap=200)


def test_old_wrong_geometry_schema_and_mixed_domain_are_rejected(domain):
    data = records(domain, cases=2)
    altered = copy.deepcopy(data)
    del altered[0]["difficulty"]["features"]["cue_distance_source"]
    with pytest.raises(ValueError, match="re-extracted"):
        fit(altered, domain, bootstrap=200)
    altered = copy.deepcopy(data)
    altered[0]["domain_hash"] = "different"
    with pytest.raises(ValueError, match="mix simulator"):
        fit(altered, domain, bootstrap=200)


def test_case_balancing_does_not_let_repeated_easy_trials_dominate():
    labels = np.r_[np.zeros(100), 1.0]
    prediction = np.zeros(101)
    groups = np.array(["easy"] * 100 + ["hard"])
    assert _metrics(labels, prediction, groups)["brier"] == pytest.approx(0.5, abs=1e-5)


def test_stroke_and_route_parameters_are_present_in_features(domain):
    row = records(domain, cases=1)[0]
    base = normalized_features(row)
    for key in ("side", "top", "cue_speed_mps", "elevation_deg"):
        changed = copy.deepcopy(row)
        changed["shot"][key] += 0.1
        assert not np.array_equal(base, normalized_features(changed))
    changed = copy.deepcopy(row)
    changed["route"]["cue_cushion_before_first_ball"] = True
    assert not np.array_equal(base, normalized_features(changed))


def test_calibrate_result_changes_only_diagnostics(fitted, domain):
    artifact, data = fitted
    row = data[0]
    result = DifficultyResult(**row["difficulty"])
    calibrated = calibrate_result(result, row["shot"], row["route"], artifact, domain)
    assert calibrated.calibrated
    assert calibrated.success_probability is not None
    assert calibrated.heuristic_success_score == result.heuristic_success_score
    assert result.success_probability is None


def test_nonpredictive_features_do_not_pass_holdout_gate(domain):
    data = records(domain)
    for index, row in enumerate(data):
        success = index % 10 < 5
        row["execution"] = {
            "points": int(success and row["objective"] == "legal_pot"),
            "foul_points": 0 if success else 4,
            "first_contacts": ["red1"] if success else [],
            "simulation_error": False,
        }
    artifact = fit(data, domain, bootstrap=200)
    assert artifact["status"] == "not_ready"
    for model in artifact["models"].values():
        assert "brier_improvement_not_established" in model["reasons"]
    assert probability(artifact, data[0], domain) is None


def test_simulation_failures_are_labelled_failures(domain):
    data = records(domain, cases=2)
    data[0]["execution"] = {"simulation_error": True}
    data[0]["label"] = 1
    with pytest.raises(ValueError, match="contradicts raw"):
        fit(data, domain, bootstrap=200)


def test_cli_fit_and_independent_evaluate_preserve_artifacts(tmp_path, domain):
    data = records(domain)
    path = tmp_path / "records.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in data), encoding="utf-8")
    domain_path = tmp_path / "domain.json"
    domain_path.write_text(json.dumps(domain), encoding="utf-8")
    artifact_path = tmp_path / "model.json"
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    base = [sys.executable, "-m", "snooker_ai.difficulty_calibration"]
    command = [
        *base,
        "fit",
        "--records",
        str(path),
        "--domain",
        str(domain_path),
        "--out",
        str(artifact_path),
        "--bootstrap",
        "200",
    ]
    completed = subprocess.run(command, env=env, capture_output=True, text=True, check=True)
    assert json.loads(completed.stdout)["status"] == "ready"
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    before = artifact_path.read_bytes()
    holdout = set(artifact["split_groups"]["holdout"])
    independent = tmp_path / "holdout.jsonl"
    independent.write_text(
        "".join(json.dumps(row) + "\n" for row in data if row["group_id"] in holdout),
        encoding="utf-8",
    )
    subprocess.run(
        [
            *base,
            "evaluate",
            "--records",
            str(independent),
            "--domain",
            str(domain_path),
            "--model",
            str(artifact_path),
            "--out",
            str(tmp_path / "evaluation.json"),
            "--bootstrap",
            "200",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert artifact_path.read_bytes() == before
    duplicate = subprocess.run(command, env=env, capture_output=True, text=True)
    assert duplicate.returncode != 0
    assert artifact_path.read_bytes() == before
