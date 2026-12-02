"""Regression checks for real fixed-state schemas and read-only A/B reports."""

import hashlib
import json
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from snooker_ai.coverage_matrix import PASS_CRITERIA, evaluate_run, summarize_validation, tag_gate
from snooker_ai.robustness import (
    benchmark_search,
    compare_saved_runs,
    parser,
    report_saved,
    summarize,
    verify_experiment_manifest,
)


def row(case_id="one", variant="current-2x2", tag="safety/escape", *, foul=0, score=0):
    return {
        "case_id": case_id,
        "case_index": int(case_id) if case_id.isdigit() else 0,
        "variant": variant,
        "setup_tags": [tag],
        "selected_groups": [tag],
        "state": {"balls": [{"id": "cue", "x": 0.4, "y": 0.7}]},
        "validation": {
            "legal_score_rate": score,
            "legal_non_scoring_rate": 1 - score - foul,
            "foul_rate": foul,
            "simulation_error_rate": 0,
            "samples": 32,
        },
        "zero_noise": {"passed": True},
        "selected": {"shot": {"phi_deg": 0}, "nominal_points": int(score > 0), "tactics": {}},
        "selection_simulation_calls": {"nominal": 1},
        "selection_wall_seconds": 0.1,
        "excluded_candidates": [],
    }


def write_run(directory, rows, **manifest_extra):
    (directory / "cases").mkdir(parents=True)
    manifest = {
        "dataset_sha256": "fixed-dataset",
        "seed": 430001,
        "samples": 32,
        "noise": True,
        "variants": list(dict.fromkeys(r["variant"] for r in rows)),
        **manifest_extra,
    }
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    for n, value in enumerate(rows):
        (directory / "cases" / f"{n:04d}.json").write_text(json.dumps(value), encoding="utf-8")
    return directory


def hashes(directory):
    return {
        str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in directory.rglob("*")
        if p.is_file()
    }


def test_missing_tags_cannot_pass_full_coverage(tmp_path):
    write_run(tmp_path / "only_direct", [row(str(i), tag="direct", score=1) for i in range(40)])
    result = evaluate_run(tmp_path / "only_direct", min_cases=40)
    assert not result["passed"]
    assert set(result["by_variant"]["current-2x2"]["missing_or_insufficient_tags"]) == set(
        PASS_CRITERIA
    ) - {"direct"}


def test_focused_coverage_requires_explicit_tags(tmp_path):
    write_run(tmp_path / "focused", [row(tag="cue-cushion-first")])
    assert evaluate_run(tmp_path / "focused", required_tags=("cue-cushion-first",))["passed"]


def test_error_only_files_and_unknown_tags_fail_closed(tmp_path):
    write_run(
        tmp_path / "errors",
        [{"case_id": str(i), "variant": "current", "error": "failed"} for i in range(40)],
    )
    result = evaluate_run(tmp_path / "errors", min_cases=40)
    assert not result["passed"] and result["cases"] == 0 and len(result["errors"]) == 40
    assert not tag_gate("unknown", {"score": 1, "legal_any": 1, "foul": 0})["passed"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("legal_score_rate", float("nan")),
        ("foul_rate", float("inf")),
        ("legal_non_scoring_rate", -0.1),
        ("samples", 0),
        ("samples", True),
        ("simulation_error_rate", None),
        ("legal_score_rate", 0.8),
    ],
)
def test_invalid_validation_rejected(field, value):
    data = row()["validation"]
    data[field] = value
    with pytest.raises(ValueError):
        summarize_validation(data)


def test_mixed_variants_do_not_pool_scores_or_counts(tmp_path):
    rows = [
        row(str(i), variant=v, tag="direct", score=score)
        for i in range(20)
        for v, score in (("good_old", 1), ("bad_new", 0.4))
    ]
    write_run(tmp_path / "mixed", rows)
    result = evaluate_run(tmp_path / "mixed", min_cases=40, required_tags=("direct",))
    assert not result["passed"]
    assert result["cases"] == 20 and result["case_files"] == 40
    assert result["by_variant"]["bad_new"]["tags"]["direct"]["score"] == pytest.approx(0.4)
    assert not result["by_variant"]["bad_new"]["complete"]


def test_duplicate_case_is_an_error_not_extra_coverage(tmp_path):
    write_run(tmp_path / "duplicates", [row(), row()])
    result = evaluate_run(tmp_path / "duplicates", min_cases=2, required_tags=("safety/escape",))
    assert result["cases"] == 1 and not result["passed"]
    assert "Duplicate" in result["errors"][0]["error"]


def test_full_tag_gate_with_valid_real_schema(tmp_path):
    rows = [
        row(
            tag=tag, case_id=str(i), score=0 if tag in ("safety/escape", "cue-cushion-first") else 1
        )
        for i, tag in enumerate(PASS_CRITERIA)
    ]
    write_run(tmp_path / "valid", rows)
    result = evaluate_run(tmp_path / "valid", min_cases=8)
    assert result["passed"] and result["cases"] == 8


def test_changed_selected_route_does_not_move_fixed_setup_population():
    before = [row("0", "baseline", foul=0), row("1", "baseline", foul=0.5)]
    after = [row("0", "candidate", foul=0), row("1", "candidate", foul=0.5)]
    before[1]["selected_groups"] = ["direct"]
    after[0]["selected_groups"] = ["direct"]
    result = summarize(before + after, ["baseline", "candidate"])
    assert (
        result["by_variant"]["baseline"]["selected_route_groups"]["safety/escape"]["mean_foul_rate"]
        == 0
    )
    assert (
        result["by_variant"]["candidate"]["selected_route_groups"]["safety/escape"][
            "mean_foul_rate"
        ]
        == 0.5
    )
    paired = result["paired_vs_first_variant"]["candidate"]["fixed_setup_groups"]["safety/escape"]
    assert paired["paired_cases"] == 2 and paired["mean_foul_rate_delta"] == 0
    assert paired["mean_legal_any_rate_delta"] == 0
    assert paired["case_paired_foul_rate_bootstrap95"] == [0, 0]


def test_complete_search_config_and_flags_in_resume_manifest(tmp_path):
    args = SimpleNamespace(
        seed=1,
        candidates=8,
        search_iterations=1,
        cushion_rest_seeds=False,
        escape_risk_screen=False,
    )
    config = asdict(benchmark_search(args))
    assert config["cushion_rest_seeds"] is False
    identity = {"experiment_identity_version": 2, "search_config": config}
    verify_experiment_manifest(tmp_path, identity)
    verify_experiment_manifest(tmp_path, identity)
    args.escape_risk_screen = True
    changed = {**identity, "search_config": asdict(benchmark_search(args))}
    with pytest.raises(ValueError, match="configuration changed"):
        verify_experiment_manifest(tmp_path, changed)
    assert json.loads((tmp_path / "manifest.json").read_text())["search_config"] == json.loads(json.dumps(config))


def test_legacy_manifest_cannot_resume_but_can_reaggregate_read_only(tmp_path):
    original = write_run(tmp_path / "legacy", [row()])
    untouched = hashes(original)
    with pytest.raises(ValueError, match="Legacy manifest"):
        verify_experiment_manifest(
            original, {"experiment_identity_version": 2, "search_config": {}}
        )
    with patch(
        "snooker_ai.robustness.PooltoolSimulator", side_effect=AssertionError("Must not simulate")
    ):
        result = report_saved(original, tmp_path / "report")
    assert result["source"]["phase2_settings_verified"] is False
    assert hashes(original) == untouched
    assert result["by_variant"]["current-2x2"]["fixed_setup_groups"]["safety/escape"]["cases"] == 1
    with pytest.raises(ValueError, match="outside"):
        report_saved(original, original / "rewritten")
    assert hashes(original) == untouched


def test_cross_run_paired_report_is_read_only_and_includes_all_deltas(tmp_path):
    baseline = write_run(tmp_path / "before", [row(foul=0.5)])
    candidate = write_run(tmp_path / "after", [row(foul=0.25)])
    old = (hashes(baseline), hashes(candidate))
    with patch(
        "snooker_ai.robustness.PooltoolSimulator", side_effect=AssertionError("Must not simulate")
    ):
        result = compare_saved_runs(baseline, candidate, output=tmp_path / "comparison")
    assert result["paired"]["complete"]
    assert result["paired"]["mean_legal_any_rate_delta"] == 0.25
    assert result["paired"]["mean_foul_rate_delta"] == -0.25
    assert result["paired"]["mean_simulation_error_rate_delta"] == 0
    assert result["paired"]["case_deltas"][0]["foul_rate"] == -0.25
    assert old == (hashes(baseline), hashes(candidate))
    assert (tmp_path / "comparison/comparison.json").is_file()
    assert (
        parser()
        .parse_args(["compare", "--baseline", str(baseline), "--candidate", str(candidate)])
        .command
        == "compare"
    )


def test_pairing_rejects_different_seed_and_flags_mismatched_states(tmp_path):
    baseline = write_run(tmp_path / "before", [row()])
    candidate = write_run(tmp_path / "after", [row()], seed=430002)
    with pytest.raises(ValueError, match="seed"):
        compare_saved_runs(baseline, candidate)
    manifest = candidate / "manifest.json"
    values = json.loads(manifest.read_text())
    values["seed"] = 430001
    manifest.write_text(json.dumps(values), encoding="utf-8")
    case_path = candidate / "cases/0000.json"
    changed = json.loads(case_path.read_text())
    changed["state"]["balls"][0]["x"] = 0.9
    case_path.write_text(json.dumps(changed), encoding="utf-8")
    result = compare_saved_runs(baseline, candidate)
    assert not result["paired"]["complete"]
    assert result["paired"]["mismatched_case_ids"] == ["one"]
