import json

from snooker_ai.coverage_matrix import aggregate_cases, evaluate_run, tag_gate


def write_case(path, tag, score, non_scoring, foul):
    path.write_text(
        json.dumps(
            {
                "case_id": path.stem,
                "variant": "current-2x2",
                "zero_noise": {"passed": True},
                "setup_tags": [tag],
                "validation": {
                    "legal_score_rate": score,
                    "legal_non_scoring_rate": non_scoring,
                    "foul_rate": foul,
                    "simulation_error_rate": 0,
                    "samples": 32,
                },
            }
        ),
        encoding="utf-8",
    )


def test_cue_cushion_gate_uses_legal_any_not_score(tmp_path):
    cases = tmp_path / "cases"
    cases.mkdir()
    write_case(cases / "a.json", "cue-cushion-first", 0.0, 0.95, 0.05)
    write_case(cases / "b.json", "cue-cushion-first", 0.0, 0.95, 0.05)
    result = evaluate_run(tmp_path, required_tags=("cue-cushion-first",))
    gate = result["gates"]["cue-cushion-first"]
    assert gate["passed"]
    assert result["passed"]


def test_bank_gate_fails_when_score_low(tmp_path):
    cases = tmp_path / "cases"
    cases.mkdir()
    write_case(cases / "a.json", "bank", 0.2, 0.75, 0.05)
    result = evaluate_run(tmp_path, required_tags=("bank",))
    assert not result["gates"]["bank"]["passed"]


def test_aggregate_legal_any():
    metrics = {
        "legal_score_rate": 0.2,
        "legal_non_scoring_rate": 0.7,
        "foul_rate": 0.1,
        "samples": 32,
    }
    rows = aggregate_cases([])
    assert rows == {}
    assert tag_gate(
        "cue-cushion-first",
        {"score": 0, "legal_any": 0.9, "foul": 0.1, "simulation_error": 0, "cases": 1},
    )["passed"]
