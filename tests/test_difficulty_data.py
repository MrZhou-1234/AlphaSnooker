"""Truthful grouping, fixed feature timing, atomic resumes and external labels."""
import copy
import json
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from snooker_ai import difficulty_data as collection
from snooker_ai.difficulty_calibration import _prepare, _label
from snooker_ai.model import Ball, PhysicsConfig, Shot, State, TableConfig, UncertaintyConfig


def case(x=.5):
    table = TableConfig()
    state = State((Ball("cue", "white", x, table.length / 2),
                   Ball("red1", "red", 1.3, table.length / 2)))
    return {"id": "one", "tags": ["direct"], "state": state.to_dict()}


def dataset(cases):
    return {"dataset_version": 1, "cases": cases, "table": asdict(TableConfig()),
            "physics": asdict(PhysicsConfig()), "uncertainty": asdict(UncertaintyConfig())}


def test_scores_seats_candidates_and_mirrors_do_not_create_independent_groups():
    a = case()
    b = copy.deepcopy(a)
    b["state"].update(scores=[100, 0], player=1, stroke=24, break_points=16)
    c = copy.deepcopy(a)
    for ball in c["state"]["balls"]:
        ball["x"] = TableConfig().width - ball["x"]
    group = lambda row: collection.geometry_group(row, TableConfig(), PhysicsConfig())
    assert group(a) == group(b) == group(c)
    assert group(a) != group(case(.6))
    with pytest.raises(ValueError, match="found 1"):
        collection.unique_cases(dataset([a, b, c]), 2, TableConfig(), PhysicsConfig())


def test_excluding_external_geometry_prevents_exact_holdout_leakage():
    a, b = case(), case(.6)
    group = collection.geometry_group(a, TableConfig(), PhysicsConfig())
    result = collection.unique_cases(dataset([a, b]), 1, TableConfig(), PhysicsConfig(), [group])
    assert result[0]["group_id"] != group
    assert result[0]["state"]["balls"][0]["x"] == .6


def test_candidate_sampling_has_fixed_speed_variants_and_does_not_use_outcomes(monkeypatch):
    state = State.from_dict(case()["state"])
    proposals = [Shot(0, 1., target_id="red1", pocket_id="rc", intent="attack"),
                 Shot(90, 1.5, target_id="red1", intent="escape")]
    monkeypatch.setattr(collection, "generate_candidates", lambda *_args: proposals)
    monkeypatch.setattr(collection, "make_executable", lambda _s, shot, *_args: shot)
    chosen = collection.candidate_shots(state, TableConfig(), PhysicsConfig(), budget=4, seed=5)
    assert [(objective, round(shot.cue_speed_mps, 2)) for objective, shot in chosen] == [
        ("legal_pot", 1.), ("legal_pot", .7), ("legal_contact", 1.5), ("legal_contact", 1.05)]


def test_small_physics_collection_keeps_nominal_features_fixed_and_resumes(tmp_path):
    source = tmp_path / "source.json"
    source.write_text(json.dumps(dataset([case()])))
    args = SimpleNamespace(cases=1, samples=2, candidate_budget=4, workers=1,
                           seed=734221, config=None, dataset=str(source),
                           exclude_dataset=[], out=str(tmp_path / "data"))
    summary = collection.collect(args)
    assert summary["planned_unique_cases"] == 1 and summary["completed_cases"] == 1
    assert summary["records"] >= 4
    target = tmp_path / "data"
    records = [json.loads(line) for line in (target / "records.jsonl").read_text().splitlines()]
    domain = json.loads((target / "domain.json").read_text())
    prepared = _prepare(records, domain)
    assert len(prepared) == len(records)
    assert all(row["feature_timing"] == "nominal_pre_execution" for row in records)
    by_candidate = {}
    for row in records:
        key = (row["objective"], row["candidate_id"])
        previous = by_candidate.setdefault(key, row["difficulty"])
        assert previous == row["difficulty"]
        if not row["execution"]["simulation_error"]:
            assert isinstance(row["execution"]["first_contacts"], list)
    case_path = next((target / "cases").glob("*.jsonl"))
    initial = case_path.read_bytes(), case_path.stat().st_mtime_ns
    again = collection.collect(args)
    assert again == summary
    assert initial == (case_path.read_bytes(), case_path.stat().st_mtime_ns)
    args.samples = 3
    with pytest.raises(ValueError, match="sampling changed"):
        collection.collect(args)


def test_generated_dataclass_source_can_resume_after_json_tuple_normalization(tmp_path):
    args = SimpleNamespace(cases=1, samples=1, candidate_budget=4, workers=1,
                           seed=734221, config=None, dataset=None,
                           exclude_dataset=[], out=str(tmp_path / "generated"))
    first = collection.collect(args)
    assert collection.collect(args) == first


def test_legacy_external_labels_do_not_fabricate_contacts_or_claim_same_domain(tmp_path):
    source = tmp_path / "dataset.json"
    source.write_text(json.dumps(dataset([case()])))
    run = tmp_path / "legacy"
    (run / "cases").mkdir(parents=True)
    (run / "manifest.json").write_text(json.dumps({"seed": 430001,
        "source_sha256": {"physics.py": "old-code"}, "package_versions": {"pooltool": "old-version"}}))
    (run / "cases/0000.json").write_text(json.dumps({
        "case_id": "one", "case_index": 0, "state": case()["state"],
        "selected": {"shot": asdict(Shot(0, 1., elevation_deg=3., target_id="red1", pocket_id="rc", intent="attack"))},
        "validation": {"executions": [{"points": 1, "foul_points": 0, "foul_reasons": []}]}}))
    output = tmp_path / "external"
    summary = collection.import_external(SimpleNamespace(run=str(run), dataset=str(source), out=str(output)))
    assert summary["records"] == 1
    assert summary["skipped_reasons"]["contact_label_unknown_missing_first_contacts"] == 1
    row = json.loads((output / "records.jsonl").read_text())
    assert row["objective"] == "legal_pot" and _label(row) == 1
    assert row["purpose"] == "external_validation_only"
    domains = json.loads((output / "domains.json").read_text())
    assert domains[row["domain_hash"]]["extra"]["recorded_code_hashes"]["physics.py"] == "old-code"
    with pytest.raises(FileExistsError):
        collection.import_external(SimpleNamespace(run=str(run), dataset=str(source), out=str(output)))


def test_explicit_external_replay_supplies_real_current_contacts_and_domain(tmp_path):
    from snooker_ai.difficulty_calibration import make_domain

    source = tmp_path / "dataset.json"
    source.write_text(json.dumps(dataset([case()])))
    run = tmp_path / "legacy"
    (run / "cases").mkdir(parents=True)
    (run / "manifest.json").write_text(json.dumps({"source_sha256": {"physics.py": "old"}}))
    (run / "cases/0000.json").write_text(json.dumps({
        "case_id": "one", "case_index": 0, "state": case()["state"],
        "selected": {"shot": asdict(Shot(0, 1., elevation_deg=3., target_id="red1", pocket_id="rc", intent="attack"))},
        "validation": {"executions": [{"points": 0, "foul_points": 7}]}}))
    target = tmp_path / "replayed"
    summary = collection.import_external(SimpleNamespace(run=str(run), dataset=str(source),
        out=str(target), replay_external=True, samples=2, seed=734223))
    assert summary["records"] == 4
    domain = json.loads((target / "domain.json").read_text())
    assert domain == make_domain(TableConfig(), PhysicsConfig(), UncertaintyConfig())
    records = [json.loads(line) for line in (target / "records.jsonl").read_text().splitlines()]
    assert {row["objective"] for row in records} == {"legal_contact", "legal_pot"}
    assert all("first_contacts" in row["execution"] for row in records)
    assert all(row["label_source"].startswith("current_engine") for row in records)
    assert len(_prepare(records, domain)) == 4
