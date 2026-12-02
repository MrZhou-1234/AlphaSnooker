"""Factorial protocols, cache equivalence, progress and conservative readiness."""

import copy
import json
from dataclasses import asdict, replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from snooker_ai import phase2_validation as validation
from snooker_ai.model import Ball, SearchConfig, Shot, State


def arguments(tmp_path):
    args = validation.parser().parse_args(
        [
            "--checkpoint",
            str(tmp_path / "model.pt"),
            "--dataset",
            str(tmp_path / "dataset.json"),
            "--out",
            str(tmp_path / "out"),
        ]
    )
    return args


def case(index=12, cue_x=0.5):
    state = State((Ball("cue", "white", cue_x, 0.6), Ball("red1", "red", 1.2, 1.8)))
    return {
        "id": f"cue-cushion-first-{index:04d}",
        "tags": ["cue-cushion-first"],
        "state": json.loads(json.dumps(state.to_dict())),
    }


def data():
    from snooker_ai.model import PhysicsConfig, TableConfig, UncertaintyConfig

    return {
        "table": asdict(TableConfig()),
        "physics": asdict(PhysicsConfig()),
        "uncertainty": asdict(UncertaintyConfig()),
    }


def test_subset_preserves_original_case_indices():
    rows = {
        "cases": [
            {"id": str(i), "tags": ["direct" if i % 2 else "cue-cushion-first"]} for i in range(8)
        ]
    }
    chosen = validation.select_cases(rows, ("cue-cushion-first",), limit=3)
    assert [index for index, _ in chosen] == [0, 2, 4]


def test_factorial_flags_and_seed_are_actual_search_config(tmp_path):
    args = arguments(tmp_path)
    for variant, flags in validation.VARIANTS.items():
        search = validation.make_search(SearchConfig(), args, 12, variant)
        assert search.seed == args.seed + 12 * 1009
        assert search.tree_simulations == 0
        assert {key: getattr(search, key) for key in flags} == flags
        assert search.max_candidates == 32 and search.cem_iterations == 1


def test_generation_cache_restores_rng_diagnostics_and_never_reuses_mutable_candidates(tmp_path):
    args = arguments(tmp_path)
    state = State.from_dict(case()["state"])
    cache, calls = {}, []

    def generated(planner, current):
        calls.append(True)
        value = float(planner.rng.random())
        planner.last_candidate_diagnostics = {"stamp": value}
        planner.failures = 2
        planner.quality_simulations_total = 17
        return [SimpleNamespace(value=value, tactics={"stamp": value})]

    def usage():
        from collections import Counter

        return {
            "hits": 0,
            "misses": 0,
            "omitted_wall_seconds": 0.0,
            "omitted_simulation_calls": Counter(),
        }

    first_usage, second_usage = usage(), usage()
    with patch.object(validation.Planner, "candidates", generated):
        first = validation.cached_planner(cache, first_usage)(
            search=validation.make_search(SearchConfig(), args, 12, "baseline")
        )
        original = first.candidates(state)
        expected_next_rng = first.rng.random()
        original[0].tactics["stamp"] = "mutated by downstream risk gate"
        first.last_candidate_diagnostics["stamp"] = "also mutated"
        # Cue is not near a cushion: seeds=True has no generation effect.
        second = validation.cached_planner(cache, second_usage)(
            search=validation.make_search(SearchConfig(), args, 12, "both")
        )
        cached = second.candidates(state)
        assert second.rng.random() == expected_next_rng
        assert cached[0].tactics["stamp"] == cached[0].value
        assert second.last_candidate_diagnostics["stamp"] == cached[0].value
        assert second.failures == 2 and second.quality_simulations_total == 17
        assert second.search.escape_risk_screen is True and second.search.cushion_rest_seeds is True
    assert len(calls) == 1 and second_usage["hits"] == 1


def test_near_cushion_seed_variants_do_not_share_generation(tmp_path):
    args = arguments(tmp_path)
    state = State.from_dict(case(cue_x=0.03)["state"])
    from collections import Counter

    cache = {}

    def usage():
        return {
            "hits": 0,
            "misses": 0,
            "omitted_wall_seconds": 0.0,
            "omitted_simulation_calls": Counter(),
        }

    with patch.object(validation.Planner, "candidates", return_value=[]) as generated:
        for variant in ("baseline", "seeds_only"):
            planner = validation.cached_planner(cache, usage())(
                search=validation.make_search(SearchConfig(), args, 12, variant)
            )
            planner.candidates(state)
    assert generated.call_count == 2


def test_manifest_rejects_changed_phase2_flags_and_unverified_orphan_cases(tmp_path):
    first = {"variant_flags": copy.deepcopy(validation.VARIANTS), "seed": 1}
    validation.verify_manifest(tmp_path / "run", first)
    changed = copy.deepcopy(first)
    changed["variant_flags"]["both"]["escape_risk_screen"] = False
    with pytest.raises(ValueError, match="changed"):
        validation.verify_manifest(tmp_path / "run", changed)
    orphan = tmp_path / "orphan/cases"
    orphan.mkdir(parents=True)
    (orphan / "x.json").write_text("{}")
    with pytest.raises(ValueError, match="without a verified manifest"):
        validation.verify_manifest(orphan.parent, first)


def test_identical_executed_actions_share_validation_and_resume_preserves_raw_rows(tmp_path):
    args = arguments(tmp_path)
    root = tmp_path / "out"
    validation._CONTEXT.clear()
    validation._CONTEXT.update(
        args=vars(args),
        search=asdict(SearchConfig()),
        data=data(),
        out=str(root),
        device="cpu",
        policy=object(),
    )
    shot = Shot(90, 1, target_id="red1", intent="escape")

    def select(*unused, **kwargs):
        return SimpleNamespace(shot=shot), {
            "selection_protocol": validation.SELECTION_PROTOCOL,
            "selected_action_sha256": validation.action_identity(shot),
            "selected": {"shot": asdict(shot), "nominal_points": 0, "tactics": {}},
            "selected_groups": ["safety/escape"],
            "selection_wall_seconds": 0.1,
            "selection_simulation_calls": {"nominal": 1},
            "excluded_candidates": [],
        }

    execution = {
        "samples": 32,
        "legal_score_rate": 0.0,
        "legal_non_scoring_rate": 1.0,
        "foul_rate": 0.0,
        "simulation_error_rate": 0.0,
        "wall_seconds": 0.2,
    }
    with (
        patch.object(validation, "select_action", side_effect=select),
        patch.object(validation, "validate_action", return_value=execution) as trials,
        patch.object(validation, "zero_noise_check", return_value={"passed": True}) as check,
    ):
        validation._case_task((12, case()))
        assert trials.call_count == 1 and check.call_count == 1
        saved = {p.name: p.read_bytes() for p in (root / "cases").glob("*.json")}
        validation._case_task((12, case()))
        assert trials.call_count == 1 and check.call_count == 1
        assert saved == {p.name: p.read_bytes() for p in (root / "cases").glob("*.json")}
    rows = [json.loads(value) for value in saved.values()]
    assert sum(row["validation_reused_for_identical_action"] for row in rows) == 3
    assert {row["variant"] for row in rows} == set(validation.VARIANTS)
    assert all(row["case_index"] == 12 for row in rows)
    (root / "manifest.json").write_text(
        json.dumps({"selected_case_ids": [case()["id"]], "samples": 32, "noise": True})
    )
    report = validation.summarize_results(root)
    assert report["complete"] and not report["training_ready"]
    assert all(not value["training_ready"] for value in report["readiness"].values())
    assert len((root / "progress.jsonl").read_text().splitlines()) == 12


def test_saved_case_flags_or_validation_budget_mismatch_rejected(tmp_path):
    args = arguments(tmp_path)
    current = case()
    search = validation.make_search(SearchConfig(), args, 12, "both")
    saved = {
        "case_id": current["id"],
        "case_index": 12,
        "variant": "both",
        "state": current["state"],
        "phase2_flags": validation.VARIANTS["both"],
        "search_config": asdict(search),
        "validation": {"samples": 32},
    }
    validation.verify_saved_case(saved, current, 12, "both", search, 32)
    saved["validation"]["samples"] = 16
    with pytest.raises(ValueError, match="sample count"):
        validation.verify_saved_case(saved, current, 12, "both", search, 32)


def test_slurm_cpu_allocation_is_respected(tmp_path, monkeypatch):
    args = arguments(tmp_path)
    args.workers = 8
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "4")
    with pytest.raises(ValueError, match="SLURM_CPUS_PER_TASK"):
        validation._run(args)

@pytest.mark.integration
def test_cached_generation_matches_fresh_physics_and_policy_selection():
    from collections import Counter
    import torch
    from snooker_ai.model import PhysicsConfig, TableConfig, UncertaintyConfig
    from snooker_ai.network import CandidateActorCritic

    torch.set_num_threads(1)
    torch.manual_seed(9)
    policy = SimpleNamespace(model=CandidateActorCritic(32, 1).eval(), device="cpu")
    state = State((Ball("cue", "white", .8, 1.7845), Ball("red1", "red", 1.3, 1.7845)))
    table, physics, uncertainty = TableConfig(), PhysicsConfig(), UncertaintyConfig()
    search = SearchConfig(seed=77, max_candidates=8, population=8, elites=2,
                          cem_iterations=0, skill_budget=0, tactical_trials=0,
                          tactical_top_k=0, reply_probe_budget=0,
                          continuation_top_k=1, continuation_candidates=1,
                          continuation_depth=1, continuation_width=1,
                          cushion_rest_seeds=False, escape_risk_screen=False)
    cache = {}
    def usage():
        return {"hits": 0, "misses": 0, "omitted_wall_seconds": 0., "omitted_simulation_calls": Counter()}
    validation.select_action(validation.cached_planner(cache, usage()), policy, state,
                             table, physics, uncertainty, search, 2, 2, True)
    target = replace(search, escape_risk_screen=True)
    measured = usage()
    cached_choice, cached = validation.select_action(validation.cached_planner(cache, measured), policy,
        state, table, physics, uncertainty, target, 2, 2, True)
    fresh_choice, fresh = validation.select_action(validation.Planner, policy, state,
        table, physics, uncertainty, target, 2, 2, True)
    assert measured["hits"] == 1
    assert cached_choice.shot == fresh_choice.shot
    assert [c["shot"] for c in cached["final_candidates"]] == [c["shot"] for c in fresh["final_candidates"]]
    assert [c["value"] for c in cached["final_candidates"]] == pytest.approx([c["value"] for c in fresh["final_candidates"]])
