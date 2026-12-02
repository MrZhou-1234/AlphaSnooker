import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from snooker_ai.model import PhysicsConfig, SearchConfig, TableConfig, UncertaintyConfig
from snooker_ai.planner import Planner
from snooker_ai.recording import atomic_json
from snooker_ai.robustness import (
    actor_diagnostics,
    load_reference,
    summarize,
    validate_action,
    validation_rng,
    zero_noise_check,
)
from snooker_ai.robustness_data import GROUPS, build_dataset, load_dataset, make_shot
from snooker_ai.scenarios import example_states


def test_source_identity_for_heuristic_evaluation_does_not_import_torch():
    code = """
import sys
from importlib import metadata

version = metadata.version

def version_without_torch(package):
    if package == "torch":
        raise metadata.PackageNotFoundError(package)
    return version(package)

sys.modules["torch"] = None
metadata.version = version_without_torch

from snooker_ai.robustness import source_identity

assert source_identity()["package_versions"]["torch"] is None
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=30)


def test_fixed_dataset_balanced_close_scores_full_and_reproducible(tmp_path):
    data = build_dataset()
    assert data == build_dataset()
    assert len(data["cases"]) == 40
    assert len({json.dumps(c["state"], sort_keys=True) for c in data["cases"]}) == 40
    assert {tag: sum(tag in c["tags"] for c in data["cases"]) for tag in GROUPS} == dict.fromkeys(
        GROUPS, 5
    )
    full = [c for c in data["cases"] if "full" in c["tags"]]
    assert all(sum(b["colour"] == "red" for b in c["state"]["balls"]) == 15 for c in full)
    assert all(c["state"]["scores"] == (0, 0) for c in full)
    path = tmp_path / "dataset.json"
    atomic_json(path, data)
    assert len(load_dataset(path)["cases"]) == 40


def test_incomplete_frame_logs_not_reconstructed_and_real_records_preserved(tmp_path):
    atomic_json(tmp_path / "frame_0000.json", {"result": {}, "strokes": [{"points": 6}]})
    state = example_states()["attack"]
    atomic_json(tmp_path / "stroke.json", {"state_before": state.to_dict()})
    data = build_dataset(count=1, records=[tmp_path])
    assert len(data["cases"]) == 1
    assert data["cases"][0]["state"] == state.to_dict()
    assert data["skipped_records"][0]["reason"] == "no_complete_decision_state"


def test_reference_sources_are_actual_distinct_planners():
    v2, v3 = load_reference("v2"), load_reference("v3")
    assert v2 is not v3
    assert v2.policy_candidates.__code__.co_filename != v3.policy_candidates.__code__.co_filename
    assert load_reference("current") is Planner


def test_validation_stream_replay_world_sharing_and_screen_rng_independence():
    a = validation_rng(99, 2, 3, 0).normal(size=10)
    np.random.default_rng(99).normal(size=2000)  # Represents arbitrarily more screening.
    assert np.array_equal(a, validation_rng(99, 2, 3, 0).normal(size=10))
    assert not np.array_equal(a, validation_rng(99, 2, 3, 1).normal(size=10))
    assert not np.array_equal(a, validation_rng(99, 2, 4, 0).normal(size=10))


def test_paired_summary_counts_states_not_execution_samples():
    def row(case, variant, score):
        return {
            "case_id": case,
            "variant": variant,
            "selected_groups": ["bank"],
            "setup_tags": ["bank"],
            "validation": {
                "legal_score_rate": score,
                "foul_rate": 0,
                "legal_non_scoring_rate": 1 - score,
                "simulation_error_rate": 0,
                "samples": 32,
            },
            "selected": {"shot": {}, "nominal_points": 1, "tactics": {}},
            "zero_noise": {"passed": True},
            "selection_simulation_calls": {"nominal": 8},
            "selection_wall_seconds": 1,
            "excluded_candidates": [],
        }

    rows = [
        row("one", "off", 0),
        row("one", "on", 1),
        row("two", "off", 0.5),
        row("two", "on", 0.5),
    ]
    data = summarize(rows, ["off", "on"])
    assert data["independent_cases"] == 2
    paired = data["paired_vs_first_variant"]["on"]
    assert paired["paired_cases"] == 2
    assert paired["mean_score_rate_delta"] == 0.5
    assert paired["case_paired_bootstrap95"] == [0, 1]


def test_partial_case_error_is_reported_without_crashing_summary():
    rows = [{"case_id": "failed", "variant": "one", "validation": {}, "error": "support blocked"}]
    summary = summarize(rows, ["one"])
    assert summary["independent_cases"] == 0
    assert summary["errors"][0]["error"] == "support blocked"


@pytest.mark.integration
def test_underhit_is_nominal_miss_not_pot_and_zero_noise_matches():
    from snooker_ai.model import State
    from snooker_ai.physics import PooltoolSimulator

    data = build_dataset(count=2)
    case = data["cases"][1]
    state = State.from_dict(case["state"])
    shot = make_shot(case["probes"][0]["shot"])
    outcome = PooltoolSimulator().simulate(state, shot)
    assert "red1" not in outcome.potted
    assert zero_noise_check(state, shot, TableConfig(), PhysicsConfig(), UncertaintyConfig())[
        "passed"
    ]


@pytest.mark.integration
def test_independent_execution_same_action_reproducible_and_no_mutation():
    from snooker_ai.model import Shot

    state = example_states()["attack"]
    shot = Shot(0, 0.8, target_id="red1", pocket_id="rc", intent="attack", elevation_deg=1)
    original = state.to_dict()
    kwargs = dict(samples=3, seed=430001, case_index=1)
    a = validate_action(state, shot, TableConfig(), PhysicsConfig(), UncertaintyConfig(), **kwargs)
    b = validate_action(state, shot, TableConfig(), PhysicsConfig(), UncertaintyConfig(), **kwargs)
    assert a["executions"] == b["executions"]
    assert sum(a["counts"].values()) == 3
    assert state.to_dict() == original


@pytest.mark.integration
def test_final_ppo_action_mask_logprob_and_execution_share_index():
    import torch

    from snooker_ai.features import encode
    from snooker_ai.network import CandidateActorCritic, to_torch
    from snooker_ai.physics import PooltoolSimulator

    torch.manual_seed(19)
    torch.set_num_threads(1)
    state = example_states()["attack"]
    table, physics = TableConfig(), PhysicsConfig()
    planner = Planner(
        search=SearchConfig(
            max_candidates=8, population=8, elites=4, cem_iterations=0, continuation_top_k=1
        )
    )
    final = planner.policy_candidates(state, 8, risk_top_k=2, risk_samples=2)
    obs = encode(state, final, table, physics, 8)
    model = CandidateActorCritic(hidden=32, layers=1).eval()
    batch = to_torch({k: v[None] for k, v in obs.items()})
    action, old_logp, _ = model.act(batch)
    index = int(action[0])
    logits, _ = model(batch)
    assert obs["candidate_mask"][index]
    assert torch.allclose(old_logp, torch.distributions.Categorical(logits=logits).log_prob(action))
    # Validate the exact indexed shot: no post-sampling search or replacement.
    actual = PooltoolSimulator().simulate(state, final[index].shot, execution=True)
    assert actual.potted == final[index].outcome.potted
    fake_policy = SimpleNamespace(model=model, device="cpu")
    diagnostic = actor_diagnostics(fake_policy, state, final, table, physics, 8)
    assert diagnostic["selected_index"] == int(logits[0, : len(final)].argsort(descending=True)[0])


@pytest.mark.integration
@pytest.mark.parametrize("case_index", range(3))
def test_verified_jaw_fixtures_really_pot_via_circular_cushion(case_index):
    from snooker_ai.model import State
    from snooker_ai.physics import PooltoolSimulator
    from snooker_ai.route_quality import route_diagnostics
    from snooker_ai.rules import adjudicate

    path = Path(__file__).resolve().parents[1] / "benchmarks/robustness_verified_jaws_v1.json"
    case = load_dataset(path)["cases"][case_index]
    state = State.from_dict(case["state"])
    shot = make_shot(case["probes"][0]["shot"])
    outcome = PooltoolSimulator().simulate(state, shot)
    transition = adjudicate(state, shot, outcome)
    assert transition.points == 1 and not transition.foul_points
    assert route_diagnostics(outcome, "red1")["target_jaw_before_pot"]
