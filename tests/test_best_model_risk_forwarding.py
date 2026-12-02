"""Test that best-model gate uses the same risk-screen budgets as training."""

import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1] / "src" / "snooker_ai"


@pytest.mark.parametrize("directed_safety", [False, True])
@pytest.mark.parametrize("simple_attack_priority", [False, True])
def test_gate_forwards_risk_budget(tmp_path, monkeypatch, directed_safety, simple_attack_priority):
    package = types.ModuleType("snooker_ai")
    package.__path__ = [str(ROOT)]
    monkeypatch.setitem(sys.modules, "snooker_ai", package)
    spec = importlib.util.spec_from_file_location("snooker_ai.best_model", ROOT / "best_model.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "snooker_ai.best_model", module)
    spec.loader.exec_module(module)

    seen = {}
    evaluate_module = types.ModuleType("snooker_ai.evaluate")

    def fake_evaluate(args):
        seen.update(vars(args))
        return {
            "frames": args.frames,
            "incomplete_excluded_from_win_rate": 0,
            "paired_completed_pairs": args.frames // 2,
            "paired_a_win_rate": 0.50,
            "paired_a_win_rate_lower95": 0.45,
            "paired_sign_pvalue": 0.5,
            "a_wins": args.frames // 2,
            "a_losses": args.frames // 2,
            "a_draws": 0,
        }

    evaluate_module.run = fake_evaluate
    monkeypatch.setitem(sys.modules, "snooker_ai.evaluate", evaluate_module)
    out = tmp_path / "runs"
    out.mkdir()
    baseline = tmp_path / "old.pt"
    candidate = tmp_path / "candidate.pt"
    torch.save({"update": 444, "feature_version": 3}, baseline)
    torch.save({"update": 600, "feature_version": 3}, candidate)
    module.initialize_best(out, baseline, 444)
    event = module.challenge(
        out,
        candidate,
        update=600,
        stage="score_tactics",
        config=None,
        frames=20,
        max_strokes=300,
        candidates=32,
        search_iterations=1,
        seed=123,
        device="cpu",
        min_win_rate=0.55,
        min_paired_lower=0.50,
        min_completed_pairs=10,
        max_incomplete_fraction=0.10,
        keep_candidates=3,
        policy_risk_top_k=2,
        policy_risk_samples=2,
        directed_safety=directed_safety,
        simple_attack_priority=simple_attack_priority,
    )
    assert event["status"] == "rejected"
    assert event["policy_risk_top_k"] == 2
    assert event["policy_risk_samples"] == 2
    assert seen["policy_risk_top_k"] == 2
    assert seen["policy_risk_samples"] == 2
    assert seen["directed_safety"] is directed_safety
    assert event["directed_safety"] is directed_safety
    assert seen["simple_attack_priority"] is simple_attack_priority
    assert event["simple_attack_priority"] is simple_attack_priority
    assert module.checkpoint_identity(out / "best.pt")["update"] == 444
    from snooker_ai.shot_quality import PLANNING_VERSION

    assert event["planning_version"] == PLANNING_VERSION
