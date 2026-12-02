"""Small, physics-free safety tests for best.pt gating."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest
import torch

from snooker_ai.best_model import (
    atomic_copy,
    challenge,
    initialize_best,
    promotion_decision,
    prune_candidates,
)


def report(score=0.85, lower=0.72, incomplete=0, pairs=20):
    return {
        "frames": 40,
        "incomplete_excluded_from_win_rate": incomplete,
        "paired_completed_pairs": pairs,
        "paired_a_win_rate": score,
        "paired_a_win_rate_lower95": lower,
        "paired_sign_pvalue": 0.001,
        "a_wins": 33,
        "a_losses": 7,
        "a_draws": 0,
    }


def gate_kwargs(tmp_path):
    return dict(
        out=tmp_path, candidate=tmp_path / "candidates" / "update_000100.pt",
        update=100, stage="six_red", config=None,
        frames=40, max_strokes=300, candidates=32, search_iterations=1,
        seed=743919, device="cpu", min_win_rate=0.55, min_paired_lower=0.50,
        min_completed_pairs=10, max_incomplete_fraction=0.10,
        keep_candidates=3,
    )


def test_promotion_requires_complete_pairs_and_confidence():
    base = dict(min_win_rate=0.55, min_paired_lower=0.50,
                min_completed_pairs=10, max_incomplete_fraction=0.10)
    assert promotion_decision(report(), **base)["promoted"]
    assert not promotion_decision(report(score=0.40), **base)["promoted"]
    assert not promotion_decision(report(lower=0.49), **base)["promoted"]
    assert not promotion_decision(report(pairs=5), **base)["promoted"]
    assert not promotion_decision(report(incomplete=6), **base)["promoted"]
    assert not promotion_decision(report(lower=None), **base)["promoted"]


def test_initialization_never_overwrites_existing_best(tmp_path):
    source = tmp_path / "latest.pt"
    torch.save({"feature_version": 3, "update": 40}, source)
    assert initialize_best(tmp_path, source, update=40)
    assert (tmp_path / "best.pt").read_bytes() == source.read_bytes()
    source.write_bytes(b"not a checkpoint anymore")
    assert not initialize_best(tmp_path, source, update=41)
    assert (tmp_path / "best.pt").read_bytes() != source.read_bytes()
    assert len((tmp_path / "best_history.jsonl").read_text().splitlines()) == 1


def test_atomic_copy_never_leaves_partial_best(tmp_path):
    old = tmp_path / "best.pt"
    old.write_bytes(b"old")
    with pytest.raises(FileNotFoundError):
        atomic_copy(tmp_path / "missing.pt", old)
    assert old.read_bytes() == b"old"
    candidate = tmp_path / "candidate.pt"
    candidate.write_bytes(b"new")
    atomic_copy(candidate, old)
    assert old.read_bytes() == b"new"
    assert not list(tmp_path.glob("*.tmp"))


def test_first_candidate_is_baseline_not_a_verified_promotion(tmp_path):
    opts = gate_kwargs(tmp_path)
    opts["candidate"].parent.mkdir()
    opts["candidate"].write_bytes(b"model100")
    result = challenge(**opts)
    assert result["status"] == "initialized"
    assert result["promoted"] is False
    assert (tmp_path / "best.pt").read_bytes() == b"model100"


def test_challenge_promotes_and_writes_journal(tmp_path, monkeypatch):
    opts = gate_kwargs(tmp_path)
    opts["candidate"].parent.mkdir()
    opts["candidate"].write_bytes(b"model100")
    (tmp_path / "best.pt").write_bytes(b"previousbest")
    eval_module = types.ModuleType("snooker_ai.evaluate")
    eval_module.run = lambda args: report()
    monkeypatch.setitem(sys.modules, "snooker_ai.evaluate", eval_module)
    result = challenge(**opts)
    assert result["status"] == "promoted"
    assert (tmp_path / "best.pt").read_bytes() == b"model100"
    event = json.loads((tmp_path / "best_history.jsonl").read_text().splitlines()[0])
    assert event["promoted"]
    assert Path(event["incumbent_archive"]).read_bytes() == b"previousbest"
    assert Path(event["best_archive"]).read_bytes() == b"model100"
    assert event["incumbent_identity"]["sha256"] != event["candidate_identity"]["sha256"]


def test_rejection_and_evaluation_error_both_preserve_best(tmp_path, monkeypatch):
    opts = gate_kwargs(tmp_path)
    opts["candidate"].parent.mkdir()
    opts["candidate"].write_bytes(b"new")
    (tmp_path / "best.pt").write_bytes(b"old")
    eval_module = types.ModuleType("snooker_ai.evaluate")
    eval_module.run = lambda args: report(score=0.4, lower=0.3)
    monkeypatch.setitem(sys.modules, "snooker_ai.evaluate", eval_module)
    assert challenge(**opts)["status"] == "rejected"
    assert (tmp_path / "best.pt").read_bytes() == b"old"

    def broken_eval(_):
        raise RuntimeError("synthetic physics error")

    eval_module.run = broken_eval
    assert challenge(**opts)["status"] == "evaluation_error"
    assert (tmp_path / "best.pt").read_bytes() == b"old"
    assert len((tmp_path / "best_history.jsonl").read_text().splitlines()) == 2


def test_candidate_retention(tmp_path):
    directory = tmp_path / "candidates"
    directory.mkdir()
    for update in (100, 200, 300):
        (directory / f"update_{update:06d}.pt").write_bytes(b"test")
    prune_candidates(directory, 1)
    assert [p.name for p in directory.iterdir()] == ["update_000300.pt"]


@pytest.mark.parametrize("field", ["paired_a_win_rate", "paired_a_win_rate_lower95", "paired_sign_pvalue"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1, 1.01, None])
def test_invalid_statistics_never_promote(field, value):
    data = report()
    data[field] = value
    decision = promotion_decision(data, min_win_rate=.55, min_paired_lower=.5,
                                  min_completed_pairs=10, max_incomplete_fraction=.1)
    assert not decision["promoted"]
    json.dumps(decision, allow_nan=False)


def test_challenge_preserves_training_rng_even_when_evaluation_fails(tmp_path, monkeypatch):
    import random

    import numpy as np

    opts = gate_kwargs(tmp_path)
    opts["candidate"].parent.mkdir()
    opts["candidate"].write_bytes(b"new")
    (tmp_path / "best.pt").write_bytes(b"old")
    random.seed(111)
    np.random.seed(112)
    torch.manual_seed(113)
    python_before, numpy_before, torch_before = random.getstate(), np.random.get_state(), torch.get_rng_state()

    def broken(_):
        random.random()
        np.random.rand(3)
        torch.randn(5)
        raise RuntimeError("test failure after random draws")

    module = types.ModuleType("snooker_ai.evaluate")
    module.run = broken
    monkeypatch.setitem(sys.modules, "snooker_ai.evaluate", module)
    assert challenge(**opts)["status"] == "evaluation_error"
    assert random.getstate() == python_before
    assert np.array_equal(np.random.get_state()[1], numpy_before[1])
    assert torch.equal(torch.get_rng_state(), torch_before)


def test_retention_error_does_not_abort_training_or_lose_best(tmp_path, monkeypatch):
    import snooker_ai.best_model as gating

    opts = gate_kwargs(tmp_path)
    opts["candidate"].parent.mkdir()
    opts["candidate"].write_bytes(b"new")
    def locked(*_):
        raise PermissionError("candidate opened by another program")
    monkeypatch.setattr(gating, "prune_candidates", locked)
    result = challenge(**opts)
    assert result["status"] == "initialized" and result["retention_warning"]
    assert (tmp_path / "best.pt").read_bytes() == b"new"
