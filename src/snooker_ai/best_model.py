"""Evaluation-gated best checkpoint, independent from PPO continuation checkpoints.

This module never resets a running policy or optimizer. All promotion decisions
use paired, seat-swapped complete frames, not PPO rollout rewards.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def isolated_rng():
    """Evaluation/model construction must not consume PPO's sampling stream."""
    import numpy as np
    import torch

    python_state, numpy_state = random.getstate(), np.random.get_state()
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_initialized() else []
    try:
        with torch.random.fork_rng(devices=devices):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def checkpoint_identity(path: Path) -> dict:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    import torch

    try:
        update = int(torch.load(path, map_location="cpu", weights_only=True)["update"])
    except (ValueError, KeyError, TypeError, RuntimeError, EOFError, OSError):
        update = None
    except Exception:
        # A corrupt model will subsequently fail the evaluator, never be promoted.
        update = None
    return {"sha256": digest.hexdigest(), "update": update}


def archive_champion(out: Path, source: Path, identity: dict) -> Path:
    archive = out / "champions" / f"{identity['sha256']}.pt"
    if not archive.exists():
        atomic_copy(source, archive)
    return archive


def atomic_copy(source: str | Path, destination: str | Path) -> None:
    """Copy onto a same-directory temporary file, then atomically publish it."""
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        return
    if not source.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with source.open("rb") as src, tempfile.NamedTemporaryFile(
            mode="wb", prefix=f".{destination.name}.", suffix=".tmp",
            dir=destination.parent, delete=False,
        ) as dst:
            temporary = Path(dst.name)
            shutil.copyfileobj(src, dst, length=1024 * 1024)
            dst.flush()
            os.fsync(dst.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def append_history(out: Path, event: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    from .jsonl import append_jsonl

    append_jsonl(out / "best_history.jsonl", event)
    print(json.dumps({"best_model": event}, ensure_ascii=False), flush=True)


def initialize_best(out: Path, source: str | Path | None, update: int) -> bool:
    """Install an explicit/resumed baseline once; never overwrite existing best."""
    best = out / "best.pt"
    if best.is_file() or source is None:
        return False
    source = Path(source)
    if not source.is_file():
        raise FileNotFoundError(f"Best-model baseline does not exist: {source}")
    # Loading verifies that the source is a readable PyTorch checkpoint.
    import torch

    data = torch.load(source, map_location="cpu", weights_only=True)
    if not isinstance(data, dict) or "feature_version" not in data or "update" not in data:
        raise ValueError(f"Not a Snooker AI checkpoint: {source}")
    identity = checkpoint_identity(source)
    archive = archive_champion(out, source, identity)
    atomic_copy(archive, best)
    append_history(out, {
        "status": "initialized", "update": update,
        "best_source": str(source), "best_path": str(best),
        "best_identity": identity, "best_archive": str(archive),
    })
    return True


def promotion_decision(
    report: dict,
    *,
    min_win_rate: float,
    min_paired_lower: float,
    min_completed_pairs: int,
    max_incomplete_fraction: float,
) -> dict:
    """Fail closed on incomplete, unpaired or missing confidence evidence."""
    total = int(report["frames"])
    incomplete = int(report["incomplete_excluded_from_win_rate"])
    pairs = int(report.get("paired_completed_pairs", 0))
    score = report.get("paired_a_win_rate")
    lower = report.get("paired_a_win_rate_lower95")
    pvalue = report.get("paired_sign_pvalue")
    incomplete_fraction = incomplete / total if total > 0 else 1.0
    reasons = []
    def probability(value):
        return isinstance(value, (int, float)) and math.isfinite(value) and 0 <= value <= 1

    if (total < 2 or total % 2 or not 0 <= incomplete <= total
            or not 0 <= pairs <= (total - incomplete) // 2):
        reasons.append("invalid_frame_counts")
    if pairs < min_completed_pairs:
        reasons.append("insufficient_completed_pairs")
    if incomplete_fraction > max_incomplete_fraction:
        reasons.append("too_many_incomplete_frames")
    if not probability(score) or score < min_win_rate:
        reasons.append("win_rate_below_threshold")
    if not probability(lower) or lower <= min_paired_lower:
        reasons.append("paired_lower_bound_below_threshold")
    if probability(lower) and probability(score) and lower > score:
        reasons.append("invalid_confidence_bound")
    # Bootstrap percentiles can be overconfident with very few decisive pairs.
    # Require independent seed-pair sign evidence as an additional guard.
    if not probability(pvalue) or pvalue > 0.05:
        reasons.append("insufficient_decisive_pair_evidence")
    return {
        "promoted": not reasons,
        "reasons": reasons,
        "paired_completed_pairs": pairs,
        "paired_a_win_rate": score if probability(score) else None,
        "paired_a_win_rate_lower95": lower if probability(lower) else None,
        "paired_sign_pvalue": pvalue if probability(pvalue) else None,
        "paired_sign_pvalue_threshold": 0.05,
        "incomplete_fraction": incomplete_fraction,
        "a_wins": report.get("a_wins"),
        "a_losses": report.get("a_losses"),
        "a_draws": report.get("a_draws"),
    }


def prune_candidates(directory: Path, keep: int) -> None:
    candidates = sorted(directory.glob("update_*.pt"))
    if keep < 0:
        return
    if keep == 0:
        discard = candidates
    else:
        discard = candidates[:-keep]
    for old in discard:
        old.unlink(missing_ok=True)


def challenge(
    out: Path,
    candidate: Path,
    *,
    update: int,
    stage: str,
    config: str | None,
    frames: int,
    max_strokes: int,
    candidates: int,
    search_iterations: int,
    seed: int,
    device: str,
    min_win_rate: float,
    min_paired_lower: float,
    min_completed_pairs: int,
    max_incomplete_fraction: float,
    keep_candidates: int,
    ruleset: str = "standard",
    noise: bool = True,
    policy_risk_top_k: int = 4,
    policy_risk_samples: int = 3,
    directed_safety: bool = True,
    simple_attack_priority: bool = True,
    workers: int = 1,
    confirm_frames: int = 0,
    confirm_seed_offset: int = 100003,
    confirm_p_threshold: float = 0.20,
) -> dict:
    """Evaluate on independent paired frames; fail closed and retain best on errors.

    Designed for rank zero only. The calling PPO process remains unchanged.
    """
    best = out / "best.pt"
    from .shot_quality import PLANNING_VERSION

    event = {
        "planning_version": PLANNING_VERSION,
        "run": str(out),
        "update": update, "candidate": str(candidate), "best_path": str(best),
        "seed": seed, "stage": stage, "frames": frames,
        "policy_risk_top_k": policy_risk_top_k,
        "policy_risk_samples": policy_risk_samples,
        "directed_safety": directed_safety,
        "simple_attack_priority": simple_attack_priority,
        "workers": workers,
        "confirm_frames": confirm_frames,
        "confirm_p_threshold": confirm_p_threshold,
    }
    try:
        if frames < 2 or frames % 2 or workers < 1:
            raise ValueError("Evaluation needs even frames >=2 and positive workers")
        if confirm_frames < 0 or confirm_frames % 2:
            raise ValueError("Confirmation frames must be even and nonnegative")
        if confirm_frames and confirm_seed_offset < frames // 2:
            raise ValueError("Confirmation seed batch overlaps the initial seed pairs")
        if not 0 < confirm_p_threshold <= 1:
            raise ValueError("Confirmation p threshold must be in (0,1]")
        candidate_identity = checkpoint_identity(candidate)
        event["candidate_identity"] = candidate_identity
        if not best.is_file():
            # Fresh run: first scheduled candidate establishes a baseline; it
            # does not count as a statistically verified promotion.
            archive = archive_champion(out, candidate, candidate_identity)
            atomic_copy(archive, best)
            event.update(status="initialized", promoted=False,
                         reason="first_candidate_baseline", best_archive=str(archive))
        else:
            from argparse import Namespace

            from .evaluate import run as evaluate

            evaluation_dir = out / "evaluations" / f"update_{update:06d}"
            incumbent_identity = checkpoint_identity(best)
            incumbent = archive_champion(out, best, incumbent_identity)
            event.update(incumbent_identity=incumbent_identity,
                         incumbent_archive=str(incumbent))
            print(json.dumps({"best_evaluation_started": event}), flush=True)
            with isolated_rng():
                report = evaluate(Namespace(
                    policy_a=str(candidate.resolve()), policy_b=str(incumbent.resolve()),
                    stage=stage, frames=frames, max_strokes=max_strokes,
                    candidates=candidates, search_iterations=search_iterations,
                    seed=seed, noise=noise, ruleset=ruleset, record_values=False,
                    policy_risk_top_k=policy_risk_top_k,
                    policy_risk_samples=policy_risk_samples,
                    directed_safety=directed_safety,
                    simple_attack_priority=simple_attack_priority,
                    config=config, device=device, out=str(evaluation_dir),
                    workers=workers, register_rating=True,
                ))
            decision = promotion_decision(
                report, min_win_rate=min_win_rate,
                min_paired_lower=min_paired_lower,
                min_completed_pairs=min_completed_pairs,
                max_incomplete_fraction=max_incomplete_fraction,
            )
            final_decision = decision
            score = decision.get("paired_a_win_rate")
            lower = decision.get("paired_a_win_rate_lower95")
            pvalue = decision.get("paired_sign_pvalue")
            near_miss = (
                all(isinstance(value, (int, float)) and math.isfinite(value)
                    for value in (score, lower, pvalue))
                and score >= min_win_rate
                and lower >= min_paired_lower
                and pvalue <= confirm_p_threshold
                and decision.get("paired_completed_pairs", 0) >= min_completed_pairs
                and decision.get("incomplete_fraction", 1.0) <= max_incomplete_fraction
            )
            if confirm_frames >= 2 and (decision["promoted"] or near_miss):
                event["confirmation_trigger"] = (
                    "promoted" if decision["promoted"] else "near_miss_pvalue"
                )
                # A single 40-frame batch is noisy.  Replay the same candidate
                # against the same incumbent on a disjoint seed batch and decide
                # on the combined evidence, not on the lucky first batch.
                confirm_dir = out / "evaluations" / f"update_{update:06d}_confirm"
                with isolated_rng():
                    confirm_report = evaluate(Namespace(
                        policy_a=str(candidate.resolve()), policy_b=str(incumbent.resolve()),
                        stage=stage, frames=confirm_frames, max_strokes=max_strokes,
                        candidates=candidates, search_iterations=search_iterations,
                        seed=seed + confirm_seed_offset, noise=noise, ruleset=ruleset,
                        record_values=False,
                        policy_risk_top_k=policy_risk_top_k,
                        policy_risk_samples=policy_risk_samples,
                        directed_safety=directed_safety,
                        simple_attack_priority=simple_attack_priority,
                        config=config, device=device, out=str(confirm_dir),
                        workers=workers, register_rating=False,
                    ))
                from .evaluate import merge_reports
                from .model import write_json

                combined = merge_reports([report, confirm_report])
                combined_dir = out / "evaluations" / f"update_{update:06d}_combined"
                write_json(combined_dir / "report.json", combined)
                final_decision = promotion_decision(
                    combined, min_win_rate=min_win_rate,
                    min_paired_lower=min_paired_lower,
                    min_completed_pairs=min_completed_pairs,
                    max_incomplete_fraction=max_incomplete_fraction,
                )
                event.update(
                    combined_evaluation=str(combined_dir / "report.json"),
                    confirm_evaluation=str(confirm_dir / "report.json"),
                    confirm_paired_completed_pairs=confirm_report.get("paired_completed_pairs"),
                    confirm_paired_a_win_rate=confirm_report.get("paired_a_win_rate"),
                    confirm_paired_sign_pvalue=confirm_report.get("paired_sign_pvalue"),
                    combined_frames=combined.get("frames"),
                    combined_paired_a_win_rate=combined.get("paired_a_win_rate"),
                    combined_paired_sign_pvalue=combined.get("paired_sign_pvalue"),
                    combined_reasons=final_decision.get("reasons"),
                )
            event.update(status="promoted" if final_decision["promoted"] else "rejected",
                         evaluation=str(evaluation_dir / "report.json"), **final_decision)
            if final_decision["promoted"]:
                archive = archive_champion(out, candidate, candidate_identity)
                atomic_copy(archive, best)
                event["best_archive"] = str(archive)
            elif (isinstance(final_decision.get("paired_a_win_rate"),(int,float))
                  and math.isfinite(final_decision["paired_a_win_rate"])
                  and final_decision["paired_a_win_rate"] > .50):
                # Independent of the rolling candidate retention policy.
                near = out / "above50_not_promoted" / f"update_{update:06d}_{candidate_identity['sha256'][:12]}.pt"
                atomic_copy(candidate,near)
                event["above50_archive"] = str(near)
                event["above50_criterion"] = "final paired score rate > 0.50; not statistically promoted"
                from .recording import atomic_json
                atomic_json(near.with_suffix(".json"),event)
    except Exception as error:
        # Do not update best on evaluation errors or partial reports.
        event.update(status="evaluation_error", promoted=False,
                     error=f"{type(error).__name__}: {error}")
    try:
        prune_candidates(out / "candidates", keep_candidates)
    except OSError as error:
        event["retention_warning"] = str(error)
    append_history(out, event)
    return event
