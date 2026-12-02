"""Fixed-state planner ablations with independent, paired execution validation.

This program never trains, promotes models, or feeds validation results into
action selection. A case, not a stroke or an execution rollout, is the paired
statistical unit. Frozen V2/V3 planner sources are loaded verbatim.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib.metadata
import importlib.util
import json
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .cueing import ExecutionBlocked
from .features import FEATURE_VERSION, encode
from .geometry import pot_options
from .model import PhysicsConfig, SearchConfig, State, TableConfig, UncertaintyConfig, load_config
from .physics import PooltoolSimulator, SimulationFailure
from .planner import (
    Planner,
    perturb_physics,
    perturb_state,
    sample_execution_shot,
    shortlist_candidates,
    wilson,
)
from .pockets import perturb_table
from .recording import atomic_json
from .robustness_data import build_dataset, digest, load_dataset, make_shot, shot_dict
from .route_quality import route_diagnostics
from .rules import adjudicate
from .tactics import best_attack_prior

SELECTION_PROTOCOL = "shared-prepolicy-v2"


def action_identity(shot):
    value = shot if isinstance(shot, dict) else shot_dict(shot)
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


VARIANTS = {
    "v3-off": ("v3", 0, 0),
    "v3-2x2": ("v3", 2, 2),
    "v3-4x3": ("v3", 4, 3),
    "v2-2x2": ("v2", 2, 2),
    "current-2x2": ("current", 2, 2),
    "current-4x3": ("current", 4, 3),
}
VARIANTS["adaptive-2x2"] = ("current", 2, 2)


def load_reference(version):
    if version == "current":
        return Planner
    root = Path(__file__).with_name("benchmark_refs")
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf8"))
    for name in ("planner.py", "route_quality.py"):
        if digest(root / version / name) != manifest[f"{version}/{name}"]:
            raise ValueError(f"Modified frozen reference: {version}/{name}")
    modules = []
    for name in ("route_quality", "planner"):
        fullname = f"snooker_ai._benchmark_{version}_{name}"
        spec = importlib.util.spec_from_file_location(fullname, root / version / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[fullname] = module
        spec.loader.exec_module(module)
        modules.append(module)
    modules[1].route_diagnostics = modules[0].route_diagnostics
    return modules[1].Planner


def validation_rng(seed, case_index, sample, channel):
    # Different entropy namespace from all planner/screening seeds. World and
    # execution streams are separate so rejection resampling cannot move worlds.
    return np.random.default_rng(
        np.random.SeedSequence([seed, case_index, 8675309, sample, channel])
    )


def bootstrap_interval(values, seed=20261017):
    if not values:
        return None
    array = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = array[rng.integers(0, len(array), (4096, len(array)))].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def candidate_record(candidate, index):
    return {
        "source_index": index,
        "shot": shot_dict(candidate.shot),
        "value": float(candidate.value),
        "nominal_points": candidate.transition.points,
        "nominal_foul_points": candidate.transition.foul_points,
        "nominal_events": candidate.outcome.events,
        "tactics": copy.deepcopy(candidate.tactics),
    }


def route_groups(candidate):
    route = candidate.tactics.get("nominal_route", {})
    if not candidate.transition.points:
        return [
            "safety/escape"
            if candidate.shot.intent
            in ("safety", "escape", "multi_escape", "contain", "snooker", "deny_snooker")
            else "non-scoring-attack"
        ]
    groups = []
    if route.get("target_jaw_before_pot"):
        groups.append("jaw-sensitive")
    if route.get("target_cushion_before_pot"):
        groups.append("bank")
    if route.get("cue_cushion_before_first_ball"):
        groups.append("cue-cushion-first")
    return groups or ["direct"]


def actor_diagnostics(policy, state, candidates, table, physics, budget):
    import torch

    from .network import to_torch

    obs = encode(state, candidates, table, physics, budget)
    with torch.inference_mode():
        logits, value = policy.model(to_torch({k: v[None] for k, v in obs.items()}, policy.device))
        real = logits[0, : len(candidates)].cpu().double()
        probabilities = torch.softmax(real, dim=0)
    order = real.argsort(descending=True).tolist()
    selected = order[0]  # Match Policy.rank, including its argsort tie behavior.
    return {
        "logits": real.tolist(),
        "probabilities": probabilities.tolist(),
        "top_indices": order[: min(5, len(order))],
        "selected_index": selected,
        "selected_log_probability": float(torch.log_softmax(real, dim=0)[selected]),
        "candidate_mask": obs["candidate_mask"].tolist(),
        "value": float(value[0]),
    }


def zero_noise_check(state, shot, table, physics, uncertainty):
    # Both branches use the SAME placed balls, cue support, engine and stroke.
    simulator = PooltoolSimulator(table, physics)
    nominal = simulator.simulate(state, shot, trajectories=True)
    executed, constraints = sample_execution_shot(
        shot, state, table, physics, uncertainty, np.random.default_rng(0), noise=False
    )
    actual = simulator.simulate(state, executed, trajectories=True, execution=True)
    same_keys = nominal.final_positions.keys() == actual.final_positions.keys()
    delta = max(
        (
            float(np.linalg.norm(np.asarray(xy) - actual.final_positions[ball]))
            for ball, xy in nominal.final_positions.items()
            if ball in actual.final_positions
        ),
        default=0.0,
    )
    exact = (
        same_keys
        and delta <= 1e-9
        and nominal.events == actual.events
        and nominal.potted == actual.potted
        and nominal.trajectories == actual.trajectories
        and nominal.execution_fouls == actual.execution_fouls
        and shot == executed
    )
    return {
        "passed": exact,
        "max_position_error_m": delta,
        "same_shot": shot == executed,
        "same_events": nominal.events == actual.events,
        "same_trajectories": nominal.trajectories == actual.trajectories,
        "support_constraints": constraints,
    }


def validate_action(
    state, shot, table, physics, uncertainty, *, samples, seed, case_index, noise=True
):
    """Out-of-selection validation: never mutate candidates or planner RNG."""
    rows, cue_positions, next_chances, opponent_chances = [], [], [], []
    started = time.perf_counter()
    from .tactical_acceptance import stratum_context, actual_route
    nominal_error = None
    try:
        nominal = PooltoolSimulator(table, physics).simulate(state, shot)
    except (ValueError, SimulationFailure, ExecutionBlocked) as error:
        # An invalid intended stroke must remain in the validation denominator.
        # Execution can adjudicate cue contact as a foul; a diagnostic preview
        # must not abort the entire fixed-state benchmark beforehand.
        nominal = None
        nominal_error = f"{type(error).__name__}: {error}"
    stratum = stratum_context(state, shot, nominal, table, physics)
    simulation_calls = 1
    for sample in range(samples):
        row = {
            "sample": sample,
            "seed_key": [seed, case_index, 8675309, sample],
            "scored_legally": False,
            "foul": False,
            "legal_non_scoring": False,
        }
        try:
            world_rng = validation_rng(seed, case_index, sample, 0)
            t = perturb_table(table, uncertainty, world_rng) if noise else table
            p = perturb_physics(physics, uncertainty, world_rng) if noise else physics
            s = perturb_state(state, t, p, uncertainty, world_rng) if noise else state
            row["world_sha256"] = hashlib.sha256(
                json.dumps([s.to_dict(), asdict(t), asdict(p)], sort_keys=True).encode()
            ).hexdigest()
            executed, constraints = sample_execution_shot(
                shot, s, t, p, uncertainty, validation_rng(seed, case_index, sample, 1), noise
            )
            simulator = PooltoolSimulator(t, p)
            simulation_calls += 1
            outcome = simulator.simulate(s, executed, execution=True)
            transition = adjudicate(s, executed, outcome, t, p,intended_shot=shot)
            from .shot_feedback import diagnose_shot
            row.update(
                shot=shot_dict(executed),
                execution_constraints=constraints,
                points=transition.points,
                foul_points=transition.foul_points,
                foul_reasons=transition.reasons,
                scored_legally=bool(transition.points and not transition.foul_points),
                foul=bool(transition.foul_points),
                legal_non_scoring=not bool(transition.points or transition.foul_points),
                cue_final=outcome.final_positions.get("cue"),
                route=route_diagnostics(outcome, shot.target_id),
                actual_route=actual_route(outcome, shot.target_id),
                legal_contact=bool(outcome.first_contacts) and not bool(transition.foul_points),
                shot_feedback=diagnose_shot(s,executed,outcome,t,p),
            )
            if row["cue_final"] is not None:
                cue_positions.append(row["cue_final"])
            if transition.state.phase != "finished" and not transition.state.referee_required:
                chance = best_attack_prior(transition.state, t, p, uncertainty)
                if transition.kept_turn and row["scored_legally"]:
                    next_chances.append(chance)
                    row["next_attack_prior"] = chance
                elif transition.state.player != s.player:
                    opponent_chances.append(chance)
                    row["opponent_attack_prior"] = chance
        except (ValueError, SimulationFailure, ExecutionBlocked) as error:
            row["simulation_error"] = f"{type(error).__name__}: {error}"
        rows.append(row)
    counts = {
        key: sum(bool(r.get(key)) for r in rows)
        for key in ("scored_legally", "foul", "legal_non_scoring", "simulation_error")
    }
    distribution = None
    if cue_positions:
        xy = np.asarray(cue_positions)
        distribution = {
            "n": len(xy),
            "mean_xy": xy.mean(axis=0).tolist(),
            "std_xy": xy.std(axis=0).tolist(),
            "min_xy": xy.min(axis=0).tolist(),
            "max_xy": xy.max(axis=0).tolist(),
            "p10_xy": np.quantile(xy, 0.1, axis=0).tolist(),
            "p90_xy": np.quantile(xy, 0.9, axis=0).tolist(),
        }
    return {
        "samples": samples,
        "stratum": stratum,
        "nominal_error": nominal_error,
        "counts": counts,
        "legal_score_rate": counts["scored_legally"] / samples,
        "legal_score_wilson95": wilson(counts["scored_legally"], samples),
        "foul_rate": counts["foul"] / samples,
        "legal_non_scoring_rate": counts["legal_non_scoring"] / samples,
        "simulation_error_rate": counts["simulation_error"] / samples,
        "cue_final_distribution": distribution,
        "next_attack_prior_mean": float(np.mean(next_chances)) if next_chances else None,
        "next_attack_prior_n": len(next_chances),
        "opponent_attack_prior_mean": float(np.mean(opponent_chances))
        if opponent_chances
        else None,
        "opponent_attack_prior_n": len(opponent_chances),
        "opportunity_metric": "analytic aperture prior, not independent next-stroke rollouts",
        "simulation_calls": simulation_calls,
        "shot_failure_kinds":dict(Counter(r.get("shot_feedback",{}).get("kind","simulation_error") for r in rows)),
        "wall_seconds": time.perf_counter() - started,
        "executions": rows,
    }


def select_action(
    planner_class,
    policy,
    state,
    table,
    physics,
    uncertainty,
    search,
    risk_top_k,
    risk_samples,
    noise,
    compare_policy=None,
    adaptive=False,
):
    planner = planner_class(table, physics, uncertainty, search)
    generated = []
    original = planner.candidates

    def capture(current_state, *args, **kwargs):
        result = original(current_state, *args, **kwargs)
        generated.extend(result)
        return result

    planner.candidates = capture
    simulation_counts = Counter()
    simulate = PooltoolSimulator.simulate

    def counted(simulator, *args, **kwargs):
        simulation_counts["execution" if kwargs.get("execution") else "nominal"] += 1
        return simulate(simulator, *args, **kwargs)

    started = time.perf_counter()
    with patch.object(PooltoolSimulator, "simulate", counted):
        experimental = {"adaptive": True} if adaptive else {}
        candidates = planner.policy_candidates(
            state,
            search.max_candidates,
            risk_top_k=risk_top_k,
            risk_samples=risk_samples,
            noise=noise,
            **experimental,
        )
    if not candidates:
        raise ValueError("Planner returned an empty final action set")
    actor = actor_diagnostics(policy, state, candidates, table, physics, search.max_candidates)
    chosen = candidates[actor["selected_index"]]
    # Shared quality recovery can evaluate new shots after candidates() returns.
    # Include those actual final actions in the audit, without reranking them or
    # changing the action index already encoded for the actor.
    captured_ids = {id(c) for c in generated}
    recovered_ids = set()
    for candidate in candidates:
        if id(candidate) not in captured_ids:
            generated.append(candidate)
            captured_ids.add(id(candidate))
            recovered_ids.add(id(candidate))
    ids = {id(candidate): i for i, candidate in enumerate(generated)}
    final_ids = {id(candidate) for candidate in candidates}
    shortlist_ids = {id(c) for c in shortlist_candidates(generated, search.max_candidates)}
    final_records = [candidate_record(c, ids[id(c)]) for c in candidates]
    for i, record in enumerate(final_records):
        record["final_index"] = i
        record["selected"] = i == actor["selected_index"]
        record["source_stage"] = "shared_recovery" if id(candidates[i]) in recovered_ids else "candidate_generation"
    selected_record = final_records[actor["selected_index"]]
    removed = []
    for i, candidate in enumerate(generated):
        if id(candidate) in final_ids:
            continue
        screen = candidate.tactics.get("policy_risk_screen", {})
        record = candidate_record(candidate, i)
        record["reason"] = (
            "shortlist_budget_or_nominal_foul"
            if id(candidate) not in shortlist_ids
            else screen.get("decision_reason")
        ) or (
            "nominal_attack_miss"
            if candidate.tactics.get("nominal_attack_miss")
            else "nominal_jaw_same_target_clean_alternative"
            if candidate.tactics.get("nominal_route", {}).get("target_jaw_before_pot")
            else "legacy_screen_exclusion"
        )
        removed.append(record)
    direct_physical = [
        i
        for i, c in enumerate(generated)
        if c.transition.points and not c.transition.foul_points and route_groups(c) == ["direct"]
    ]
    geometric = {(o[1], o[2]) for o in pot_options(state, table, physics)}
    comparison = None
    if compare_policy is not None:
        other = actor_diagnostics(
            compare_policy, state, candidates, table, physics, search.max_candidates
        )
        comparison = {
            "actor": other,
            "same_selected_index": other["selected_index"] == actor["selected_index"],
            "max_abs_logit_delta": float(
                np.max(np.abs(np.asarray(other["logits"]) - np.asarray(actor["logits"])))
            ),
        }
    return chosen, {
        "selection_protocol": SELECTION_PROTOCOL,
        "selected_action_sha256": action_identity(chosen.shot),
        "selected": selected_record,
        "selected_groups": route_groups(chosen),
        "actor": actor,
        "compare_checkpoint": comparison,
        "generated_candidates": [candidate_record(c, i) for i, c in enumerate(generated)],
        "final_candidates": final_records,
        "excluded_candidates": removed,
        "candidate_diagnostics": copy.deepcopy(planner.last_candidate_diagnostics),
        "generation_coverage": {
            "geometric_direct_options": len(geometric),
            "physical_clean_scoring_source_indices": direct_physical,
            "nominal_attack_misses": sum(
                bool(c.tactics.get("nominal_attack_miss")) for c in generated
            ),
            "limitation": "A geometric option is not proof of a physical pot; CEM/search budget is bounded.",
        },
        "selection_simulation_calls": dict(simulation_counts),
        "selection_wall_seconds": time.perf_counter() - started,
    }


def source_identity():
    root = Path(__file__).resolve().parent
    files = {str(p.relative_to(root)): digest(p) for p in sorted(root.rglob("*.py"))}
    project = root.parents[1]
    commit = None
    try:
        top = subprocess.run(
            ["git", "-C", str(project), "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        if Path(top).resolve() == project:
            commit = subprocess.run(
                ["git", "-C", str(project), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    versions = {
        package: importlib.metadata.version(package)
        for package in ("pooltool-billiards", "numpy", "scipy")
    }
    try:
        versions["torch"] = importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        versions["torch"] = None
    return {
        "git_commit": commit,
        "source_sha256": files,
        "package_versions": versions,
        "python": sys.version,
        "feature_version": FEATURE_VERSION,
        "reference_manifest": json.loads((root / "benchmark_refs/manifest.json").read_text()),
    }


def _report_rows(rows):
    from .coverage_matrix import summarize_validation

    valid, errors, seen = [], [], set()
    for row in rows:
        try:
            if row.get("error"):
                raise ValueError(str(row["error"]))
            if not row.get("case_id") or not row.get("variant"):
                raise ValueError("Missing case_id or variant")
            if not isinstance(row.get("zero_noise"), dict):
                raise ValueError("Missing zero_noise check")
            summarize_validation(row.get("validation"))
            identity = (row["case_id"], row["variant"])
            if identity in seen:
                raise ValueError(f"Duplicate case identity: {identity}")
            seen.add(identity)
            valid.append(row)
        except (ValueError, TypeError) as error:
            errors.append(
                {"case_id": row.get("case_id"), "variant": row.get("variant"), "error": str(error)}
            )
    return valid, errors


def _group_summary(rows, field, expected=()):
    groups = {"all": list(rows), **{name: [] for name in expected}}
    for row in rows:
        for tag in dict.fromkeys(row.get(field, [])):
            groups.setdefault(tag, []).append(row)
    result = {}
    for name, group in groups.items():
        rates = [r["validation"]["legal_score_rate"] for r in group]
        legal = [
            r["validation"]["legal_score_rate"] + r["validation"]["legal_non_scoring_rate"]
            for r in group
        ]
        foul = [r["validation"]["foul_rate"] for r in group]
        failures = [r["validation"]["simulation_error_rate"] for r in group]
        following = [
            r["validation"].get("next_attack_prior_mean")
            for r in group
            if r["validation"].get("next_attack_prior_mean") is not None
        ]
        opponent = [
            r["validation"].get("opponent_attack_prior_mean")
            for r in group
            if r["validation"].get("opponent_attack_prior_mean") is not None
        ]
        result[name] = {
            "cases": len(group),
            "case_ids": [r["case_id"] for r in group],
            "mean_legal_score_rate": float(np.mean(rates)) if rates else None,
            "case_bootstrap95": bootstrap_interval(rates),
            "mean_legal_any_rate": float(np.mean(legal)) if legal else None,
            "case_legal_any_bootstrap95": bootstrap_interval(legal),
            "mean_foul_rate": float(np.mean(foul)) if foul else None,
            "case_foul_bootstrap95": bootstrap_interval(foul),
            "mean_simulation_error_rate": float(np.mean(failures)) if failures else None,
            "case_simulation_error_bootstrap95": bootstrap_interval(failures),
            "mean_legal_non_scoring_rate": float(
                np.mean([r["validation"]["legal_non_scoring_rate"] for r in group])
            )
            if group
            else None,
            "mean_next_attack_prior": float(np.mean(following)) if following else None,
            "next_attack_cases": len(following),
            "mean_opponent_attack_prior": float(np.mean(opponent)) if opponent else None,
            "opponent_attack_cases": len(opponent),
        }
    return result


def _paired_metrics(pairs):
    getters = {
        "score_rate": lambda row: row["validation"]["legal_score_rate"],
        "legal_any_rate": lambda row: (
            row["validation"]["legal_score_rate"] + row["validation"]["legal_non_scoring_rate"]
        ),
        "foul_rate": lambda row: row["validation"]["foul_rate"],
        "simulation_error_rate": lambda row: row["validation"]["simulation_error_rate"],
    }
    result = {
        "paired_cases": len(pairs),
        "case_ids": [a["case_id"] for a, _ in pairs],
        "metrics": {},
    }
    for name, getter in getters.items():
        before, after = [getter(a) for a, _ in pairs], [getter(b) for _, b in pairs]
        delta = [b - a for a, b in zip(before, after)]
        mean = float(np.mean(delta)) if delta else None
        interval = bootstrap_interval(delta)
        result["metrics"][name] = {
            "baseline_mean": float(np.mean(before)) if before else None,
            "candidate_mean": float(np.mean(after)) if after else None,
            "mean_delta": mean,
            "case_paired_bootstrap95": interval,
        }
        result[f"mean_{name}_delta"] = mean
        result[f"case_paired_{name}_bootstrap95"] = interval
    # Keep historical score-only consumers working, with the grouping explicit.
    result["case_paired_bootstrap95"] = result["case_paired_score_rate_bootstrap95"]
    result["same_selected_shots"] = sum(
        a["selected"]["shot"] == b["selected"]["shot"] for a, b in pairs
    )
    result["case_deltas"] = [
        {
            "case_id": a["case_id"],
            "same_selected_shot": a["selected"]["shot"] == b["selected"]["shot"],
            **{name: getter(b) - getter(a) for name, getter in getters.items()},
        }
        for a, b in pairs
    ]
    return result


def _paired_summary(baseline, candidate):
    pairs, mismatched = [], []
    common = sorted(set(baseline) & set(candidate))
    for case_id in common:
        a, b = baseline[case_id], candidate[case_id]
        # Matching names alone do not establish the same initial physical state.
        if (
            a.get("state") != b.get("state")
            or a.get("case_index") != b.get("case_index")
            or set(a.get("setup_tags", [])) != set(b.get("setup_tags", []))
        ):
            mismatched.append(case_id)
        else:
            pairs.append((a, b))
    result = _paired_metrics(pairs)
    result.update(
        baseline_only=sorted(set(baseline) - set(candidate)),
        candidate_only=sorted(set(candidate) - set(baseline)),
        mismatched_case_ids=mismatched,
    )
    tags = sorted({tag for a, _ in pairs for tag in a.get("setup_tags", [])})
    result["fixed_setup_groups"] = {
        tag: _paired_metrics([(a, b) for a, b in pairs if tag in a.get("setup_tags", [])])
        for tag in tags
    }
    return result


def summarize(rows, variants):
    from .coverage_matrix import PASS_CRITERIA

    valid, errors = _report_rows(rows)
    result = {
        "independent_cases": len({r["case_id"] for r in valid}),
        "statistical_unit": "fixed initial case; execution samples are not independent cases",
        "grouping_note": "fixed_setup_groups uses initial tags; selected_route_groups (legacy groups) conditions on the selected action and is not a paired A/B population",
        "by_variant": {},
        "paired_vs_first_variant": {},
        "errors": errors,
    }
    for variant in variants:
        selected = [r for r in valid if r["variant"] == variant]
        by_route = _group_summary(selected, "selected_groups")
        tested = sum(
            bool(r["selected"]["tactics"].get("policy_risk_screen", {}).get("samples"))
            for r in selected
        )
        simulations = sum(sum(r["selection_simulation_calls"].values()) for r in selected)
        scoring = [r for r in selected if r["selected"]["nominal_points"]]
        scoring_tested = sum(
            bool(r["selected"]["tactics"].get("policy_risk_screen", {}).get("samples"))
            for r in scoring
        )
        result["by_variant"][variant] = {
            "groups": by_route,
            "selected_route_groups": by_route,
            "fixed_setup_groups": _group_summary(selected, "setup_tags", PASS_CRITERIA),
            "selected_screen_coverage": tested / len(selected) if selected else None,
            "selected_scoring_screen_coverage": scoring_tested / len(scoring) if scoring else None,
            "selected_nominal_scoring": len(scoring),
            "zero_noise_failures": sum(r["zero_noise"].get("passed") is not True for r in selected),
            "selection_simulation_calls": simulations,
            "selection_wall_seconds": sum(r["selection_wall_seconds"] for r in selected),
            "independent_validation_calls_not_reused": sum(
                r["validation"].get("simulation_calls", 0)
                for r in selected
                if not r.get("validation_reused_for_identical_action")
            ),
            "removed_reasons": dict(
                Counter(c["reason"] for r in selected for c in r["excluded_candidates"])
            ),
        }
    baseline = {r["case_id"]: r for r in valid if r["variant"] == variants[0]}
    for variant in variants[1:]:
        candidate = {r["case_id"]: r for r in valid if r["variant"] == variant}
        result["paired_vs_first_variant"][variant] = _paired_summary(baseline, candidate)
    return result


def write_reports(output, rows, variants):
    summary = summarize(rows, variants)
    valid_rows, _ = _report_rows(rows)
    atomic_json(output / "summary.json", summary)
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        fields = [
            "case_id",
            "variant",
            "setup_tags",
            "selected_groups",
            "nominal_points",
            "legal_score_rate",
            "foul_rate",
            "legal_non_scoring_rate",
            "simulation_error_rate",
            "selection_wall_seconds",
            "selection_simulation_calls",
            "zero_noise_passed",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in valid_rows:
            writer.writerow(
                {
                    "case_id": row["case_id"],
                    "variant": row["variant"],
                    "setup_tags": ",".join(row["setup_tags"]),
                    "selected_groups": ",".join(row["selected_groups"]),
                    "nominal_points": row["selected"]["nominal_points"],
                    **{k: row["validation"][k] for k in fields[5:9]},
                    "selection_wall_seconds": row["selection_wall_seconds"],
                    "selection_simulation_calls": sum(row["selection_simulation_calls"].values()),
                    "zero_noise_passed": row["zero_noise"]["passed"],
                }
            )
    lines = [
        "# 固定球形规划器鲁棒性验证",
        "",
        f"独立球形：{summary['independent_cases']}；推断单位为球形，不是复验次数。",
        "",
        "| 版本 | 球形数 | 平均合法得分率 | 平均犯规率 | 选中动作复验覆盖率 | 规划物理调用 | 规划秒数 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for variant, data in summary["by_variant"].items():
        all_group = data["groups"]["all"]
        if not all_group["cases"]:
            continue
        lines.append(
            f"| {variant} | {all_group['cases']} | {all_group['mean_legal_score_rate']:.3f} | "
            f"{all_group['mean_foul_rate']:.3f} | {data['selected_screen_coverage']:.3f} | "
            f"{data['selection_simulation_calls']} | {data['selection_wall_seconds']:.2f} |"
        )
    lines += [
        "",
        "## 固定初始局面分类（可用于相同 case 的 A/B 比较）",
        "",
        "| 版本 | 初始 tag | 球形数 | 合法得分率 | 合法率 | 犯规率 | 仿真错误率 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for variant, data in summary["by_variant"].items():
        for tag, group in data["fixed_setup_groups"].items():
            if tag == "all":
                continue

            def fmt(key):
                value = group[key]
                return "未覆盖" if value is None else f"{value:.3f}"

            lines.append(
                f"| {variant} | {tag} | {group['cases']} | "
                f"{fmt('mean_legal_score_rate')} | {fmt('mean_legal_any_rate')} | "
                f"{fmt('mean_foul_rate')} | {fmt('mean_simulation_error_rate')} |"
            )
    lines += [
        "",
        "JSON 的 groups/selected_route_groups 按选中杆法分类；两版本可能包含不同球形，不能据此比较固定 tag 的退化。",
        "合法防守不以进球率评价优劣；请同时查看 JSON 中对手进攻机会与犯规率。",
        "机会指标是解析先验，不是实测下一杆成功率。袋角属于正常碰撞，不统一禁止。",
        "筛选样本与独立复验使用不同随机流；复验不会参与当次动作选择。",
        "所有区间按球形重采样；每杆 Wilson 区间仅描述该固定动作的执行样本。",
        "少量模板局面不足以证明实桌准确度、整局胜率或职业水平。",
        "真实 V2/V3 只冻结规划器与路线诊断，其他依赖使用本次清单中的相同代码。",
        "",
        f"错误记录：{len(summary['errors'])}。所有逐候选、逐次执行数据保存在 cases/。",
    ]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    return summary


def benchmark_search(args, case_index=0):
    """The same complete configuration is used for execution and fingerprinting."""
    return SearchConfig(
        seed=args.seed + case_index * 1009,
        max_candidates=args.candidates,
        population=args.candidates,
        elites=min(8, args.candidates),
        cem_iterations=args.search_iterations,
        robust_top_k=1,
        robust_samples=1,
        response_depth=0,
        cushion_rest_seeds=args.cushion_rest_seeds,
        escape_risk_screen=args.escape_risk_screen,
    )


def verify_experiment_manifest(output, identity):
    output = Path(output)
    manifest = output / "manifest.json"
    if manifest.exists():
        existing = json.loads(manifest.read_text(encoding="utf8"))
        if existing.get("experiment_identity_version") != 2 or "search_config" not in existing:
            raise ValueError(
                "Legacy manifest does not identify Phase2 flags/configuration. It cannot safely resume sampling; use robustness report/compare for read-only reanalysis, or a new --out directory."
            )
        if json.dumps(existing,sort_keys=True) != json.dumps(identity,sort_keys=True):
            raise ValueError(
                "Experiment inputs/code/Phase2 configuration changed; use a new --out directory"
            )
    else:
        if (output / "cases").exists() and any((output / "cases").glob("*.json")):
            raise ValueError("Cases exist without a manifest; refusing to adopt unverified results")
        output.mkdir(parents=True, exist_ok=True)
        atomic_json(manifest, identity)


def _saved_run(run_dir):
    directory = Path(run_dir).resolve()
    paths = sorted((directory / "cases").glob("*.json"))
    if not paths:
        raise ValueError(f"No recorded cases in {directory}")
    rows = [json.loads(path.read_text(encoding="utf8")) for path in paths]
    manifest_path = directory / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf8")) if manifest_path.exists() else {}
    )
    variants = list(manifest.get("variants") or sorted({row["variant"] for row in rows}))
    if set(row.get("variant") for row in rows) - set(variants):
        raise ValueError("Recorded variant is absent from the manifest")
    sources = {
        "run": str(directory),
        "manifest": manifest,
        "case_files_sha256": {path.name: digest(path) for path in paths},
        "phase2_settings_verified": manifest.get("experiment_identity_version") == 2
        and "search_config" in manifest,
    }
    if not sources["phase2_settings_verified"]:
        sources["warning"] = (
            "Legacy manifest omitted Phase2 flags; recorded outcomes can be reanalysed but enabled settings cannot be authenticated from this manifest. Do not infer missing flags as False."
        )
    return rows, variants, sources


def _analysis_output(output, inputs):
    if output is None:
        return None
    output = Path(output).resolve()
    if any(output.is_relative_to(Path(directory).resolve()) for directory in inputs):
        raise ValueError("Analysis --out must be outside the original experiment directories")
    output.mkdir(parents=True, exist_ok=True)
    return output


def report_saved(run_dir, output=None):
    """Reaggregate recorded cases without loading a policy or simulating a shot."""
    rows, variants, sources = _saved_run(run_dir)
    destination = _analysis_output(output, [run_dir])
    summary = (
        write_reports(destination, rows, variants) if destination else summarize(rows, variants)
    )
    summary["source"] = sources
    if destination:
        atomic_json(destination / "summary.json", summary)
    return summary


def compare_saved_runs(
    baseline_dir, candidate_dir, *, baseline_variant=None, candidate_variant=None, output=None
):
    """Pair the same initial cases from two runs, preserving their raw files."""
    before, avariants, asource = _saved_run(baseline_dir)
    after, bvariants, bsource = _saved_run(candidate_dir)
    if baseline_variant is None:
        if len(avariants) != 1:
            raise ValueError("Select --baseline-variant for a multivariant baseline")
        baseline_variant = avariants[0]
    if candidate_variant is None:
        if len(bvariants) != 1:
            raise ValueError("Select --candidate-variant for a multivariant candidate")
        candidate_variant = bvariants[0]
    if baseline_variant not in avariants or candidate_variant not in bvariants:
        raise ValueError("Requested variant is missing")
    # These fields define the paired execution worlds; budgets/weights may differ.
    protocol_fields = ("dataset_sha256", "seed", "samples", "noise")
    for key in protocol_fields:
        a, b = asource["manifest"].get(key), bsource["manifest"].get(key)
        if a is None or b is None or a != b:
            raise ValueError(f"Cannot establish paired protocol: missing/different {key}")
    before = [row for row in before if row["variant"] == baseline_variant]
    after = [row for row in after if row["variant"] == candidate_variant]
    labelled = [{**row, "variant": "baseline"} for row in before]
    labelled += [{**row, "variant": "candidate"} for row in after]
    summary = summarize(labelled, ["baseline", "candidate"])
    paired = summary["paired_vs_first_variant"]["candidate"]
    failed_zero = any(data["zero_noise_failures"] for data in summary["by_variant"].values())
    paired["complete"] = not (
        summary["errors"]
        or failed_zero
        or paired["baseline_only"]
        or paired["candidate_only"]
        or paired["mismatched_case_ids"]
    )
    # Missing errored records must not be counted as successfully paired cases.
    paired["complete"] = paired["complete"] and paired["paired_cases"] == len(before) == len(after)
    result = {
        "baseline": {"variant": baseline_variant, **asource},
        "candidate": {"variant": candidate_variant, **bsource},
        "paired": paired,
        "summary": summary,
        "delta_direction": "candidate minus baseline; positive legal is better, positive foul/error is worse",
        "phase2_settings_verified": asource["phase2_settings_verified"]
        and bsource["phase2_settings_verified"],
    }
    destination = _analysis_output(output, [baseline_dir, candidate_dir])
    if destination:
        atomic_json(destination / "comparison.json", result)
        lines = [
            "# Fixed-state paired comparison",
            "",
            result["delta_direction"],
            "",
            f"Complete paired cases: {paired['paired_cases']}; complete: {paired['complete']}",
            "",
            "| Fixed setup | Cases | Score delta | Legal delta | Foul delta | Error delta |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for tag, values in {"all": paired, **paired["fixed_setup_groups"]}.items():

            def fmt(name):
                value = values[f"mean_{name}_delta"]
                return "unknown" if value is None else f"{100 * value:+.2f}pp"

            lines.append(
                f"| {tag} | {values['paired_cases']} | {fmt('score_rate')} | {fmt('legal_any_rate')} | {fmt('foul_rate')} | {fmt('simulation_error_rate')} |"
            )
        if not result["phase2_settings_verified"]:
            lines.extend(
                [
                    "",
                    "Legacy manifest flags are unknown, not False. Inspect original launch records/diagnostics before attributing changes to a specific switch.",
                ]
            )
        (destination / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    return result


def run(args):
    import torch

    from .network import Policy

    if (
        min(args.samples, args.candidates, args.threads) < 1
        or args.search_iterations < 0
        or args.limit < 0
    ):
        raise ValueError("Positive execution/search/thread budgets required")
    torch.set_num_threads(args.threads)
    data = load_dataset(args.dataset)
    variants = args.variants.split(",")
    if len(variants) != len(set(variants)) or any(v not in VARIANTS for v in variants):
        raise ValueError(f"Choose unique variants from {list(VARIANTS)}")
    policy = Policy(args.checkpoint, args.device)
    compare = Policy(args.compare_checkpoint, args.device) if args.compare_checkpoint else None
    selected_cases = data["cases"][: args.limit] if args.limit else data["cases"]
    identity = {
        "dataset_sha256": digest(args.dataset),
        "checkpoint_sha256": digest(args.checkpoint),
        "compare_checkpoint_sha256": digest(args.compare_checkpoint) if compare else None,
        "variants": variants,
        "samples": args.samples,
        "seed": args.seed,
        "candidates": args.candidates,
        "search_iterations": args.search_iterations,
        "noise": not args.no_noise,
        "limit": args.limit,
        "device": args.device,
        "threads": args.threads,
        "experiment_identity_version": 2,
        "search_config": asdict(benchmark_search(args)),
        "variant_settings": {name: list(VARIANTS[name]) for name in variants},
        "search_seed_rule": "base_seed + case_index * 1009",
        **source_identity(),
    }
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    verify_experiment_manifest(output, identity)
    rows = []
    # Exclude first numba/pooltool import compilation from per-variant timing.
    from .model import Shot
    from .scenarios import example_states

    warm_state = State(
        tuple(b for b in example_states()["attack"].balls if b.id in ("cue", "red1"))
    )
    PooltoolSimulator().simulate(
        warm_state, Shot(0, 0.8, elevation_deg=1, target_id="red1", pocket_id="rc", intent="attack")
    )
    for case_index, case in enumerate(selected_cases):
        table = TableConfig(**case.get("table", data["table"]))
        physics = PhysicsConfig(**case.get("physics", data["physics"]))
        uncertainty = UncertaintyConfig(**case.get("uncertainty", data["uncertainty"]))
        state = State.from_dict(case["state"])
        validations = {}
        # Balance shared-cache and host-load advantages across variants.
        offset = case_index % len(variants)
        for variant in variants[offset:] + variants[:offset]:
            destination = output / "cases" / f"{case_index:04d}_{variant}.json"
            if destination.exists():
                saved = json.loads(destination.read_text(encoding="utf8"))
                rows.append(saved)
                if "validation" in saved:
                    validations[json.dumps(saved["selected"]["shot"], sort_keys=True)] = saved[
                        "validation"
                    ]
                continue
            version, top_k, sample_count = VARIANTS[variant]
            search = benchmark_search(args, case_index)
            row = {
                "case_id": case["id"],
                "case_index": case_index,
                "setup_tags": case["tags"],
                "variant": variant,
                "state": case["state"],
            }
            try:
                chosen, selection = select_action(
                    load_reference(version),
                    policy,
                    state,
                    table,
                    physics,
                    uncertainty,
                    search,
                    top_k,
                    sample_count,
                    not args.no_noise,
                    compare,
                    adaptive=variant == "adaptive-2x2",
                )
                row.update(selection)
                key = json.dumps(shot_dict(chosen.shot), sort_keys=True)
                reused = key in validations
                if key not in validations:
                    validations[key] = validate_action(
                        state,
                        chosen.shot,
                        table,
                        physics,
                        uncertainty,
                        samples=args.samples,
                        seed=args.seed,
                        case_index=case_index,
                        noise=not args.no_noise,
                    )
                row["validation"] = validations[key]
                row["zero_noise"] = zero_noise_check(
                    state, chosen.shot, table, physics, uncertainty
                )
                row["validation_reused_for_identical_action"] = reused
            except Exception as error:
                row["error"] = f"{type(error).__name__}: {error}"
            atomic_json(destination, row)
            rows.append(row)
            print(
                json.dumps(
                    {
                        "case": case["id"],
                        "variant": variant,
                        "score_rate": row.get("validation", {}).get("legal_score_rate"),
                        "error": row.get("error"),
                    }
                ),
                flush=True,
            )
        probes_path = output / "probes" / f"{case_index:04d}.json"
        if not probes_path.exists():
            probes = []
            for probe in case.get("probes", []):
                shot = make_shot(probe["shot"])
                try:
                    nominal = PooltoolSimulator(table, physics).simulate(state, shot)
                    transition = adjudicate(state, shot, nominal, table, physics)
                    probes.append(
                        {
                            **probe,
                            "nominal_points": transition.points,
                            "nominal_foul_points": transition.foul_points,
                            "nominal_route": route_diagnostics(nominal, shot.target_id),
                            "validation": validate_action(
                                state,
                                shot,
                                table,
                                physics,
                                uncertainty,
                                samples=args.samples,
                                seed=args.seed,
                                case_index=case_index,
                                noise=not args.no_noise,
                            ),
                        }
                    )
                except (ValueError, SimulationFailure, ExecutionBlocked) as error:
                    probes.append({**probe, "error": str(error)})
            atomic_json(probes_path, {"case_id": case["id"], "probes": probes})
        write_reports(output, rows, variants)
    summary = write_reports(output, rows, variants)
    if summary["errors"] or any(d["zero_noise_failures"] for d in summary["by_variant"].values()):
        raise RuntimeError(
            "Benchmark reported errors/zero-noise disagreement; inspect summary.json"
        )
    return summary


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    sub = root.add_subparsers(dest="command", required=True)
    dataset = sub.add_parser(
        "dataset", help="Create fixed cases; incomplete frame logs are skipped"
    )
    dataset.add_argument("--count", type=int, default=40)
    dataset.add_argument("--seed", type=int, default=20261017)
    dataset.add_argument("--config")
    dataset.add_argument("--records", nargs="*", default=[])
    dataset.add_argument("--out", default="benchmarks/robustness_states_v1.json")
    benchmark = sub.add_parser("run", help="Resume a fixed-state paired experiment; never train")
    benchmark.add_argument("--dataset", default="benchmarks/robustness_states_v1.json")
    benchmark.add_argument("--checkpoint", required=True)
    benchmark.add_argument("--compare-checkpoint")
    benchmark.add_argument(
        "--variants", default="v3-off,v3-2x2,v3-4x3,v2-2x2,current-2x2,adaptive-2x2"
    )
    benchmark.add_argument("--samples", type=int, default=32)
    benchmark.add_argument("--candidates", type=int, default=32)
    benchmark.add_argument("--search-iterations", type=int, default=1)
    benchmark.add_argument("--seed", type=int, default=430001)
    benchmark.add_argument("--limit", type=int, default=0)
    benchmark.add_argument("--no-noise", action="store_true")
    benchmark.add_argument("--cushion-rest-seeds", action="store_true")
    benchmark.add_argument("--escape-risk-screen", action="store_true")
    benchmark.add_argument("--device", default="cpu")
    benchmark.add_argument("--threads", type=int, default=1)
    benchmark.add_argument("--out", default="runs/robustness_ab")
    report = sub.add_parser("report", help="Read-only reaggregation; no policy/physics calls")
    report.add_argument("--run-dir", required=True)
    report.add_argument(
        "--out", help="New analysis directory outside the original run; default stdout"
    )
    compare = sub.add_parser("compare", help="Read-only paired comparison of two recorded runs")
    compare.add_argument("--baseline", required=True)
    compare.add_argument("--candidate", required=True)
    compare.add_argument("--baseline-variant")
    compare.add_argument("--candidate-variant")
    compare.add_argument("--out", help="New analysis directory outside both original runs")
    return root


def main():
    args = parser().parse_args()
    if args.command == "dataset":
        table, physics, uncertainty, _ = load_config(args.config)
        data = build_dataset(args.count, args.seed, table, physics, uncertainty, args.records)
        atomic_json(args.out, data)
        print(
            json.dumps(
                {
                    "cases": len(data["cases"]),
                    "skipped_records": len(data["skipped_records"]),
                    "dataset_sha256": digest(args.out),
                }
            )
        )
    elif args.command == "report":
        print(
            json.dumps(
                report_saved(args.run_dir, args.out), ensure_ascii=False, indent=2, allow_nan=False
            )
        )
    elif args.command == "compare":
        print(
            json.dumps(
                compare_saved_runs(
                    args.baseline,
                    args.candidate,
                    baseline_variant=args.baseline_variant,
                    candidate_variant=args.candidate_variant,
                    output=args.out,
                ),
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
        )
    else:
        run(args)


if __name__ == "__main__":
    main()
