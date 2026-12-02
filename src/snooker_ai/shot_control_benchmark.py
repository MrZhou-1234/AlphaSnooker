"""Bounded physics validation for placement, short/aim correction and kick retries.

No RL updates. Forced rail-family trials are capability diagnostics; actual game
selection retains the one/two-rail and post-miss safety preferences.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import traceback
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .escape_control import (
    assess_escape,
    assess_retry_sequence,
    escape_quality,
    planned_rails,
    polish_escape_candidate,
)
from .model import State, load_config
from .phase2_validation_data import build_dataset
from .planner import Planner
from .recording import atomic_json
from .robustness import validate_action
from .selection_identity import candidate_source_identity

POLICY = None


def effective_search(base, seed, index):
    return replace(
        base,
        seed=seed + index * 1009,
        max_candidates=32,
        population=32,
        elites=8,
        cem_iterations=1,
        tree_simulations=0,
        difficulty_calibration_path=None,
        response_depth=0,
        continuation_depth=1,
        continuation_width=1,
        continuation_top_k=2,
        continuation_candidates=2,
        escape_risk_screen=True,
        escape_risk_top_k=64,
        escape_assess_top_k=3,
        escape_refine_budget=24,
    )


def init(checkpoint):
    global POLICY
    import torch
    from .network import Policy

    torch.set_num_threads(1)
    POLICY = Policy(checkpoint, "cpu") if checkpoint else None


def case_task(task):
    case = task["case"]
    started = time.perf_counter()
    table, physics, uncertainty, base = load_config(task["config"])
    search = effective_search(base, task["seed"], task["index"])
    state = State.from_dict(case["state"])
    planner = Planner(table, physics, uncertainty, search)
    result = {
        "case_id": case["id"],
        "tags": case["tags"],
        "state": state.to_dict(),
        "effective_search": asdict(search),
        "error": None,
    }
    try:
        choices = planner.policy_candidates(state, 32, risk_top_k=2, risk_samples=2, noise=True)
        ranked = (
            POLICY.rank(state, choices, table, physics)
            if POLICY
            else sorted(choices, key=lambda c: c.value, reverse=True)
        )
        selected = ranked[0]
        result.update(
            shot=asdict(selected.shot),
            selection_seconds=time.perf_counter() - started,
            candidate_diagnostics=planner.last_candidate_diagnostics,
            selected_feedback=selected.tactics.get("shot_feedback"),
            selected_escape=selected.tactics.get("escape_control"),
        )
        result["validation"] = validate_action(
            state,
            selected.shot,
            table,
            physics,
            uncertainty,
            samples=task["samples"],
            seed=task["seed"] + 91463,
            case_index=task["index"],
            noise=True,
        )
        if "cue-cushion-first" in case["tags"]:
            # Do not force these family choices into a real match. Query a
            # separately generated complete pool for diagnostic route coverage.
            candidates = planner.candidates(state)
            families = defaultdict(list)
            for candidate in candidates:
                n = planned_rails(candidate.shot, candidate.outcome)
                if n >= 1:
                    families[min(3, n)].append(candidate)
            routes = {}
            for family in (1, 2, 3):
                candidates = sorted(
                    families[family], key=lambda c: (bool(c.transition.foul_points), -c.value)
                )[:2]
                assessed = []
                for candidate in candidates:
                    profile = assess_escape(
                        state,
                        candidate.shot,
                        table,
                        physics,
                        uncertainty,
                        samples=8,
                        seed=task["seed"] + task["index"] * 1217 + 61153,
                    )
                    assessed.append(
                        (escape_quality(profile, family, search, state), candidate, profile)
                    )
                if not assessed:
                    routes[str(family)] = {
                        "available": False,
                        "reason": "bounded pool has no nominal route; not proof of impossibility",
                    }
                    continue
                _, candidate, profile = max(assessed, key=lambda x: x[0])
                candidate, profile, polish_counts = polish_escape_candidate(
                    planner,
                    state,
                    candidate,
                    profile,
                    seed=task["seed"] + task["index"] * 1301 + 518173,
                )
                retry = assess_retry_sequence(
                    state,
                    candidate.shot,
                    table,
                    physics,
                    uncertainty,
                    samples=task["samples"],
                    seed=task["seed"] + task["index"] * 1783 + 91273,
                )
                references = (
                    search.escape_reference_one
                    if family == 1
                    else search.escape_reference_two
                    if family == 2
                    else search.escape_reference_multi
                )
                routes[str(family)] = {
                    "available": True,
                    "shot": asdict(candidate.shot),
                    "selection_screen": profile,
                    "polish_simulations": polish_counts,
                    "reference_rates": list(references),
                    "reference_is_hard_gate": False,
                    "retry_validation": retry,
                }
            result["forced_family_diagnostics"] = routes
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
        result["traceback"] = traceback.format_exc()
    result["elapsed_seconds"] = time.perf_counter() - started
    return result


def bootstrap(values):
    values = np.asarray(values, float)
    if not len(values):
        return None
    rng = np.random.default_rng(762131)
    return np.quantile(
        values[rng.integers(0, len(values), (2000, len(values)))].mean(axis=1), [0.025, 0.975]
    ).tolist()


def summarize(rows, samples):
    groups = {}
    for tag in ("in-hand", "underhit", "cue-cushion-first"):
        selected = [r for r in rows if tag in r["tags"]]
        valid = [r for r in selected if not r["error"]]
        failures = Counter()
        for row in valid:
            failures.update(row["validation"].get("shot_failure_kinds", {}))
        score = [r["validation"]["legal_score_rate"] for r in valid]
        foul = [r["validation"]["foul_rate"] for r in valid]
        groups[tag] = {
            "requested_cases": len(selected),
            "available_cases": len(valid),
            "errors": [
                {"case_id": r["case_id"], "error": r["error"]} for r in selected if r["error"]
            ],
            "mean_score_rate": float(np.mean(score)) if score else None,
            "mean_foul_rate": float(np.mean(foul)) if foul else None,
            "score_case_bootstrap95": bootstrap(score),
            "foul_case_bootstrap95": bootstrap(foul),
            "execution_failure_kinds": dict(failures),
            "mean_selection_seconds": float(np.mean([r["selection_seconds"] for r in valid]))
            if valid
            else None,
        }
    kicks = {}
    kick_rows = [r for r in rows if "cue-cushion-first" in r["tags"]]
    for family in ("1", "2", "3"):
        valid = [
            r["forced_family_diagnostics"][family]
            for r in kick_rows
            if not r["error"]
            and r.get("forced_family_diagnostics", {}).get(family, {}).get("available")
        ]
        cumulative = np.array([r["retry_validation"]["cumulative_legal_rates"] for r in valid])
        kicks[family] = {
            "requested_cases": len(kick_rows),
            "available_cases": len(valid),
            "cumulative_legal_rates": cumulative.mean(axis=0).tolist() if valid else None,
            "case_bootstrap95": [bootstrap(cumulative[:, i]) for i in range(3)] if valid else None,
            "reference_rates": valid[0]["reference_rates"] if valid else None,
            "simulation_errors": sum(r["retry_validation"]["simulation_errors"] for r in valid),
            "observed_misses": sum(r["retry_validation"]["observed_misses"] for r in valid),
            "mean_miss_easy_opportunity_rate": float(
                np.mean(
                    [
                        r["retry_validation"]["miss_easy_opportunity_rate"]
                        for r in valid
                        if r["retry_validation"]["observed_misses"]
                    ]
                )
            )
            if any(r["retry_validation"]["observed_misses"] for r in valid)
            else None,
            "scope": "forced family capability; conditional original-position replacement; shared world within sequence",
        }
    return {
        "cases": len(rows),
        "samples_per_case": samples,
        "error_cases": sum(bool(r["error"]) for r in rows),
        "groups": groups,
        "forced_family_diagnostics": kicks,
        "training_started": False,
        "reference_rates_are_hard_gates": False,
        "statistical_unit": "independent geometry case; small diagnostic sets cannot certify the reference rates",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint")
    parser.add_argument("--config")
    parser.add_argument("--count-per-kind", type=int, default=8)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026110191)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=False)
    table, physics, uncertainty, search = load_config(args.config)
    dataset = build_dataset(
        args.count_per_kind, args.seed, table, physics, uncertainty, include_opening=False
    )
    cases = [
        c for c in dataset["cases"] if set(c["tags"]) & {"in-hand", "underhit", "cue-cushion-first"}
    ]
    atomic_json(
        root / "manifest.json",
        {
            "cases": cases,
            "samples": args.samples,
            "seed": args.seed,
            "checkpoint_sha256": hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest()
            if args.checkpoint
            else None,
            "table": asdict(table),
            "physics": asdict(physics),
            "uncertainty": asdict(uncertainty),
            "configured_search": asdict(search),
            "search": asdict(effective_search(search, args.seed, 0)),
            "per_case_search_seed": "seed + case_index * 1009; each case records its effective_search",
            "candidate_source_identity": candidate_source_identity(),
            "purpose": "new-model-assumption diagnostic, not comparable to old noise scores",
        },
    )
    rows = []
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=get_context("spawn"),
        initializer=init,
        initargs=(args.checkpoint,),
    ) as pool:
        tasks = [
            {
                "case": c,
                "config": args.config,
                "seed": args.seed,
                "index": i,
                "samples": args.samples,
            }
            for i, c in enumerate(cases)
        ]
        for future in as_completed([pool.submit(case_task, t) for t in tasks]):
            row = future.result()
            rows.append(row)
            atomic_json(root / "cases" / f"{row['case_id']}.json", row)
            print(json.dumps({"case": row["case_id"], "error": row["error"]}), flush=True)
    report = summarize(rows, args.samples)
    atomic_json(root / "report.json", report)
    print(json.dumps(report), flush=True)
    if report["error_cases"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
