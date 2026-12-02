"""Parallel, resumable Phase2 factorial validation; never trains or promotes.

Four variants share initial states and independent execution-noise streams.
Candidate generation is cached only across configurations where the Phase2
screen is downstream of generation; RNG and mutable planner diagnostics are
restored with deep copies. Cached work is never reported as intrinsic speedup.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

from .coverage_matrix import evaluate_run
from .cushion_shots import is_cue_on_cushion
from .jsonl import append_jsonl
from .model import (
    PhysicsConfig,
    SearchConfig,
    Shot,
    State,
    TableConfig,
    UncertaintyConfig,
    load_config,
)
from .network import Policy
from .physics import PooltoolSimulator
from .planner import Planner
from .recording import atomic_json
from .robustness import (
    SELECTION_PROTOCOL,
    action_identity,
    select_action,
    source_identity,
    validate_action,
    write_reports,
    zero_noise_check,
)
from .robustness_data import digest, load_dataset, shot_dict

VARIANTS = {
    "baseline": {"cushion_rest_seeds": False, "escape_risk_screen": False},
    "seeds_only": {"cushion_rest_seeds": True, "escape_risk_screen": False},
    "screen_only": {"cushion_rest_seeds": False, "escape_risk_screen": True},
    "both": {"cushion_rest_seeds": True, "escape_risk_screen": True},
}
_CONTEXT = {}


def select_cases(data, tags=(), limit=0):
    """Keep original dataset indices: subset pilots must keep identical noise."""
    cases = [
        (index, case)
        for index, case in enumerate(data["cases"])
        if not tags or set(tags) & set(case["tags"])
    ]
    if limit:
        cases = cases[:limit]
    if not cases:
        raise ValueError("No cases match the requested tags")
    if len({case["id"] for _, case in cases}) != len(cases):
        raise ValueError("Dataset case identities must be unique")
    return cases


def make_search(base, args, case_index, variant):
    overrides = {}
    for argument, field in (
        ("screen_samples", "escape_risk_samples"),
        ("screen_top_k", "escape_risk_top_k"),
    ):
        value = getattr(args, argument, None)
        if value is not None:
            if not hasattr(base, field):
                raise ValueError(
                    f"Installed SearchConfig lacks {field}; update shared planner first"
                )
            overrides[field] = value
    return replace(
        base,
        seed=args.seed + case_index * 1009,
        max_candidates=args.candidates,
        population=args.candidates,
        elites=min(8, args.candidates),
        cem_iterations=args.search_iterations,
        robust_top_k=1,
        robust_samples=1,
        response_depth=0,
        tree_simulations=0,
        **VARIANTS[variant],
        **overrides,
    )


def verify_saved_case(saved, case, index, variant, search, samples):
    if (
        saved.get("case_id") != case["id"]
        or saved.get("case_index") != index
        or saved.get("variant") != variant
        or json.dumps(saved.get("state"),sort_keys=True) != json.dumps(case["state"],sort_keys=True)
        or saved.get("phase2_flags") != VARIANTS[variant]
        or json.dumps(saved.get("search_config"),sort_keys=True) != json.dumps(asdict(search),sort_keys=True)
    ):
        raise ValueError("Existing case state/variant/flags/config differs from its manifest")
    if "selected" in saved:
        key = action_identity(saved["selected"]["shot"])
        if (saved.get("selection_protocol") != SELECTION_PROTOCOL
                or saved.get("selected_action_sha256") != key
                or ("validation" in saved and saved.get("validation_action_sha256") != key)):
            raise ValueError("Saved action/validation binding is stale or inconsistent; use a new output")
    if "validation" in saved and saved["validation"].get("samples") != samples:
        raise ValueError("Existing validation sample count differs from its manifest")


def cached_planner(cache, usage):
    """Construct a per-case cache, never sharing mutable Candidate instances."""

    class CachedPlanner(Planner):
        def candidates(self, state, *args, **kwargs):
            configuration = asdict(self.search)
            configuration["escape_risk_screen"] = False  # finish() only, after generation.
            if not is_cue_on_cushion(state, self.table, self.physics):
                configuration["cushion_rest_seeds"] = False
            key = json.dumps(
                {"state": state.to_dict(), "search": configuration, "args": args, "kwargs": kwargs},
                sort_keys=True,
            )
            if key in cache:
                entry = cache[key]
                self.rng.bit_generator.state = copy.deepcopy(entry["rng"])
                self.last_candidate_diagnostics = copy.deepcopy(entry["diagnostics"])
                self.failures = entry["failures"]
                self.quality_simulations_total = entry["quality_simulations_total"]
                usage["hits"] += 1
                usage["omitted_wall_seconds"] += entry["wall_seconds"]
                usage["omitted_simulation_calls"].update(entry["simulation_calls"])
                return copy.deepcopy(entry["candidates"])
            counter = Counter()
            original = PooltoolSimulator.simulate

            def counted(simulator, *call_args, **call_kwargs):
                counter["execution" if call_kwargs.get("execution") else "nominal"] += 1
                return original(simulator, *call_args, **call_kwargs)

            started = time.perf_counter()
            with patch.object(PooltoolSimulator, "simulate", counted):
                candidates = super().candidates(state, *args, **kwargs)
            elapsed = time.perf_counter() - started
            cache[key] = {
                "candidates": copy.deepcopy(candidates),
                "rng": copy.deepcopy(self.rng.bit_generator.state),
                "diagnostics": copy.deepcopy(self.last_candidate_diagnostics),
                "failures": self.failures,
                "quality_simulations_total": self.quality_simulations_total,
                "wall_seconds": elapsed,
                "simulation_calls": dict(counter),
            }
            usage["misses"] += 1
            return candidates

    return CachedPlanner


def experiment_identity(args, data, cases, base):
    return {
        "schema_version": 1,
        "experiment": "phase2-factorial-fixed-states-v2",
        "selection_protocol": SELECTION_PROTOCOL,
        "readiness_gates": {"score_noninferiority_margin": .02, "tag_score_margin": .05},
        "dataset_sha256": digest(args.dataset),
        "checkpoint_sha256": digest(args.checkpoint),
        "config_sha256": digest(args.config) if args.config else None,
        "selected_case_ids": [case["id"] for _, case in cases],
        "original_case_indices": [index for index, _ in cases],
        "variants": list(VARIANTS),
        "variant_flags": VARIANTS,
        "search_configs": {name: asdict(make_search(base, args, 0, name)) for name in VARIANTS},
        "seed": args.seed,
        "samples": args.samples,
        "noise": not args.no_noise,
        "candidates": args.candidates,
        "search_iterations": args.search_iterations,
        "risk_top_k": args.risk_top_k,
        "risk_samples": args.risk_samples,
        "device": args.device,
        "threads_per_worker": 1,
        "search_seed_rule": "seed + original_case_index * 1009",
        "validation_seed_rule": "robustness.validation_rng(seed, original_case_index, sample, channel)",
        "configuration_scope": "SearchConfig from --config; physical world from frozen dataset/case",
        "data_schema_version": data.get("schema_version"),
        "cache_version": 2,
        **source_identity(),
    }


def verify_manifest(output, identity):
    output = Path(output)
    manifest = output / "manifest.json"
    if manifest.exists():
        if json.dumps(json.loads(manifest.read_text(encoding="utf8")),sort_keys=True) != json.dumps(identity,sort_keys=True):
            raise ValueError("Factorial inputs/code/flags changed; use a new --out directory")
    else:
        if any((output / "cases").glob("*.json")):
            raise ValueError("Cases exist without a verified manifest")
        output.mkdir(parents=True, exist_ok=True)
        atomic_json(manifest, identity)


def _emit(output, event):
    record = {"timestamp": time.time(), "pid": os.getpid(), **event}
    append_jsonl(Path(output) / "progress.jsonl", record)
    print(json.dumps(record, ensure_ascii=False), flush=True)


def _init_worker(payload):
    import torch

    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[key] = "1"
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    if payload["device"].startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA device is unavailable in this allocated job")
    _CONTEXT.clear()
    _CONTEXT.update(payload)
    started = time.perf_counter()
    _CONTEXT["policy"] = Policy(payload["checkpoint"], payload["device"])
    # Compile the common resolver before timing variants, once per process.
    from .scenarios import example_states

    state = example_states()["attack"]
    state = replace(state, balls=tuple(b for b in state.balls if b.id in ("cue", "red1")))
    PooltoolSimulator().simulate(
        state, Shot(0, 0.8, elevation_deg=1, target_id="red1", pocket_id="rc", intent="attack")
    )
    _CONTEXT["initialization_wall_seconds"] = time.perf_counter() - started
    _emit(
        payload["out"],
        {
            "status": "worker_ready",
            "device": payload["device"],
            "initialization_wall_seconds": _CONTEXT["initialization_wall_seconds"],
        },
    )


def _case_task(task):
    from types import SimpleNamespace

    args = SimpleNamespace(**_CONTEXT["args"])
    base = SearchConfig(**_CONTEXT["search"])
    index, case = task
    table = TableConfig(**case.get("table", _CONTEXT["data"]["table"]))
    physics = PhysicsConfig(**case.get("physics", _CONTEXT["data"]["physics"]))
    uncertainty = UncertaintyConfig(**case.get("uncertainty", _CONTEXT["data"]["uncertainty"]))
    state = State.from_dict(case["state"])
    root = Path(_CONTEXT["out"])
    cache, validations, checks = {}, {}, {}
    variants = list(VARIANTS)
    # Rotate which variant receives the one-time generation cache miss.
    rotation = index % len(variants)
    ordering = variants[rotation:] + variants[:rotation]
    for variant in ordering:
        destination = root / "cases" / f"{index:04d}_{variant}.json"
        if destination.exists():
            saved = json.loads(destination.read_text(encoding="utf8"))
            verify_saved_case(
                saved, case, index, variant, make_search(base, args, index, variant), args.samples
            )
            if "validation" in saved and "selected" in saved:
                key = json.dumps(saved["selected"]["shot"], sort_keys=True)
                validations[key] = saved["validation"]
                if "zero_noise" in saved:
                    checks[key] = saved["zero_noise"]
            _emit(root, {"status": "case_variant_skipped", "case": case["id"], "variant": variant})
            continue
        search = make_search(base, args, index, variant)
        usage = {
            "hits": 0,
            "misses": 0,
            "omitted_wall_seconds": 0.0,
            "omitted_simulation_calls": Counter(),
        }
        row = {
            "case_id": case["id"],
            "case_index": index,
            "setup_tags": case["tags"],
            "variant": variant,
            "state": case["state"],
            "search_config": asdict(search),
            "phase2_flags": VARIANTS[variant],
            "worker_device": _CONTEXT["device"],
        }
        _emit(root, {"status": "case_variant_started", "case": case["id"], "variant": variant})
        started = time.perf_counter()
        try:
            chosen, selection = select_action(
                cached_planner(cache, usage),
                _CONTEXT["policy"],
                state,
                table,
                physics,
                uncertainty,
                search,
                args.risk_top_k,
                args.risk_samples,
                not args.no_noise,
            )
            row.update(selection)
            if (selection.get("selection_protocol") != SELECTION_PROTOCOL
                    or selection.get("selected_action_sha256") != action_identity(chosen.shot)
                    or action_identity(selection["selected"]["shot"]) != action_identity(chosen.shot)):
                raise ValueError("Selected action differs from the action being validated")
            row["validation_action_sha256"] = action_identity(chosen.shot)
            key = json.dumps(shot_dict(chosen.shot), sort_keys=True)
            reused = key in validations
            if not reused:
                validations[key] = validate_action(
                    state,
                    chosen.shot,
                    table,
                    physics,
                    uncertainty,
                    samples=args.samples,
                    seed=args.seed,
                    case_index=index,
                    noise=not args.no_noise,
                )
            row["validation"] = validations[key]
            row["validation_reused_for_identical_action"] = reused
            row["validation_wall_seconds_charged"] = (
                0.0 if reused else validations[key]["wall_seconds"]
            )
            row["zero_noise_reused_for_identical_action"] = key in checks
            if key not in checks:
                checks[key] = zero_noise_check(state, chosen.shot, table, physics, uncertainty)
            row["zero_noise"] = checks[key]
            row["generation_cache"] = {
                **usage,
                "omitted_simulation_calls": dict(usage["omitted_simulation_calls"]),
            }
            row["selection_uncached_wall_seconds_estimate"] = (
                row["selection_wall_seconds"] + usage["omitted_wall_seconds"]
            )
            row["selection_uncached_simulation_calls_estimate"] = sum(
                row["selection_simulation_calls"].values()
            ) + sum(usage["omitted_simulation_calls"].values())
        except Exception as error:
            row["error"] = f"{type(error).__name__}: {error}"
        row["task_wall_seconds"] = time.perf_counter() - started
        atomic_json(destination, row)
        _emit(
            root,
            {
                "status": "case_variant_finished",
                "case": case["id"],
                "variant": variant,
                "score": row.get("validation", {}).get("legal_score_rate"),
                "foul": row.get("validation", {}).get("foul_rate"),
                "error": row.get("error"),
                "wall_seconds": row["task_wall_seconds"],
            },
        )
    return {"case": case["id"], "case_index": index, "variants": len(VARIANTS)}


def summarize_results(output, *, min_independent_cases=20, max_time_ratio=2.0):
    output = Path(output)
    rows = [
        json.loads(path.read_text(encoding="utf8"))
        for path in sorted((output / "cases").glob("*.json"))
    ]
    summary = write_reports(output, rows, list(VARIANTS))
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf8"))
    planned = len(manifest["selected_case_ids"])
    complete = len(rows) == planned * len(VARIANTS) and not summary["errors"]
    complete = complete and all(
        data["zero_noise_failures"] == 0 for data in summary["by_variant"].values()
    )
    coverage = evaluate_run(output, min_cases=40)
    timing = {}
    for variant in VARIANTS:
        selected = [
            r
            for r in rows
            if r.get("variant") == variant and "selection_wall_seconds" in r and not r.get("error")
        ]
        timing[variant] = {
            "cases": len(selected),
            "measured_selection_seconds": sum(r["selection_wall_seconds"] for r in selected),
            "estimated_uncached_selection_seconds": sum(
                r["selection_uncached_wall_seconds_estimate"] for r in selected
            ),
            "measured_simulation_calls": sum(
                sum(r["selection_simulation_calls"].values()) for r in selected
            ),
            "estimated_uncached_simulation_calls": sum(
                r["selection_uncached_simulation_calls_estimate"] for r in selected
            ),
            "note": "Restored work is estimated; cache savings are not an algorithm speedup claim",
        }
    gates = {}
    focus_tags = ("cue-cushion-first", "safety/escape")
    candidate_variants = ("screen_only",)
    relative_tags = {"in-hand", "safety/escape"}
    baseline_groups = summary["by_variant"]["baseline"]["fixed_setup_groups"]
    for variant in candidate_variants:
        reasons = []
        if manifest["samples"] < 32 or not manifest["noise"]:
            reasons.append("requires_at_least_32_noisy_execution_samples")
        comparison = summary["paired_vs_first_variant"][variant]
        if not complete or comparison["paired_cases"] != planned:
            reasons.append("incomplete_or_error_cases")
        variant_coverage = coverage["by_variant"].get(variant, {})
        if not variant_coverage.get("passed", False):
            failed = {tag for tag, gate in variant_coverage.get("gates", {}).items() if not gate["passed"]}
            relative_ok = True
            for tag in failed & relative_tags:
                base = baseline_groups.get(tag, {})
                cand = summary["by_variant"][variant]["fixed_setup_groups"].get(tag, {})
                if not base.get("cases", 0) or not cand.get("cases", 0) or any("score" in reason for reason in variant_coverage["gates"][tag]["reasons"]):
                    relative_ok = False
                    break
                base_legal = base["mean_legal_score_rate"] + base["mean_legal_non_scoring_rate"]
                cand_legal = cand["mean_legal_score_rate"] + cand["mean_legal_non_scoring_rate"]
                if cand_legal < base_legal - 0.005 or cand["mean_foul_rate"] > base["mean_foul_rate"] + 0.005:
                    relative_ok = False
                    break
            if not relative_ok or (failed - relative_tags):
                reasons.append("strict_fixed_tag_coverage_not_passed")
        for tag in focus_tags:
            group = comparison["fixed_setup_groups"].get(tag, {})
            if group.get("paired_cases", 0) < min_independent_cases:
                reasons.append(f"insufficient_independent_cases:{tag}")
            metrics = group.get("metrics", {})
            legal_ci = metrics.get("legal_any_rate", {}).get("case_paired_bootstrap95")
            foul_ci = metrics.get("foul_rate", {}).get("case_paired_bootstrap95")
            if not legal_ci or legal_ci[0] < 0 or not foul_ci or foul_ci[1] > 0:
                reasons.append(f"noninferiority_unproven:{tag}")
        # Predeclared score noninferiority: legality alone cannot certify attack.
        score_ci = comparison.get("metrics", {}).get("score_rate", {}).get("case_paired_bootstrap95")
        if not score_ci or score_ci[0] < -.02:
            reasons.append("overall_score_noninferiority_unproven")
        for tag in ("direct", "underhit", "jaw-sensitive", "bank", "full"):
            group = comparison.get("fixed_setup_groups", {}).get(tag, {})
            interval = group.get("metrics", {}).get("score_rate", {}).get("case_paired_bootstrap95")
            if not interval or interval[0] < -.05:
                reasons.append(f"score_noninferiority_unproven:{tag}")
        base_time = timing["baseline"]["estimated_uncached_selection_seconds"]
        own_time = timing[variant]["estimated_uncached_selection_seconds"]
        ratio = own_time / base_time if base_time > 0 else None
        if ratio is None or ratio > max_time_ratio:
            reasons.append("decision_time_budget_not_met")
        gates[variant] = {
            "training_ready": not reasons,
            "reasons": reasons,
            "estimated_selection_time_ratio": ratio,
        }
    report = {
        "complete": complete,
        "summary": summary,
        "coverage": coverage,
        "timing": timing,
        "readiness": gates,
        "training_ready": bool(gates) and all(gate["training_ready"] for gate in gates.values()),
        "min_independent_cases_per_focus_tag": min_independent_cases,
        "limitations": [
            "Pilot evidence is not professional strength or real-table calibration.",
            "Five cases per tag cannot certify Phase2 training readiness.",
            "Default Phase2 flags remain disabled; this runner never changes training config.",
        ],
    }
    atomic_json(output / "factorial_report.json", report)
    return report


def _run(args):
    if (
        args.samples < 1
        or args.candidates < 1
        or args.search_iterations < 0
        or args.workers < 1
        or args.limit < 0
    ):
        raise ValueError("Invalid sample/search/worker budget")
    if min(args.risk_top_k, args.risk_samples) < 0:
        raise ValueError("Risk budgets must be nonnegative")
    if (
        args.min_independent_cases < 1
        or not math.isfinite(args.max_time_ratio)
        or args.max_time_ratio <= 0
    ):
        raise ValueError("Invalid readiness evidence/time threshold")
    if any(value is not None and value < 1 for value in (args.screen_samples, args.screen_top_k)):
        raise ValueError("Screen budgets must be positive")
    allocated = int(os.environ.get("SLURM_CPUS_PER_TASK", args.workers))
    if args.workers > allocated:
        raise ValueError("workers exceeds SLURM_CPUS_PER_TASK; every worker uses one CPU thread")
    data = load_dataset(args.dataset)
    tags = tuple(filter(None, args.tags.split(","))) if args.tags else ()
    cases = select_cases(data, tags, args.limit)
    _, _, _, base = load_config(args.config)
    identity = experiment_identity(args, data, cases, base)
    output = Path(args.out).resolve()
    verify_manifest(output, identity)
    for index, case in cases:
        for variant in VARIANTS:
            existing = output / "cases" / f"{index:04d}_{variant}.json"
            if existing.exists():
                verify_saved_case(
                    json.loads(existing.read_text(encoding="utf8")),
                    case,
                    index,
                    variant,
                    make_search(base, args, index, variant),
                    args.samples,
                )
    resources = {
        "workers": args.workers,
        "threads_per_worker": 1,
        "device": args.device,
        "allocated_cpus": allocated,
        "planned_cases": len(cases),
        "samples": args.samples,
        "planned_variants": len(VARIANTS),
        "checkpoint_sha256": identity["checkpoint_sha256"],
    }
    _emit(output, {"status": "run_started", **resources})
    payload = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "device": args.device,
        "out": str(output),
        "search": asdict(base),
        "args": vars(args),
        "data": {key: data[key] for key in ("table", "physics", "uncertainty")},
    }
    # Finished cases are not resubmitted, so resumed runs avoid policy cold starts.
    tasks = [
        (index, case)
        for index, case in cases
        if any(
            not (output / "cases" / f"{index:04d}_{variant}.json").exists() for variant in VARIANTS
        )
    ]
    if tasks:
        with ProcessPoolExecutor(
            max_workers=min(args.workers, len(tasks)),
            mp_context=get_context("spawn"),
            initializer=_init_worker,
            initargs=(payload,),
        ) as pool:
            for future in as_completed([pool.submit(_case_task, task) for task in tasks]):
                _emit(output, {"status": "case_complete", **future.result()})
    report = summarize_results(
        output, min_independent_cases=args.min_independent_cases, max_time_ratio=args.max_time_ratio
    )
    _emit(
        output,
        {
            "status": "run_finished",
            "complete": report["complete"],
            "training_ready": report["training_ready"],
            "report": str(output / "factorial_report.json"),
        },
    )
    if not report["complete"]:
        raise RuntimeError(
            "Factorial run contains missing/error/zero-noise-failure cases; inspect report"
        )
    return report


def run(args):
    from .resume_training import continuation_lock

    output = Path(args.out).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with continuation_lock(output):
        return _run(args)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default="benchmarks/robustness_states_v1.json")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--config")
    p.add_argument("--out", required=True)
    p.add_argument(
        "--tags",
        default="",
        help="Comma-separated initial setup tags; empty runs the whole dataset",
    )
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--candidates", type=int, default=32)
    p.add_argument("--search-iterations", type=int, default=1)
    p.add_argument("--risk-top-k", type=int, default=2)
    p.add_argument("--risk-samples", type=int, default=2)
    p.add_argument(
        "--screen-samples",
        type=int,
        help="Explicit escape-risk execution samples; requires shared SearchConfig support",
    )
    p.add_argument(
        "--screen-top-k",
        type=int,
        help="Explicit escape-risk candidate budget; requires shared SearchConfig support",
    )
    p.add_argument("--seed", type=int, default=430001)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--device", default="cpu")
    p.add_argument("--no-noise", action="store_true")
    p.add_argument("--min-independent-cases", type=int, default=20)
    p.add_argument("--max-time-ratio", type=float, default=2.0)
    return p


def main():
    run(parser().parse_args())


if __name__ == "__main__":
    main()
