"""Collect grouped nominal features and independent physics labels; no learning.

Candidate selection is fixed before execution labels exist. Repeated scores,
candidate variants and mirrored geometry share a case group. Files are atomic
per case; incompatible resumes fail before replacing any result.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from .cueing import ExecutionBlocked, make_executable
from .difficulty_calibration import make_domain, nominal_row
from .geometry import generate_candidates
from .model import PhysicsConfig, State, TableConfig, UncertaintyConfig, load_config
from .physics import PooltoolSimulator, SimulationFailure
from .planner import perturb_physics, perturb_state, sample_execution_shot
from .pockets import perturb_table
from .robustness_data import build_dataset, load_dataset, make_shot
from .route_quality import route_diagnostics
from .rules import adjudicate
from .shot_difficulty import estimate_shot_difficulty

SCHEMA = "difficulty_data_v1"
OBJECTIVES = ("legal_pot", "legal_contact")


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data.encode("utf-8"))
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def geometry_group(case, table, physics):
    """Ignore score/seat counters; group x-mirrors with their source geometry."""
    state = State.from_dict(case["state"])
    context = {key: state.to_dict()[key] for key in (
        "phase", "clearance_on", "cue_in_hand", "free_ball", "hand_area", "ruleset",
    )}
    context.update(table=asdict(table), physics=asdict(physics))
    balls = sorted((ball.id, ball.colour, float(ball.x), float(ball.y)) for ball in state.balls)
    mirrored = sorted((ball.id, ball.colour, round(table.width - ball.x, 12), float(ball.y))
                      for ball in state.balls)
    balls = [(identity, colour, round(x, 12), round(y, 12)) for identity, colour, x, y in balls]
    mirrored = [(identity, colour, round(x, 12), round(y, 12))
                for identity, colour, x, y in mirrored]
    return min(_hash({**context, "balls": balls}), _hash({**context, "balls": mirrored}))


def unique_cases(dataset, count, table, physics, excluded=()):
    """Return count genuinely distinct physical groups, never score-only copies."""
    selected, seen = [], set(excluded)
    for source in dataset["cases"]:
        case = copy.deepcopy(source)
        t = TableConfig(**case.get("table", asdict(table)))
        p = PhysicsConfig(**case.get("physics", asdict(physics)))
        if asdict(t) != asdict(table) or asdict(p) != asdict(physics):
            raise ValueError("Collect separate calibration domains for different table/physics configs")
        group = geometry_group(case, t, p)
        if group in seen:
            continue
        state = State.from_dict(case["state"])
        if state.pending_choices or state.referee_required or state.phase == "finished":
            continue
        state.validate(t, p)
        seen.add(group)
        case.update(group_id=group, source_case_id=case["id"], id=f"geometry-{group[:20]}")
        selected.append(case)
        if len(selected) >= count:
            break
    if len(selected) != count:
        raise ValueError(f"Requested {count} distinct physical cases, found {len(selected)}; "
                         "increase the source pool, not the score-only case count")
    return selected


def candidate_shots(state, table, physics, *, budget=16, seed=0):
    """One preselected anchor and a slower variant per objective; no outcome use."""
    rng = np.random.default_rng(seed)
    generated = generate_candidates(state, table, physics, budget)
    executable = []
    for shot in generated:
        if shot.decision or shot.target_id not in state.legal_ids:
            continue
        supported = make_executable(state, shot, table, physics)
        if supported is not None:
            executable.append(supported)
    result = []
    for objective in OBJECTIVES:
        pool = [shot for shot in executable if shot.pocket_id] if objective == "legal_pot" else [
            shot for shot in executable if not shot.pocket_id
        ]
        if not pool and objective == "legal_contact":
            pool = executable
        if not pool:
            continue
        anchor = pool[int(rng.integers(len(pool)))]
        variants = [anchor, replace(anchor, cue_speed_mps=max(.1, .7 * anchor.cue_speed_mps))]
        seen = set()
        for shot in variants:
            shot = make_executable(state, shot, table, physics)
            if shot is None or shot in seen:
                continue
            seen.add(shot)
            result.append((objective, shot))
    return result


def _trial(state, shot, table, physics, uncertainty, seed, group, trial):
    key = [int(seed), int(group[:8], 16), int(trial), 578431]
    world = np.random.default_rng(np.random.SeedSequence([*key, 0]))
    actuator = np.random.default_rng(np.random.SeedSequence([*key, 1]))
    try:
        t = perturb_table(table, uncertainty, world)
        p = perturb_physics(physics, uncertainty, world)
        s = perturb_state(state, t, p, uncertainty, world)
        executed, constraints = sample_execution_shot(shot, s, t, p, uncertainty, actuator, True)
        outcome = PooltoolSimulator(t, p).simulate(s, executed, execution=True)
        transition = adjudicate(s, executed, outcome, t, p)
        return {"points": transition.points, "foul_points": transition.foul_points,
                "first_contacts": list(outcome.first_contacts), "simulation_error": False,
                "foul_reasons": list(transition.reasons), "executed_shot": asdict(executed),
                "world_hash": _hash([s.to_dict(), asdict(t), asdict(p)]),
                "support_constraints": constraints, "seed_key": key}
    except (ValueError, SimulationFailure, ExecutionBlocked) as error:
        return {"simulation_error": True, "error": f"{type(error).__name__}: {error}",
                "seed_key": key}


def _collect_case(task):
    case, domain = task["case"], task["domain"]
    table, physics, uncertainty = [cls(**domain[key]) for cls, key in (
        (TableConfig, "table"), (PhysicsConfig, "physics"), (UncertaintyConfig, "uncertainty")
    )]
    state = State.from_dict(case["state"])
    rows, nominees = [], []
    for objective, shot in candidate_shots(state, table, physics, budget=task["budget"],
                                           seed=task["seed"] + int(case["group_id"][:8], 16)):
        candidate_id = _hash(asdict(shot))[:24]
        outcome, route, nominal = None, {}, {}
        try:
            outcome = PooltoolSimulator(table, physics).simulate(state, shot, trajectories=True)
            transition = adjudicate(state, shot, outcome, table, physics)
            route = route_diagnostics(outcome, shot.target_id)
            nominal = {"points": transition.points, "foul_points": transition.foul_points,
                       "first_contacts": list(outcome.first_contacts)}
        except (ValueError, SimulationFailure, ExecutionBlocked) as error:
            nominal = {"simulation_error": True, "error": f"{type(error).__name__}: {error}"}
        difficulty = estimate_shot_difficulty(state, shot, table, physics, route=route, outcome=outcome)
        base = nominal_row(case["id"], candidate_id, objective, difficulty, shot, domain,
                           group_id=case["group_id"], route=route)
        base.update(nominal=nominal, setup_tags=case.get("tags", []),
                    source_case_id=case.get("source_case_id"),
                    candidate_sampling="seeded geometry-only anchor plus 0.7 speed; labels unused")
        nominees.append({"candidate_id": candidate_id, "objective": objective, "shot": asdict(shot)})
        for sample in range(task["samples"]):
            row = copy.deepcopy(base)
            row.update(trial=sample, execution=_trial(
                state, shot, table, physics, uncertainty, task["seed"], case["group_id"], sample))
            rows.append(row)
    return {"case_id": case["id"], "group_id": case["group_id"], "rows": rows,
            "candidates": nominees, "setup_tags": case.get("tags", [])}


def _worker_init():
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[name] = "1"
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=1)
    except ImportError:
        pass


def _existing_case(path, case, domain, samples):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    combinations = {}
    for row in rows:
        if (row.get("case_id") != case["id"] or row.get("group_id") != case["group_id"]
                or row.get("domain_hash") != _hash(domain) or "execution" not in row):
            raise ValueError(f"Incompatible completed case: {path}")
        key = (row["candidate_id"], row["objective"])
        trials = combinations.setdefault(key, [])
        trials.append(row.get("trial"))
    if any(sorted(trials) != list(range(samples)) for trials in combinations.values()):
        raise ValueError(f"Incomplete or duplicate trial records: {path}")
    return {"case_id": case["id"], "group_id": case["group_id"], "rows": rows}


def collect(args):
    if min(args.cases, args.samples, args.candidate_budget, args.workers) < 1:
        raise ValueError("Positive case/sample/candidate/worker budgets required")
    table, physics, uncertainty, _ = load_config(args.config)
    if args.dataset:
        dataset = load_dataset(args.dataset)
        if not args.config:
            table, physics, uncertainty = (TableConfig(**dataset["table"]),
                                           PhysicsConfig(**dataset["physics"]),
                                           UncertaintyConfig(**dataset["uncertainty"]))
    else:
        dataset = build_dataset(count=args.cases * 3, seed=args.seed, table=table,
                                physics=physics, uncertainty=uncertainty)
    excluded = set()
    sources = {}
    for source in args.exclude_dataset:
        source = Path(source)
        if not source.is_file():
            raise FileNotFoundError(f"Requested external holdout dataset missing: {source}")
        heldout = load_dataset(source)
        sources[str(source.resolve())] = _file_hash(source)
        for case in heldout["cases"]:
            excluded.add(geometry_group(case, TableConfig(**case.get("table", heldout["table"])),
                                         PhysicsConfig(**case.get("physics", heldout["physics"]))))
    cases = unique_cases(dataset, args.cases, table, physics, excluded)
    if any(case.get("uncertainty", asdict(uncertainty)) != asdict(uncertainty) for case in cases):
        raise ValueError("Separate collection runs are required for differing uncertainty domains")
    domain = make_domain(table, physics, uncertainty, ruleset="standard")
    if any(State.from_dict(case["state"]).ruleset != domain["ruleset"] for case in cases):
        raise ValueError("Separate collection runs are required for different rulesets")
    manifest = {"schema_version": SCHEMA, "purpose": "case_grouped_calibration_collection",
                "domain": domain, "domain_hash": _hash(domain), "seed": args.seed,
                "samples_per_candidate": args.samples, "candidate_budget": args.candidate_budget,
                "max_candidates_per_objective": 2, "requested_unique_cases": args.cases,
                "source_dataset_hash": _hash(dataset), "excluded_external_datasets": sources,
                "collector_sha256": _file_hash(__file__), "cases": cases,
                "selection_rule": "seeded executable geometry-only anchor and 0.7-speed variant; no execution labels"}
    # State/asdict contains tuples; disk JSON contains lists. Normalize before
    # comparison so an identical generated-data resume remains identical.
    manifest = json.loads(json.dumps(manifest, allow_nan=False))
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    existing = output / "manifest.json"
    if existing.exists() and json.loads(existing.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Collection code/domain/sampling changed; choose a new output directory")
    if not existing.exists():
        _atomic(existing, json.dumps(manifest, indent=2))
    domain_path = output / "domain.json"
    if domain_path.exists() and json.loads(domain_path.read_text(encoding="utf-8")) != domain:
        raise ValueError("Stored domain metadata changed; preserve results and use a new directory")
    if not domain_path.exists():
        _atomic(output / "domain.json", json.dumps(domain, indent=2))
    results, pending = [], []
    for case in cases:
        path = output / "cases" / f"{case['id']}.jsonl"
        if path.exists():
            results.append(_existing_case(path, case, domain, args.samples))
        else:
            pending.append({"case": case, "domain": domain, "samples": args.samples,
                            "budget": args.candidate_budget, "seed": args.seed})
    def consume(result):
        path = output / "cases" / f"{result['case_id']}.jsonl"
        _atomic(path, "".join(json.dumps(row, allow_nan=False) + "\n" for row in result["rows"]))
        results.append(result)
        print(json.dumps({"completed_cases": len(results), "planned_unique_cases": len(cases),
                          "case_id": result["case_id"], "trial_records": len(result["rows"])}), flush=True)
    if args.workers == 1:
        _worker_init()
        for task in pending:
            consume(_collect_case(task))
    elif pending:
        from multiprocessing import get_context
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn"),
                                 initializer=_worker_init) as executor:
            futures = [executor.submit(_collect_case, task) for task in pending]
            for future in as_completed(futures):
                consume(future.result())
    results.sort(key=lambda row: row["case_id"])
    all_rows = [row for result in results for row in result["rows"]]
    _atomic(output / "records.jsonl", "".join(json.dumps(row, allow_nan=False) + "\n" for row in all_rows))
    summary = {"planned_unique_cases": len(cases), "completed_cases": len(results),
               "records": len(all_rows), "domain_hash": _hash(domain),
               "objective_unique_groups": {objective: len({r["group_id"] for r in all_rows
                                                             if r["objective"] == objective})
                                             for objective in OBJECTIVES},
               "source_tags": dict(Counter(tag for case in cases for tag in case.get("tags", []))),
               "simulation_errors": sum(r["execution"]["simulation_error"] for r in all_rows),
               "scope": "simulator calibration data only; readiness determined by independent grouped fit/holdout gates"}
    _atomic(output / "summary.json", json.dumps(summary, indent=2))
    return summary


def import_external(args):
    """Re-extract nominal features but preserve the historical label domain.

    Old executions without first_contacts cannot supply legal-contact labels.
    They remain unknown, never inferred from absence of a reported foul.
    """
    source = Path(args.run)
    original = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    dataset = load_dataset(args.dataset)
    if original.get("dataset_sha256") and original["dataset_sha256"] != _file_hash(args.dataset):
        raise ValueError("External run was recorded against a different dataset")
    replay = bool(getattr(args, "replay_external", False))
    replay_samples = int(getattr(args, "samples", 16))
    replay_seed = int(getattr(args, "seed", 734223))
    if replay and replay_samples < 1:
        raise ValueError("Positive external replay sample count required")
    records, skipped, domains = [], [], {}
    for path in sorted((source / "cases").glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        source_case_hash = _file_hash(path)
        if "validation" not in record or "selected" not in record:
            skipped.append({"file": path.name, "reason": "no_validated_selected_action"})
            continue
        case = dataset["cases"][record["case_index"]]
        if case["id"] != record["case_id"]:
            raise ValueError("External results and dataset do not match")
        table, physics, uncertainty = [cls(**case.get(key, dataset[key])) for cls, key in (
            (TableConfig, "table"), (PhysicsConfig, "physics"), (UncertaintyConfig, "uncertainty")
        )]
        state, shot = State.from_dict(record["state"]), make_shot(record["selected"]["shot"])
        if state.to_dict() != State.from_dict(case["state"]).to_dict():
            raise ValueError("External recorded geometry/state does not match the provided dataset")
        # Historical labels have a distinct domain: do not masquerade as a new
        # same-engine holdout. Public calibrated probability must reject shifts.
        historical = {
            "purpose": "external_validation_only", "source_manifest_sha256": _file_hash(source / "manifest.json"),
            "recorded_code_hashes": original.get("source_sha256"),
            "recorded_package_versions": original.get("package_versions"),
            "labels_reused_without_new_execution": True}
        domain = make_domain(table, physics, uncertainty, ruleset=state.ruleset,
                             extra=None if replay else historical)
        domains[_hash(domain)] = domain
        try:
            outcome = PooltoolSimulator(table, physics).simulate(state, shot, trajectories=True)
            route = route_diagnostics(outcome, shot.target_id)
            difficulty = estimate_shot_difficulty(state, shot, table, physics, route=route, outcome=outcome)
        except (ValueError, SimulationFailure, ExecutionBlocked) as error:
            skipped.append({"file": path.name, "reason": f"nominal_reextract_failed:{error}"})
            continue
        group = geometry_group(case, table, physics)
        replayed = [_trial(state, shot, table, physics, uncertainty, replay_seed, group, trial)
                    for trial in range(replay_samples)] if replay else None
        for objective in OBJECTIVES:
            if not replay and objective == "legal_pot" and not shot.pocket_id:
                continue
            external_id = f"external-{source_case_hash[:12]}-{record['case_id']}"
            base = nominal_row(external_id, _hash(asdict(shot))[:24], objective,
                               difficulty, shot, domain, group_id=group, route=route)
            if replay:
                for trial, execution in enumerate(replayed):
                    records.append({**copy.deepcopy(base), "trial": trial,
                        "execution": copy.deepcopy(execution), "purpose": "external_validation_only",
                        "label_source": "current_engine_independent_replay_of_frozen_external_shot",
                        "original_validation": {"file": str(path.resolve()), "sha256": source_case_hash,
                                                "historical_domain": historical}})
                continue
            for trial, execution in enumerate(record["validation"].get("executions", [])):
                error = bool(execution.get("simulation_error"))
                if objective == "legal_contact" and not error and "first_contacts" not in execution:
                    skipped.append({"file": path.name, "trial": trial,
                                    "reason": "contact_label_unknown_missing_first_contacts"})
                    continue
                raw = {"simulation_error": error}
                if not error:
                    if "points" not in execution or "foul_points" not in execution:
                        skipped.append({"file": path.name, "trial": trial, "reason": "missing_raw_points"})
                        continue
                    raw.update(points=execution["points"], foul_points=execution["foul_points"])
                    if "first_contacts" in execution:
                        raw["first_contacts"] = execution["first_contacts"]
                records.append({**copy.deepcopy(base), "trial": trial, "execution": raw,
                                "source_execution": {"file": str(path.resolve()), "sha256": source_case_hash},
                                "purpose": "external_validation_only"})
        if replay:
            print(json.dumps({"external_case": record["case_id"], "new_trial_labels": replay_samples,
                              "reselected_shot": False}), flush=True)
    output = Path(args.out)
    if output.exists():
        raise FileExistsError("Preserve previous external imports; choose a new output directory")
    output.mkdir(parents=True)
    _atomic(output / "records.jsonl", "".join(json.dumps(row, allow_nan=False) + "\n" for row in records))
    _atomic(output / "domains.json", json.dumps(domains, indent=2))
    if len(domains) == 1:
        _atomic(output / "domain.json", json.dumps(next(iter(domains.values())), indent=2))
    _atomic(output / "manifest.json", json.dumps({"schema_version": SCHEMA,
        "purpose": "external_validation_only", "run": str(source.resolve()),
        "dataset_sha256": _file_hash(args.dataset), "source_manifest_sha256": _file_hash(source / "manifest.json"),
        "collector_sha256": _file_hash(__file__), "records": len(records), "skipped": skipped,
        "replay_external": replay, "replay_samples": replay_samples if replay else None,
        "replay_seed": replay_seed if replay else None,
        "note": ("Current-engine independent labels on frozen external shots; geometry groups must be excluded from train/calibration"
                 if replay else "Historical labels retained with a distinct execution domain; no fabricated first contacts or same-domain calibration claim")}, indent=2))
    return {"records": len(records), "domains": len(domains),
            "skipped_reasons": dict(Counter(row["reason"] for row in skipped))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    collect_parser = sub.add_parser("collect")
    collect_parser.add_argument("--cases", type=int, default=160)
    collect_parser.add_argument("--samples", type=int, default=16)
    collect_parser.add_argument("--candidate-budget", type=int, default=16)
    collect_parser.add_argument("--workers", type=int, default=8)
    collect_parser.add_argument("--seed", type=int, default=734221)
    collect_parser.add_argument("--config")
    collect_parser.add_argument("--dataset")
    collect_parser.add_argument("--exclude-dataset", nargs="*", default=[])
    collect_parser.add_argument("--out", required=True)
    external = sub.add_parser("import-external")
    external.add_argument("--run", required=True)
    external.add_argument("--dataset", required=True)
    external.add_argument("--out", required=True)
    external.add_argument("--replay-external", action="store_true",
                          help="Replay frozen old selected shots under current physics and an independent seed; do not reuse old labels")
    external.add_argument("--samples", type=int, default=16)
    external.add_argument("--seed", type=int, default=734223)
    args = parser.parse_args()
    print(json.dumps(collect(args) if args.command == "collect" else import_external(args), indent=2))


if __name__ == "__main__":
    main()
