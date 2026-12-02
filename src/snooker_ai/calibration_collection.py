"""Collect current planner queries and independent labels, with no model fitting.

Each nominated stroke has both legal-score and legal-contact objectives.
Unnominated pockets do not exclude a valid zero/rare incidental score query.
All selection uses nominal/planning observations before validation labels exist.
"""

from __future__ import annotations
import argparse, hashlib, json, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from multiprocessing import get_context
from pathlib import Path
import numpy as np

from . import difficulty_calibration as dc, difficulty_data as data
from .model import State, load_config
from .phase2_validation_data import build_dataset
from .physics_probe import observe, PROBE_SEED, PROBE_SAMPLES
from .planner import Planner
from .recording import atomic_json
from .selection_identity import candidate_source_identity

POLICY = None
PROTOCOL = "all_actual_query_objectives_with_independent_probe_v1"


def query_binding(manifest):
    keys = (
        "query_protocol",
        "candidate_source_identity",
        "checkpoint_sha256",
        "search_base",
        "nominees_per_case",
        "probe_seed",
        "probe_samples",
        "collector_sha256",
    )
    return {key: manifest[key] for key in keys}


def init(checkpoint):
    global POLICY
    import torch
    from .network import Policy

    torch.set_num_threads(1)
    POLICY = Policy(checkpoint, "cpu")


def choose_nominees(ranked, generated, limit=4):
    choices = []
    seen = set()

    def add(c):
        if c is not None and not c.shot.decision and c.shot not in seen:
            seen.add(c.shot)
            choices.append(c)

    if ranked:
        add(ranked[0])
    ordered = sorted(generated, key=lambda c: c.value, reverse=True)
    add(next((c for c in ordered if c.shot.pocket_id), None))
    add(next((c for c in ordered if not c.shot.pocket_id), None))
    # A fixed control hash samples an additional actually generated query.
    # Nominal and future validation success do not choose this representative.
    for c in sorted(generated, key=lambda c: data._hash(asdict(c.shot))):
        if len(choices) >= limit:
            break
        add(c)
    return choices[:limit]


def case_task(task):
    case = task["case"]
    start = time.perf_counter()
    records = []
    t, p, u, base = load_config(task["config"])
    state = State.from_dict(case["state"])
    search = replace(
        base,
        seed=task["seed"] + int(case["group_id"][:8], 16),
        max_candidates=32,
        population=32,
        elites=8,
        cem_iterations=1,
        robust_top_k=1,
        robust_samples=1,
        response_depth=0,
        tree_simulations=0,
        difficulty_calibration_path=None,
    )
    planner = Planner(t, p, u, search)
    generated = []

    def capture(before, candidate):
        if before == state:
            generated.append(candidate)

    planner.on_candidate = capture
    try:
        slate = planner.policy_candidates(state, 32, risk_top_k=2, risk_samples=2, noise=True)
        ranked = POLICY.rank(state, slate, t, p)
        nominees = choose_nominees(ranked, generated, task["nominees"])
        if not nominees:
            raise RuntimeError("No actual query nominees")
        for candidate in nominees:
            shot = candidate.shot
            identity = data._hash(asdict(shot))[:24]
            probe = observe(state, shot, t, p, u)
            # Exactly the same independent executions label both objectives.
            executions = [
                data._trial(state, shot, t, p, u, task["seed"], case["group_id"], i)
                for i in range(task["samples"])
            ]
            for objective in dc.OBJECTIVES:
                row = dc.nominal_row(
                    case["id"],
                    identity,
                    objective,
                    candidate.tactics["difficulty"],
                    shot,
                    task["domain"],
                    group_id=case["group_id"],
                    route=candidate.tactics["nominal_route"],
                )
                row.update(
                    setup_tags=case["tags"],
                    nominal={
                        "points": candidate.transition.points,
                        "foul_points": candidate.transition.foul_points,
                        "first_contacts": list(candidate.outcome.first_contacts),
                    },
                    physics_probe=probe,
                    candidate_selected=bool(ranked and candidate is ranked[0]),
                    candidate_sampling="ranked_final"
                    if any(candidate is c for c in ranked)
                    else "actual_generated_nominal_query",
                    effective_search=asdict(search),
                    query_protocol=PROTOCOL,
                )
                records.extend(
                    {**row, "trial": i, "execution": execution}
                    for i, execution in enumerate(executions)
                )
        return {
            "case": case,
            "records": records,
            "error": None,
            "seconds": time.perf_counter() - start,
        }
    except Exception as error:
        return {
            "case": case,
            "records": [],
            "error": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(),
            "seconds": time.perf_counter() - start,
        }


def selected_report(rows):
    chosen = [r for r in rows if r["objective"] == "legal_contact" and r["candidate_selected"]]
    groups = {}
    for tag in sorted({tag for r in chosen for tag in r["setup_tags"]}):
        rs = [r for r in chosen if tag in r["setup_tags"]]
        cases = {r["group_id"] for r in rs}
        legal = []
        scores = []
        fouls = []
        errors = []
        case_fouls = []
        for group in cases:
            batch = [r for r in rs if r["group_id"] == group]
            values = [r["execution"] for r in batch]
            legal.append(
                np.mean([not x.get("simulation_error") and not x["foul_points"] for x in values])
            )
            scores.append(
                np.mean(
                    [
                        not x.get("simulation_error") and not x["foul_points"] and x["points"] > 0
                        for x in values
                    ]
                )
            )
            foul = float(
                np.mean([not x.get("simulation_error") and bool(x["foul_points"]) for x in values])
            )
            fouls.append(foul)
            case_fouls.append(foul)
            errors.append(np.mean([x.get("simulation_error", False) for x in values]))
        groups[tag] = {
            "cases": len(cases),
            "legal_rate": float(np.mean(legal)),
            "score_rate": float(np.mean(scores)),
            "foul_rate": float(np.mean(fouls)),
            "simulation_error_rate": float(np.mean(errors)),
            "worst_case_foul_rate": max(case_fouls),
        }
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--count-per-tag", type=int, default=80)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--nominees", type=int, default=4)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.seed == PROBE_SEED:
        raise ValueError("Feature probes and validation executions must use different streams")
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=False)
    t, p, u, base = load_config(args.config)
    domain = dc.make_domain(t, p, u)
    dataset = build_dataset(args.count_per_tag, args.seed, t, p, u, include_opening=False)
    cases = data.unique_cases(dataset, len(dataset["cases"]), t, p)
    atomic_json(
        root / "manifest.json",
        {
            "cases": cases,
            "samples": args.samples,
            "seed": args.seed,
            "candidate_source_identity": candidate_source_identity(),
            "checkpoint_sha256": data._file_hash(args.checkpoint),
            "query_protocol": PROTOCOL,
            "collector_sha256": hashlib.sha256(
                Path(__file__).read_bytes().replace(b"\r\n", b"\n")
            ).hexdigest(),
            "search_base": asdict(base),
            "nominees_per_case": args.nominees,
            "probe_seed": PROBE_SEED,
            "probe_samples": PROBE_SAMPLES,
            "evaluation_tags_are_predictors": False,
        },
    )
    atomic_json(root / "domain.json", domain)
    rows = []
    errors = []
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=get_context("spawn"),
        initializer=init,
        initargs=(args.checkpoint,),
    ) as pool:
        tasks = [
            dict(
                case=c,
                domain=domain,
                config=args.config,
                seed=args.seed,
                samples=args.samples,
                nominees=args.nominees,
            )
            for c in cases
        ]
        for future in as_completed([pool.submit(case_task, task) for task in tasks]):
            result = future.result()
            case = result["case"]
            if result["error"]:
                errors.append({k: v for k, v in result.items() if k != "records"})
            else:
                rows.extend(result["records"])
            path = root / "cases" / f"{case['id']}.jsonl"
            path.parent.mkdir(exist_ok=True)
            path.write_text(
                "".join(json.dumps(r, allow_nan=False) + "\n" for r in result["records"])
            )
            print(
                json.dumps(
                    {"case": case["id"], "error": result["error"], "seconds": result["seconds"]}
                ),
                flush=True,
            )
    (root / "records.jsonl").write_text(
        "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows)
    )
    report = {
        "requested_cases": len(cases),
        "errors": errors,
        "rows": len(rows),
        "selected_by_tag": selected_report(rows),
        "training_started": False,
        "query_protocol": PROTOCOL,
    }
    atomic_json(root / "collection_report.json", report)
    print(json.dumps(report), flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
