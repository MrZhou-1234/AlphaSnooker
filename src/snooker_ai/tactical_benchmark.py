"""Generate varied cuts/all-pocket bank opportunities; evaluate frozen models.

Never trains. Setup groups are separate from event-observed selected routes.
Probe selection is an explicitly separate physical-control test, not AI strength.
"""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .model import Ball, State, TableConfig, UncertaintyConfig, load_config, physics_from_dict
from .phase2_validation_data import build_dataset, geometry_hash
from .recording import atomic_json
from .robustness_data import digest, load_dataset, make_shot
from .tactical_acceptance import aggregate


def build(count, seed, table, physics, uncertainty):
    if count < 1:
        raise ValueError("count must be positive")
    data = build_dataset(count, seed, table, physics, uncertainty, include_opening=False)
    seen = {geometry_hash(State.from_dict(c["state"])) for c in data["cases"]}
    rng = np.random.default_rng(seed + 8731)
    # Cut angle varies independently of approach-to-pocket angle and both distances.
    for band in ("easy", "long", "large-cut", "back-obstructed"):
        for index in range(count):
            for attempt in range(1000):
                pockets = ("lb", "rb", "lt", "rt") if band == "long" else tuple(table.pockets)
                pocket_id = pockets[index % len(pockets)]
                pocket = np.array(table.pockets[pocket_id])
                inward = np.array((table.width / 2, table.length / 2)) - pocket
                inward /= np.linalg.norm(inward)
                target = pocket + rng.uniform(0.3, 0.75 if band == "easy" else 1.25) * inward
                outgoing = -inward
                cut = math.radians(rng.uniform(5, 25) if band == "easy" else rng.uniform(45, 65))
                if band == "long":
                    cut = math.radians(rng.uniform(10, 40))
                cut *= -1 if rng.random() < 0.5 else 1
                incoming = np.array(
                    (
                        outgoing[0] * math.cos(cut) - outgoing[1] * math.sin(cut),
                        outgoing[0] * math.sin(cut) + outgoing[1] * math.cos(cut),
                    )
                )
                ghost = target - 2 * physics.radius * outgoing
                distance = rng.uniform(0.25, 0.65) if band == "easy" else rng.uniform(0.7, 1.4)
                cue = ghost - distance * incoming
                if band == "long":
                    cue = ghost - rng.uniform(1.8, 2.5) * incoming
                balls = [Ball("cue", "white", *cue), Ball("red1", "red", *target)]
                if band == "back-obstructed":
                    behind = cue - incoming * rng.uniform(0.07, 0.12)
                    balls.append(Ball("blue", "blue", *behind))
                state = State(tuple(balls), scores=(40, 40))
                try:
                    state.validate(table, physics)
                except ValueError:
                    continue
                key = geometry_hash(state)
                if key in seen:
                    continue
                seen.add(key)
                data["cases"].append(
                    dict(
                        id=f"cut-{band}-{index:04d}",
                        tags=["direct", band],
                        state=state.to_dict(),
                        probes=[],
                        case_annotations=dict(
                            intended_pocket=pocket_id,
                            constructed_cut_deg=abs(math.degrees(cut)),
                            geometry_sha256_without_scores_or_ids=key,
                        ),
                    )
                )
                break
            else:
                raise ValueError("Unable to construct cut geometry: " + band)
    # Existing bank states nominate the right side pocket; build additional
    # constructive opportunities for EACH pocket. They are not asserted pots.
    from .cueing import make_executable
    from .geometry import angle, unit
    from .model import Shot
    from .tactical_routes import rail_route, route_speed

    for pocket_id, pocket in table.pockets.items():
        for index in range(count):
            for attempt in range(1000):
                target = np.array(
                    (rng.uniform(0.3, table.width - 0.3), rng.uniform(0.3, table.length - 0.3))
                )
                points = rail_route(
                    target, np.asarray(pocket), (int(rng.integers(4)),), table, physics.radius
                )
                if points is None:
                    continue
                direction = unit(points[1] - points[0])
                ghost = target - 2 * physics.radius * direction
                cue = ghost - rng.uniform(0.25, 0.6) * direction
                state = State(
                    (Ball("cue", "white", *cue), Ball("red1", "red", *target)), scores=(40, 40)
                )
                try:
                    state.validate(table, physics)
                except ValueError:
                    continue
                key = geometry_hash(state)
                if key in seen:
                    continue
                length = sum(
                    np.linalg.norm(b - a) for a, b in zip(points, points[1:])
                ) + np.linalg.norm(ghost - cue)
                shot = make_executable(
                    state,
                    Shot(
                        angle(direction),
                        min(physics.max_cue_speed, route_speed(length, 1, physics)),
                        target_id="red1",
                        pocket_id=pocket_id,
                        intent="bank",
                    ),
                    table,
                    physics,
                )
                if shot is None:
                    continue
                seen.add(key)
                data["cases"].append(
                    dict(
                        id=f"bank-{pocket_id}-{index:04d}",
                        tags=["bank", pocket_id],
                        state=state.to_dict(),
                        probes=[dict(label="geometric-bank", shot=asdict(shot))],
                        case_annotations=dict(
                            intended_pocket=pocket_id, geometry_sha256_without_scores_or_ids=key
                        ),
                    )
                )
                break
            else:
                raise ValueError("Unable to construct bank opportunity: " + pocket_id)
    data["geometry_unique_cases"] = len(seen)
    data["generator"] = "tactical-cuts-six-pocket-v1"
    return data


def task(payload):
    import torch

    torch.set_num_threads(1)
    from .network import Policy
    from .planner import Planner
    from .robustness import action_identity, validate_action

    case, args, data, index = payload
    table, physics, uncertainty, search = load_config(args["config"])
    table = TableConfig(**case.get("table", data["table"]))
    physics = physics_from_dict(case.get("physics", data["physics"]))
    uncertainty = UncertaintyConfig(**case.get("uncertainty", data["uncertainty"]))
    state = State.from_dict(case["state"])
    path = Path(args["out"]) / "cases" / (case["id"] + ".json")
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    search = replace(
        search,
        seed=args["seed"] + index * 1009,
        max_candidates=args["candidates"],
        population=args["candidates"],
        cem_iterations=args["search_iterations"],
        tree_simulations=0,
    )
    if args["selection"] == "probe":
        if not case.get("probes"):
            return dict(case_id=case["id"], skipped="no_nominated_probe")
        shot = make_shot(case["probes"][0]["shot"])
    else:
        planner = Planner(table, physics, uncertainty, search)
        candidates = planner.policy_candidates(
            state, args["candidates"], risk_top_k=2, risk_samples=2, noise=True
        )
        if args["checkpoint"] == "heuristic":
            chosen = candidates[0]
        else:
            chosen = Policy(args["checkpoint"], args["device"]).rank(
                state, candidates, table, physics
            )[0]
        shot = chosen.shot
    validation = validate_action(
        state,
        shot,
        table,
        physics,
        uncertainty,
        samples=args["samples"],
        seed=args["seed"],
        case_index=index,
        noise=True,
    )
    result = dict(
        case_id=case["id"],
        setup_tags=case["tags"],
        selected_action_sha256=action_identity(shot),
        shot=asdict(shot),
        validation=validation,
    )
    atomic_json(path, result)
    print(
        json.dumps(
            dict(
                case=case["id"],
                score_rate=validation["legal_score_rate"],
                groups=validation["stratum"]["groups"],
            )
        ),
        flush=True,
    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--generate", action="store_true")
    p.add_argument("--dataset", required=True)
    p.add_argument("--config")
    p.add_argument("--checkpoint", default="heuristic")
    p.add_argument("--selection", choices=("policy", "probe"), default="policy")
    p.add_argument("--out")
    p.add_argument("--count-per-group", type=int, default=40)
    p.add_argument("--seed", type=int, default=20261102)
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--device", default="cpu")
    p.add_argument("--candidates", type=int, default=32)
    p.add_argument("--search-iterations", type=int, default=1)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()
    if min(args.samples, args.workers, args.candidates) < 1 or args.limit < 0:
        p.error("Invalid budget")
    if args.generate:
        path = Path(args.dataset)
        if path.exists():
            raise FileExistsError("Never overwrite a fixed dataset")
        table, physics, uncertainty, _ = load_config(args.config)
        atomic_json(path, build(args.count_per_group, args.seed, table, physics, uncertainty))
        return
    if not args.out:
        p.error("--out is required for evaluation")
    from .robustness import source_identity

    data = load_dataset(args.dataset)
    cases = data["cases"][: args.limit or None]
    identity = dict(
        args=vars(args),
        dataset_sha256=digest(args.dataset),
        checkpoint_sha256=digest(args.checkpoint)
        if args.checkpoint != "heuristic"
        else "heuristic",
        config_sha256=digest(args.config) if args.config else None,
        source=source_identity(),
    )
    # Runtime host/package metadata may differ; source/version must not.
    manifest = Path(args.out) / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != identity:
        raise ValueError("Inputs/code changed; use a new --out")
    atomic_json(manifest, identity)
    payload = [(case, vars(args), data, index) for index, case in enumerate(cases)]
    if args.workers == 1:
        results = list(map(task, payload))
    else:
        with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
            results = list(pool.map(task, payload))
    evaluated = [r for r in results if "validation" in r]
    report = aggregate(evaluated)
    report.update(
        selection_scope=args.selection,
        checkpoint_sha256=identity["checkpoint_sha256"],
        skipped_cases=len(results) - len(evaluated),
        training_started=False,
    )
    if args.selection != "policy":
        report["training_ready"] = False
    atomic_json(Path(args.out) / "report.json", report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
