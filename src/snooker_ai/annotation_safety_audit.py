"""Build diverse annotation rows and diagnose defense on paired candidate pools."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from datetime import datetime, timezone
from itertools import islice, zip_longest
import json
from multiprocessing import get_context
from pathlib import Path
from time import monotonic
from uuid import UUID, uuid5

import numpy as np

from .cueing import make_executable
from .model import State, TableConfig, UncertaintyConfig, load_config, physics_from_dict
from .phase2_validation_data import geometry_hash
from .physics import SimulationFailure
from .planner import Planner, sample_execution_shot
from .planning_budget import PlanningBudget, PlanningStopped, budget_scope
from .progressive_planner import seed_shots
from .recording import atomic_json
from .robustness_data import digest
from .rules import adjudicate
from .safety import directed_safety_seeds
from .shot_quality import PLANNING_VERSION
from .tactical_routes import bank_seeds, combination_seeds, escape_seeds

NAMESPACE = UUID("71532d70-366f-4c08-9682-a79e8820752e")
TRIALS = 3
ROOT_BUDGET = 28
RESERVE = 8
REPLY_BUDGET = 10


def physical_key(shot):
    values = (shot.phi_deg % 360, shot.cue_speed_mps, shot.side, shot.top, shot.elevation_deg)
    return (tuple(round(value, 7) for value in values),
            tuple(round(value, 7) for value in shot.cue_position) if shot.cue_position else None)


def interleave(*streams):
    return (shot for row in zip_longest(*streams) for shot in row if shot is not None)


def collect(state, streams, table, physics, maximum, seen):
    if maximum <= 0:
        return
    for raw in islice(streams, maximum * 12):
        shot = make_executable(state, raw, table, physics)
        if shot is None or physical_key(shot) in seen:
            continue
        seen.add(physical_key(shot))
        maximum -= 1
        yield shot
        if not maximum:
            break


def domain(data):
    return (TableConfig(**data["table"]), physics_from_dict(data["physics"]),
            UncertaintyConfig(**data["uncertainty"]))


def init_worker(data, config, ppo, dqn, proposal):
    import torch

    from .network import Policy

    global DOMAIN, SEARCH, POLICIES, PROPOSER
    torch.set_num_threads(1)
    DOMAIN = domain(data)
    SEARCH = load_config(config)[3]
    POLICIES = {"PPO130": Policy(ppo), "DQN90": Policy(dqn)}
    PROPOSER = None
    if proposal:
        from .shot_proposals import load_shot_proposer

        PROPOSER = load_shot_proposer(proposal)


def planner(seed, budget):
    return Planner(*DOMAIN, replace(SEARCH, seed=seed, tree_simulations=0), budget=budget)


def make_roots(state, seed, arm, cache):
    table, physics, _ = DOMAIN
    budget = PlanningBudget(monotonic() + 100, max_physics_calls=ROOT_BUDGET)
    engine = planner(seed, budget)
    candidates, seen, generated = [], set(), []
    stopped = None
    try:
        with budget_scope(budget):
            base = seed_shots(state, table, physics, False, budget)
            common = list(collect(state, base, table, physics, ROOT_BUDGET - RESERVE, seen))
            generated.extend((shot, "common") for shot in common)
            if arm != "baseline":
                if arm == "learned":
                    priority = PROPOSER.propose(state, table, physics, RESERVE * 2)
                else:
                    priority = interleave(directed_safety_seeds(state, table, physics),
                                          escape_seeds(state, table, physics, limit=RESERVE))
                additions = list(collect(state, priority, table, physics, RESERVE, seen))
                generated.extend((shot, arm) for shot in additions)
            generated.extend((shot, "baseline") for shot in
                             collect(state, base, table, physics, ROOT_BUDGET-len(generated), seen))
            for shot, origin in generated:
                key = physical_key(shot)
                if key not in cache:
                    cache[key] = engine.evaluate(state, shot)
                candidate = cache[key]
                if candidate is not None:
                    candidates.append((candidate, origin))
    except PlanningStopped as exc:
        stopped = str(exc)
    unique = {}
    for candidate, source in candidates:
        unique.setdefault(physical_key(candidate.shot), (candidate, source))
    usage = budget.snapshot()
    return list(unique.values()), {"allocated": len(generated),
                                  "new_simulation_calls": usage["total_calls"]-usage["blocked_calls"],
                                  "stop": stopped}


def legal_handover(before, transition):
    after = transition.state
    return (not transition.foul_points and not transition.points and after.player != before.player
            and after.phase != "finished" and not after.pending_choices and not after.referee_required)


def execute(engine, state, shot, seed):
    table, physics, uncertainty = DOMAIN
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    actual, _ = sample_execution_shot(shot, state, table, physics, uncertainty, rng)
    outcome = engine.simulator.simulate(state, actual, execution=True)
    return adjudicate(state, actual, outcome, table, physics, intended_shot=shot)


def reply_trial(after, seed, index):
    table, physics, _ = DOMAIN
    budget = PlanningBudget(monotonic() + 28, max_physics_calls=REPLY_BUDGET + 1)
    engine = planner(seed+index+3001, budget)
    pool, valid = [], []
    try:
        with budget_scope(budget):
            direct = (shot for shot in islice(seed_shots(after, table, physics, True, budget), 40)
                      if shot.intent == "attack")
            streams = [islice(direct, 5), combination_seeds(after, table, physics, limit=3),
                       bank_seeds(after, table, physics, limit=3)]
            shots = list(collect(after, interleave(*streams), table, physics, REPLY_BUDGET, set()))
            if len(shots) < REPLY_BUDGET:
                seen = {physical_key(shot) for shot in shots}
                shots.extend(collect(after, seed_shots(after, table, physics, True, budget),
                                     table, physics, REPLY_BUDGET-len(shots), seen))
            for shot in shots:
                test = engine.evaluate(after, shot)
                if test is not None:
                    pool.append(test)
                    if not test.transition.foul_points:
                        valid.append(test)
            scoring = [c for c in valid if c.transition.points]
            if not valid:
                return {"reply_status": "unknown", "reply_tested": len(pool)}
            candidate = POLICIES["DQN90"].rank(after, scoring or valid, table, physics)[0]
            reply = execute(engine, after, candidate.shot, [seed, 967, index])
    except (SimulationFailure, PlanningStopped, ValueError, IndexError) as exc:
        return {"reply_status": "unknown", "reply_tested": len(pool), "error": str(exc)}
    return {"reply_status": "scored" if reply.points and not reply.foul_points else "no_score",
            "reply_tested": len(pool), "reply_scoring_plans": len(scoring),
            "reply_intents": dict(Counter(c.shot.intent for c in pool)),
            "reply_shot": asdict(candidate.shot), "reply_foul": reply.foul_points}


def check_defense(state, candidate, seed):
    trials = []
    engine = planner(seed, None)
    for index in range(TRIALS):
        try:
            result = execute(engine, state, candidate.shot, [seed, 3557, index])
            row = {"foul": result.foul_points, "points": result.points,
                   "handover": legal_handover(state, result)}
            if row["handover"]:
                row.update(reply_trial(result.state, seed, index))
        except (SimulationFailure, ValueError) as exc:
            row = {"execution_error": str(exc)}
        trials.append(row)
    if any(row.get("reply_status") == "scored" for row in trials):
        grade = "leak"
    elif any(row.get("foul") for row in trials):
        grade = "foul"
    elif all(row.get("handover") and row.get("reply_status") == "no_score"
             and row.get("reply_scoring_plans") == 0 for row in trials):
        grade = "no_leak_observed"
    else:
        grade = "unknown"
    return {"grade": grade, "trials": trials}


def defense_prior(candidate):
    defense = candidate.tactics.get("defense", {})
    return (not defense.get("opponent_attack_available", True),
            defense.get("defensive_separation_value", 0), candidate.value)


def assess_pool(state, tagged, seed, checks):
    table, physics, _ = DOMAIN
    legal = [c for c, _ in tagged if not c.transition.foul_points]
    defensives = [c for c in legal if legal_handover(state, c.transition)]
    overall = {name: policy.rank(state, legal, table, physics)[0] if legal else None
               for name, policy in POLICIES.items()}
    heads = {name: policy.rank(state, defensives, table, physics)[0] if defensives else None
             for name, policy in POLICIES.items()}
    reviewed = []
    for candidate in (*heads.values(), *sorted(defensives, key=defense_prior, reverse=True)):
        if candidate is None:
            continue
        key = physical_key(candidate.shot)
        if any(physical_key(c.shot) == key for c in reviewed):
            continue
        if key not in checks:
            checks[key] = check_defense(state, candidate, seed)
        reviewed.append(candidate)
        if len(reviewed) == 4:
            break
    has_safe = any(checks[physical_key(c.shot)]["grade"] == "no_leak_observed" for c in reviewed)
    models = {}
    for name, candidate in heads.items():
        entry = checks[physical_key(candidate.shot)] if candidate else None
        grade = entry["grade"] if entry else "no_legal_defense"
        if grade == "no_leak_observed":
            attribution = "selected_verified"
        elif has_safe:
            attribution = "ranking_miss" if grade in ("leak", "foul") else "selection_unknown"
        else:
            attribution = "coverage_not_found" if candidate else "no_legal_defense"
        chosen = overall[name]
        models[name] = {"top": asdict(chosen.shot) if chosen else None,
                        "top_points": chosen.transition.points if chosen else None,
                        "top_is_defense": bool(chosen and legal_handover(state, chosen.transition)),
                        "defense": asdict(candidate.shot) if candidate else None,
                        "result": entry, "attribution": attribution}
    return {"nominal_legal": len(legal), "nominal_legal_defenses": len(defensives),
            "verified_safe_available": has_safe, "models": models,
            "reviewed": [{"shot": asdict(c.shot), **checks[physical_key(c.shot)]} for c in reviewed]}


def select_examples(state, tagged, checks):
    unique = {}
    for candidate, _ in tagged:
        if not candidate.transition.foul_points:
            unique.setdefault(physical_key(candidate.shot), candidate)
    candidates = list(unique.values())
    graded = [(c, checks[physical_key(c.shot)]["grade"]) for c in candidates if physical_key(c.shot) in checks]
    choices = []
    for pool in ([c for c, grade in graded if grade == "no_leak_observed"],
                 [c for c, grade in graded if grade == "leak"],
                 [c for c in candidates if c.transition.points],
                 [c for c in candidates if legal_handover(state, c.transition)], candidates):
        ordered = sorted(pool, key=lambda c: c.value, reverse=True)
        for candidate in ordered:
            end = candidate.outcome.final_positions.get("cue")
            if any(candidate.shot == other.shot or
                   (candidate.shot.intent == other.shot.intent and candidate.shot.target_id == other.shot.target_id
                    and end is not None and other.outcome.final_positions.get("cue") is not None
                    and np.linalg.norm(np.asarray(end)-other.outcome.final_positions["cue"]) < .14)
                   for other in choices):
                continue
            choices.append(candidate)
            if len(choices) == 4:
                return choices
            if pool is not candidates:
                break
    return choices


def annotation_row(case, candidate, index, count, created, package):
    from .generate_annotation_frame import compact_events

    table, physics, uncertainty = DOMAIN
    outcome, transition = asdict(candidate.outcome), candidate.transition
    outcome.update(trajectories={}, trajectories_3d={}, events=compact_events(outcome["events"]))
    frame = uuid5(NAMESPACE, str(case["source_seed"]))
    shot = asdict(candidate.shot)
    return {"schema_version": 1, "source": "manual_simulated_stroke",
            "id": uuid5(frame, f"{package}/{index}").hex,
            "created_at": created, "rating": None, "note": "", "note_tags": [], "manual_results": {},
            "desired_cue_m": None, "desired_cue_region": None, "cue_in_desired_region": None,
            "state": case["state"], "next_state": transition.state.to_dict(), "shot": shot,
            "executed_shot": shot, "requested_shot": None, "outcome": outcome, "seed": case["seed"],
            "table": asdict(table), "physics": asdict(physics), "uncertainty": asdict(uncertainty),
            "noise_enabled": False, "points": transition.points, "foul_points": transition.foul_points,
            "foul_reasons": transition.reasons, "cue_destination_m": outcome["final_positions"].get("cue"),
            "cue_cushion_contacts": [e for e in outcome["events"] if "cushion" in e["type"] and e["ids"][0] == "cue"],
            "candidate": {"frame_id": frame.hex, "position": 1, "index": index, "count": count,
                          "advanced": False, "frame_seed": case["source_seed"], "case_id": case["id"],
                          "source_group": str(case["source_seed"]), "stratum": case["tag"],
                          "split": case["split"], "planner": PLANNING_VERSION}}


def run_case(case, created, package):
    state = State.from_dict(case["state"])
    state.validate(*DOMAIN[:2])
    cache, checks, good = {}, {}, {}
    for arm in ("baseline", "learned" if PROPOSER else "expanded"):
        tested, timing = make_roots(state, case["seed"], arm, cache)
        score = assess_pool(state, tested, case["seed"], checks)
        good[arm] = {**score, "budget": timing,
                     "candidates": [{"shot": asdict(c.shot), "origin": source, "points": c.transition.points,
                                     "foul": c.transition.foul_points} for c, source in tested]}
        if arm == "baseline":
            base = tested
        else:
            new = [(c, source) for c, source in tested if physical_key(c.shot) not in
                   {physical_key(a.shot) for a, _ in base}]
            good[arm]["new_candidates"] = sum(source == arm for c, source in new)
            good[arm]["new_legal_candidates"] = sum(source == arm and not c.transition.foul_points for c, source in new)
            good[arm]["new_legal_scoring_candidates"] = sum(
                source == arm and not c.transition.foul_points and c.transition.points > 0 for c, source in new)
    options = select_examples(state, [*base, *tested], checks)
    rows = [annotation_row(case, candidate, i+1, len(options), created, package)
            for i, candidate in enumerate(options)] if len(options) >= 2 and not PROPOSER else []
    return {**{key: case[key] for key in ("id", "split", "tag", "source_seed", "geometry")},
            "arms": good, "rows": rows}


def check_cases(cases):
    if not cases:
        raise ValueError("No cases supplied")
    for key in ("id", "source_seed", "geometry"):
        if len({case[key] for case in cases}) != len(cases):
            raise ValueError(f"Duplicate {key} in audit cases")
    for case in cases:
        if geometry_hash(State.from_dict(case["state"])) != case["geometry"]:
            raise ValueError(f"Geometry fingerprint mismatch for {case['id']}")


def write_annotation_packs(results, folder):
    for split in sorted({case["split"] for case in results}):
        filename = folder / f"{split}.jsonl"
        temporary = filename.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            for position, case in enumerate((r for r in results if r["split"] == split and r["rows"]), 1):
                for row in case["rows"]:
                    record = {**row, "candidate": {**row["candidate"], "position": position}}
                    stream.write(json.dumps(record,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n")
        temporary.replace(filename)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cases", "config", "ppo", "dqn", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--proposal", type=Path, help="Optional learned arm against exactly the same root budget")
    p.add_argument("--holdout-only", action="store_true")
    args = p.parse_args(argv)
    if args.workers < 1 or args.proposal and not args.holdout_only:
        p.error("Proposal evaluation requires --holdout-only. Workers must be positive.")
    data = json.loads(args.cases.read_text(encoding="utf-8-sig"))
    check_cases(data["cases"])
    cases = [c for c in data["cases"] if not args.holdout_only or c["split"] == "holdout"]
    check_cases(cases)
    args.out.mkdir(parents=True, exist_ok=True)
    settings = {k: digest(v) for k,v in vars(args).items() if k in ("cases","config","ppo","dqn","proposal") and v}
    settings["script"] = digest(__file__)
    settings.update(root_budget=ROOT_BUDGET, reply_budget=REPLY_BUDGET, trials=TRIALS, holdout_only=args.holdout_only)
    manifest = args.out / "protocol.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != settings:
        raise ValueError("Audit settings differ. Use a new --out directory.")
    atomic_json(manifest, settings)
    created = datetime.now(timezone.utc).isoformat()
    package = json.dumps(settings, sort_keys=True, separators=(",", ":"))
    with ProcessPoolExecutor(min(args.workers, len(cases)), mp_context=get_context("spawn"),
                             initializer=init_worker, initargs=(data,args.config,args.ppo,args.dqn,args.proposal)) as pool:
        jobs = {}
        for index, case in enumerate(cases):
            path = args.out/"cases"/f"{index+1:03d}.json"
            if not path.is_file():
                jobs[pool.submit(run_case,case,created,package)] = path
        for task in as_completed(jobs):
            result = task.result()
            atomic_json(jobs[task],result)
            print(json.dumps({key:result[key] for key in ("id","split","tag")} |
                             {"annotation_rows":len(result["rows"])}),flush=True)
    results = [json.loads(path.read_text(encoding="utf-8")) for path in sorted((args.out/"cases").glob("*.json"))]
    if len(results) != len(cases) or {row["id"] for row in results} != {case["id"] for case in cases}:
        raise RuntimeError("Case results do not match the submitted manifest")
    if not args.proposal:
        write_annotation_packs(results, args.out)
    atomic_json(args.out/"audit.json",{"protocol":settings,"cases":results})


if __name__ == "__main__":
    main()
