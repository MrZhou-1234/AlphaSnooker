"""Reproducible per-skill physical evaluation; never performs neural training."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from .model import load_config, write_json
from .planner import Planner
from .skill_scenarios import SKILLS, skill_state
from .skill_metrics import skill_result
from .tactical_planning import assess_branches


def run(args):
    if args.cases < 1 or args.samples < 1:
        raise ValueError("Positive cases and samples required")
    table, physics, uncertainty, search = load_config(args.config)
    search = replace(
        search,
        tree_simulations=0,
        max_candidates=args.candidates,
        population=args.candidates,
        elites=min(8, args.candidates),
        cem_iterations=args.search_iterations,
    )
    policy = None
    if args.policy:
        from .network import Policy

        policy = Policy(args.policy, args.device)
        policy.max_candidates = args.candidates
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    # Each input and each execution seed are saved; mirror pairs share noise seeds.
    for skill in args.skills:
        for case in range(args.cases):
            seed = args.seed + case // 2 * 104729 + SKILLS.index(skill) * 1009
            state = skill_state(
                skill,
                table,
                physics,
                mirror=bool(case % 2),
                jitter=args.jitter,
                rng=np.random.default_rng(seed),
            )
            started = time.monotonic()
            planner = Planner(table, physics, uncertainty, replace(search, seed=seed), policy)
            row = {
                "skill": skill,
                "case": case,
                "seed": seed,
                "mirror": bool(case % 2),
                "state": state.to_dict(),
            }
            try:
                candidates = planner.policy_candidates(
                    state, args.candidates, risk_top_k=2, risk_samples=2
                )
                selected = (
                    policy.rank(state, candidates, table, physics)[0]
                    if policy
                    else max(candidates, key=lambda c: c.value)
                )
                nominal = [
                    skill_result(
                        skill, state, c.shot, c.outcome, c.transition, table, physics, uncertainty
                    )
                    for c in candidates
                ]
                row.update(
                    selected=selected.shot.__dict__,
                    tactics=selected.tactics,
                    candidate_techniques=sorted(
                        {c.shot.technique or c.shot.intent for c in candidates}
                    ),
                    qualifying_nominal_candidates=sum(r["success"] is True for r in nominal),
                    selected_skill_result=skill_result(
                        skill,
                        state,
                        selected.shot,
                        selected.outcome,
                        selected.transition,
                        table,
                        physics,
                        uncertainty,
                    ),
                    execution=assess_branches(
                        planner, state, selected, args.samples, seed + 7919, skill=skill
                    ),
                    diagnostics=planner.last_candidate_diagnostics,
                    error=None,
                )
            except (ValueError, RuntimeError) as error:
                row["error"] = f"{type(error).__name__}: {error}"
            row["seconds"] = time.monotonic() - started
            rows.append(row)
            with (out / "cases.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            print(
                json.dumps({k: row[k] for k in ("skill", "case", "seconds", "error")}), flush=True
            )
    summary = {
        "config": vars(args),
        "cases": len(rows),
        "errors": sum(r["error"] is not None for r in rows),
        "skills": {},
    }
    for skill in args.skills:
        group = [r for r in rows if r["skill"] == skill]
        valid = [r["execution"] for r in group if not r["error"]]
        summary["skills"][skill] = {
            "cases": len(group),
            "errors": len(group) - len(valid),
            **{
                key: float(np.mean([r[key] for r in valid])) if valid else None
                for key in (
                    "score_rate",
                    "foul_or_failure_rate",
                    "position_zone_hit_rate",
                    "contact_goal_rate",
                )
            },
            "skill_success_rate": float(np.mean([r["skill_success_rate"] for r in valid]))
            if valid and skill != "two_way"
            else None,
            "two_way_cases_supported": sum(r.get("skill_joint_supported") is True for r in valid)
            if skill == "two_way"
            else None,
            "mean_seconds": float(np.mean([r["seconds"] for r in group])),
        }
    write_json(out / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--config")
    parser.add_argument("--policy")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--skills", nargs="+", choices=SKILLS, default=list(SKILLS))
    parser.add_argument("--cases", type=int, default=4)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--seed", type=int, default=630517)
    parser.add_argument("--jitter", type=float, default=0.001)
    parser.add_argument("--candidates", type=int, default=32)
    parser.add_argument("--search-iterations", type=int, default=1)
    args = parser.parse_args()
    if (Path(args.out) / "cases.jsonl").exists():
        raise SystemExit("Choose an unused --out; existing evaluation is preserved")
    run(args)


if __name__ == "__main__":
    main()
