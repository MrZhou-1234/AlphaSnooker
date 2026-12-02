"""Fixed paired layouts with different scores for inspecting strategic decisions."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace

from .model import SearchConfig, load_config, write_json
from .planner import Planner
from .scenarios import example_states
from .strategy import remaining_points, score_context


def cases(table, physics):
    for name, state in example_states(table, physics).items():
        if name not in ("attack", "safety", "clearance"):
            continue
        available = remaining_points(state)
        for label, margin in (
            ("balanced", 0),
            ("one_ahead", 1),
            ("protect", available + 4),
            ("need_penalties", -available - 4),
        ):
            yield (
                name + "/" + label,
                replace(state, scores=(max(0, margin), max(0, -margin)), player=0),
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint")
    p.add_argument("--config")
    p.add_argument("--out", default="runs/score_benchmark.json")
    p.add_argument("--candidates", type=int, default=32)
    args = p.parse_args()
    t, ph, u, _ = load_config(args.config)
    policy = None
    if args.checkpoint:
        from .network import Policy

        policy = Policy(args.checkpoint)
    search = SearchConfig(
        max_candidates=args.candidates,
        population=args.candidates,
        elites=min(8, args.candidates),
        cem_iterations=1,
        robust_top_k=3,
        robust_samples=4,
        response_depth=1,
        response_candidates=4,
    )
    results = []
    for name, state in cases(t, ph):
        plan = Planner(t, ph, u, search, policy).plan(state)
        row = {
            "case": name,
            "state": state.to_dict(),
            "score_context": asdict(score_context(state)),
            "shot": plan["shot"],
            "nominal": plan["nominal"],
            "robustness": plan["robustness"],
        }
        results.append(row)
        print(name, plan["shot"]["intent"], flush=True)
    write_json(
        args.out,
        {
            "cases": results,
            "note": "Fixed-layout diagnostic, not a strength or calibrated win-probability claim.",
        },
    )


if __name__ == "__main__":
    main()
