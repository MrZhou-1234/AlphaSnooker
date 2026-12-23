"""Profile planning latency and physics-call budgets on recorded frames.

Example:
    python scripts/profile_planning.py \
      --frames 'work/*/frame_0000.json' \
      --config configs/tactical_training.json \
      --budget-calls 160 \
      --out work/planning_profile.jsonl
"""
from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

from snooker_ai.model import (
    PhysicsConfig,
    SearchConfig,
    State,
    TableConfig,
    UncertaintyConfig,
    load_config,
    physics_from_dict,
)
from snooker_ai.planner import Planner
from snooker_ai.planning_budget import PlanningBudget, PlanningStopped, budget_scope


def load_state(frame):
    state = frame.get("initial_state")
    if state is None:
        strokes = frame.get("strokes") or []
        state = strokes[0].get("state_before") if strokes else None
    if state is None:
        raise ValueError("frame has no initial_state/state_before")
    return State.from_dict(state)


def run_one(state, table, physics, uncertainty, search, *, max_calls=0, stage_limits=None, deadline=180):
    if max_calls:
        search = SearchConfig(**{
            **search.__dict__,
            "physics_call_budget": int(max_calls),
            "physics_stage_limits": dict(stage_limits or {}),
        })
    else:
        search = SearchConfig(**{
            **search.__dict__,
            "physics_call_budget": 0,
            "physics_stage_limits": {},
        })
    budget = PlanningBudget(
        time.monotonic() + float(deadline),
        max_physics_calls=int(max_calls or 0),
        stage_limits=dict(stage_limits or {}),
    )
    started = time.perf_counter()
    status = "ok"
    plan = None
    try:
        with budget_scope(budget):
            plan = Planner(table, physics, uncertainty, search, policy=None, budget=budget).plan(state)
    except PlanningStopped as error:
        status = f"stopped:{error}"
    except Exception as error:  # keep the diagnostic row even when physics fails
        status = f"error:{type(error).__name__}:{error}"
    elapsed = time.perf_counter() - started
    telemetry = budget.snapshot()
    result = plan.get("budget", {}) if isinstance(plan, dict) else {}
    return {
        "status": status,
        "elapsed_seconds": elapsed,
        "telemetry": telemetry,
        "nominal_simulations": result.get("nominal_simulations"),
        "selected_intent": ((plan or {}).get("shot") or {}).get("intent") if isinstance(plan, dict) else None,
        "selected_points": ((plan or {}).get("nominal") or {}).get("points") if isinstance(plan, dict) else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", nargs="+", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--budget-calls", type=int, default=160)
    parser.add_argument("--deadline", type=float, default=180)
    parser.add_argument("--stage-limit", action="append", default=[], metavar="STAGE=N")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    stage_limits = {}
    for item in args.stage_limit:
        name, value = item.split("=", 1)
        stage_limits[name] = int(value)

    config_path = Path(args.config).resolve()
    _, default_physics, default_uncertainty, default_search = load_config(config_path)
    paths = []
    for pattern in args.frames:
        paths.extend(Path(p) for p in glob.glob(pattern))
    paths = sorted(set(paths))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as stream:
        for path in paths:
            frame = json.loads(path.read_text(encoding="utf-8-sig"))
            state = load_state(frame)
            table = TableConfig(**frame.get("table", {})) if frame.get("table") else TableConfig()
            physics = physics_from_dict(frame.get("physics", {})) if frame.get("physics") else default_physics
            uncertainty = (
                UncertaintyConfig(**frame.get("uncertainty", {}))
                if frame.get("uncertainty") else default_uncertainty
            )
            row = {
                "frame": str(path),
                "paired_seed": (frame.get("result") or {}).get("paired_seed"),
                "a_outcome": (frame.get("result") or {}).get("a_outcome"),
                "baseline": run_one(
                    state, table, physics, uncertainty, default_search,
                    deadline=args.deadline,
                ),
                "budget": run_one(
                    state, table, physics, uncertainty, default_search,
                    max_calls=args.budget_calls, stage_limits=stage_limits,
                    deadline=args.deadline,
                ),
            }
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(json.dumps({
                "frame": path.name,
                "base_s": round(row["baseline"]["elapsed_seconds"], 2),
                "budget_s": round(row["budget"]["elapsed_seconds"], 2),
                "base_status": row["baseline"]["status"],
                "budget_status": row["budget"]["status"],
            }), flush=True)


if __name__ == "__main__":
    main()
