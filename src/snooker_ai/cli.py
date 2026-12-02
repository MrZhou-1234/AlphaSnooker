from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

from .model import SearchConfig, State, load_config, write_json


def main():
    parser = argparse.ArgumentParser(description="斯诺克物理规划与训练工具")
    sub = parser.add_subparsers(dest="command", required=True)
    examples = sub.add_parser("examples", help="生成示例台面及参数配置")
    examples.add_argument("--out", default="examples")
    plan = sub.add_parser("plan", help="规划一杆，输出参数与回放")
    plan.add_argument("state")
    plan.add_argument("--config")
    plan.add_argument("--out", default="plan.json")
    plan.add_argument("--html")
    plan.add_argument("--quick", action="store_true")
    plan.add_argument("--seed", type=int)
    plan.add_argument("--checkpoint")
    plan.add_argument("--device", default="cpu")
    plan.add_argument("--goal", nargs=2, type=float, metavar=("X", "Y"))
    plan.add_argument("--tactic", choices=["auto", "attack", "safety"], default="auto")
    cal = sub.add_parser("calibrate", help="用实测停球坐标/进球标签拟合物理与袋口参数")
    cal.add_argument("dataset")
    cal.add_argument("--config")
    cal.add_argument("--out", required=True)
    cal.add_argument("--parameters", nargs="+", default=["rolling_friction", "sliding_friction"])
    cal.add_argument("--max-evaluations", type=int, default=100)
    args = parser.parse_args()
    if args.command == "examples":
        from .scenarios import example_states

        table, physics, uncertainty, search = load_config()
        for name, state in example_states(table, physics).items():
            state.validate(table, physics)
            write_json(Path(args.out) / f"{name}.json", state.to_dict())
        write_json(
            Path(args.out) / "config.json",
            {
                "table": asdict(table),
                "physics": asdict(physics),
                "uncertainty": asdict(uncertainty),
                "search": asdict(search),
            },
        )
        print(f"Examples written: {Path(args.out).resolve()}")
    elif args.command == "plan":
        from .planner import Planner
        from .visualize import write_replay

        table, physics, uncertainty, search = load_config(args.config)
        if args.quick:
            search = SearchConfig.quick()
        if args.seed is not None:
            search = replace(search, seed=args.seed)
        policy = None
        if args.checkpoint:
            from .network import Policy

            policy = Policy(args.checkpoint, args.device)
        state = State.from_dict(json.loads(Path(args.state).read_text(encoding="utf-8-sig")))
        result = Planner(table, physics, uncertainty, search, policy).plan(
            state, args.goal, args.tactic
        )
        write_json(args.out, result)
        if args.html:
            write_replay(args.html, result)
        print(
            json.dumps(
                {
                    "shot": result["shot"],
                    "nominal_points": result["nominal"]["points"],
                    "nominal_foul_points": result["nominal"]["foul_points"],
                    "robustness": result["robustness"],
                    "budget": result["budget"],
                    "output": str(Path(args.out).resolve()),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    elif args.command == "calibrate":
        from .calibrate import calibrate

        report = calibrate(
            args.dataset, args.out, args.config, args.parameters, args.max_evaluations
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
