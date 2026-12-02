"""Remote-only curriculum runner with paired held-out promotion checks.

Invoking this command starts training. It is never launched by the game.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from .model import write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="runs/curriculum_v3")
    p.add_argument(
        "--stages",
        nargs="+",
        default=["one_red", "three_red", "six_red", "score_tactics", "endgame", "full"],
    )
    p.add_argument("--updates-per-check", type=int, default=100)
    p.add_argument("--checks-per-stage", type=int, default=10)
    p.add_argument("--eval-frames", type=int, default=20)
    p.add_argument("--promote-win-lower", type=float, default=0.5)
    p.add_argument("--max-incomplete-fraction", type=float, default=0.1)
    p.add_argument("--resume")
    args, train_args = p.parse_known_args()
    if (
        min(args.updates_per_check, args.checks_per_stage) < 1
        or args.eval_frames < 2
        or args.eval_frames % 2
    ):
        p.error("Positive budgets and an even evaluation frame count are required")
    if not 0 <= args.promote_win_lower <= 1 or not 0 <= args.max_incomplete_fraction <= 1:
        p.error("Invalid promotion threshold")
    if any(x in train_args for x in ("--stage", "--out", "--updates", "--resume")):
        p.error("Curriculum manages stage, output, updates and resume")
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = args.resume
    updates = 0
    if checkpoint:
        import torch

        updates = int(
            torch.load(checkpoint, map_location="cpu", weights_only=True).get("update", 0)
        )
    journal = []
    for stage in args.stages:
        promoted = False
        for check in range(args.checks_per_stage):
            updates += args.updates_per_check
            cmd = [
                sys.executable,
                "-m",
                "snooker_ai.train",
                "--out",
                str(out),
                "--stage",
                stage,
                "--updates",
                str(updates),
                *train_args,
            ]
            if checkpoint:
                cmd.extend(("--resume", checkpoint))
            subprocess.run(cmd, check=True)
            checkpoint = str(out / "latest.pt")
            evaluation = out / "promotion" / f"{stage}_{updates:07d}"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "snooker_ai.evaluate",
                    "--policy-a",
                    checkpoint,
                    "--policy-b",
                    "heuristic",
                    "--stage",
                    stage,
                    "--frames",
                    str(args.eval_frames),
                    "--seed",
                    "734219",
                    "--candidates",
                    "32",
                    "--max-strokes",
                    "300",
                    "--out",
                    str(evaluation),
                ],
                check=True,
            )
            report = json.loads((evaluation / "report.json").read_text(encoding="utf-8"))
            interval = report.get("a_win_rate_wilson95") or [0, 1]
            incomplete = report["incomplete_excluded_from_win_rate"]
            promoted = (
                float(interval[0]) >= args.promote_win_lower
                and incomplete / args.eval_frames <= args.max_incomplete_fraction
            )
            journal.append(
                dict(stage=stage, update=updates, promoted=promoted, evaluation=str(evaluation))
            )
            write_json(out / "curriculum.json", journal)
            if promoted:
                break
        if not promoted:
            print(
                f"Stage {stage} did not pass held-out checks; stopped without advancing.",
                flush=True,
            )
            return


if __name__ == "__main__":
    main()
