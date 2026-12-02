"""Sequential fixed-layout course. Starts from zero in a new output directory.

Every stage preserves the same learner, optimizer, best checkpoint and Q replay.
Only the training layout changes; championship matches are always 100 full frames.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

STAGES = ((20, "one_red"), (50, "six_red"), (100, "full"))


def checkpoint(out, algorithm):
    import torch

    found = []
    for name in ("latest.pt", "emergency.pt"):
        path = out / name
        if not path.exists():
            continue
        data = torch.load(path, map_location="cpu", weights_only=True)
        expected = "ppo" if algorithm == "ppo" else "candidate_double_q"
        if data.get("algorithm") != expected:
            raise ValueError("Wrong checkpoint algorithm in course output")
        found.append((int(data["update"]), path))
    return max(found, key=lambda pair: pair[0]) if found else (0, None)


def stage_command(args, end, stage, resume=None):
    module = "snooker_ai.train" if args.algorithm == "ppo" else "snooker_ai.train_q"
    argv = [
        sys.executable,
        "-u",
        "-m",
        module,
        "--out",
        str(args.out),
        "--config",
        str(args.config),
        "--stage",
        stage,
        "--fixed-start-layout",
        "--score-scenarios",
        "0",
        "--ruleset",
        "standard",
        "--updates",
        str(end),
        "--device",
        args.device,
        "--hidden",
        "128",
        "--layers",
        "2",
        "--seed",
        str(args.seed),
        "--actors",
        str(args.actors),
        "--rollout-steps",
        "64",
        "--candidates",
        "32",
        "--search-iterations",
        "1",
        "--max-strokes",
        "600",
        "--policy-risk-top-k",
        "2",
        "--policy-risk-samples",
        "2",
        "--simple-attack-priority",
        "--directed-safety",
        "--no-league",
        "--checkpoint-every",
        "10",
        "--best-eval-every",
        "10",
        "--best-eval-frames",
        "100",
        "--best-eval-stage",
        "full",
        "--best-eval-workers",
        str(args.eval_workers),
        "--best-eval-device",
        "cpu",
        "--best-eval-confirm-frames",
        "0",
        "--best-min-win-rate",
        "0.55",
        "--best-min-paired-lower",
        "0.50",
        "--best-min-completed-pairs",
        "10",
        "--best-max-incomplete-fraction",
        "0.10",
        "--best-keep-candidates",
        "3",
        "--best-eval-seed",
        "2026110217",
    ]
    if args.algorithm == "ppo":
        argv += ["--epochs", "4", "--minibatch", "128"]
    else:
        argv += [
            "--batch-size",
            "64",
            "--gradient-steps",
            "64",
            "--learning-starts",
            "2048",
            "--epsilon-decay-steps",
            "51200",
            "--replay-capacity",
            "50000",
            "--save-replay",
        ]
    if resume is not None:
        argv += ["--resume", str(resume)]
    return argv


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--algorithm", choices=("ppo", "double_q"), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--config", type=Path, default=Path("configs/tactical_training.json"))
    p.add_argument("--actors", type=int, default=8)
    p.add_argument("--eval-workers", type=int, default=24)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=20261102)
    args = p.parse_args()
    args.out = args.out.resolve()
    args.config = args.config.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    current, resume = checkpoint(args.out, args.algorithm)
    if resume is None and (args.out / "metrics.jsonl").exists():
        raise ValueError(
            "Metrics exist without a continuation checkpoint; refusing a silent restart"
        )
    child = [None]
    interrupted = [False]

    def stop(signum, _frame):
        interrupted[0] = True
        if child[0] is not None and child[0].poll() is None:
            forwarded = signal.SIGINT if args.algorithm == "ppo" else signal.SIGUSR1
            child[0].send_signal(forwarded)

    for name in ("SIGUSR1", "SIGTERM", "SIGINT"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), stop)
    from .jsonl import append_jsonl

    for end, stage in STAGES:
        if current >= end:
            continue
        argv = stage_command(args, end, stage, resume)
        event = dict(
            algorithm=args.algorithm,
            resume_update=current,
            target_update=end,
            stage=stage,
            command=argv,
            job_id=os.environ.get("SLURM_JOB_ID"),
            fresh_initialization=resume is None,
            champion_initialization="own update0; no legacy weights",
        )
        append_jsonl(args.out / "course_history.jsonl", event)
        print(json.dumps({"course_stage_started": event}), flush=True)
        child[0] = subprocess.Popen(argv)
        code = child[0].wait()
        if code or interrupted[0]:
            raise SystemExit(code or 75)
        current, resume = checkpoint(args.out, args.algorithm)
        if current < end:
            raise RuntimeError(
                "Learner stopped before the stage target; resume instead of advancing"
            )
        append_jsonl(args.out / "course_history.jsonl", dict(stage_completed=stage, update=current))
    print(
        json.dumps(
            dict(course_complete=True, algorithm=args.algorithm, update=current, out=str(args.out))
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
