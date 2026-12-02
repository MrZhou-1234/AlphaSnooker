"""Independent holdout re-evaluation of promising historical checkpoints."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import multiprocessing as mp
import re
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from pathlib import Path

from .best_model import atomic_copy, checkpoint_identity, promotion_decision
from .evaluation_store import atomic_json, atomic_text, exclusive_evaluation, sha256
from .shot_quality import PLANNING_VERSION

STAGES = (
    "clearance",
    "one_red",
    "three_red",
    "six_red",
    "full",
    "difficult",
    "mixed",
    "score_tactics",
    "endgame",
    "six_red_match",
)


def probability(value):
    return isinstance(value, (int, float)) and math.isfinite(value) and 0 <= value <= 1


def checked_identity(path, update=None):
    identity = checkpoint_identity(path)
    if identity["update"] is None or (update is not None and identity["update"] != update):
        raise ValueError(f"Checkpoint update does not match its record: {path}")
    return identity


def load_screening(args):
    history, source = Path(args.history).resolve(), Path(args.run).resolve()
    journal = history / "best_history.jsonl"
    events = [
        json.loads(line) for line in journal.read_text(encoding="utf8").splitlines() if line.strip()
    ]
    events = [row.get("best_model", row) for row in events]
    last, initialized = {}, set()
    expected_best = None
    for event in events:
        status = event.get("status")
        if status == "initialized":
            identity = event.get("best_identity", event.get("candidate_identity", {}))
            initialized.add(int(identity.get("update", event["update"])))
            expected_best = identity.get("sha256")
        elif status in ("promoted", "rejected", "evaluation_error"):
            last[int(event["update"])] = event
            if status == "promoted":
                expected_best = event.get("candidate_identity", {}).get("sha256")
    snapshots = {}
    for path in sorted((source / "snapshots").glob("update_*.pt")):
        match = re.fullmatch(r"update_(\d+)\.pt", path.name)
        if match and args.min_update <= int(match[1]) <= args.max_update:
            snapshots[int(match[1])] = path
    if not snapshots:
        raise ValueError("No snapshots in the requested update range")
    missing = [
        u
        for u in snapshots
        if u not in initialized and last.get(u, {}).get("status") not in ("promoted", "rejected")
    ]
    baseline_path = history / "best.pt"
    baseline = dict(path=str(baseline_path), **checked_identity(baseline_path))
    if expected_best is not None and baseline["sha256"] != expected_best:
        raise ValueError("Initial screening best.pt does not match its completed history")
    selected, excluded, seed_ranges, settings, inputs = [], [], [], [], []
    for update, path in snapshots.items():
        event = last.get(update)
        if not event or event.get("status") not in ("promoted", "rejected"):
            continue
        report_path = history / "evaluations" / f"update_{update:06d}" / "report.json"
        if not report_path.is_file():
            raise ValueError(f"Missing screening report: {report_path}")
        report = json.loads(report_path.read_text(encoding="utf8"))
        config = report["config"]
        frames, seed = int(report["frames"]), int(config["seed"])
        if frames < 2 or frames % 2:
            raise ValueError(f"Invalid paired screening report: {report_path}")
        seed_ranges.append([seed, seed + frames // 2])
        inputs.append(dict(update=update, report_sha256=sha256(report_path)))
        settings.append(
            dict(
                stage=config["stage"],
                max_strokes=config["max_strokes"],
                candidates=config["candidates"],
                search_iterations=config["search_iterations"],
                ruleset=config.get("ruleset", "standard"),
                noise=config.get("noise", False),
                config=config.get("config"),
                policy_risk_top_k=config.get("policy_risk_top_k", 4),
                policy_risk_samples=config.get("policy_risk_samples", 3),
                directed_safety=config.get("directed_safety", False),
                simple_attack_priority=config.get("simple_attack_priority", False),
                planning_version=config.get("planning_version", "legacy"),
            )
        )
        rate = report.get("paired_a_win_rate")
        if rate is not None and not probability(rate):
            raise ValueError(f"Invalid screening win rate: {report_path}")
        if "paired_a_win_rate" in event and event["paired_a_win_rate"] != rate:
            raise ValueError(f"Report and screening history disagree: {report_path}")
        if rate is None or rate <= args.entry_rate:
            excluded.append(dict(update=update, rate=rate, reason="entry_rate_not_exceeded"))
            continue
        identity = checked_identity(path, update)
        recorded_hash = event.get("candidate_identity", {}).get("sha256")
        if recorded_hash and identity["sha256"] != recorded_hash:
            raise ValueError(f"Screened candidate was replaced or changed: {path}")
        if identity["sha256"] == baseline["sha256"] or update == baseline["update"]:
            excluded.append(dict(update=update, rate=rate, reason="already_fixed_baseline"))
            continue
        selected.append(dict(path=str(path), initial_rate=rate, **identity))
    if settings and any(s != settings[0] for s in settings):
        raise ValueError(
            "Screening reports use different evaluation settings; select a consistent history"
        )
    defaults = dict(
        stage="score_tactics",
        max_strokes=600,
        candidates=32,
        search_iterations=1,
        ruleset="standard",
        noise=True,
        config=None,
        policy_risk_top_k=4,
        policy_risk_samples=3,
        directed_safety=True,
        simple_attack_priority=True,
        planning_version=PLANNING_VERSION,
    )
    config = settings[0] if settings else defaults
    config = {
        k: getattr(args, k) if getattr(args, k, None) is not None else v for k, v in config.items()
    }
    screening_planning_version = config["planning_version"]
    config["planning_version"] = PLANNING_VERSION
    fresh_start, fresh_end = args.seed, args.seed + args.frames // 2
    if any(fresh_start < end and start < fresh_end for start, end in seed_ranges):
        raise ValueError("Recheck seeds overlap screening seeds; use a different --seed")
    return dict(
        baseline=baseline,
        selected=selected,
        excluded=excluded,
        missing_updates=missing,
        settings=config,
        screening_planning_version=screening_planning_version,
        journal_sha256=sha256(journal),
        reports=inputs,
        holdout_seed_range=[fresh_start, fresh_end],
    )


def validate_batch(report, expected):
    if report["frames"] != expected["frames"] or len(report["results"]) != expected["frames"]:
        raise ValueError("Incomplete recheck batch")
    for i, result in enumerate(report["results"]):
        if (
            result["frame"] != i
            or result["a_seat"] != i % 2
            or result["paired_seed"] != expected["seed"] + i // 2
        ):
            raise ValueError("Recheck batch has changed seed/seat assignments")
        allowed = ("win", "loss", "draw") if result["complete"] else ("incomplete",)
        if result["a_outcome"] not in allowed:
            raise ValueError("Invalid recheck outcome")


def simulate_batch(parameters):
    from .evaluate import run as evaluate

    return evaluate(argparse.Namespace(**parameters))


def recheck_candidate(task):
    import torch

    from .evaluate import paired_evidence

    torch.set_num_threads(1)
    for name in ("candidate", "baseline"):
        model = task[name]
        if checked_identity(Path(model["frozen"])) != {k: model[k] for k in ("sha256", "update")}:
            raise ValueError(f"Frozen {name} checkpoint changed")
    update = task["candidate"]["update"]
    directory = Path(task["out"]) / "evaluations" / f"update_{update:06d}"
    directory.mkdir(parents=True, exist_ok=True)
    log = Path(task["log"])
    log.parent.mkdir(parents=True, exist_ok=True)
    results = []
    with log.open("a", encoding="utf8", buffering=1) as stream, redirect_stdout(stream):
        try:
            for offset in range(0, task["frames"], task["batch_frames"]):
                count = min(task["batch_frames"], task["frames"] - offset)
                batch_dir = directory / f"batch_{offset // task['batch_frames']:04d}"
                committed = batch_dir / "completed_batch.json"
                parameters = dict(
                    task["settings"],
                    frames=count,
                    seed=task["seed"] + offset // 2,
                    policy_a=task["candidate"]["frozen"],
                    policy_b=task["baseline"]["frozen"],
                    out=str(batch_dir),
                    device=task["device"],
                    record_values=False,
                )
                if committed.is_file():
                    cached = json.loads(committed.read_text(encoding="utf8"))
                    if cached["parameters"] != parameters:
                        raise ValueError("Cached batch uses different evaluation settings")
                    report = cached["report"]
                else:
                    print(
                        json.dumps({"update": update, "batch_start": offset, "frames": count}),
                        flush=True,
                    )
                    report = simulate_batch(parameters)
                    validate_batch(report, parameters)
                    atomic_json(committed, dict(parameters=parameters, report=report))
                validate_batch(report, parameters)
                results.extend(dict(row, frame=row["frame"] + offset) for row in report["results"])
        except Exception:
            traceback.print_exc(file=stream)
            raise
    wins = sum(r["a_outcome"] == "win" for r in results)
    losses = sum(r["a_outcome"] == "loss" for r in results)
    draws = sum(r["a_outcome"] == "draw" for r in results)
    report = dict(
        update=update,
        frames=len(results),
        completed=wins + losses + draws,
        incomplete_excluded_from_win_rate=len(results) - wins - losses - draws,
        a_wins=wins,
        a_losses=losses,
        a_draws=draws,
        a_scored_win_rate_completed=(wins + 0.5 * draws) / (wins + losses + draws)
        if wins + losses + draws
        else None,
        results=results,
        **paired_evidence(results, task["seed"]),
    )
    atomic_json(directory / "report.json", report)
    return report


def holm_adjust(pvalues):
    adjusted = [1.0] * len(pvalues)
    previous = 0.0
    for rank, index in enumerate(sorted(range(len(pvalues)), key=lambda i: pvalues[i])):
        previous = max(previous, min(1.0, pvalues[index] * (len(pvalues) - rank)))
        adjusted[index] = previous
    return adjusted


def rank_reports(reports, plan, args):
    raw = [
        r.get("paired_sign_pvalue") if probability(r.get("paired_sign_pvalue")) else 1.0
        for r in reports
    ]
    adjusted = holm_adjust(raw) if args.p_adjust == "holm" else raw
    candidates = {r["update"]: r for r in plan["selected"]}
    rows = []
    for report, pvalue in zip(reports, adjusted):
        decision = promotion_decision(
            report,
            min_win_rate=args.min_win_rate,
            min_paired_lower=args.min_paired_lower,
            min_completed_pairs=args.min_completed_pairs,
            max_incomplete_fraction=args.max_incomplete_fraction,
        )
        if pvalue > 0.05:
            decision["promoted"] = False
            decision["reasons"].append("multiple_comparison_evidence_insufficient")
        candidate = candidates[report["update"]]
        rows.append(
            dict(
                update=report["update"],
                initial_rate=candidate["initial_rate"],
                wins=report["a_wins"],
                losses=report["a_losses"],
                draws=report["a_draws"],
                adjusted_pvalue=pvalue,
                **decision,
            )
        )
    rows.sort(
        key=lambda r: (
            r["paired_a_win_rate"] if r["paired_a_win_rate"] is not None else -1,
            r["paired_a_win_rate_lower95"] if r["paired_a_win_rate_lower95"] is not None else -1,
            -r["update"],
        ),
        reverse=True,
    )
    confirmed = [r for r in rows if r["promoted"]]
    winner = candidates[confirmed[0]["update"]] if confirmed else plan["baseline"]
    return rows, winner


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--history", default="runs/v030_history_u570")
    p.add_argument("--run", default="runs/v030_score")
    p.add_argument("--out", default="runs/v030_recheck_u570")
    p.add_argument("--min-update", type=int, default=90)
    p.add_argument("--max-update", type=int, default=570)
    p.add_argument("--entry-rate", type=float, default=0.50)
    p.add_argument("--frames", type=int, default=200)
    p.add_argument("--batch-frames", type=int, default=20)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=2000000)
    p.add_argument("--stage", choices=STAGES)
    p.add_argument("--config")
    p.add_argument("--max-strokes", type=int)
    p.add_argument("--candidates", type=int)
    p.add_argument("--search-iterations", type=int)
    p.add_argument("--ruleset", choices=("standard", "six_red", "shootout"))
    p.add_argument("--noise", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--policy-risk-top-k", type=int)
    p.add_argument("--policy-risk-samples", type=int)
    p.add_argument("--directed-safety", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--simple-attack-priority", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--min-win-rate", type=float, default=0.55)
    p.add_argument("--min-paired-lower", type=float, default=0.50)
    p.add_argument("--min-completed-pairs", type=int)
    p.add_argument("--max-incomplete-fraction", type=float, default=0.10)
    p.add_argument("--p-adjust", choices=("holm", "none"), default="holm")
    p.add_argument("--log-dir", default="logs")
    p.add_argument("--list-only", action="store_true")
    return p


def run(args):
    if args.min_completed_pairs is None:
        args.min_completed_pairs = max(1, args.frames // 4)
    if (
        args.frames < 2
        or args.frames % 2
        or args.batch_frames < 2
        or args.batch_frames % 2
        or args.workers < 1
        or not 1 <= args.min_completed_pairs <= args.frames // 2
    ):
        raise ValueError("Use even frame budgets, positive workers and feasible completed pairs")
    if (
        args.min_update < 0
        or args.max_update < args.min_update
        or not all(
            probability(v)
            for v in (
                args.entry_rate,
                args.min_win_rate,
                args.min_paired_lower,
                args.max_incomplete_fraction,
            )
        )
    ):
        raise ValueError("Invalid update range or probability threshold")
    history, source, out = (
        Path(args.history).resolve(),
        Path(args.run).resolve(),
        Path(args.out).resolve(),
    )
    if any(out == parent or out.is_relative_to(parent) for parent in (history, source)):
        raise ValueError(
            "Recheck output must be outside the initial history and source training run"
        )
    plan = load_screening(args)
    print(
        json.dumps(
            {
                "recheck_plan": {
                    "screening_complete": not plan["missing_updates"],
                    "missing_updates": plan["missing_updates"],
                    "candidate_updates": [m["update"] for m in plan["selected"]],
                    "baseline_update": plan["baseline"]["update"],
                    "frames_per_model": args.frames,
                    "planned_frames": len(plan["selected"]) * args.frames,
                    "parallel_workers": min(args.workers, len(plan["selected"])),
                    "holdout_seed_range": plan["holdout_seed_range"],
                }
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    if args.list_only:
        return plan
    if plan["missing_updates"]:
        raise ValueError(
            f"Initial screening is not complete; missing updates: {plan['missing_updates']}"
        )
    settings = plan["settings"]
    if (
        min(settings["candidates"], settings["max_strokes"]) < 1
        or settings["search_iterations"] < 0
        or min(settings["policy_risk_top_k"], settings["policy_risk_samples"]) < 0
    ):
        raise ValueError("Invalid search budget")
    import torch

    torch.set_num_threads(1)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable; request a GPU or use --device cpu")
    parameters = {
        k: v for k, v in vars(args).items() if k not in ("workers", "log_dir", "list_only", "out")
    }
    config = settings["config"]
    parameters["config_sha256"] = sha256(config) if config else None
    manifest = dict(
        plan=plan,
        parameters=parameters,
        code_hashes={p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
    )
    out.mkdir(parents=True, exist_ok=True)
    with exclusive_evaluation(out):
        manifest_path = out / "manifest.json"
        if manifest_path.is_file():
            if json.loads(manifest_path.read_text(encoding="utf8")) != manifest:
                raise ValueError(
                    "Recheck inputs/code changed; choose a new --out instead of mixing results"
                )
        else:
            if any(p.name != "evaluation.lock" for p in out.iterdir()):
                raise ValueError("Recheck output is not empty and has no manifest")
            atomic_json(manifest_path, manifest)
        for model in [plan["baseline"], *plan["selected"]]:
            frozen = out / "models" / f"update_{model['update']:06d}_{model['sha256']}.pt"
            if frozen.exists() and sha256(frozen) != model["sha256"]:
                raise ValueError(f"Frozen model changed: {frozen}")
            if not frozen.exists():
                atomic_copy(model["path"], frozen)
            model["frozen"] = str(frozen)
        tasks = [
            dict(
                candidate=model,
                baseline=plan["baseline"],
                out=str(out),
                frames=args.frames,
                batch_frames=args.batch_frames,
                seed=args.seed,
                device=args.device,
                settings=settings,
                log=str(
                    Path(args.log_dir).resolve() / f"{out.name}_update_{model['update']:06d}.log"
                ),
            )
            for model in plan["selected"]
        ]
        reports, errors = [], []
        if args.workers == 1:
            for task in tasks:
                try:
                    reports.append(recheck_candidate(task))
                    print(
                        json.dumps({"recheck_completed_update": task["candidate"]["update"]}),
                        flush=True,
                    )
                except Exception as error:
                    errors.append(dict(update=task["candidate"]["update"], error=str(error)))
                    print(
                        json.dumps(
                            {
                                "recheck_failed_update": task["candidate"]["update"],
                                "error": str(error),
                            }
                        ),
                        flush=True,
                    )
        elif tasks:
            with ProcessPoolExecutor(
                max_workers=min(args.workers, len(tasks)), mp_context=mp.get_context("spawn")
            ) as pool:
                futures = {
                    pool.submit(recheck_candidate, task): task["candidate"]["update"]
                    for task in tasks
                }
                for future in as_completed(futures):
                    update = futures[future]
                    try:
                        reports.append(future.result())
                        print(json.dumps({"recheck_completed_update": update}), flush=True)
                    except Exception as error:
                        errors.append(dict(update=update, error=str(error)))
                        print(
                            json.dumps({"recheck_failed_update": update, "error": str(error)}),
                            flush=True,
                        )
        if errors:
            atomic_json(
                out / "partial_summary.json",
                dict(
                    complete=False,
                    errors=errors,
                    completed_updates=sorted(r["update"] for r in reports),
                ),
            )
            raise RuntimeError(
                "Some rechecks failed; rerun the same command to reuse completed batches: "
                + str(errors)
            )
        reports.sort(key=lambda r: r["update"])
        rows, winner = rank_reports(reports, plan, args)
        summary = dict(
            complete=True,
            stage=settings["stage"],
            entry_rate=args.entry_rate,
            frames_per_model=args.frames,
            p_adjust=args.p_adjust,
            baseline_update=plan["baseline"]["update"],
            best_update=winner["update"],
            best_sha256=winner["sha256"],
            best_path=str(out / "best.pt"),
            ranking=rows,
            limitation="Holdout evidence against one fixed baseline; not a round robin or proof of universal superiority",
        )
        stream = io.StringIO(newline="")
        fields = [
            "update",
            "initial_rate",
            "paired_a_win_rate",
            "paired_a_win_rate_lower95",
            "wins",
            "losses",
            "draws",
            "paired_completed_pairs",
            "paired_sign_pvalue",
            "adjusted_pvalue",
            "incomplete_fraction",
            "promoted",
            "reasons",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(dict(row, reasons=";".join(row["reasons"])) for row in rows)
        atomic_text(out / "ranking.csv", stream.getvalue())
        atomic_copy(winner["frozen"], out / "best.pt")
        atomic_json(out / "recheck_summary.json", summary)
        print(
            json.dumps(
                {
                    "recheck_complete": {
                        "best_update": winner["update"],
                        "baseline_update": plan["baseline"]["update"],
                        "best_path": str(out / "best.pt"),
                        "ranking": str(out / "ranking.csv"),
                        "summary": str(out / "recheck_summary.json"),
                    }
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        return summary


def main():
    run(parser().parse_args())


if __name__ == "__main__":
    main()
