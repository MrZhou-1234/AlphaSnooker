from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
from torch import distributed as dist
from torch.distributions import Categorical
from torch.nn.parallel import DistributedDataParallel

from .best_model import challenge, initialize_best
from .breakoff import BreakoffStats
from .break_metrics import BreakMetrics, training_break_report
from .model_breaks import ModelBreaks, BreakLedger
from .tactical_reward import load_reward_config, RewardMetrics
from .environment import ActorPool, PhysicsWorkerError
from .features import FEATURE_VERSION, stack_observations
from .jsonl import append_jsonl
from .model import load_config, write_json
from .network import (
    CandidateActorCritic,
    choose_observations,
    load_compatible_weights,
    save_checkpoint,
    to_torch,
)
from .match_metrics import TrainingShotMetrics
from .rules import FOUL_CATEGORIES
from .shot_quality import PLANNING_VERSION


def signed_gae(rewards, values, next_values, terminated, truncated, signs, gamma, lam,
               valid=None):
    advantages = np.zeros_like(rewards)
    carry = np.zeros(rewards.shape[1], dtype=np.float32)
    for t in reversed(range(len(rewards))):
        alive = 1 - terminated[t]
        delta = rewards[t] + gamma * alive * signs[t] * next_values[t] - values[t]
        carry = delta + gamma * lam * alive * (1 - truncated[t]) * signs[t] * carry
        if valid is not None:
            # A recovered worker has no real transition or bootstrap successor.
            # Cut credit assignment at the gap; do not contaminate older steps.
            carry = np.where(valid[t], carry, 0.0)
        advantages[t] = carry
    return advantages, advantages + values


def parser():
    p = argparse.ArgumentParser(
        description="Remote PPO self-play. No training occurs unless invoked."
    )
    p.add_argument("--out", default="runs/selfplay")
    p.add_argument("--config")
    p.add_argument(
        "--stage",
        choices=[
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
            "skills",
        ],
        default="three_red",
    )
    p.add_argument("--updates", type=int, default=10000)
    p.add_argument("--actors", type=int, default=8, help="CPU physics actors per GPU rank")
    p.add_argument("--rollout-steps", type=int, default=64)
    p.add_argument("--candidates", type=int, default=32)
    p.add_argument("--search-iterations", type=int, default=1)
    p.add_argument("--max-strokes", type=int, default=300)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatch", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.0003)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--entropy", type=float, default=0.01)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--checkpoint-every", type=int, default=20)
    p.add_argument("--resume")
    p.add_argument("--best-eval-every", type=int, default=0,
                   help="Evaluate versus best.pt every N updates; 0 disables gating")
    p.add_argument("--best-eval-frames", type=int, default=40,
                   help="Even number of seat-swapped evaluation frames")
    p.add_argument("--best-eval-stage", default=None,
                   help="Evaluation stage; defaults to training stage")
    p.add_argument("--best-eval-device", default="cpu")
    p.add_argument("--best-eval-workers", type=int, default=8,
                   help="Parallel worker processes for independent evaluation frames")
    p.add_argument("--best-eval-confirm-frames", type=int, default=40,
                   help="Second independent seed batch required before promotion; 0 disables")
    p.add_argument("--best-eval-confirm-seed-offset", type=int, default=100003,
                   help="Seed offset for the confirmation batch")
    p.add_argument("--best-eval-confirm-p", type=float, default=0.20,
                   help="Also confirm near-miss candidates with p <= this threshold")
    p.add_argument("--best-eval-seed", type=int, default=734219)
    p.add_argument("--best-min-win-rate", type=float, default=0.55)
    p.add_argument("--best-min-paired-lower", type=float, default=0.50)
    p.add_argument("--best-min-completed-pairs", type=int, default=10)
    p.add_argument("--best-max-incomplete-fraction", type=float, default=0.10)
    p.add_argument("--best-keep-candidates", type=int, default=3)
    p.add_argument("--best-init", help="Baseline checkpoint when best.pt does not exist")
    p.add_argument("--score-scenarios", type=float, default=0.4)
    p.add_argument("--fixed-start-layout", action="store_true", help="Use fixed regulation-style course starts")
    p.add_argument("--ruleset", choices=("standard", "six_red", "shootout"), default="standard")
    p.add_argument("--league", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--opponent-fraction", type=float, default=0.5)
    p.add_argument("--policy-risk-top-k", type=int, default=4,
                   help="Top attack candidates to risk-test per actor decision; 0 disables")
    p.add_argument("--policy-risk-samples", type=int, default=3,
                   help="Noisy simulations per tested attack; 0 disables")
    p.add_argument("--no-randomization", action="store_true")
    p.add_argument("--simple-attack-priority", action=argparse.BooleanOptionalAction, default=True,
                   help="Prefer verified simple direct pots before difficult attacks or safety")
    p.add_argument("--directed-safety", action=argparse.BooleanOptionalAction, default=True,
                   help="Physically verified baulk-return and hidden-position safety proposals")
    p.add_argument(
        "--record-shots",
        action="store_true",
        help="Save every ideal/actual trajectory for the browser viewer",
    )
    p.add_argument("--trajectory-dt", type=float, default=0.05)
    return p


def run(args):
    if (
        min(
            args.updates,
            args.actors,
            args.rollout_steps,
            args.candidates,
            args.epochs,
            args.minibatch,
            args.checkpoint_every,
            args.max_strokes,
        )
        < 1
    ):
        raise ValueError("All training budgets must be positive")
    if args.hidden % 4 or not 0 < args.gamma <= 1 or not 0 <= args.gae_lambda <= 1:
        raise ValueError("Invalid hidden size or discount parameters")
    if not 0.01 <= args.trajectory_dt <= 0.25:
        raise ValueError("trajectory-dt must be between 0.01 and 0.25 seconds")
    if not 0 <= args.score_scenarios <= 1 or not 0 <= args.opponent_fraction <= 1:
        raise ValueError("Scenario and opponent fractions must lie in [0,1]")
    if args.policy_risk_top_k < 0 or args.policy_risk_samples < 0:
        raise ValueError("Policy risk budgets cannot be negative")
    if args.best_eval_every < 0 or args.best_keep_candidates < 0:
        raise ValueError("Best-model intervals and retention must be nonnegative")
    if args.best_eval_every:
        if args.best_eval_frames < 2 or args.best_eval_frames % 2:
            raise ValueError("best-eval-frames must be even and >=2")
        if not 0 <= args.best_min_win_rate <= 1 or not 0 <= args.best_min_paired_lower <= 1:
            raise ValueError("Best-model win-rate thresholds must be in [0,1]")
        if not 0 <= args.best_max_incomplete_fraction <= 1:
            raise ValueError("Best-model incomplete threshold must be in [0,1]")
        if args.best_min_completed_pairs < 1:
            raise ValueError("best-min-completed-pairs must be positive")
        if args.best_eval_frames // 2 < args.best_min_completed_pairs:
            raise ValueError("Evaluation requires at least best-min-completed-pairs pairs")
        if args.best_eval_stage is not None and args.best_eval_stage not in (
            "clearance", "one_red", "three_red", "six_red", "full", "difficult",
            "mixed", "score_tactics", "endgame", "six_red_match", "skills",
        ):
            raise ValueError("Invalid best-eval-stage")
        if args.best_eval_workers < 1:
            raise ValueError("best-eval-workers must be positive")
        if args.best_eval_confirm_frames < 0 or args.best_eval_confirm_frames % 2:
            raise ValueError("best-eval-confirm-frames must be even and nonnegative")
        if not 0 < args.best_eval_confirm_p <= 1:
            raise ValueError("best-eval-confirm-p must be in (0,1]")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA unavailable. Use remote GPU or explicit --device cpu for a smoke test."
        )
    rank, world = int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device(f"cuda:{local_rank}" if args.device == "cuda" else args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group(
            "nccl" if device.type == "cuda" else "gloo",
            timeout=timedelta(hours=24) if args.best_eval_every else timedelta(minutes=10),
        )
    seed = args.seed + rank * 100003
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    table, physics, uncertainty, search_config = load_config(args.config)
    reward_config = load_reward_config(args.config)
    config_hash = hashlib.sha256(json.dumps({
        "planning_version": PLANNING_VERSION,
        "reward_config": asdict(reward_config),
        "feature_version": FEATURE_VERSION,
        "stage": args.stage,
        "ruleset": args.ruleset,
        "candidates": args.candidates,
        "search_iterations": args.search_iterations,
        "table": asdict(table),
        "physics": asdict(physics),
        "uncertainty": asdict(uncertainty),
        "search": asdict(search_config),
        "directed_safety": args.directed_safety,
        "simple_attack_priority": args.simple_attack_priority,
    }, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    from .tactical_planning import search_options
    model = CandidateActorCritic(args.hidden, args.layers).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)
    first_update = 0
    prior_steps = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        if ckpt["feature_version"] not in (2, 3, FEATURE_VERSION):
            raise ValueError(
                "Resume checkpoint schema mismatch: supported feature versions are 2, 3 and 4"
            )
        migration = load_compatible_weights(model, ckpt)
        if not migration["optimizer_reset_required"]:
            optimizer.load_state_dict(ckpt["optimizer"])
        else:
            print(json.dumps({"checkpoint_migration": migration}), flush=True)
        first_update = ckpt["update"]
        previous = ckpt["config"]
        prior_steps = ckpt.get(
            "total_steps",
            first_update
            * previous.get("actors", args.actors)
            * previous.get("rollout_steps", args.rollout_steps)
            * previous.get("world_size", 1),
        )
        torch.set_rng_state(ckpt["torch_rng"].cpu())
    wrapped = (
        DistributedDataParallel(model, device_ids=[local_rank] if device.type == "cuda" else None)
        if world > 1
        else model
    )
    out = Path(args.out)
    from .selection_identity import candidate_source_identity
    config = vars(args).copy()
    config["candidate_source_identity"] = candidate_source_identity()
    config.update(
        planning_version=PLANNING_VERSION,
        table=asdict(table),
        physics=asdict(physics),
        uncertainty=asdict(uncertainty),
        world_size=world,
        reward=reward_config.profile,
        reward_config=asdict(reward_config),
        algorithm="symmetric self-play PPO with signed GAE",
        resume_semantics="optimizer and weights restored; actors restart fresh episodes",
        candidate_selection="nominally legal candidates when available; expanded recovery search before explicit foul fallback",
        execution_support="bounded rejection of rail/cloth intersections; elevation-only support adjustment recorded separately from rules fouls",
    )
    if rank == 0:
        print(json.dumps({"planning_version": PLANNING_VERSION,
            "directed_safety": args.directed_safety,
            "simple_attack_priority": args.simple_attack_priority,
            "resume_update": first_update}), flush=True)
        write_json(out / "run_config.json", config)
        if args.best_eval_every and not (out / "best.pt").is_file():
            baseline = args.best_init or args.resume
            if baseline is None:
                baseline = out / "baselines" / f"update_{first_update:06d}.pt"
                save_checkpoint(
                    baseline, model, optimizer, first_update, config, args.candidates,
                    extras={"total_steps": prior_steps},
                )
            initialize_best(out, baseline, first_update)
    pool = ActorPool(
        args.actors,
        tactical_search=search_options(search_config),
        reward_config=asdict(reward_config),
        seed=seed,
        stage=args.stage,
        fixed_start_layout=args.fixed_start_layout,
        max_candidates=args.candidates,
        max_strokes=args.max_strokes,
        table=table,
        physics=physics,
        uncertainty=uncertainty,
        domain_randomization=not args.no_randomization,
        search_iterations=args.search_iterations,
        diagnostics_dir=str((out / "failures" / f"rank_{rank}").resolve()),
        record_dir=str(out.resolve()),
        record_shots=args.record_shots,
        trajectory_dt=args.trajectory_dt,
        rank=rank,
        gamma=args.gamma,
        score_scenarios=args.score_scenarios,
        ruleset=args.ruleset,
        league_dir=str((out / "snapshots").resolve()) if args.league else None,
        opponent_fraction=args.opponent_fraction,
        policy_risk_top_k=args.policy_risk_top_k,
        policy_risk_samples=args.policy_risk_samples,
        directed_safety=args.directed_safety,
        simple_attack_priority=args.simple_attack_priority,
    )
    last_completed_update, last_completed_steps = first_update, prior_steps
    try:
        observations = pool.reset()
        break_trackers = [BreakMetrics() for _ in range(args.actors)]
        model_breaks = [ModelBreaks() for _ in range(args.actors)]
        break_ledger = BreakLedger(out, first_update)
        started = time.perf_counter()
        for update in range(first_update + 1, args.updates + 1):
            learning_masks = []
            transition_valid = []
            records, actions_log, logps, values, rewards, ends, cuts, signs, next_values = (
                [] for _ in range(9)
            )
            points = fouls = frames = truncations = 0
            physical_strokes = 0
            worker_recoveries = 0
            breakoff_stats = BreakoffStats()
            reward_stats = RewardMetrics()
            shot_stats = TrainingShotMetrics()
            foul_counts = dict.fromkeys(FOUL_CATEGORIES, 0)
            nominal_fouls = foul_fallbacks = support_resamples = support_adjustments = 0
            model.eval()
            for _ in range(args.rollout_steps):
                actions, logp, value = choose_observations(model, observations, device)
                records.extend(observations)
                results = pool.step(actions)
                valid = [not bool(r[5].get("worker_recovered", False)) for r in results]
                transition_valid.append(valid)
                learning_masks.extend(bool(r[5].get("learning_action", True)) and ok
                                      for r, ok in zip(results, valid))
                final = [r[1] if r[1] is not None else r[0] for r in results]
                # Final observations precede auto-reset, so time-limit bootstrap is correct.
                _, _, next_v = choose_observations(model, final, device, deterministic=True)
                next_v = np.where(valid, next_v, 0.0)
                actions_log.append(actions)
                logps.append(logp)
                values.append(value)
                rewards.append([r[2] for r in results])
                ends.append([r[3] for r in results])
                cuts.append([r[4] for r in results])
                signs.append([r[5]["turn_sign"] for r in results])
                next_values.append(next_v)
                points += sum(r[5]["points"] for r in results)
                physical_strokes += sum(r[5].get("is_stroke", True) for r in results)
                fouls += sum(bool(r[5]["foul_points"]) for r in results)
                frames += sum(r[3] and ok for r, ok in zip(results, valid))
                truncations += sum(r[4] and ok for r, ok in zip(results, valid))
                for actor, result in enumerate(results):
                    info = result[5]
                    break_trackers[actor].observe_info(info, result[3], result[4])
                    model_breaks[actor].observe_info(info, result[3], result[4], update=update-1)
                    reward_stats.observe(info)
                    shot_stats.observe(info)
                    if not valid[actor]:
                        worker_recoveries += 1
                        continue
                    breakoff_stats.observe(info)
                    if info.get("foul_category"):
                        foul_counts[info["foul_category"]] += 1
                    nominal_fouls += bool(info.get("nominal_foul"))
                    foul_fallbacks += bool(info.get("foul_fallback"))
                    constraints = info.get("execution_constraints", {})
                    support_resamples += constraints.get("support_resamples", 0)
                    support_adjustments += bool(constraints.get("support_adjusted"))
                observations = [r[0] for r in results]
            adv, returns = signed_gae(
                *(
                    np.asarray(v, dtype=np.float32)
                    for v in (rewards, values, next_values, ends, cuts, signs)
                ),
                args.gamma,
                args.gae_lambda,
                valid=np.asarray(transition_valid, dtype=bool),
            )
            batch = to_torch(stack_observations(records), device)
            acts = torch.as_tensor(np.asarray(actions_log).reshape(-1), device=device)
            old_logp = torch.as_tensor(np.asarray(logps).reshape(-1), device=device)
            advantages = torch.as_tensor(adv.reshape(-1), device=device)
            targets = torch.as_tensor(returns.reshape(-1), device=device)
            learning = torch.as_tensor(learning_masks, device=device, dtype=torch.float32)
            validity = torch.as_tensor(np.asarray(transition_valid).reshape(-1),
                                       device=device, dtype=torch.float32)
            eligible = advantages[learning.bool()]
            if eligible.numel():
                advantages = (advantages - eligible.mean()) / eligible.std(
                    unbiased=False
                ).clamp_min(1e-6)
            model.train()
            metrics = []
            for _ in range(args.epochs):
                order = torch.randperm(len(acts), device=device)
                for indices in order.split(args.minibatch):
                    valid_count = validity[indices].sum().detach().clone()
                    if world > 1:
                        dist.all_reduce(valid_count)
                    if not valid_count:
                        continue
                    logits, predicted_value = wrapped({k: v[indices] for k, v in batch.items()})
                    distribution = Categorical(logits=logits)
                    new_logp = distribution.log_prob(acts[indices])
                    ratio = (new_logp - old_logp[indices]).exp()
                    surrogate = torch.minimum(
                        ratio * advantages[indices],
                        ratio.clamp(1 - args.clip, 1 + args.clip) * advantages[indices],
                    )
                    lm = learning[indices]
                    policy_loss = -(surrogate * lm).sum() / lm.sum().clamp_min(1)
                    vm = validity[indices]
                    value_loss = 0.5 * (
                        (predicted_value - targets[indices]).square() * vm
                    ).sum() / vm.sum().clamp_min(1)
                    entropy = (distribution.entropy() * lm).sum() / lm.sum().clamp_min(1)
                    loss = policy_loss + value_loss - args.entropy * entropy
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Non-finite PPO loss")
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    optimizer.step()
                    approx_kl = (
                        ((ratio - 1) - (new_logp - old_logp[indices])) * lm
                    ).sum() / lm.sum().clamp_min(1)
                    metrics.append(
                        [float(loss.detach()), float(entropy.detach()), float(approx_kl.detach())]
                    )
            stats = torch.tensor(
                [points, fouls, frames, truncations,
                 *(np.mean(metrics, axis=0) if metrics else [0., 0., 0.]), physical_strokes],
                dtype=torch.float64,
                device=device,
            )
            if world > 1:
                dist.all_reduce(stats)
                stats[4:7] /= world
            diagnostic_stats = torch.tensor(
                [
                    *foul_counts.values(),
                    nominal_fouls,
                    foul_fallbacks,
                    support_resamples,
                    support_adjustments,
                ],
                dtype=torch.int64,
                device=device,
            )
            if world > 1:
                dist.all_reduce(diagnostic_stats)
            opening_stats = torch.tensor(breakoff_stats.counts, dtype=torch.float64, device=device)
            if world > 1:
                dist.all_reduce(opening_stats)
            break_report = training_break_report(
                break_trackers, device=device, distributed=world > 1
            )
            identity_break_report = break_ledger.record(model_breaks, device=device, distributed=world > 1)
            shot_report = shot_stats.distributed_report(device, distributed=world > 1)
            reward_report = reward_stats.report()
            if world > 1:
                gathered = [None for _ in range(world)]
                dist.all_gather_object(gathered, reward_report)
                reward_report = {"by_rank": gathered}
            recovery_stats = torch.tensor(worker_recoveries, dtype=torch.int64, device=device)
            if world > 1:
                dist.all_reduce(recovery_stats)
            counts = np.asarray([o["candidate_mask"].sum() for o in records], dtype=float)
            availability = torch.tensor(
                [counts.sum(), np.log(counts).sum(), len(counts)],
                dtype=torch.float64,
                device=device,
            )
            if world > 1:
                dist.all_reduce(availability)
            last_completed_update = update
            last_completed_steps = (
                prior_steps + (update - first_update) * args.actors * args.rollout_steps * world
            )
            if rank == 0:
                row = {
                    "update": update,
                    "total_steps": prior_steps
                    + (update - first_update) * args.actors * args.rollout_steps * world,
                    "points": stats[0].item(),
                    "fouls": stats[1].item(),
                    "completed_frames": stats[2].item(),
                    "time_limit_truncations": stats[3].item(),
                    "loss": stats[4].item(),
                    "entropy": stats[5].item(),
                    "approx_kl": stats[6].item(),
                    "elapsed_seconds": time.perf_counter() - started,
                    "physical_strokes": int(stats[7]),
                    "referee_decisions": (args.actors * args.rollout_steps * world
                                          - int(stats[7]) - int(recovery_stats)),
                    "worker_recoveries": int(recovery_stats),
                    "foul_rate": stats[1].item() / max(1, stats[7].item()),
                    "foul_breakdown": dict(
                        zip(
                            FOUL_CATEGORIES, diagnostic_stats[: len(FOUL_CATEGORIES)].cpu().tolist()
                        )
                    ),
                    "nominal_fouls_selected": int(diagnostic_stats[-4]),
                    "foul_fallback_strokes": int(diagnostic_stats[-3]),
                    "support_resamples": int(diagnostic_stats[-2]),
                    "support_adjustments": int(diagnostic_stats[-1]),
                    "mean_valid_candidates": float(availability[0] / availability[2]),
                    "entropy_fraction": float(stats[5] / (availability[1] / availability[2]))
                    if availability[1] > 0
                    else 0.0,
                    "planning_version": PLANNING_VERSION,
                    "feature_version": FEATURE_VERSION,
                    "config_sha256": config_hash,
                    "run_dir": str(out),
                    **break_report,
                    **identity_break_report,
                    **shot_report,
                    "reward_components": reward_report,
                    "reward_version": reward_config.profile,
                    **BreakoffStats.report(opening_stats.cpu().tolist()),
                }
                append_jsonl(out / "metrics.jsonl", row)
                print(json.dumps(row), flush=True)
                if update % args.checkpoint_every == 0 or update == args.updates:
                    save_checkpoint(
                        out / "latest.pt",
                        model,
                        optimizer,
                        update,
                        config,
                        args.candidates,
                        extras={"total_steps": row["total_steps"]},
                    )
                    save_checkpoint(
                        out / f"snapshots/update_{update:06d}.pt",
                        model,
                        optimizer,
                        update,
                        config,
                        args.candidates,
                        extras={"total_steps": row["total_steps"]},
                    )
                if args.best_eval_every and update % args.best_eval_every == 0:
                    # latest.pt remains the PPO continuation checkpoint, whether
                    # best.pt is promoted or rejected; evaluation cannot roll back PPO.
                    candidate_path = out / "candidates" / f"update_{update:06d}.pt"
                    if update % args.checkpoint_every != 0 and update != args.updates:
                        save_checkpoint(
                            out / "latest.pt", model, optimizer, update, config,
                            args.candidates, extras={"total_steps": row["total_steps"]},
                        )
                    save_checkpoint(
                        candidate_path, model, optimizer, update, config,
                        args.candidates, extras={"total_steps": row["total_steps"]},
                    )
                    challenge(
                        out, candidate_path, update=update,
                        stage=args.best_eval_stage or args.stage,
                        config=args.config, frames=args.best_eval_frames,
                        max_strokes=args.max_strokes, candidates=args.candidates,
                        search_iterations=args.search_iterations,
                        seed=args.best_eval_seed + update * 97,
                        device=args.best_eval_device,
                        min_win_rate=args.best_min_win_rate,
                        min_paired_lower=args.best_min_paired_lower,
                        min_completed_pairs=args.best_min_completed_pairs,
                        max_incomplete_fraction=args.best_max_incomplete_fraction,
                        keep_candidates=args.best_keep_candidates,
                        ruleset=args.ruleset, noise=not args.no_randomization,
                        policy_risk_top_k=args.policy_risk_top_k,
                        policy_risk_samples=args.policy_risk_samples,
                        directed_safety=args.directed_safety,
                        simple_attack_priority=args.simple_attack_priority,
                        workers=args.best_eval_workers,
                        confirm_frames=args.best_eval_confirm_frames,
                        confirm_seed_offset=args.best_eval_confirm_seed_offset,
                        confirm_p_threshold=args.best_eval_confirm_p,
                    )
            # Other DDP ranks must not advance to the next update until rank 0
            # completes a potentially long physics evaluation.
            if world > 1 and args.best_eval_every and update % args.best_eval_every == 0:
                dist.barrier()
    except PhysicsWorkerError as error:
        if rank == 0:
            # The failed rollout has not reached optimisation. Save only the
            # completed updates, and fail the job visibly so it can be repaired.
            save_checkpoint(
                out / "emergency.pt",
                model,
                optimizer,
                last_completed_update,
                config,
                args.candidates,
                extras={
                    "total_steps": last_completed_steps,
                    "save_reason": "physics_worker_failure",
                },
            )
            write_json(
                out / "failure.json",
                {
                    "last_completed_update": last_completed_update,
                    "last_completed_steps": last_completed_steps,
                    "error": str(error),
                    "emergency_checkpoint": str((out / "emergency.pt").resolve()),
                },
            )
            print(f"Actor failed; completed updates saved to {out / 'emergency.pt'}", flush=True)
        raise
    finally:
        pool.close()
        if world > 1:
            dist.destroy_process_group()


def main():
    run(parser().parse_args())


if __name__ == "__main__":
    main()
