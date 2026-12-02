"""Off-policy candidate Double DQN; explicitly invoked remote training only."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import signal
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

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
    CandidateQNetwork,
    load_compatible_weights,
    save_checkpoint,
    to_torch,
)
from .q_learning import NStepAccumulator, ReplayBuffer, optimize_batch, pack_observation
from .match_metrics import TrainingShotMetrics
from .rules import FOUL_CATEGORIES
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
    "skills",
)


def parser():
    p = argparse.ArgumentParser(description="Candidate Double DQN with signed self-play replay")
    p.add_argument("--out", default="runs/double_q")
    p.add_argument("--config")
    p.add_argument("--stage", choices=STAGES, default="one_red")
    p.add_argument(
        "--updates", type=int, default=300, help="Absolute final update, including resume"
    )
    p.add_argument("--actors", type=int, default=2)
    p.add_argument("--rollout-steps", type=int, default=64)
    p.add_argument("--candidates", type=int, default=32)
    p.add_argument("--search-iterations", type=int, default=1)
    p.add_argument("--max-strokes", type=int, default=300)
    p.add_argument("--replay-capacity", type=int, default=10000)
    p.add_argument(
        "--learning-starts", type=int, default=512, help="Experiences before optimization"
    )
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--gradient-steps", type=int, default=16, help="Replay minibatches per update")
    p.add_argument(
        "--target-update-every", type=int, default=200, help="Optimizer steps, not updates"
    )
    p.add_argument(
        "--n-step",
        type=int,
        default=1,
        help="1 is the baseline; longer uncorrected off-policy returns can be biased",
    )
    p.add_argument("--per-alpha", type=float, default=0.6,
                   help="Prioritized replay exponent (0 = uniform)")
    p.add_argument("--per-beta", type=float, default=0.4,
                   help="Importance-sampling correction exponent")
    p.add_argument("--epsilon-start", type=float, default=0.4)
    p.add_argument("--epsilon-end", type=float, default=0.05)
    p.add_argument("--epsilon-decay-steps", type=int, default=20000)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--state-value-weight", type=float, default=0.1)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--checkpoint-every", type=int, default=10)
    p.add_argument("--resume", help="Double Q checkpoint only; PPO checkpoints are not Q values")
    p.add_argument("--reset-replay", action="store_true")
    p.add_argument(
        "--save-replay",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Store lossless compressed replay inside latest.pt, not each snapshot",
    )
    p.add_argument("--score-scenarios", type=float, default=0.4)
    p.add_argument("--fixed-start-layout", action="store_true", help="Use fixed regulation-style course starts")
    p.add_argument("--ruleset", choices=("standard", "six_red", "shootout"), default="standard")
    p.add_argument("--league", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--opponent-fraction", type=float, default=0.5)
    p.add_argument("--policy-risk-top-k", type=int, default=2)
    p.add_argument("--policy-risk-samples", type=int, default=2)
    p.add_argument("--no-randomization", action="store_true")
    p.add_argument("--simple-attack-priority", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--directed-safety", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--record-shots", action="store_true")
    p.add_argument("--trajectory-dt", type=float, default=0.05)
    p.add_argument("--best-eval-every", type=int, default=100)
    p.add_argument("--best-eval-frames", type=int, default=40)
    p.add_argument("--best-eval-stage", choices=STAGES)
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
    p.add_argument("--best-init", help="Optional PPO or Q baseline for independent matches")
    return p


def validate(args):
    positive = (
        args.updates,
        args.actors,
        args.rollout_steps,
        args.candidates,
        args.max_strokes,
        args.replay_capacity,
        args.learning_starts,
        args.batch_size,
        args.gradient_steps,
        args.target_update_every,
        args.n_step,
        args.epsilon_decay_steps,
        args.checkpoint_every,
        args.hidden,
        args.layers,
    )
    if min(positive) < 1 or args.hidden % 4 or args.search_iterations < 0:
        raise ValueError("Invalid network, search or training budget")
    if max(args.learning_starts, args.batch_size) > args.replay_capacity:
        raise ValueError("Replay capacity must cover learning-starts and batch-size")
    if not 0 <= args.epsilon_end <= args.epsilon_start <= 1:
        raise ValueError("Require 0 <= epsilon-end <= epsilon-start <= 1")
    if not 0 < args.gamma <= 1 or not args.lr > 0 or not args.max_grad_norm > 0:
        raise ValueError("Invalid learning rate, gamma or gradient bound")
    if not 0 <= args.per_alpha <= 1 or not 0 < args.per_beta <= 1:
        raise ValueError("PER alpha must be in [0,1] and beta in (0,1]")
    if not args.state_value_weight >= 0:
        raise ValueError("state-value-weight must be nonnegative")
    if not 0 <= args.score_scenarios <= 1 or not 0 <= args.opponent_fraction <= 1:
        raise ValueError("Invalid scenario or opponent fraction")
    if (
        min(
            args.policy_risk_top_k,
            args.policy_risk_samples,
            args.best_eval_every,
            args.best_keep_candidates,
        )
        < 0
    ):
        raise ValueError("Risk/evaluation budgets cannot be negative")
    if not 0.01 <= args.trajectory_dt <= 0.25:
        raise ValueError("Invalid trajectory-dt")
    if args.best_eval_every:
        if args.best_eval_frames < 2 or args.best_eval_frames % 2:
            raise ValueError("best-eval-frames must be even and >=2")
        if not 1 <= args.best_min_completed_pairs <= args.best_eval_frames // 2:
            raise ValueError("Not enough evaluation pairs")
        if any(
            not 0 <= v <= 1
            for v in (
                args.best_min_win_rate,
                args.best_min_paired_lower,
                args.best_max_incomplete_fraction,
            )
        ):
            raise ValueError("Invalid promotion thresholds")
        if args.best_eval_workers < 1:
            raise ValueError("best-eval-workers must be positive")
        if args.best_eval_confirm_frames < 0 or args.best_eval_confirm_frames % 2:
            raise ValueError("best-eval-confirm-frames must be even and nonnegative")
        if not 0 < args.best_eval_confirm_p <= 1:
            raise ValueError("best-eval-confirm-p must be in (0,1]")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError(
            "This replay learner uses one GPU process; increase --actors, not torchrun"
        )
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use remote GPU or --device cpu for a short check")


@contextmanager
def training_lock(out):
    """Do not let two submitted jobs overwrite one training run."""
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".q_training.lock").open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            if stream.seek(0, 2) == 0:
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise RuntimeError("Another learner is using this output directory") from error
        else:
            import fcntl

            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                raise RuntimeError("Another learner is using this output directory") from error
        try:
            yield
        finally:
            if os.name == "nt":
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def replay_signature(args, table, physics, uncertainty):
    from .tactical_planning import search_options
    from .selection_identity import candidate_source_identity, replay_source_identity
    # Stages may change for curriculum learning. Changes to feature shapes,
    # reward or action generation need an explicit fresh replay buffer.
    return {
        "planning_version": PLANNING_VERSION,
        "reward_config": asdict(load_reward_config(getattr(args, "config", None))),
        "tactical_search": search_options(load_config(getattr(args, "config", None))[3]),
        "feature_version": FEATURE_VERSION,
        "candidate_source_identity": candidate_source_identity(),
        "replay_source_identity": replay_source_identity(),
        "transition_semantics": "physical_state_no_teleport_recovery_gap_v2",
        "replay_priority_encoding": "raw_td_error_v2",
        "gamma": args.gamma,
        "n_step": args.n_step,
        "candidates": args.candidates,
        "search_iterations": args.search_iterations,
        "noise": not args.no_randomization,
        "ruleset": "six_red" if args.stage == "six_red_match" else args.ruleset,
        "fixed_start_layout": bool(getattr(args,"fixed_start_layout",False)),
        "policy_risk_top_k": args.policy_risk_top_k,
        "policy_risk_samples": args.policy_risk_samples,
        "directed_safety": args.directed_safety,
        "simple_attack_priority": args.simple_attack_priority,
        "table": asdict(table),
        "physics": asdict(physics),
        "uncertainty": asdict(uncertainty),
    }


def run(args):
    validate(args)
    with training_lock(Path(args.out)):
        return _run(args)


def _run(args):
    device = torch.device(args.device)
    # torch.device("cuda") has no index; set_device requires an explicit one.
    # Zero is relative to CUDA_VISIBLE_DEVICES, including Slurm's GPU mapping.
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", 0)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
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
    signature = replay_signature(args, table, physics, uncertainty)
    model = CandidateQNetwork(args.hidden, args.layers).to(device)
    target = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)
    replay = ReplayBuffer(args.replay_capacity, alpha=args.per_alpha)
    first_update = total_steps = gradient_steps = 0
    out = Path(args.out)
    if (out / "latest.pt").exists() and not args.resume:
        raise ValueError("Output already contains latest.pt; choose a new --out or use --resume")
    if args.resume:
        data = torch.load(args.resume, map_location=device, weights_only=True)
        migration = load_compatible_weights(model, data)
        if data["architecture"] != model.architecture:
            raise ValueError("Resume architecture changed")
        if not migration["optimizer_reset_required"]:
            optimizer.load_state_dict(data["optimizer"])
        else:
            print(json.dumps({"checkpoint_migration": migration}), flush=True)
        for group in optimizer.param_groups:
            group["lr"] = args.lr
        load_compatible_weights(target, {**data, "model": data["target_model"]})
        first_update, total_steps = int(data["update"]), int(data["total_steps"])
        gradient_steps = int(data["gradient_steps"])
        if data.get("replay_state") is not None and not args.reset_replay:
            if data.get("replay_signature") != signature:
                raise ValueError("Replay domain or planning version changed; use --reset-replay "
                                 "to retain network/optimizer/target weights with fresh experiences")
            replay.load_state_dict(data["replay_state"])
        elif not args.reset_replay:
            print(
                json.dumps(
                    {"resume_notice": "Checkpoint has no replay; refilling before learning"}
                ),
                flush=True,
            )
        if "sampling_rng" in data:
            rng.bit_generator.state = data["sampling_rng"]
        torch.set_rng_state(data["torch_rng"].cpu())
        if device.type == "cuda" and data.get("cuda_rng"):
            torch.cuda.set_rng_state_all([state.cpu() for state in data["cuda_rng"]])
        del data
    if args.updates <= first_update:
        raise ValueError(
            "--updates is the absolute final update and must exceed the resumed update"
        )
    config = dict(
        vars(args),
        planning_version=PLANNING_VERSION,
        world_size=1,
        algorithm=model.algorithm,
        architecture=model.architecture,
        table=asdict(table),
        physics=asdict(physics),
        uncertainty=asdict(uncertainty),
        reward=reward_config.profile,
        reward_config=asdict(reward_config),
        replay_semantics="signed minimax backup from each acting seat; stores actual actions",
        resume_semantics="weights, optimizer, target, replay and sampling RNG restored; actors restart",
    )
    write_json(out / "run_config.json", config)
    print(
        json.dumps(
            {
                "algorithm": model.algorithm,
                "parameters": sum(p.numel() for p in model.parameters()),
                "resume_update": first_update,
                "planning_version": PLANNING_VERSION,
                "directed_safety": args.directed_safety,
                "simple_attack_priority": args.simple_attack_priority,
                "replay_size": len(replay),
            }
        ),
        flush=True,
    )
    accumulators = [NStepAccumulator(args.n_step, args.gamma) for _ in range(args.actors)]

    def flush_pending():
        for accumulator in accumulators:
            for experience in accumulator.flush():
                replay.add(experience)

    def save(path, update, with_replay=False, reason=None):
        flush_pending()
        extras = {
            "total_steps": total_steps,
            "gradient_steps": gradient_steps,
            "target_model": target.state_dict(),
            "sampling_rng": rng.bit_generator.state,
            "replay_signature": signature,
            "replay_state": replay.state_dict() if with_replay and args.save_replay else None,
            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
            "save_reason": reason,
        }
        save_checkpoint(path, model, optimizer, update, config, args.candidates, extras)

    if args.best_eval_every and not (out / "best.pt").exists():
        baseline = args.best_init
        if baseline is None:
            baseline = out / "baselines" / f"update_{first_update:06d}.pt"
            save(baseline, first_update)
        initialize_best(out, baseline, first_update)
    stopping = [False]
    previous_handlers = {}
    for signum in (signal.SIGTERM, getattr(signal, "SIGUSR1", None)):
        if signum is not None:
            previous_handlers[signum] = signal.getsignal(signum)
            signal.signal(signum, lambda *_: stopping.__setitem__(0, True))
    pool = None
    completed_update = first_update
    started = time.perf_counter()
    try:
        pool = ActorPool(
            args.actors,
            tactical_search=search_options(search_config),
        reward_config=asdict(reward_config),
            seed=args.seed + total_steps * 17,
            stage=args.stage,
        fixed_start_layout=args.fixed_start_layout,
            max_candidates=args.candidates,
            max_strokes=args.max_strokes,
            table=table,
            physics=physics,
            uncertainty=uncertainty,
            domain_randomization=not args.no_randomization,
            search_iterations=args.search_iterations,
            diagnostics_dir=str((out / "failures" / "rank_0").resolve()),
            record_dir=str(out.resolve()),
            record_shots=args.record_shots,
            trajectory_dt=args.trajectory_dt,
            rank=0,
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
        observations = pool.reset()
        break_trackers = [BreakMetrics() for _ in range(args.actors)]
        model_breaks = [ModelBreaks() for _ in range(args.actors)]
        break_ledger = BreakLedger(out, first_update)
        packed = [pack_observation(obs) for obs in observations]
        for update in range(first_update + 1, args.updates + 1):
            points = fouls = frames = cuts = strokes = decisions = exploratory = 0
            breakoff_stats = BreakoffStats()
            reward_stats = RewardMetrics()
            shot_stats = TrainingShotMetrics()
            worker_recoveries = 0
            foul_counts = dict.fromkeys(FOUL_CATEGORIES, 0)
            for _ in range(args.rollout_steps):
                epsilon = args.epsilon_start + min(1, total_steps / args.epsilon_decay_steps) * (
                    args.epsilon_end - args.epsilon_start
                )
                model.eval()
                with torch.inference_mode():
                    q, _ = model(to_torch(stack_observations(observations), device))
                    actions = q.argmax(-1).cpu().numpy()
                for actor, obs in enumerate(observations):
                    if rng.random() < epsilon:
                        actions[actor] = rng.choice(np.flatnonzero(obs["candidate_mask"]))
                        exploratory += 1
                results = pool.step(actions)
                for actor, (following, final, reward, terminal, truncated, info) in enumerate(
                    results
                ):
                    break_trackers[actor].observe_info(info, terminal, truncated)
                    model_breaks[actor].observe_info(info, terminal, truncated, update=update-1)
                    reward_stats.observe(info)
                    shot_stats.observe(info)
                    if info.get("worker_recovered", False):
                        # No physical action/outcome was returned. Pending
                        # n-step paths cannot bootstrap into a fresh frame.
                        accumulators[actor].discard()
                        packed[actor] = pack_observation(following)
                        worker_recoveries += 1
                        continue
                    # final is PRE-RESET; following can already belong to a different frame.
                    bootstrap = None if terminal else pack_observation(final)
                    actual_action = int(info["actual_action"])
                    for experience in accumulators[actor].push(
                        packed[actor],
                        actual_action,
                        reward,
                        bootstrap,
                        terminal,
                        truncated,
                        info["turn_sign"],
                    ):
                        replay.add(experience)
                    packed[actor] = (
                        pack_observation(following) if terminal or truncated else bootstrap
                    )
                    points += info["points"]
                    breakoff_stats.observe(info)
                    fouls += bool(info["foul_points"])
                    frames += terminal
                    cuts += truncated
                    strokes += bool(info.get("is_stroke", True))
                    decisions += 1
                    if info.get("foul_category"):
                        foul_counts[info["foul_category"]] += 1
                observations = [result[0] for result in results]
                total_steps += len(results)
                if stopping[0]:
                    break
            metrics = []
            if len(replay) >= max(args.learning_starts, args.batch_size) and not stopping[0]:
                for _ in range(args.gradient_steps):
                    batch = replay.sample(
                        args.batch_size, rng, device, beta=args.per_beta
                    )
                    metrics.append(
                        optimize_batch(
                            model,
                            target,
                            optimizer,
                            batch,
                            args.state_value_weight,
                            args.max_grad_norm,
                            weights=batch["weights"],
                        )
                    )
                    replay.update_priorities(batch["indices"], metrics[-1]["td_errors"])
                    gradient_steps += 1
                    if gradient_steps % args.target_update_every == 0:
                        target.load_state_dict(model.state_dict())
                    if stopping[0]:
                        break
            completed_update = update
            row = {
                "update": update,
                "algorithm": model.algorithm,
                "total_steps": total_steps,
                "points": points,
                "fouls": fouls,
                "completed_frames": frames,
                "time_limit_truncations": cuts,
                "worker_recoveries": worker_recoveries,
                "physical_strokes": strokes,
                "referee_decisions": decisions - strokes,
                "foul_rate": fouls / max(1, strokes),
                "foul_breakdown": foul_counts,
                "epsilon": epsilon,
                "exploratory_actions": exploratory,
                "replay_size": len(replay),
                "gradient_steps": gradient_steps,
                "optimizer_batches_this_update": len(metrics),
                "warming_up": not metrics,
                "elapsed_seconds": time.perf_counter() - started,
                "planning_version": PLANNING_VERSION,
                "feature_version": FEATURE_VERSION,
                "config_sha256": config_hash,
                "run_dir": str(out),
                **training_break_report(break_trackers),
                **break_ledger.record(model_breaks),
                **shot_stats.report(),
                "reward_components": reward_stats.report(),
                "reward_version": reward_config.profile,
                **BreakoffStats.report(breakoff_stats.counts),
            }
            if metrics:
                row.update(
                    {
                        key: float(np.mean([item[key] for item in metrics]))
                        for key, value in metrics[0].items()
                        if isinstance(value, (int, float))
                    }
                )
            append_jsonl(out / "metrics.jsonl", row)
            print(json.dumps(row), flush=True)
            due_eval = args.best_eval_every and update % args.best_eval_every == 0
            if (
                update % args.checkpoint_every == 0
                or update == args.updates
                or due_eval
                or stopping[0]
            ):
                save(
                    out / "latest.pt",
                    update,
                    with_replay=True,
                    reason="signal" if stopping[0] else None,
                )
                save(out / f"snapshots/update_{update:06d}.pt", update)
            if due_eval and not stopping[0]:
                candidate = out / f"candidates/update_{update:06d}.pt"
                save(candidate, update)
                result = challenge(
                    out,
                    candidate,
                    update=update,
                    stage=args.best_eval_stage or args.stage,
                    config=args.config,
                    frames=args.best_eval_frames,
                    max_strokes=args.max_strokes,
                    candidates=args.candidates,
                    search_iterations=args.search_iterations,
                    seed=args.best_eval_seed + update * 97,
                    device=args.best_eval_device,
                    min_win_rate=args.best_min_win_rate,
                    min_paired_lower=args.best_min_paired_lower,
                    min_completed_pairs=args.best_min_completed_pairs,
                    max_incomplete_fraction=args.best_max_incomplete_fraction,
                    keep_candidates=args.best_keep_candidates,
                    ruleset=args.ruleset,
                    noise=not args.no_randomization,
                    policy_risk_top_k=args.policy_risk_top_k,
                    policy_risk_samples=args.policy_risk_samples,
                    directed_safety=args.directed_safety,
                    simple_attack_priority=args.simple_attack_priority,
                    workers=args.best_eval_workers,
                    confirm_frames=args.best_eval_confirm_frames,
                    confirm_seed_offset=args.best_eval_confirm_seed_offset,
                    confirm_p_threshold=args.best_eval_confirm_p,
                )
                if result.get("status") == "evaluation_error":
                    print(json.dumps({"evaluation_warning": result}), flush=True)
            if stopping[0]:
                print("Stop signal received; resumable latest.pt saved", flush=True)
                break
    except (PhysicsWorkerError, KeyboardInterrupt) as error:
        reason = (
            "physics_worker_failure"
            if isinstance(error, PhysicsWorkerError)
            else "keyboard_interrupt"
        )
        save(out / "emergency.pt", completed_update, with_replay=True, reason=reason)
        write_json(
            out / "failure.json",
            {
                "last_completed_update": completed_update,
                "total_steps": total_steps,
                "error": str(error),
                "emergency_checkpoint": str((out / "emergency.pt").resolve()),
            },
        )
        raise
    finally:
        if pool is not None:
            pool.close()
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)


def main():
    run(parser().parse_args())


if __name__ == "__main__":
    main()
