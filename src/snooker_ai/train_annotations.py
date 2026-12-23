"""Warm-start candidate ranking from same-position human stroke preferences."""
from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch.nn import functional as F

from .annotations import load_annotations
from .features import encode, stack_observations
from .model import SearchConfig, Shot, State, TableConfig, UncertaintyConfig, physics_from_dict
from .network import CandidateActorCritic, CandidateQNetwork, load_compatible_weights, save_checkpoint, to_torch
from .planner import Planner


def prepare_preferences(records, min_gap):
    groups = defaultdict(lambda: defaultdict(list))
    ignored = 0
    for row in records:
        rating = row.get("rating")
        if rating is None and row.get("candidate"):
            ignored += 1
            continue
        if (row.get("schema_version") != 1 or row.get("source") != "manual_simulated_stroke"
                or type(rating) is not int or not 0 <= rating <= 100):
            raise ValueError(f"Invalid annotation schema or rating for {row.get('id', '?')}")
        if row["foul_points"] or row["noise_enabled"]:
            ignored += 1
            continue
        shot = Shot(**row["shot"])
        if shot.decision:
            ignored += 1
            continue
        state = {**row["state"], "balls": sorted(row["state"]["balls"], key=lambda ball: ball["id"])}
        identity = json.dumps([state, row["table"], row["physics"], row["uncertainty"]],
                              sort_keys=True, allow_nan=False)
        groups[identity][shot].append(rating)

    samples, pairs = [], []
    usable_positions = 0
    for identity, ratings in groups.items():
        if len(ratings) < 2 or max(map(mean, ratings.values())) - min(map(mean, ratings.values())) < min_gap:
            continue
        state_data, table_data, physics_data, uncertainty_data = json.loads(identity)
        state = State.from_dict(state_data)
        table, physics = TableConfig(**table_data), physics_from_dict(physics_data)
        state.validate(table, physics)
        planner = Planner(table, physics, UncertaintyConfig(**uncertainty_data), SearchConfig.quick())
        evaluated = []
        for shot, scores in ratings.items():
            candidate = planner.evaluate(state, shot)
            if candidate is None or candidate.transition.foul_points:
                ignored += len(scores)
                continue
            evaluated.append((len(samples), mean(scores)))
            samples.append(encode(state, [candidate], table, physics, 1))
        previous = len(pairs)
        for (high, upper), (low, lower) in combinations(sorted(evaluated, key=lambda item: -item[1]), 2):
            if upper - lower >= min_gap:
                pairs.append((high, low, (upper - lower) / 100))
        usable_positions += len(pairs) > previous
    return samples, pairs, {"positions": len(groups), "usable_positions": usable_positions,
                            "preference_pairs": len(pairs), "ignored_annotations": ignored}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path, help="Annotation directory or JSONL export")
    parser.add_argument("--out", required=True, type=Path, help="New .pt checkpoint path")
    parser.add_argument("--checkpoint", type=Path, help="Optional existing PPO or Candidate Double Q checkpoint")
    parser.add_argument("--algorithm", choices=("ppo", "candidate_double_q"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--min-score-gap", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if (args.epochs < 1 or args.batch_size < 1 or not 1 <= args.min_score_gap <= 100
            or not np.isfinite(args.lr) or args.lr <= 0):
        parser.error("Epochs, batch size, score gap and learning rate must be positive")
    if args.out.suffix != ".pt" or args.out.exists():
        parser.error("--out must be a new .pt path")
    torch.manual_seed(args.seed)
    metadata = None
    if args.checkpoint:
        metadata = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    algorithm = metadata.get("algorithm", "ppo") if metadata else args.algorithm or "ppo"
    if args.algorithm and args.algorithm != algorithm:
        parser.error("--algorithm does not match the source checkpoint")
    networks = {"ppo": CandidateActorCritic, "candidate_double_q": CandidateQNetwork}
    if algorithm not in networks:
        parser.error(f"Unsupported model algorithm {algorithm}")
    model = networks[algorithm](**(metadata["architecture"] if metadata else {})).to(args.device)
    if metadata:
        load_compatible_weights(model, metadata)
    samples, pairs, stats = prepare_preferences(load_annotations(args.dataset), args.min_score_gap)
    if not pairs:
        raise SystemExit("没有可训练的偏好对。请在同一球形标注至少两种合法杆法，并给出有差别的评分。")
    print(json.dumps(stats), flush=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    rng = np.random.default_rng(args.seed)
    for epoch in range(args.epochs):
        losses = []
        for indexes in np.array_split(rng.permutation(len(pairs)), (len(pairs) + args.batch_size - 1) // args.batch_size):
            batch = [pairs[i] for i in indexes]
            obs = to_torch(stack_observations([samples[i] for a, b, _ in batch for i in (a, b)]), args.device)
            logits, _ = model(obs)
            ranks = logits.reshape(-1, 2)
            weights = torch.tensor([weight for _, _, weight in batch], device=args.device, dtype=ranks.dtype)
            loss = (F.softplus(ranks[:, 1] - ranks[:, 0]) * weights).sum() / weights.sum()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
            losses.append(loss.detach().item())
        print(json.dumps({"epoch": epoch + 1, "pairwise_loss": mean(losses)}), flush=True)
    config = {"pretraining": "human_stroke_preference", "source_update": metadata.get("update") if metadata else None,
              "epochs": args.epochs, "min_score_gap": args.min_score_gap, **stats}
    extras = {"total_steps": 0}
    if algorithm == "candidate_double_q":
        extras.update(target_model=model.state_dict(), gradient_steps=0, replay_state=None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    reservation = args.out.with_name(args.out.name + ".lock")
    with reservation.open("x", encoding="ascii"):
        pass
    try:
        if args.out.exists():
            parser.error("--out already exists")
        save_checkpoint(args.out, model, optimizer, 0, config,
                        int(metadata["max_candidates"]) if metadata else 32, extras=extras)
    finally:
        reservation.unlink()


if __name__ == "__main__":
    main()
