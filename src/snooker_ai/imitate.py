"""Offline supervised warm start from explicit expert state/shot examples."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .features import encode, stack_observations
from .model import SearchConfig, Shot, State, load_config
from .network import CandidateActorCritic, load_compatible_weights, save_checkpoint, to_torch
from .planner import Planner, shortlist_candidates


def prepare_example(example, planner, max_candidates):
    state = State.from_dict(example["state"])
    shot = Shot(**example["shot"])
    expert = planner.evaluate(state, shot)
    if expert is None or expert.transition.foul_points:
        raise ValueError("Expert example is not physically valid and legal")
    others = [c for c in planner.candidates(state) if c.shot != shot]
    candidates = [expert, *shortlist_candidates(others, max_candidates - 1)]
    observation = encode(state, candidates, planner.table, planner.physics, max_candidates)
    return observation, 0, example.get("outcome_value")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--checkpoint")
    p.add_argument("--config")
    p.add_argument("--device", default="cuda")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--candidates", type=int, default=32)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--layers", type=int, default=2)
    args = p.parse_args()
    torch.manual_seed(42)
    t, phys, u, _ = load_config(args.config)
    planner = Planner(t, phys, u, SearchConfig(max_candidates=args.candidates, cem_iterations=1))
    examples = [
        json.loads(line)
        for line in Path(args.dataset).read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    if not examples:
        raise ValueError("Dataset is empty")
    prepared = [prepare_example(e, planner, args.candidates) for e in examples]
    model = CandidateActorCritic(args.hidden, args.layers).to(args.device)
    if args.checkpoint:
        load_compatible_weights(
            model, torch.load(args.checkpoint, map_location=args.device, weights_only=True)
        )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    rng = np.random.default_rng(42)
    for epoch in range(args.epochs):
        losses = []
        for indexes in np.array_split(
            rng.permutation(len(prepared)), max(1, int(np.ceil(len(prepared) / args.batch_size)))
        ):
            batch = to_torch(stack_observations([prepared[i][0] for i in indexes]), args.device)
            logits, values = model(batch)
            loss = F.cross_entropy(
                logits, torch.zeros(len(indexes), device=args.device, dtype=torch.long)
            )
            labels = [
                (j, prepared[i][2]) for j, i in enumerate(indexes) if prepared[i][2] is not None
            ]
            if labels:
                ix = torch.tensor([j for j, _ in labels], device=args.device)
                target = torch.tensor(
                    [v for _, v in labels], device=args.device, dtype=values.dtype
                )
                loss = loss + 0.5 * (values[ix] - target).square().mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
            losses.append(float(loss.detach()))
        print(json.dumps({"epoch": epoch + 1, "loss": float(np.mean(losses))}), flush=True)
    save_checkpoint(
        args.out,
        model,
        optimizer,
        0,
        {"pretraining": "expert imitation", "examples": len(examples)},
        args.candidates,
    )


if __name__ == "__main__":
    main()
