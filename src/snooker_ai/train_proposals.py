"""Train the continuous shot proposer from rated, legally executed demonstrations."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from .annotations import load_annotations
from .features import FEATURE_VERSION
from .model import Shot, State, TableConfig, physics_from_dict
from .route_quality import route_diagnostics
from .shot_proposals import (
    PROPOSAL_FORMAT, ShotProposalNetwork, layout_features, route_features, shot_parameters,
)


def demonstrations(records, min_rating):
    rows, families, accepted = [], set(), 0
    for row in records:
        rating = row.get("rating")
        if rating is None and row.get("candidate"):
            continue
        if (row.get("schema_version") != 1 or row.get("source") != "manual_simulated_stroke"
                or type(rating) is not int or not 0 <= rating <= 100):
            raise ValueError(f"Invalid annotation schema or rating for {row.get('id', '?')}")
        if rating < min_rating or row["foul_points"] or row["noise_enabled"]:
            continue
        state = State.from_dict(row["state"])
        shot = Shot(**row["executed_shot"])
        if state.cue_in_hand or state.pending_choices or shot.decision or shot.target_id not in state.legal_ids:
            continue
        feedback = row.get("manual_results") or {}
        if row["points"]:
            intent = "attack"
        elif shot.intent in ("attack", "bank", "multi_bank", "plant"):
            continue
        else:
            intent = "snooker" if shot.intent == "snooker" or feedback.get("snooker") == "success" else "safety"
        if feedback.get(intent) == "failure":
            continue
        table, physics = TableConfig(**row["table"]), physics_from_dict(row["physics"])
        state.validate(table, physics)
        shot.validate(physics)
        layout = layout_features(state, table, physics)
        observed = route_diagnostics(SimpleNamespace(**row["outcome"]), shot.target_id)
        pocket = observed["target_pocket_id"]
        pockets = (pocket, None) if intent == "attack" and pocket in table.pockets else (None,)
        for pocket_id in pockets:
            route, anchor = route_features(state, table, physics, shot.target_id, intent, pocket_id)
            rows.append((*layout, route, shot_parameters(shot, physics, anchor),
                         np.float32((max(rating, 1) / 100) ** 2 / len(pockets))))
            families.add((intent, pocket_id is not None))
        accepted += 1
    return rows, sorted(families, key=lambda pair: (pair[0], not pair[1])), accepted


def proposal_loss(logits, proposals, target, weights):
    # Geometry supplies an aim reference. Emphasize small angular deviations.
    scale = target.new_tensor([9, 9, 2, 1, 1, 1])
    errors = ((proposals - target[:, None]) ** 2 * scale).mean(dim=-1)
    closest = errors.detach().argmin(dim=1)
    regression = errors.gather(1, closest[:, None]).squeeze(1)
    assignment = F.cross_entropy(logits, closest, reduction="none")
    return ((regression + 0.03 * assignment) * weights).sum() / weights.sum()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path, help="Manual annotation directory or JSONL")
    parser.add_argument("--out", required=True, type=Path, help="New proposal checkpoint (.pt)")
    parser.add_argument("--min-rating", default=75, type=int)
    parser.add_argument("--epochs", default=40, type=int)
    parser.add_argument("--batch-size", default=64, type=int)
    parser.add_argument("--lr", default=1e-3, type=float)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", default=42, type=int)
    args = parser.parse_args(argv)
    if args.out.suffix != ".pt" or args.out.exists():
        parser.error("--out must be a new .pt path")
    if not 0 <= args.min_rating <= 100 or min(args.epochs, args.batch_size) < 1 or not (
            math.isfinite(args.lr) and args.lr > 0):
        parser.error("Invalid score threshold, epoch count, batch size or learning rate")
    torch.manual_seed(args.seed)
    rows, families, accepted = demonstrations(load_annotations(args.dataset), args.min_rating)
    if not rows:
        raise SystemExit("没有符合评分门槛且合法的试杆。此版提议器使用非手中球示范。")
    print(json.dumps({"accepted_strokes": accepted, "samples": len(rows), "families": families}), flush=True)
    data = TensorDataset(*(torch.from_numpy(np.stack(values)) for values in zip(*rows)))
    batches = DataLoader(data, batch_size=args.batch_size, shuffle=True)
    model = ShotProposalNetwork().to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    for epoch in range(args.epochs):
        total = 0.0
        for batch in batches:
            balls, masks, game, route, target, weights = (value.to(args.device) for value in batch)
            scores, proposals = model(balls, masks, game, route)
            loss = proposal_loss(scores, proposals, target, weights)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.detach()) * len(weights)
        print(json.dumps({"epoch": epoch + 1, "proposal_loss": total / len(data)}), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    reservation = args.out.with_name(args.out.name + ".lock")
    reservation.touch(exist_ok=False)
    try:
        if args.out.exists():
            parser.error("--out already exists")
        with TemporaryDirectory(dir=args.out.parent) as workspace:
            pending = Path(workspace) / args.out.name
            torch.save({"format": PROPOSAL_FORMAT, "feature_version": FEATURE_VERSION, "families": families,
                        "model": model.cpu().state_dict(), "accepted_strokes": accepted}, pending)
            pending.replace(args.out)
    finally:
        reservation.unlink()


if __name__ == "__main__":
    main()
