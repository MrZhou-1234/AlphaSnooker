"""Explicit version-2 checkpoint migration. The source is never overwritten."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .network import CandidateActorCritic, load_compatible_weights, save_checkpoint


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if Path(args.input).resolve() == Path(args.out).resolve():
        p.error("Use a new output path to preserve the source checkpoint")
    data = torch.load(args.input, map_location="cpu", weights_only=True)
    model = CandidateActorCritic(**data["architecture"])
    report = load_compatible_weights(model, data)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    save_checkpoint(
        args.out,
        model,
        optimizer,
        data.get("update", 0),
        data.get("config", {}),
        data["max_candidates"],
        {"migration": report, "total_steps": data.get("total_steps", 0)},
    )
    print(report)


if __name__ == "__main__":
    main()
