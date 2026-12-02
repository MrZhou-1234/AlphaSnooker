"""Fit a held-out, frame-grouped calibration for learned state values."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .model import write_json


@dataclass(frozen=True)
class ValueCalibration:
    scale: float
    bias: float

    def probability(self, value):
        return expit(self.scale * np.asarray(value) + self.bias)


def fit(records):
    groups = sorted({str(r["frame_id"]) for r in records})
    if len(groups) < 10:
        raise ValueError(
            "Use at least 10 independent labelled frames; shots within a frame are not independent"
        )
    rng = np.random.default_rng(734219)
    rng.shuffle(groups)
    holdout = set(groups[: max(2, len(groups) // 5)])
    train = [r for r in records if str(r["frame_id"]) not in holdout]
    test = [r for r in records if str(r["frame_id"]) in holdout]
    x = np.array([r["value"] for r in train])
    y = np.array([r["won"] for r in train], float)
    if not np.isfinite(x).all() or not set(y) <= {0, 1} or len(set(y)) < 2:
        raise ValueError("Finite values and wins/losses are required")
    result = minimize(
        lambda a: (
            np.mean(np.logaddexp(0, np.exp(a[0]) * x + a[1]) - y * (np.exp(a[0]) * x + a[1]))
            + 0.0001 * np.square(a).sum()
        ),
        [0.0, 0.0],
        bounds=[(-6, 6), (-10, 10)],
    )
    cal = ValueCalibration(float(np.exp(result.x[0])), float(result.x[1]))
    prediction = cal.probability([r["value"] for r in test])
    labels = np.array([r["won"] for r in test], float)
    bins = []
    for low in np.linspace(0, 0.9, 10):
        mask = (prediction >= low) & (prediction < (low + 0.1 if low < 0.9 else 1.00001))
        if mask.any():
            bins.append(
                {
                    "samples": int(mask.sum()),
                    "predicted": float(prediction[mask].mean()),
                    "won": float(labels[mask].mean()),
                }
            )
    return cal, {
        "train_frames": len(groups) - len(holdout),
        "holdout_frames": len(holdout),
        "holdout_samples": len(test),
        "brier_score": float(np.mean((prediction - labels) ** 2)),
        "ece": sum(b["samples"] * abs(b["predicted"] - b["won"]) for b in bins) / len(test),
        "bins": bins,
        "optimizer_success": bool(result.success),
        "scope": "Only valid for the opponents, rules and table domain represented in the labelled data.",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--checkpoint")
    p.add_argument("--checkpoint-out")
    args = p.parse_args()
    records = [
        json.loads(line)
        for line in Path(args.records).read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    calibration, report = fit(records)
    write_json(args.out, {"calibration": asdict(calibration), "validation": report})
    if args.checkpoint or args.checkpoint_out:
        if not args.checkpoint or not args.checkpoint_out:
            p.error("Specify both --checkpoint and --checkpoint-out")
        if Path(args.checkpoint).resolve() == Path(args.checkpoint_out).resolve():
            p.error("Preserve the original checkpoint with a new output path")
        import torch

        data = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        data["value_calibration"] = asdict(calibration)
        data["value_calibration_validation"] = report
        Path(args.checkpoint_out).parent.mkdir(parents=True, exist_ok=True)
        torch.save(data, args.checkpoint_out)


if __name__ == "__main__":
    main()
