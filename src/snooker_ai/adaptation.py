"""Measured execution errors and bounded online physics identification.

These tools consume observations, never the simulator's hidden randomized truth.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from .calibrate import BOUNDS
from .game_logic import trajectory_position
from .model import Shot, State, UncertaintyConfig, load_config, write_json
from .physics import PooltoolSimulator, SimulationFailure


def fit_execution_errors(samples, base=UncertaintyConfig()):
    if len(samples) < 6:
        raise ValueError("At least six measured intended/executed stroke pairs are required")
    errors = []
    for pair in samples:
        a, b = Shot(**pair["intended"]), Shot(**pair["executed"])
        if a.cue_speed_mps <= 0:
            raise ValueError("Intended cue speed must be positive")
        errors.append(
            [
                ((b.phi_deg - a.phi_deg + 180) % 360) - 180,
                b.cue_speed_mps / a.cue_speed_mps - 1,
                b.side - a.side,
                b.top - a.top,
                b.elevation_deg - a.elevation_deg,
            ]
        )
    errors = np.asarray(errors, float)
    if not np.isfinite(errors).all():
        raise ValueError("Measured errors must be finite")
    covariance = np.cov(errors, rowvar=False) + np.eye(5) * 1e-12
    return replace(
        base,
        # This fitter's input vector is degrees / relative cue speed / a,b.
        # Explicitly label its legacy units; it is not the bounded V5 profile.
        execution_model="legacy",
        execution_bias=tuple(errors.mean(0)),
        execution_covariance=tuple(map(tuple, covariance)),
    )


def fuse_views(observations, max_mahalanobis=16.0):
    """Fuse independent, already calibrated views. Keep disagreements for review."""
    groups = {}
    for view in observations:
        for ball in view["balls"]:
            groups.setdefault(ball["id"], []).append(ball)
    result = []
    review = []
    for identity, balls in groups.items():
        colours = {b["colour"] for b in balls}
        if len(colours) != 1:
            review.append("colour_conflict_" + identity)
            continue
        covariances = [np.asarray(b.get("covariance") or np.eye(2) * 1e-6, float) for b in balls]
        if any(
            c.shape != (2, 2) or not np.isfinite(c).all() or np.linalg.eigvalsh(c).min() <= 0
            for c in covariances
        ):
            raise ValueError("View covariance must be positive definite")
        precision = [np.linalg.inv(c) for c in covariances]
        cov = np.linalg.inv(sum(precision))
        means = [np.array((b["x"], b["y"])) for b in balls]
        mean = cov @ sum(p @ m for p, m in zip(precision, means))
        if any(
            float((m - mean) @ np.linalg.solve(c + cov, m - mean)) > max_mahalanobis
            for m, c in zip(means, covariances)
        ):
            review.append("view_conflict_" + identity)
        result.append(
            {
                "id": identity,
                "colour": balls[0]["colour"],
                "x": float(mean[0]),
                "y": float(mean[1]),
                "covariance": cov.tolist(),
                "confidence": min(b.get("confidence", 1.0) for b in balls),
            }
        )
    return {
        "balls": result,
        "needs_review": bool(review),
        "review_reasons": review,
        "missing_ids": [],
    }


class OnlinePhysicsEstimator:
    def __init__(
        self,
        table,
        physics,
        parameters=("rolling_friction", "sliding_friction"),
        measurement_std=0.001,
        process_std=0.0001,
    ):
        if not parameters or any(p not in BOUNDS for p in parameters):
            raise ValueError("Use supported global physics parameters")
        if min(measurement_std, process_std) <= 0:
            raise ValueError("Estimator uncertainties must be positive")
        self.table, self.physics, self.parameters = table, physics, tuple(parameters)
        self.measurement_std, self.process_std = measurement_std, process_std
        self.covariance = np.eye(len(parameters)) * 0.002**2
        self.updates = 0

    def update(self, trial):
        state = State.from_dict(trial["state"])
        shot = Shot(**trial["shot"])
        observed = []
        keys = []
        for identity, xy in sorted(trial.get("observed_final_positions", {}).items()):
            keys.append((identity, None))
            observed.extend(xy)
        for identity, path in sorted(trial.get("observed_trajectories", {}).items()):
            for t, x, y in path:
                keys.append((identity, t))
                observed.extend((x, y))
        y = np.asarray(observed, float)
        if not len(y) or not np.isfinite(y).all():
            raise ValueError("Finite measured coordinates are required")

        def predict(parameters):
            p = replace(self.physics, **dict(zip(self.parameters, parameters)))
            out = PooltoolSimulator(self.table, p).simulate(
                state, shot, trajectories=any(t is not None for _, t in keys)
            )
            values = []
            for identity, time in keys:
                xy = (
                    out.final_positions.get(identity)
                    if time is None
                    else trajectory_position(out.trajectories.get(identity, []), time)
                )
                if xy is None:
                    raise ValueError("Measured ball has no corresponding predicted state")
                values.extend(xy)
            return np.asarray(values)

        x = np.array([getattr(self.physics, p) for p in self.parameters])
        base = predict(x)
        columns = []
        for i, p in enumerate(self.parameters):
            step = max(abs(x[i]) * 0.001, 1e-6)
            hi = x.copy()
            lo = x.copy()
            hi[i] = min(BOUNDS[p][1], x[i] + step)
            lo[i] = max(BOUNDS[p][0], x[i] - step)
            columns.append((predict(hi) - predict(lo)) / (hi[i] - lo[i]))
        h = np.column_stack(columns)
        rank = int(np.linalg.matrix_rank(h))
        prior = self.covariance + np.eye(len(x)) * self.process_std**2
        gain = np.linalg.solve(
            h @ prior @ h.T + np.eye(len(y)) * self.measurement_std**2, h @ prior
        ).T
        proposed = x + gain @ (y - base)
        proposed = np.array([np.clip(v, *BOUNDS[p]) for p, v in zip(self.parameters, proposed)])
        accepted = False
        full_step = proposed - x
        step_scale = 1.0
        for _ in range(8):
            proposed = x + step_scale * full_step
            try:
                accepted = float(np.mean((predict(proposed) - y) ** 2)) < float(
                    np.mean((base - y) ** 2)
                )
            except (SimulationFailure, ValueError):
                accepted = False
            if accepted:
                break
            step_scale *= 0.5
        if accepted:
            self.physics = replace(self.physics, **dict(zip(self.parameters, map(float, proposed))))
            # Joseph form preserves positive semidefiniteness under roundoff.
            gain *= step_scale
            a = np.eye(len(x)) - gain @ h
            self.covariance = a @ prior @ a.T + gain @ gain.T * self.measurement_std**2
            self.updates += 1
        return {
            "accepted": accepted,
            "jacobian_rank": rank,
            "parameter_count": len(x),
            "before_rmse_m": float(np.sqrt(np.mean((base - y) ** 2))),
            "after_rmse_m": float(
                np.sqrt(np.mean((predict(proposed if accepted else x) - y) ** 2))
            ),
            "updates": self.updates,
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("execution", "physics"))
    p.add_argument("--records", required=True)
    p.add_argument("--config")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    table, physics, uncertainty, search = load_config(args.config)
    trials = [
        json.loads(line)
        for line in Path(args.records).read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    report = []
    if args.command == "execution":
        uncertainty = fit_execution_errors(trials, uncertainty)
    else:
        estimator = OnlinePhysicsEstimator(table, physics)
        for trial in trials:
            report.append(estimator.update(trial))
        physics = estimator.physics
    write_json(
        args.out,
        {
            "table": asdict(table),
            "physics": asdict(physics),
            "uncertainty": asdict(uncertainty),
            "search": asdict(search),
        },
    )
    write_json(
        str(args.out) + ".report.json",
        {"observations": len(trials), "updates": report, "source": "measured observation inputs"},
    )


if __name__ == "__main__":
    main()
