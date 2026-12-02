from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution, least_squares

from .game_logic import trajectory_position
from .model import Shot, State, load_config, write_json
from .physics import PooltoolSimulator, SimulationFailure

BOUNDS = {
    "rolling_friction": (0.002, 0.04),
    "sliding_friction": (0.05, 0.5),
    "cushion_restitution": (0.4, 0.99),
    "cushion_friction": (0.03, 0.6),
    "ball_restitution": (0.7, 0.999),
    "ball_friction": (0.005, 0.15),
    "cue_end_mass": (0.001, 0.02),
    "spin_friction": (0.05, 1.2),
}
TABLE_BOUNDS = {
    "corner_pocket_width": (0.065, 0.11),
    "side_pocket_width": (0.07, 0.12),
    "corner_jaw_radius": (0.05, 0.15),
    "side_jaw_radius": (0.035, 0.09),
    "corner_pocket_angle": (0.0, 15.0),
    "side_pocket_angle": (0.0, 15.0),
    "corner_shelf_depth": (0.003, 0.03),
    "side_shelf_depth": (0.003, 0.025),
    "pocket_drop_clearance": (0.001, 0.02),
    "pocket_lip_restitution": (0.1, 0.9),
    "pocket_lip_friction": (0.05, 0.6),
}


def calibrate(
    dataset,
    output,
    config=None,
    parameters=("rolling_friction", "sliding_friction"),
    max_evaluations=100,
):
    table, physics, uncertainty, search = load_config(config)
    data = json.loads(Path(dataset).read_text(encoding="utf-8-sig"))
    trials = data["trials"]
    if not trials or not parameters or len(set(parameters)) != len(parameters):
        raise ValueError("Calibration requires nonempty trials and distinct parameters")
    bounds = BOUNDS | TABLE_BOUNDS
    if any(p not in bounds for p in parameters):
        raise ValueError(f"Supported calibration parameters: {list(bounds)}")
    prepared = []
    for trial in trials:
        state = State.from_dict(trial["state"])
        state.validate(table, physics)
        measurements = trial.get("observed_final_positions", {})
        potted = trial.get("observed_potted")
        paths = trial.get("observed_trajectories", {})
        if not measurements and potted is None and not paths:
            raise ValueError("Each trial needs positions, timed trajectories or observed_potted")
        for identity, path in paths.items():
            a = np.asarray(path, dtype=float)
            if (
                identity not in state.by_id
                or a.ndim != 2
                or a.shape[1] != 3
                or len(a) < 1
                or not np.isfinite(a).all()
                or a[0, 0] < 0
                or np.any(np.diff(a[:, 0]) <= 0)
            ):
                raise ValueError(
                    "Observed trajectories must be known ball IDs with increasing finite [time,x,y] samples"
                )
        if not set(measurements) <= set(state.by_id):
            raise ValueError("Measurements must name existing balls")
        if potted is not None and not set(potted) <= set(state.by_id):
            raise ValueError("Potted labels must name existing balls")
        if any(len(xy) != 2 or not np.isfinite(xy).all() for xy in measurements.values()):
            raise ValueError("Final position measurements must be finite xy pairs")
        prepared.append(
            (state, Shot(**trial["shot"]), measurements, potted, paths, trial.get("split", "train"))
        )
    if not any(t[5] == "train" for t in prepared):
        raise ValueError("At least one training calibration trial is required")

    def configs(x):
        changes = dict(zip(parameters, map(float, x)))
        fitted_table = replace(table, **{k: v for k, v in changes.items() if k in TABLE_BOUNDS})
        fitted_physics = replace(physics, **{k: v for k, v in changes.items() if k in BOUNDS})
        return fitted_table, fitted_physics

    def residuals(x, split="train"):
        t, p = configs(x)
        simulator = PooltoolSimulator(t, p)
        residual = []
        for state, shot, measurements, potted, paths, trial_split in prepared:
            if trial_split != split:
                continue
            try:
                outcome = simulator.simulate(state, shot, trajectories=bool(paths))
                for ball, xy in measurements.items():
                    # A measured on-table ball that is simulated into a pocket is
                    # a model mismatch, not an observation to silently discard.
                    predicted = outcome.final_positions.get(ball)
                    residual.extend(np.asarray(predicted) - xy if predicted else [1.0, 1.0])
                if potted is not None:
                    residual.extend(
                        float((i in outcome.potted) != (i in potted)) for i in state.by_id
                    )
                for identity, path in paths.items():
                    predicted = outcome.trajectories.get(identity, [])
                    for time, x, y in path:
                        xy = trajectory_position(predicted, time)
                        residual.extend(np.asarray(xy) - (x, y) if xy is not None else [1.0, 1.0])
            except (SimulationFailure, ValueError):
                residual.extend([1.0, 1.0] * len(measurements))
                if potted is not None:
                    residual.extend([1.0] * len(state.balls))
                residual.extend([1.0, 1.0] * sum(len(path) for path in paths.values()))
        return np.asarray(residual)

    x0 = [getattr(table if p in TABLE_BOUNDS else physics, p) for p in parameters]
    before = residuals(x0)
    discrete = any(p in TABLE_BOUNDS for p in parameters) or any(t[3] is not None for t in prepared)
    if discrete:
        population = max(5, 5 * len(parameters))
        if max_evaluations < population:
            raise ValueError(f"Pocket calibration needs at least {population} evaluations")
        result = differential_evolution(
            lambda x: float(np.mean(residuals(x) ** 2)),
            [bounds[p] for p in parameters],
            x0=x0,
            popsize=5,
            maxiter=max(0, max_evaluations // population - 1),
            polish=False,
            seed=42,
            updating="immediate",
        )
        jacobian_rank = None
    else:
        result = least_squares(
            residuals,
            x0,
            bounds=([bounds[p][0] for p in parameters], [bounds[p][1] for p in parameters]),
            loss="soft_l1",
            f_scale=0.002,
            max_nfev=max_evaluations,
            diff_step=0.002,
            x_scale="jac",
        )
        jacobian_rank = int(np.linalg.matrix_rank(result.jac))
    fitted_table, fitted = configs(result.x)
    write_json(
        output,
        {
            "table": asdict(fitted_table),
            "physics": asdict(fitted),
            "uncertainty": asdict(uncertainty),
            "search": asdict(search),
        },
    )
    report = {
        "optimizer_success": bool(result.success),
        "message": result.message,
        "evaluations": result.nfev,
        "trials": len(trials),
        "training_trials": sum(t[5] == "train" for t in prepared),
        "holdout_trials": sum(t[5] == "holdout" for t in prepared),
        "holdout_before_mean_squared_residual": float(np.mean(residuals(x0, "holdout") ** 2))
        if any(t[5] == "holdout" for t in prepared)
        else None,
        "holdout_after_mean_squared_residual": float(np.mean(residuals(result.x, "holdout") ** 2))
        if any(t[5] == "holdout" for t in prepared)
        else None,
        "identifiable": jacobian_rank == len(parameters) if jacobian_rank is not None else None,
        "objective": "mixed position/metre and pot-label mismatch residuals"
        if discrete
        else "position/metre residuals",
        "before_coordinate_rmse_m": None if discrete else float(np.sqrt(np.mean(before**2))),
        "after_coordinate_rmse_m": None if discrete else float(np.sqrt(np.mean(result.fun**2))),
        "before_mean_squared_residual": float(np.mean(before**2)),
        "after_mean_squared_residual": float(np.mean(residuals(result.x) ** 2)),
        "jacobian_rank": jacobian_rank,
        "optimizer": "differential_evolution" if discrete else "least_squares",
        "parameter_count": len(parameters),
        "parameters": {
            p: {"before": x, "after": float(y)} for p, x, y in zip(parameters, x0, result.x)
        },
        "note": "Use held-out real shots and varied spin/cushion/collision trials; low training residual alone is not validation.",
    }
    write_json(str(output) + ".report.json", report)
    return report
