"""Case-grouped calibration of simulator pot/contact diagnostics, never human skill.

Fit the feature model on train cases, a positive-slope Platt map on calibration
cases, and accept only on untouched holdout cases. The public probability API
fails closed on insufficient evidence, domain changes, or unsupported features.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from dataclasses import asdict, dataclass, is_dataclass, replace
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

SCHEMA_VERSION = "difficulty_calibration_v1"
FEATURE_SCHEMA = "phase12_corrected_geometry_v2"
OBJECTIVES = ("legal_pot", "legal_contact")
FEATURE_NAMES = (
    "heuristic_logit",
    "heuristic_known",
    "cue_distance",
    "object_distance",
    "object_distance_known",
    "cut_angle",
    "cut_known",
    "pocket_angle",
    "pocket_angle_known",
    "blocked",
    "cue_cushion",
    "restricted",
    "elevation",
    "speed",
    "speed_squared",
    "side",
    "abs_side",
    "top",
    "abs_top",
    "cue_cushion_first",
    "target_cushion_count",
    "target_jaw",
    "bank",
    "plant",
    "escape",
    "curve",
)
CODE_FILES = (
    "execution_units.py",
    "physics_probe.py",
    "shot_difficulty.py",
    "cueing.py",
    "physics.py",
    "pockets.py",
    "rules.py",
    "model.py",
    "table_geometry.py",
    "route_quality.py",
    "difficulty_calibration.py",
    "planner.py",
    "geometry.py",
    "features.py",
    "shot_quality.py",
    "tactical_routes.py",
    "tactical_planning.py",
    "candidate_risk.py",
    "cushion_shots.py",
)


def _plain(value):
    return asdict(value) if is_dataclass(value) else value


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _hash(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def make_domain(table, physics, uncertainty, ruleset="standard", extra=None):
    """Fingerprint the exact simulator/noise domain and corrected feature code."""
    directory = Path(__file__).parent
    codes = {
        name: hashlib.sha256((directory / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for name in CODE_FILES
    }
    versions = {"numpy": np.__version__}
    for name in ("pooltool-billiards", "scipy", "mujoco"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    result = {
        "feature_schema": FEATURE_SCHEMA,
        "table": _plain(table),
        "physics": _plain(physics),
        "uncertainty": _plain(uncertainty),
        "ruleset": ruleset,
        "code_hashes": codes,
        "dependency_versions": versions,
        "extra": extra or {},
    }
    # Canonical JSON also normalizes tuple/list differences after artifact IO.
    return json.loads(_canonical(result))


def nominal_row(
    case_id, candidate_id, objective, difficulty, shot, domain, group_id=None, route=None
):
    """Create fixed pre-execution features; append execution separately per trial.

    The difficulty must describe the nominal candidate, not its noisy trial.
    Mirrors or repeated identical geometry may supply a shared group_id.
    """
    difficulty = difficulty.to_dict() if hasattr(difficulty, "to_dict") else difficulty
    record = {
        "case_id": str(case_id),
        "group_id": str(group_id if group_id is not None else case_id),
        "candidate_id": str(candidate_id),
        "objective": objective,
        "difficulty": difficulty,
        "shot": _plain(shot),
        "route": route or {},
        "feature_schema": FEATURE_SCHEMA,
        "feature_timing": "nominal_pre_execution",
        "domain_hash": _hash(domain),
    }
    if objective not in OBJECTIVES:
        raise ValueError("Unknown calibration objective")
    normalized_features(record)
    return record


def normalized_features(record):
    """Return fixed, named pre-execution features including full stroke controls."""
    difficulty = record.get("difficulty") or {}
    features = difficulty.get("features", record.get("features", {}))
    shot, route = record["shot"], record.get("route") or {}

    def number(value):
        if value is None:
            return 0.0
        value = float(value)
        if not np.isfinite(value):
            raise ValueError("Non-finite calibration feature")
        return value

    heuristic = difficulty.get("heuristic_success_score", record.get("heuristic_success_score"))
    logit = (
        0.0
        if heuristic is None
        else float(
            np.log(
                np.clip(number(heuristic), 1e-4, 1 - 1e-4)
                / (1 - np.clip(number(heuristic), 1e-4, 1 - 1e-4))
            )
        )
    )
    for key in ("cue_speed_mps", "side", "top", "elevation_deg"):
        if key not in shot:
            raise ValueError(f"Missing nominal stroke parameter: {key}")
    speed, side, top = [number(shot[k]) for k in ("cue_speed_mps", "side", "top")]
    intent, technique = shot.get("intent", ""), shot.get("technique", "")
    values = [
        logit,
        heuristic is not None,
        number(features.get("cue_distance_m")) / 3,
        number(features.get("object_distance_m")) / 3,
        features.get("object_distance_m") is not None,
        number(features.get("cut_angle_deg")) / 90,
        features.get("cut_angle_deg") is not None,
        number(features.get("pocket_angle_deg")) / 90,
        features.get("pocket_angle_deg") is not None,
        number(features.get("blocked")),
        number(features.get("cue_cushion")),
        number(features.get("restricted")),
        number(shot["elevation_deg"]) / 25,
        speed / 3,
        speed * speed / 9,
        side,
        abs(side),
        top,
        abs(top),
        bool(route.get("cue_cushion_before_first_ball")),
        number(route.get("target_cushion_count")) / 4,
        bool(route.get("target_jaw_before_pot")),
        intent in {"bank", "multi_bank"},
        intent == "plant",
        intent in {"escape", "multi_escape"},
        technique in {"swerve", "masse"},
    ]
    result = np.asarray(values, dtype=float)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite calibration feature vector")
    return result


def _label(record):
    execution = record["execution"]
    failed = execution.get("simulation_error", False)
    if not isinstance(failed, bool):
        raise ValueError("simulation_error must be a boolean")
    if failed:
        label = 0
    else:
        points, fouls = execution["points"], execution["foul_points"]
        if not all(
            isinstance(v, (int, float)) and np.isfinite(v) and v >= 0 for v in (points, fouls)
        ):
            raise ValueError("Invalid execution points/foul_points")
        if record["objective"] == "legal_pot":
            label = int(points > 0 and fouls == 0)
        else:
            contacts = execution["first_contacts"]
            if not isinstance(contacts, (list, tuple)) or not all(
                isinstance(c, str) for c in contacts
            ):
                raise ValueError("first_contacts must be a list of ball ids")
            label = int(bool(contacts) and fouls == 0)
    if "label" in record and record["label"] != label:
        raise ValueError("Provided label contradicts raw execution; refusing changed labels")
    return label


def _prepare(records, domain):
    if domain.get("feature_schema") != FEATURE_SCHEMA:
        raise ValueError("Incorrect feature schema; re-extract corrected nominal features")
    fingerprint = _hash(domain)
    prepared, known, cases = [], {}, {}
    for row in records:
        if (
            row.get("feature_schema") != FEATURE_SCHEMA
            or row.get("feature_timing") != "nominal_pre_execution"
        ):
            raise ValueError("Only corrected nominal pre-execution features are accepted")
        diagnostic = row.get("difficulty") or {}
        features = diagnostic.get("features", row.get("features", {}))
        if not all(
            key in features
            for key in ("cue_distance_source", "object_distance_source", "cue_position_m")
        ):
            raise ValueError(
                "Old geometry features must be re-extracted with the corrected estimator"
            )
        if row.get("domain_hash") != fingerprint:
            raise ValueError("Calibration records mix simulator/uncertainty/code domains")
        if (
            row.get("objective") not in OBJECTIVES
            or not row.get("case_id")
            or not row.get("candidate_id")
        ):
            raise ValueError("case_id, candidate_id and a supported objective are required")
        group = str(row.get("group_id", row["case_id"]))
        previous = cases.setdefault(str(row["case_id"]), group)
        if previous != group:
            raise ValueError("A case was assigned to multiple groups")
        vector = normalized_features(row)
        key = (str(row["case_id"]), str(row["candidate_id"]), row["objective"])
        if key in known and not np.array_equal(known[key], vector):
            raise ValueError(
                "Candidate features changed across noisy trials; possible label leakage"
            )
        known[key] = vector
        prepared.append((row, group, vector, _label(row)))
    return prepared


def split_groups(groups, seed=734219):
    groups = sorted(set(groups))
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    n = max(1, int(np.ceil(len(groups) * 0.2)))
    return {"holdout": groups[:n], "calibration": groups[n : 2 * n], "train": groups[2 * n :]}


@dataclass(frozen=True)
class Gates:
    min_train_cases: int = 20
    min_calibration_cases: int = 10
    min_holdout_cases: int = 10
    max_ece: float = 0.10
    max_ece_upper95: float = 0.15
    min_brier_improvement: float = 0.0001

    def __post_init__(self):
        if min(self.min_train_cases, self.min_calibration_cases, self.min_holdout_cases) < 10:
            raise ValueError("At least ten independent cases per partition are required")
        if not 0 < self.max_ece <= self.max_ece_upper95 <= 0.2:
            raise ValueError("Invalid calibration error gates")
        if self.min_brier_improvement < 1e-6:
            raise ValueError("Brier improvement must exceed numerical roundoff")


def _weights(groups):
    unique, counts = np.unique(groups, return_counts=True)
    size = dict(zip(unique, counts))
    weights = np.array([1 / size[g] for g in groups])
    return weights / weights.sum()


def _logistic(x, y, weights, penalty=0.02, positive=False):
    """Regularized weighted logistic regression; no holdout data are used."""

    def objective(parameters):
        z = x @ parameters[:-1] + parameters[-1]
        loss = np.sum(weights * (np.logaddexp(0, z) - y * z))
        regularization = penalty * np.square(parameters[:-1]).sum() / 2
        residual = weights * (expit(z) - y)
        gradient = np.r_[x.T @ residual + penalty * parameters[:-1], residual.sum()]
        return loss + regularization, gradient

    bounds = (
        [(0, 30)] * x.shape[1] + [(-20, 20)] if positive else [(-30, 30)] * x.shape[1] + [(-20, 20)]
    )
    result = minimize(
        objective, np.zeros(x.shape[1] + 1), jac=True, method="L-BFGS-B", bounds=bounds
    )
    return result.x, bool(result.success and np.isfinite(result.fun))


def _metrics(y, probability, groups, bins=10):
    w = _weights(groups)
    probability = np.clip(probability, 1e-6, 1 - 1e-6)
    brier = float(w @ np.square(probability - y))
    loss = float(w @ (-y * np.log(probability) - (1 - y) * np.log(1 - probability)))
    ece, reliability = 0.0, []
    for index in range(bins):
        mask = (probability >= index / bins) & (probability < (index + 1) / bins)
        if mask.any():
            weight = float(w[mask].sum())
            predicted = float(w[mask] @ probability[mask] / weight)
            observed = float(w[mask] @ y[mask] / weight)
            ece += weight * abs(predicted - observed)
            reliability.append(
                {"bin": index, "weight": weight, "prediction": predicted, "observed": observed}
            )
    return {"brier": brier, "logloss": loss, "ece": ece, "reliability": reliability}


def _assessment(y, prediction, groups, constant, bootstrap, seed):
    model, baseline = (
        _metrics(y, prediction, groups),
        _metrics(y, np.full(len(y), constant), groups),
    )
    unique = sorted(set(groups))
    rows = [np.flatnonzero(groups == group) for group in unique]
    rng = np.random.default_rng(seed)
    improvements, eces = [], []
    for _ in range(bootstrap):
        indices, ids = [], []
        for occurrence, group in enumerate(rng.integers(0, len(rows), len(rows))):
            indices.extend(rows[group])
            ids.extend([str(occurrence)] * len(rows[group]))
        index, labels = np.array(indices, int), np.array(ids)
        estimated = _metrics(y[index], prediction[index], labels)
        reference = _metrics(y[index], np.full(len(index), constant), labels)
        improvements.append(reference["brier"] - estimated["brier"])
        eces.append(estimated["ece"])
    return {
        "model": model,
        "constant_baseline": baseline,
        "constant_probability": constant,
        "brier_improvement": baseline["brier"] - model["brier"],
        "brier_improvement_case_bootstrap95": np.quantile(improvements, [0.025, 0.975]).tolist(),
        "ece_case_bootstrap95": np.quantile(eces, [0.025, 0.975]).tolist(),
        "cases": len(unique),
        "trials": len(y),
        "bootstrap_samples": bootstrap,
        "unit": "case-balanced metrics; bootstrap resamples independent case groups",
    }


def _raw_probability(model, x):
    standardized = (x - np.array(model["mean"])) / np.array(model["scale"])
    raw = standardized @ np.array(model["weights"]) + model["bias"]
    return expit(model["platt_scale"] * raw + model["platt_bias"])


def _support(model, x):
    bounds = np.array([model["feature_ranges"][name] for name in FEATURE_NAMES])
    tolerance = 1e-7 * np.maximum(1, np.max(np.abs(bounds), axis=1))
    return np.all((x >= bounds[:, 0] - tolerance) & (x <= bounds[:, 1] + tolerance), axis=-1)


def fit(records, domain=None, seed=734219, bootstrap=1000, gates=None):
    """Return a diagnostic artifact even when evidence is insufficient; never relax gates."""
    records = list(records)
    if domain is None:
        raise ValueError("The exact simulator/uncertainty domain is required")
    if bootstrap < 200:
        raise ValueError("Use at least 200 case-bootstrap replicates")
    gates = gates or Gates()
    prepared = _prepare(records, domain)
    split = split_groups([r[1] for r in prepared], seed)
    artifact = {
        "schema_version": SCHEMA_VERSION,
        "feature_schema": FEATURE_SCHEMA,
        "feature_names": list(FEATURE_NAMES),
        "domain": domain,
        "domain_hash": _hash(domain),
        "split_seed": seed,
        "split_groups": split,
        "gates": asdict(gates),
        "models": {},
        "dataset_hash": _hash(records),
        "label_definition": {
            "legal_pot": "points > 0 and no foul and no simulation error",
            "legal_contact": "nonempty actual first_contacts and no foul and no simulation error",
        },
        "scope": "Only this simulator, uncertainty distribution, rules and observed feature support; not real-table probability.",
    }
    for objective in OBJECTIVES:
        data = [r for r in prepared if r[0]["objective"] == objective]
        partitions = {
            name: [r for r in data if r[1] in set(groups)] for name, groups in split.items()
        }
        counts = {name: len({r[1] for r in rows}) for name, rows in partitions.items()}
        reasons = [
            f"insufficient_{name}_cases"
            for name in partitions
            if counts[name] < getattr(gates, f"min_{name}_cases")
        ]
        reasons += [
            f"single_class_{name}"
            for name, rows in partitions.items()
            if len({r[3] for r in rows}) < 2
        ]
        model = {
            "status": "not_ready",
            "reasons": reasons,
            "case_counts": counts,
            "partition_trials": {name: len(rows) for name, rows in partitions.items()},
            "partition_successes": {
                name: sum(r[3] for r in rows) for name, rows in partitions.items()
            },
            "simulation_errors": sum(bool(r[0]["execution"].get("simulation_error")) for r in data),
        }
        artifact["models"][objective] = model
        if reasons:
            continue
        train, calibration, holdout = [
            partitions[key] for key in ("train", "calibration", "holdout")
        ]
        x = np.stack([r[2] for r in train])
        y = np.array([r[3] for r in train], float)
        weights = _weights(np.array([r[1] for r in train]))
        mean = weights @ x
        scale = np.sqrt(weights @ np.square(x - mean))
        scale[scale < 1e-8] = 1.0
        parameters, success = _logistic((x - mean) / scale, y, weights)
        cx = np.stack([r[2] for r in calibration])
        cy = np.array([r[3] for r in calibration], float)
        logits = (cx - mean) / scale @ parameters[:-1] + parameters[-1]
        platt, calibrated = _logistic(
            logits[:, None],
            cy,
            _weights(np.array([r[1] for r in calibration])),
            penalty=0.001,
            positive=True,
        )
        model.update(
            mean=mean.tolist(),
            scale=scale.tolist(),
            weights=parameters[:-1].tolist(),
            bias=float(parameters[-1]),
            platt_scale=float(platt[0]),
            platt_bias=float(platt[1]),
            feature_ranges={
                name: [float(x[:, i].min()), float(x[:, i].max())]
                for i, name in enumerate(FEATURE_NAMES)
            },
        )
        tx = np.stack([r[2] for r in holdout])
        ty = np.array([r[3] for r in holdout], float)
        report = _assessment(
            ty,
            _raw_probability(model, tx),
            np.array([r[1] for r in holdout]),
            float(weights @ y),
            bootstrap,
            seed + 1,
        )
        report["feature_support_fraction"] = float(_support(model, tx).mean())
        reasons += [] if success and calibrated else ["optimizer_failed"]
        if report["brier_improvement_case_bootstrap95"][0] <= gates.min_brier_improvement:
            reasons.append("brier_improvement_not_established")
        if report["model"]["logloss"] > report["constant_baseline"]["logloss"] + 1e-10:
            reasons.append("logloss_worse_than_constant")
        if (
            report["model"]["ece"] > gates.max_ece
            or report["ece_case_bootstrap95"][1] > gates.max_ece_upper95
        ):
            reasons.append("calibration_error_above_gate")
        model.update(status="not_ready" if reasons else "ready", reasons=reasons, holdout=report)
    ready = sum(model["status"] == "ready" for model in artifact["models"].values())
    artifact["status"] = (
        "ready" if ready == len(OBJECTIVES) else "partial" if ready else "not_ready"
    )
    return artifact


def probability(artifact, record, domain):
    """Return None outside the validated objective/domain/feature support."""
    if (
        artifact.get("schema_version") != SCHEMA_VERSION
        or artifact.get("feature_names") != list(FEATURE_NAMES)
        or _hash(domain) != artifact.get("domain_hash")
        or _hash(artifact.get("domain")) != artifact.get("domain_hash")
        or record.get("domain_hash") != artifact.get("domain_hash")
        or record.get("feature_schema") != FEATURE_SCHEMA
        or record.get("feature_timing") != "nominal_pre_execution"
    ):
        return None
    model = artifact.get("models", {}).get(record.get("objective"), {})
    if model.get("status") != "ready":
        return None
    try:
        vector = normalized_features(record)
    except (TypeError, ValueError, KeyError):
        return None
    if not _support(model, vector):
        return None
    return float(_raw_probability(model, vector))


def calibrate_result(result, shot, route, artifact, domain):
    """Attach a validated simulator probability without changing candidate ranking.

    Unknown objectives, stale domains, not-ready models, and unsupported feature
    ranges preserve None. The heuristic remains available in its original field.
    """
    estimate = None
    if result.objective in OBJECTIVES:
        row = nominal_row(
            "__inference__", "candidate", result.objective, result, shot, domain, route=route
        )
        estimate = probability(artifact, row, domain)
    features = dict(result.features)
    features["calibration_status"] = (
        "validated_simulator" if estimate is not None else "not_ready_or_out_of_scope"
    )
    features["calibration_domain_hash"] = artifact.get("domain_hash")
    features["calibration_scope"] = artifact.get("scope")
    return replace(
        result,
        success_probability=estimate,
        calibrated=estimate is not None,
        difficulty=1 - estimate if estimate is not None else result.difficulty,
        features=features,
    )


def evaluate(artifact, records, domain, bootstrap=1000, seed=734220):
    if _hash(domain) != artifact.get("domain_hash"):
        raise ValueError("Evaluation domain differs from fitted simulator/uncertainty domain")
    if bootstrap < 200:
        raise ValueError("Use at least 200 case-bootstrap replicates")
    data = _prepare(list(records), domain)
    forbidden = set(artifact["split_groups"]["train"]) | set(
        artifact["split_groups"]["calibration"]
    )
    if any(r[1] in forbidden for r in data):
        raise ValueError("Evaluation includes training/calibration case groups")
    reports = {}
    for objective, model in artifact["models"].items():
        rows = [r for r in data if r[0]["objective"] == objective]
        if not rows or "weights" not in model:
            reports[objective] = {
                "status": "not_ready",
                "reason": "no_fitted_model_or_evaluation_data",
            }
            continue
        x = np.stack([r[2] for r in rows])
        y = np.array([r[3] for r in rows], float)
        reports[objective] = _assessment(
            y,
            _raw_probability(model, x),
            np.array([r[1] for r in rows]),
            model["holdout"]["constant_probability"],
            bootstrap,
            seed,
        )
        reports[objective]["model_status"] = model["status"]
        reports[objective]["feature_support_fraction"] = float(_support(model, x).mean())
    return {
        "reports": reports,
        "scope": "Independent evaluation only; never updates the fitted model or readiness gates.",
    }


def _read_records(path):
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("fit", "evaluate"):
        p = commands.add_parser(name)
        p.add_argument("--records", required=True)
        p.add_argument("--domain", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--seed", type=int, default=734219)
        p.add_argument("--bootstrap", type=int, default=1000)
        if name == "evaluate":
            p.add_argument("--model", required=True)
    args = parser.parse_args()
    target = Path(args.out)
    if target.exists():
        raise FileExistsError("Preserve previous calibration artifacts; choose a new output")
    domain = json.loads(Path(args.domain).read_text(encoding="utf-8-sig"))
    records = _read_records(args.records)
    result = (
        fit(records, domain, args.seed, args.bootstrap)
        if args.command == "fit"
        else evaluate(
            json.loads(Path(args.model).read_text(encoding="utf-8-sig")),
            records,
            domain,
            args.bootstrap,
            args.seed,
        )
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(
        json.dumps(
            {"output": str(target), "status": result.get("status", "evaluated")}, ensure_ascii=False
        )
    )


if __name__ == "__main__":
    main()
