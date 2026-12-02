"""Tag-free runtime calibration with a frozen model and a separate blind test.

Only nominal features are predictors. Setup tags are evaluation strata, never
inputs. Existing inspected pools are development data. JSON artifacts contain
no executable estimator objects. Predictions remain diagnostic, not rewards.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.special import expit

from . import difficulty_calibration as dc
from .geometry import path_clear
from .model import State, TableConfig, PhysicsConfig
from .recording import atomic_json

SCHEMA = "runtime_context_calibration_v2"
PHYSICAL_CODE = (
    "physics.py",
    "pockets.py",
    "rules.py",
    "cueing.py",
    "table_geometry.py",
    "model.py",
    "physics_probe.py",
)
REGIMES = ("in_hand", "cue_first", "crowded", "bank", "jaw", "blocked", "open")
CONTEXT_NAMES = (
    "ball_count",
    "red_count",
    "legal_count",
    "visible_fraction",
    "cue_in_hand",
    "cue_rail_gap",
    "target_rail_gap",
    "target_neighbours",
    "clearance",
    "nominal_legal_contact",
    "nominal_legal_pot",
    "nominal_known",
)
FEATURE_NAMES = (
    *dc.FEATURE_NAMES,
    *CONTEXT_NAMES,
    *("regime_" + x for x in REGIMES),
    "crowded_cue_distance",
    "crowded_speed",
    "crowded_blocked",
    "crowded_nominal_fail",
    "cue_first_distance",
    "cue_first_speed",
    "jaw_speed",
    "bank_speed",
    "distance_product",
    "speed_object_distance",
    "energy_per_distance",
    "elevated_restriction",
    "probe_known",
    "probe_contact_logit",
    "probe_score_logit",
    "probe_error_rate",
)


def physical_signature(domain):
    # Unused optional backends do not change the active simulator's labels.
    versions = dict(domain["dependency_versions"])
    backend = domain["physics"].get("backend", "pooltool")
    if backend == "pooltool":
        versions.pop("mujoco", None)
    # The MuJoCo adapter still uses pooltool table geometry, so its domain
    # must retain both backend dependency versions.
    return dc._hash(
        {key: domain[key] for key in ("table", "physics", "uncertainty", "ruleset")}
        | {
            "dependency_versions": versions,
            "physical_code": {key: domain["code_hashes"][key] for key in PHYSICAL_CODE},
        }
    )


def grouped_assessment(y, prediction, groups, constant, bootstrap, seed):
    """Exact group-bootstrap sufficient statistics; no repeated trial copying."""
    y = np.asarray(y, float)
    prediction = np.clip(np.asarray(prediction, float), 1e-6, 1 - 1e-6)
    unique, inverse = np.unique(groups, return_inverse=True)
    n = len(unique)
    counts = np.bincount(inverse)
    if not n:
        raise ValueError("No independent groups")
    brier = np.bincount(inverse, weights=(prediction - y) ** 2) / counts
    baseline = np.bincount(inverse, weights=(constant - y) ** 2) / counts
    bins = np.minimum((prediction * 10).astype(int), 9)
    residual = np.zeros((n, 10))
    np.add.at(residual, (inverse, bins), (prediction - y) / counts[inverse])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n, size=(bootstrap, n))
    multiplicity = np.zeros((bootstrap, n))
    np.add.at(multiplicity, (np.repeat(np.arange(bootstrap), n), draws.reshape(-1)), 1)
    eces = np.abs(multiplicity @ residual).sum(axis=1) / n
    improvements = multiplicity @ (baseline - brier) / n
    return {
        "model": dc._metrics(y, prediction, groups),
        "constant_baseline": dc._metrics(y, np.full(len(y), constant), groups),
        "constant_probability": constant,
        "brier_improvement": float((baseline - brier).mean()),
        "brier_improvement_case_bootstrap95": np.quantile(improvements, [0.025, 0.975]).tolist(),
        "ece_case_bootstrap95": np.quantile(eces, [0.025, 0.975]).tolist(),
        "cases": n,
        "trials": len(y),
        "bootstrap_samples": bootstrap,
        "unit": "case-balanced metrics; exact independent group bootstrap using sufficient statistics",
    }


def context(state, shot, table, physics, nominal=None, route=None):
    """Available before execution in both real Planner and offline collection."""
    route = route or {}
    nominal = nominal or {}
    position = getattr(shot, "cue_position", None)
    cue = np.asarray(
        position if state.cue_in_hand and position is not None else state.cue.xy, float
    )
    target = state.by_id.get(shot.target_id)
    legal = [b for b in state.balls if b.id in state.legal_ids]
    visible = sum(path_clear(state, cue, b.xy, {"cue", b.id}, physics.radius) for b in legal)
    gap = lambda xy: max(0.0, min(xy[0], table.width - xy[0], xy[1], table.length - xy[1]))
    known = bool(nominal) and not nominal.get("simulation_error", False)
    contact = known and bool(nominal.get("first_contacts")) and not nominal.get("foul_points")
    return dict(
        zip(
            CONTEXT_NAMES,
            [
                len(state.balls) / 22,
                sum(b.colour == "red" for b in state.balls) / 15,
                len(legal) / 15,
                visible / max(1, len(legal)),
                float(state.cue_in_hand),
                gap(cue) / 0.5,
                gap(target.xy) / 0.5 if target else 0.0,
                sum(
                    np.linalg.norm(b.xy - target.xy) < 0.20
                    for b in state.balls
                    if target and b.id not in ("cue", target.id)
                )
                / 8
                if target
                else 0.0,
                float(state.phase == "clearance"),
                float(contact),
                float(known and nominal.get("points", 0) > 0 and not nominal.get("foul_points")),
                float(known),
            ],
        )
    )


def regime(row):
    c = row["runtime_context"]
    r = row.get("route") or {}
    f = (row.get("difficulty") or {}).get("features", {})
    if c["cue_in_hand"]:
        return "in_hand"
    if r.get("cue_cushion_before_first_ball"):
        return "cue_first"
    if c["red_count"] >= 6 / 15:
        return "crowded"
    if r.get("target_rail_before_pot"):
        return "bank"
    if r.get("target_jaw_before_pot"):
        return "jaw"
    if r.get("target_cushion_count") or r.get("target_cushion_before_pot"):
        return "bank"
    if f.get("blocked"):
        return "blocked"
    return "open"


def vector(row):
    base = dc.normalized_features(row).copy()
    c = row["runtime_context"]
    kind = regime(row)
    # Proposal intent and legacy post-simulation intent use different labels.
    # A physical contact diagnostic is invariant to either naming convention.
    base[22] = float(bool((row.get("route") or {}).get("target_rail_before_pot")))
    values = [float(c[name]) for name in CONTEXT_NAMES]
    d = float(base[2])
    speed = float(base[13])
    blocked = float(base[9])
    from .physics_probe import validate

    probe = row.get("physics_probe")
    known = validate(probe)

    def logit(k):
        q = (probe[k] + 0.5) / (probe["samples"] + 1) if known else 0.5
        return np.log(q / (1 - q))

    x = np.r_[
        base,
        values,
        [float(kind == name) for name in REGIMES],
        float(kind == "crowded") * np.array([d, speed, blocked, 1 - c["nominal_legal_contact"]]),
        float(kind == "cue_first") * np.array([d, speed]),
        float(kind == "jaw") * speed,
        float(kind == "bank") * speed,
        base[2] * base[3],
        speed * base[3],
        speed * speed / max(0.05, base[2] + base[3]),
        base[11] * base[12],
        float(known),
        logit("contact"),
        logit("score"),
        probe["errors"] / probe["samples"] if known else 0.0,
    ]
    if len(x) != len(FEATURE_NAMES) or not np.isfinite(x).all():
        raise ValueError("Invalid runtime feature vector")
    return x


def read_pool(directory):
    directory = Path(directory)
    domain = json.loads((directory / "domain.json").read_text())
    manifest = json.loads((directory / "manifest.json").read_text())
    cases = {c["id"]: c for c in manifest["cases"]}
    table = TableConfig(**domain["table"])
    physics = PhysicsConfig(**domain["physics"])
    from .robustness_data import make_shot

    prepared = []
    context_cache = {}
    for line in (directory / "records.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("domain_hash") != dc._hash(domain):
            raise ValueError("Mixed raw data domain")
        case = cases[row["case_id"]]
        state = State.from_dict(case["state"])
        key = (row["case_id"], row["candidate_id"])
        if key not in context_cache:
            context_cache[key] = context(
                state, make_shot(row["shot"]), table, physics, row.get("nominal"), row.get("route")
            )
        row["runtime_context"] = context_cache[key]
        prepared.append(row)
    # Validate raw labels rather than trusting a prior fitted score.
    dc._prepare(prepared, domain)
    return prepared, domain


def supported_regimes(rows):
    counts = {kind: len({r["group_id"] for r in rows if regime(r) == kind}) for kind in REGIMES}
    supported = [kind for kind, n in counts.items() if n >= 30]
    return sorted(supported)


def fit_model(rows, penalty):
    # Candidate repetitions have identical predictors. Their fractional label
    # and summed case weight are sufficient statistics for Bernoulli fitting.
    grouped = {}
    for row in rows:
        grouped.setdefault((row["group_id"], row["candidate_id"]), []).append(row)
    batches = list(grouped.values())
    totals = Counter(r["group_id"] for r in rows)
    x = np.stack([vector(batch[0]) for batch in batches])
    y = np.array([np.mean([dc._label(r) for r in batch]) for batch in batches])
    w = np.array([len(batch) / totals[batch[0]["group_id"]] / len(totals) for batch in batches])
    mean = w @ x
    scale = np.sqrt(w @ np.square(x - mean))
    scale[scale < 1e-8] = 1
    if isinstance(penalty, str):
        from sklearn.ensemble import RandomForestRegressor

        # Aggregate noisy repetitions before fitting a tree. Geometry groups,
        # not repeats, are the CV units and the weighting units.
        gx = x
        gy = y
        gw = w * len(w)
        forest = RandomForestRegressor(
            n_estimators=128,
            max_depth=int(penalty.split("_")[-1]),
            min_samples_leaf=12,
            max_features=1.0,
            random_state=734219,
            n_jobs=1,
        )
        forest.fit(gx, gy, sample_weight=gw)
        trees = []
        for estimator in forest.estimators_:
            tree = estimator.tree_
            trees.append(
                {
                    "left": tree.children_left.tolist(),
                    "right": tree.children_right.tolist(),
                    "feature": tree.feature.tolist(),
                    "threshold": tree.threshold.tolist(),
                    "value": tree.value[:, 0, 0].tolist(),
                }
            )
        model = {
            "estimator": "forest",
            "trees": trees,
            "constant": float(w @ y),
            "ranges": np.c_[x.min(axis=0), x.max(axis=0)].tolist(),
            "regimes": supported_regimes(rows),
        }
        np.testing.assert_allclose(
            expit(raw(model, gx)),
            np.clip(forest.predict(gx), 1e-6, 1 - 1e-6),
            atol=1e-10,
            rtol=1e-10,
        )
        return model
    parameters, success = dc._logistic((x - mean) / scale, y, w, penalty=penalty)
    if not success:
        raise RuntimeError("Calibration optimizer failed")
    return {
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "weights": parameters[:-1].tolist(),
        "bias": float(parameters[-1]),
        "constant": float(w @ y),
        "ranges": np.c_[x.min(axis=0), x.max(axis=0)].tolist(),
        "regimes": supported_regimes(rows),
    }


def raw(model, x):
    if model.get("estimator") == "forest":
        values = np.asarray(x, dtype=np.float32)
        single = values.ndim == 1
        values = np.atleast_2d(values)
        total = np.zeros(len(values))
        index = np.arange(len(values))
        for tree in model["trees"]:
            node = np.zeros(len(values), int)
            left = np.asarray(tree["left"])
            right = np.asarray(tree["right"])
            feature = np.asarray(tree["feature"])
            threshold = np.asarray(tree["threshold"])
            while True:
                active = left[node] >= 0
                if not active.any():
                    break
                ids = index[active]
                n = node[active]
                node[active] = np.where(values[ids, feature[n]] <= threshold[n], left[n], right[n])
            total += np.asarray(tree["value"])[node]
        q = np.clip(total / len(model["trees"]), 1e-6, 1 - 1e-6)
        z = np.log(q / (1 - q))
        return z[0] if single else z
    return (x - np.asarray(model["mean"])) / np.asarray(model["scale"]) @ np.asarray(
        model["weights"]
    ) + model["bias"]


def infer(model, row, *, calibrated=True):
    x = vector(row)
    q = float(raw(model, x))
    if calibrated:
        q = (
            model["platt_scale"] * q
            + model["platt_bias"]
            + model.get("regime_bias", {}).get(regime(row), 0.0)
        )
    bounds = np.asarray(model["ranges"])
    tol = 1e-7 * np.maximum(1, np.max(abs(bounds), axis=1))
    # A fixed 5% extension is an operational domain, itself tested blindly.
    # It never hides out-of-range requests from the all-request metrics.
    padding = 0.05 * (bounds[:, 1] - bounds[:, 0])
    supported = regime(row) in model["regimes"] and bool(
        np.all((x >= bounds[:, 0] - tol - padding) & (x <= bounds[:, 1] + tol + padding))
    )
    if model.get("probe_protocol"):
        from .physics_probe import validate

        probe = row.get("physics_probe")
        limits = model["control_limits"]
        shot = row["shot"]
        # Local sampled physics remains informative outside a training geometry
        # bounding box. Admit only the predeclared physical control envelope,
        # represented runtime regimes, and complete error-free probes.
        supported = (
            regime(row) in model["regimes"]
            and validate(probe)
            and probe["errors"] == 0
            and 0 < shot["cue_speed_mps"] <= limits["max_cue_speed"]
            and np.hypot(shot["side"], shot["top"]) <= limits["max_tip_offset"] + 1e-9
            and 0 <= shot["elevation_deg"] <= limits["max_elevation_deg"]
        )
    return float(expit(q)), supported


def fit_development(rows, domain, seed=2026110141):
    from .physics_probe import PROBE_SCHEMA, validate

    if not all(validate(r.get("physics_probe")) for r in rows):
        raise ValueError("V2 fitting requires independent pre-execution physics probes")
    groups = sorted({r["group_id"] for r in rows})
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    calibration = set(groups[: len(groups) // 4])
    train_groups = [g for g in groups if g not in calibration]
    folds = {group: i % 4 for i, group in enumerate(train_groups)}
    artifact = {
        "schema_version": SCHEMA,
        "feature_names": list(FEATURE_NAMES),
        "physical_signature": physical_signature(domain),
        "domain": domain,
        "seed": seed,
        "development_groups": groups,
        "calibration_groups": sorted(calibration),
        "evaluation_tags_are_predictors": False,
        "models": {},
        "status": "frozen_not_blind_validated",
        "gates": {
            "max_ece": 0.10,
            "max_ece_upper95": 0.15,
            "min_support_coverage": 0.95,
            "min_cases_per_stratum": 30,
        },
        "scope": "nominal-runtime context, same simulator/noise domain, diagnostic only",
        "implementation_sha256": hashlib.sha256(
            Path(__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
    }
    for objective in dc.OBJECTIVES:
        rs = [r for r in rows if r["objective"] == objective]
        tr = [r for r in rs if r["group_id"] not in calibration]
        ca = [r for r in rs if r["group_id"] in calibration]
        candidates = []
        for penalty in (0.003, 0.03, 0.3, "forest_6", "forest_10"):
            losses = []
            for fold in range(4):
                learn = [r for r in tr if folds[r["group_id"]] != fold]
                test = [r for r in tr if folds[r["group_id"]] == fold]
                m = fit_model(learn, penalty)
                p = expit(raw(m, np.stack([vector(r) for r in test])))
                y = np.array([dc._label(r) for r in test], float)
                losses.append(dc._metrics(y, p, np.array([r["group_id"] for r in test]))["logloss"])
            candidates.append({"penalty": penalty, "group_cv_logloss": float(np.mean(losses))})
        best = min(candidates, key=lambda c: c["group_cv_logloss"])
        m = fit_model(tr, best["penalty"])
        m["probe_protocol"] = PROBE_SCHEMA
        m["control_limits"] = {
            k: domain["physics"][k]
            for k in ("max_cue_speed", "max_tip_offset", "max_elevation_deg")
        }
        logits = raw(m, np.stack([vector(r) for r in ca]))
        y = np.array([dc._label(r) for r in ca], float)
        # Shrunk, runtime-observable regime offsets; no dataset tags.
        cx = np.c_[logits, [[float(regime(r) == kind) for kind in REGIMES] for r in ca]]
        platt, ok = dc._logistic(
            cx, y, dc._weights(np.array([r["group_id"] for r in ca])), penalty=0.01, positive=False
        )
        ok = ok and platt[0] >= 0
        if not ok:
            raise RuntimeError("Platt fit failed")
        m.update(
            platt_scale=float(platt[0]),
            platt_bias=float(platt[-1]),
            regime_bias={kind: float(platt[1 + i]) for i, kind in enumerate(REGIMES)},
            selection=candidates,
            selected_penalty=best["penalty"],
            train_cases=len({r["group_id"] for r in tr}),
            calibration_cases=len({r["group_id"] for r in ca}),
        )
        artifact["models"][objective] = m
    return artifact


def evaluate_blind(artifact, rows, domain, bootstrap=1000, seed=2026110147):
    if artifact["physical_signature"] != physical_signature(domain):
        raise ValueError("Physics/noise domain changed")
    if set(artifact["development_groups"]) & {r["group_id"] for r in rows}:
        raise ValueError("Blind geometry overlaps development")
    if bootstrap < 200:
        raise ValueError("At least 200 geometry-bootstrap samples required")
    reports = {}
    predictions = []
    all_reasons = []
    gates = artifact["gates"]
    tags = sorted({tag for r in rows for tag in r.get("setup_tags", [])})
    for objective, model in artifact["models"].items():
        subset = [r for r in rows if r["objective"] == objective]
        strata = {}
        cache = {}

        def prediction(row):
            key = (row["case_id"], row["candidate_id"])
            if key not in cache:
                cache[key] = infer(model, row)
            return cache[key]

        for name, items in [
            ("all", subset),
            *[(tag, [r for r in subset if tag in r.get("setup_tags", [])]) for tag in tags],
        ]:
            if not items:
                strata[name] = {
                    "status": "unsupported_no_data",
                    "requests": 0,
                    "independent_cases": 0,
                }
                continue
            p, support = zip(*(prediction(r) for r in items))
            y = np.array([dc._label(r) for r in items], float)
            groups = np.array([r["group_id"] for r in items])
            report = grouped_assessment(y, np.array(p), groups, model["constant"], bootstrap, seed)
            coverage = float(np.mean(support))
            reasons = []
            unsupported_scope = name != "all" and not any(support)
            if report["cases"] < gates["min_cases_per_stratum"]:
                reasons.append("insufficient_independent_cases")
            if (
                report["model"]["ece"] > gates["max_ece"]
                or report["ece_case_bootstrap95"][1] > gates["max_ece_upper95"]
            ):
                reasons.append("ece_above_gate")
            if coverage < gates["min_support_coverage"]:
                reasons.append("coverage_below_gate")
            if name == "all" and report["brier_improvement_case_bootstrap95"][0] <= 0:
                reasons.append("brier_improvement_unproven")
            usable = np.asarray(support, bool)
            # Abstention is honest, but cannot turn a missing required stratum
            # into a successful complete calibration acceptance.
            report.update(
                status="unsupported_scope"
                if unsupported_scope
                else "failed"
                if reasons
                else "passed",
                reasons=reasons,
                requests=len(items),
                available_predictions=int(usable.sum()),
                none_count=int((~usable).sum()),
                support_coverage=coverage,
                none_reasons={"out_of_feature_or_regime_support": int((~usable).sum())},
                supported_metrics=dc._metrics(y[usable], np.array(p)[usable], groups[usable])
                if usable.any()
                else None,
            )
            strata[name] = report
            if reasons:
                all_reasons.append(objective + "/" + name + ":" + ",".join(reasons))
        for r in subset:
            q, supported = prediction(r)
            predictions.append(
                {
                    "case_id": r["case_id"],
                    "group_id": r["group_id"],
                    "candidate_id": r["candidate_id"],
                    "trial": r["trial"],
                    "objective": objective,
                    "evaluation_tags": r.get("setup_tags", []),
                    "regime": regime(r),
                    "probability": q if supported else None,
                    "diagnostic_probability_including_out_of_support": q,
                    "label": dc._label(r),
                    "unsupported_reason": None if supported else "out_of_feature_or_regime_support",
                }
            )
        reports[objective] = strata
    return {
        "schema_version": SCHEMA,
        "ready": not all_reasons,
        "reasons": all_reasons,
        "reports": reports,
        "gates": gates,
        "scope": "complete tag-free inference, all-request denominator, case-group bootstrap",
    }, predictions


def artifact_compatible(artifact, domain):
    from .selection_identity import candidate_source_identity

    if (
        artifact.get("schema_version") != SCHEMA
        or artifact.get("status") != "ready"
        or artifact.get("planner_candidate_validation", {}).get("passed") is not True
        or artifact.get("planner_candidate_validation", {}).get("candidate_source_identity")
        != candidate_source_identity()
        or artifact.get("feature_names") != list(FEATURE_NAMES)
        or artifact.get("implementation_sha256")
        != hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        or artifact.get("physical_signature") != physical_signature(domain)
    ):
        return False
    return True


def probability(artifact, row, domain):
    if not artifact_compatible(artifact, domain):
        return None
    model = artifact.get("models", {}).get(row.get("objective"))
    if not model:
        return None
    try:
        q, supported = infer(model, row)
    except (KeyError, TypeError, ValueError):
        return None
    return q if supported else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("fit", "evaluate"))
    p.add_argument("--pool", required=True, action="append")
    p.add_argument("--out", required=True)
    p.add_argument("--model")
    p.add_argument("--bootstrap", type=int, default=1000)
    args = p.parse_args()
    target = Path(args.out)
    if target.exists():
        raise FileExistsError("Keep immutable model/validation artifacts; choose a new output")
    rows = []
    domain = None
    seen_groups = set()
    provenance = []
    bindings = []
    for source in args.pool:
        batch, d = read_pool(source)
        if domain is not None and physical_signature(domain) != physical_signature(d):
            raise ValueError("Development pools have different physics/noise domains")
        domain = domain or d
        fresh = [r for r in batch if r["group_id"] not in seen_groups]
        seen_groups.update(r["group_id"] for r in fresh)
        rows.extend(fresh)
        provenance.append(
            {
                "pool": str(Path(source).resolve()),
                "domain_hash": dc._hash(d),
                "groups": len({r["group_id"] for r in fresh}),
            }
        )
        from .calibration_collection import query_binding

        manifest = json.loads((Path(source) / "manifest.json").read_text())
        bindings.append(query_binding(manifest))
    if args.command == "fit":
        if any(binding != bindings[0] for binding in bindings):
            raise ValueError("Development query protocols differ")
        result = fit_development(rows, domain)
        result["development_provenance"] = provenance
        result["query_binding"] = bindings[0]
        atomic_json(target, result)
    else:
        model = json.loads(Path(args.model).read_text())
        result, predictions = evaluate_blind(model, rows, domain, args.bootstrap)
        result["model_sha256"] = hashlib.sha256(Path(args.model).read_bytes()).hexdigest()
        atomic_json(target, result)
        target.with_suffix(".predictions.jsonl").write_text(
            "".join(json.dumps(r, allow_nan=False) + "\n" for r in predictions)
        )
        model["status"] = "seed_validated_not_runtime_qualified" if result["ready"] else "not_ready"
        model["blind_report_sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
        atomic_json(target.with_suffix(".validated_model.json"), model)
    print(
        json.dumps(
            {
                "out": str(target),
                "status": result.get("status"),
                "ready": result.get("ready"),
                "reasons": result.get("reasons", []),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
