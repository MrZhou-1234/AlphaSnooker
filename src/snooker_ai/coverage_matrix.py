"""Strict coverage gates for independent fixed states, separately per variant."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

PASS_CRITERIA = {
    "direct": {"score": 0.70, "foul_max": 0.10, "case_foul_max": 0.25},
    "underhit": {"score": 0.70, "legal_any": 0.95, "foul_max": 0.05, "case_foul_max": 0.25},
    "jaw-sensitive": {"score": 0.95, "foul_max": 0.05, "case_foul_max": 0.25},
    "bank": {"score": 0.50, "legal_any": 0.95, "case_foul_max": 0.25},
    "cue-cushion-first": {"legal_any": 0.90, "foul_max": 0.10, "case_foul_max": 0.25},
    "safety/escape": {"legal_any": 0.95, "foul_max": 0.05, "case_foul_max": 0.25},
    "in-hand": {"score": 0.70, "legal_any": 0.98, "case_foul_max": 0.25},
    "full": {"score": 0.60, "legal_any": 0.95, "case_foul_max": 0.25},
}


def _rate(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite rate in [0, 1]")
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Missing or invalid {name}") from error
    if not math.isfinite(result) or not 0 <= result <= 1:
        raise ValueError(f"{name} must be a finite rate in [0, 1]")
    return result


def summarize_validation(validation):
    """Validate the complete mutually exclusive execution outcome schema."""
    if not isinstance(validation, dict):
        raise ValueError("Missing validation object")
    names = ("legal_score_rate", "legal_non_scoring_rate", "foul_rate", "simulation_error_rate")
    values = [_rate(validation.get(name), name) for name in names]
    samples = validation.get("samples")
    if isinstance(samples, bool) or not isinstance(samples, int) or samples <= 0:
        raise ValueError("validation.samples must be a positive integer")
    if not math.isclose(sum(values), 1.0, rel_tol=0, abs_tol=1e-6):
        raise ValueError("Execution outcome rates must sum to 1")
    return {
        "score": values[0],
        "legal_non_scoring": values[1],
        "legal_any": values[0] + values[1],
        "foul": values[2],
        "simulation_error": values[3],
        "samples": samples,
    }


def _validated_case(case, criteria):
    if not isinstance(case, dict):
        raise ValueError("Case must be a JSON object")
    if not isinstance(case.get("case_id"), str) or not case["case_id"]:
        raise ValueError("Missing case_id; filenames are not independent state identities")
    if not isinstance(case.get("variant"), str) or not case["variant"]:
        raise ValueError("Missing variant")
    if case.get("error"):
        raise ValueError(f"Case error: {case['error']}")
    if not isinstance(case.get("zero_noise"), dict) or case["zero_noise"].get("passed") is not True:
        raise ValueError("Missing or failed zero_noise consistency check")
    tags = case.get("setup_tags")
    if (
        not isinstance(tags, list)
        or not tags
        or any(not isinstance(t, str) for t in tags)
        or len(set(tags)) != len(tags)
    ):
        raise ValueError("setup_tags must contain unique tag names")
    unknown = set(tags) - set(criteria)
    if unknown:
        raise ValueError(f"Unknown setup tags without criteria: {sorted(unknown)}")
    return tags, summarize_validation(case.get("validation"))


def _aggregate_rows(rows):
    groups = defaultdict(list)
    for case, values in rows:
        for tag in case["setup_tags"]:
            groups[tag].append(values)
    result = {}
    for tag, values in groups.items():
        result[tag] = {
            key: sum(row[key] for row in values) / len(values)
            for key in ("score", "legal_non_scoring", "legal_any", "foul", "simulation_error")
        }
        result[tag].update(cases=len(values), samples=sum(row["samples"] for row in values), max_case_foul=max(row["foul"] for row in values))
    return result


def aggregate_cases(case_paths):
    """Compatibility helper for one variant; mixed variants require evaluate_run."""
    rows, variants, seen = [], set(), set()
    for path in case_paths:
        case = json.loads(Path(path).read_text(encoding="utf-8"))
        _, values = _validated_case(case, PASS_CRITERIA)
        identity = (case["variant"], case["case_id"])
        if identity in seen:
            raise ValueError(f"Duplicate case identity: {identity}")
        seen.add(identity)
        variants.add(case["variant"])
        rows.append((case, values))
    if len(variants) > 1:
        raise ValueError("Mixed variants cannot be averaged; use evaluate_run.by_variant")
    return _aggregate_rows(rows)


def tag_gate(tag, metrics, criteria=None):
    rule = (PASS_CRITERIA if criteria is None else criteria).get(tag)
    reasons = []
    if rule is None:
        return {"tag": tag, "passed": False, "reasons": ["unknown tag without criteria"]}
    for name in ("score", "legal_any", "foul", "simulation_error"):
        if name in metrics:
            try:
                _rate(metrics[name], name)
            except ValueError as error:
                reasons.append(str(error))
    for name, operation, threshold in (
        ("score", "min", rule.get("score")),
        ("legal_any", "min", rule.get("legal_any")),
        ("foul", "max", rule.get("foul_max")),
        ("simulation_error", "max", rule.get("simulation_error_max", 0.0)),
        ("max_case_foul", "max", rule.get("case_foul_max")),
    ):
        if threshold is None or (name == "max_case_foul" and name not in metrics):
            continue
        value = metrics.get(name)
        try:
            value = _rate(value, name)
        except ValueError:
            reasons.append(f"missing/nonfinite {name}")
            continue
        if operation == "min" and value < threshold:
            reasons.append(f"{name} {value:.3f} < {threshold:.2f}")
        elif operation == "max" and value > threshold:
            reasons.append(f"{name} {value:.3f} > {threshold:.2f}")
    return {
        "tag": tag,
        "passed": not reasons,
        "reasons": reasons,
        "rule": rule,
        **{k: metrics.get(k) for k in ("score", "legal_any", "foul", "simulation_error", "cases", "max_case_foul")},
    }


def evaluate_run(run_dir, criteria=None, min_cases=0, required_tags=None, min_cases_per_tag=1):
    rules = PASS_CRITERIA if criteria is None else criteria
    required = tuple(rules if required_tags is None else required_tags)
    if min_cases < 0 or min_cases_per_tag < 1 or not required or set(required) - set(rules):
        raise ValueError(
            "Require nonnegative total cases, positive per-tag cases and known required tags"
        )
    paths = sorted(Path(run_dir).glob("cases/*.json"))
    variants, errors, seen = defaultdict(list), [], set()
    for path in paths:
        variant = "<invalid>"
        try:
            case = json.loads(path.read_text(encoding="utf-8"))
            variant = case.get("variant", "<invalid>") if isinstance(case, dict) else "<invalid>"
            if not isinstance(variant, str):
                variant = "<invalid>"
            variants[variant]  # Invalid-only variants must remain visible and failing.
            _, values = _validated_case(case, rules)
            identity = (case["variant"], case["case_id"])
            if identity in seen:
                raise ValueError(f"Duplicate case identity: {identity}")
            seen.add(identity)
            variants[variant].append((case, values))
        except (ValueError, TypeError, OSError) as error:
            errors.append({"file": str(path), "variant": variant, "error": str(error)})
    results = {}
    for variant, rows in variants.items():
        tags = _aggregate_rows(rows)
        missing = [tag for tag in required if tags.get(tag, {}).get("cases", 0) < min_cases_per_tag]
        gates = {
            tag: tag_gate(tag, tags.get(tag, {}), rules)
            for tag in sorted(set(tags) | set(required))
        }
        own_errors = [error for error in errors if error["variant"] == variant]
        complete = len(rows) >= min_cases and not missing and not own_errors
        results[variant] = {
            "cases": len(rows),
            "complete": complete,
            "required_tags": list(required),
            "missing_or_insufficient_tags": missing,
            "tags": tags,
            "gates": gates,
            "errors": own_errors,
            "passed": complete and all(gate["passed"] for gate in gates.values()),
        }
    report = {
        "run": str(run_dir),
        "case_files": len(paths),
        "cases": len({case["case_id"] for rows in variants.values() for case, _ in rows}),
        "by_variant": results,
        "errors": errors,
        "complete": bool(results) and all(r["complete"] for r in results.values()),
        "passed": bool(results) and not errors and all(r["passed"] for r in results.values()),
        "statistical_unit": "unique case_id per variant; variants are never pooled",
    }
    if len(results) == 1:
        only = next(iter(results.values()))
        report.update(tags=only["tags"], gates=only["gates"])
    return report


def evaluate_root(root, criteria=None, min_cases=0, required_tags=None, min_cases_per_tag=1):
    root = Path(root)
    directories = (
        [root]
        if (root / "cases").is_dir()
        else sorted(
            child
            for child in root.iterdir()
            if child.is_dir() and not child.name.startswith("_") and (child / "cases").is_dir()
        )
    )
    runs = {
        child.name: evaluate_run(child, criteria, min_cases, required_tags, min_cases_per_tag)
        for child in directories
    }
    return {
        "root": str(root),
        "runs": runs,
        "passed": bool(runs) and all(r["passed"] for r in runs.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="runs/fixed_state_curve")
    parser.add_argument("--out", default="")
    parser.add_argument(
        "--min-cases", type=int, default=40, help="Independent case_ids per variant"
    )
    parser.add_argument("--min-cases-per-tag", type=int, default=1)
    parser.add_argument("--required-tags", default=",".join(PASS_CRITERIA))
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    report = evaluate_root(
        args.root,
        min_cases=args.min_cases,
        required_tags=tuple(args.required_tags.split(",")),
        min_cases_per_tag=args.min_cases_per_tag,
    )
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    if args.strict and not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
