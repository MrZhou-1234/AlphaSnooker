"""Two-cohort calibration and strict in-hand acceptance, with immutable evidence."""

from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
from . import runtime_calibration as runtime
from .calibration_collection import query_binding, selected_report
from .coverage_matrix import PASS_CRITERIA
from .recording import atomic_json
from .selection_identity import candidate_source_identity


def strict_hand_gate(metrics):
    if not metrics:
        return {"passed": False, "reasons": ["missing_in_hand_metrics"]}
    checks = {
        "independent_cases": metrics["cases"] >= 30,
        "legal_rate": metrics["legal_rate"] >= 0.98,
        "score_rate": metrics["score_rate"] >= 0.70,
        "worst_case_foul": metrics["worst_case_foul_rate"] <= 0.25,
        "simulation_errors": metrics["simulation_error_rate"] == 0,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "metrics": metrics,
        "scope": "actual selected strokes; original >=98% legal, >=70% score and <=25% worst-case foul gates",
    }


def audit(pool, model_path, out, bootstrap=1000):
    root = Path(out)
    root.mkdir(parents=True, exist_ok=False)
    pool = Path(pool)
    raw = Path(model_path).read_bytes()
    artifact = json.loads(raw)
    implementation = hashlib.sha256(
        Path(runtime.__file__).read_bytes().replace(b"\r\n", b"\n")
    ).hexdigest()
    if artifact.get("implementation_sha256") != implementation:
        raise ValueError("Frozen calibration implementation changed")
    manifest = json.loads((pool / "manifest.json").read_text())
    if artifact.get("query_binding") != query_binding(manifest):
        raise ValueError("Frozen actual-query protocol changed")
    if manifest["candidate_source_identity"] != candidate_source_identity():
        raise ValueError("Current planner source differs")
    (root / "frozen_model.json").write_bytes(raw)
    rows, domain = runtime.read_pool(pool)
    if {r["group_id"] for r in rows} != {c["group_id"] for c in manifest["cases"]}:
        raise ValueError("Incomplete independent geometry coverage")
    tags = {tag for r in rows for tag in r.get("setup_tags", [])}
    if tags != set(PASS_CRITERIA):
        raise ValueError("Missing or unexpected required evaluation tags")
    all_report, predictions = runtime.evaluate_blind(artifact, rows, domain, bootstrap=bootstrap)
    selected = [r for r in rows if r.get("candidate_selected")]
    selected_report_, selected_predictions = runtime.evaluate_blind(
        artifact, selected, domain, bootstrap=bootstrap, seed=2026110517
    )
    # Overall query discrimination retains the pre-existing Brier gate. The
    # additional selected-only audit requires all calibration/support gates;
    # discrimination in a nearly deterministic selected slice is descriptive.
    selected_reasons = [
        reason
        for reason in selected_report_["reasons"]
        if reason.split(":", 1)[-1] != "brier_improvement_unproven"
    ]
    hand = strict_hand_gate(selected_report(rows).get("in-hand"))
    reasons = [*all_report["reasons"], *["selected/" + x for x in selected_reasons]]
    if not hand["passed"]:
        reasons.append("strict_in_hand_gate_not_passed")
    report = {
        "ready": not reasons,
        "reasons": reasons,
        "all_queries": all_report,
        "selected_queries": selected_report_,
        "selected_calibration_passed": not selected_reasons,
        "hand_gate": hand,
        "model_sha256": hashlib.sha256(raw).hexdigest(),
        "candidate_source_identity": candidate_source_identity(),
        "query_binding": query_binding(manifest),
        "geometry_groups": sorted({r["group_id"] for r in rows}),
        "scope": "all tags and all queries; selected calibration/support additionally checked; no PPO/DQN training",
    }
    atomic_json(root / "report.json", report)
    (root / "predictions.jsonl").write_text(
        "".join(json.dumps(r, allow_nan=False) + "\n" for r in predictions)
    )
    print(json.dumps({"out": str(root), "ready": report["ready"], "reasons": reasons}), flush=True)
    return report


def combine(audit_roots, model_path, out):
    root = Path(out)
    root.mkdir(parents=True, exist_ok=False)
    reports = [json.loads((Path(p) / "report.json").read_text()) for p in audit_roots]
    raw = Path(model_path).read_bytes()
    identity = hashlib.sha256(raw).hexdigest()
    artifact = json.loads(raw)
    if len(reports) < 2:
        raise ValueError("Two independent blind cohorts are required")
    seen = set()
    reasons = []
    for i, report in enumerate(reports):
        if report["model_sha256"] != identity:
            raise ValueError("Blind cohorts used different frozen model bytes")
        if report["candidate_source_identity"] != candidate_source_identity():
            raise ValueError("Planner changed after cohort validation")
        groups = set(report["geometry_groups"])
        if seen & groups or groups & set(artifact["development_groups"]):
            raise ValueError("Independent geometry overlaps")
        seen |= groups
        if not report["ready"]:
            reasons.extend(f"cohort_{i + 1}/" + x for x in report["reasons"])
    result = {
        "ready": not reasons,
        "reasons": reasons,
        "cohorts": len(reports),
        "blind_independent_cases": len(seen),
        "fitted_model_sha256": identity,
        "scope": "diagnostic probability; not policy EV/reward qualification",
        "candidate_source_identity": candidate_source_identity(),
    }
    atomic_json(root / "report.json", result)
    artifact["status"] = "ready" if result["ready"] else "not_ready"
    artifact["planner_candidate_validation"] = {
        "passed": result["ready"],
        "candidate_source_identity": candidate_source_identity(),
        "cohort_reports": [
            {
                "path": str(Path(p).resolve()),
                "sha256": hashlib.sha256((Path(p) / "report.json").read_bytes()).hexdigest(),
            }
            for p in audit_roots
        ],
    }
    atomic_json(root / "deployment_model.json", artifact)
    print(json.dumps(result), flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pool")
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--combine", action="append")
    args = p.parse_args()
    if args.combine:
        combine(args.combine, args.model, args.out)
    elif args.pool:
        audit(args.pool, args.model, args.out)
    else:
        p.error("--pool or --combine is required")


if __name__ == "__main__":
    main()
