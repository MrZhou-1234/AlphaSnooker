"""Acceptance by event-observed route and PRE-execution shot difficulty.

Primary denominators are all executions of a selected attack/escape in a fixed
planned stratum, including misses/errors. Actual routes are an additional audit
axis; successful banks alone must never define the bank-success denominator.
Case-cluster bootstrap keeps repeated executions from pretending to be cases.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .tactical_reward import difficulty_context, is_attack

PROTOCOL = "event-route-difficulty-v1"
REQUIRED = {
    "direct:easy:free": 0.90,
    "direct:hard:free": 0.60,
    "bank:corner": 0.60,
    "bank:side": 0.60,
    "escape:1": 0.90,
    "escape:2": 0.80,
    "escape:3+": 0.50,
}


def actual_route(outcome, target_id):
    events = sorted(getattr(outcome, "events", ()) or (), key=lambda e: e.get("time", 0))
    hit = next(
        (e for e in events if "ball_ball" in str(e.get("type", "")) and "cue" in e.get("ids", ())),
        None,
    )
    hit_time = hit.get("time", float("inf")) if hit else float("inf")
    pot = next(
        (
            e
            for e in events
            if "ball_pocket" in str(e.get("type", "")) and e.get("ids", [None])[0] == target_id
        ),
        None,
    )
    pot_time = pot.get("time", float("inf")) if pot else float("inf")
    cue_rails = [
        e
        for e in events
        if "linear_cushion" in str(e.get("type", ""))
        and e.get("ids", [None])[0] == "cue"
        and e.get("time", 0) < hit_time
    ]
    object_rails = [
        e
        for e in events
        if "linear_cushion" in str(e.get("type", ""))
        and e.get("ids", [None])[0] == target_id
        and e.get("time", 0) < pot_time
    ]
    jaws = [
        e
        for e in events
        if "circular_cushion" in str(e.get("type", ""))
        and e.get("ids", [None])[0] == target_id
        and e.get("time", 0) < pot_time
    ]
    family = (
        (
            "cue-cushion-first"
            if cue_rails
            else "bank"
            if object_rails
            else "jaw"
            if jaws
            else "direct"
        )
        if hit
        else "no-contact"
    )
    return dict(
        family=family,
        cue_rails_before_contact=len(cue_rails),
        target_rails_before_pot=len(object_rails),
        jaw_contacts=len(jaws),
        object_contact=hit is not None,
        actual_pocket=pot["ids"][1] if pot and len(pot["ids"]) > 1 else None,
    )


def stratum_context(state, shot, nominal, table, physics):
    diagnostic = difficulty_context(state, shot, nominal, table, physics)
    f = diagnostic["features"]
    route = actual_route(nominal, shot.target_id)
    stance = "free" if f.get("stance") == "free" else "restricted"
    easy = (
        float(f.get("cue_distance_m") or 1e6) <= 1.2
        and float(f.get("object_distance_m") or 1e6) <= 1.2
        and float(f.get("cue_distance_m") or 1e6) + float(f.get("object_distance_m") or 1e6)
        <= table.length / 2
        and f.get("cut_angle_deg") is not None
        and f["cut_angle_deg"] <= 35
    )
    pocket = "side" if shot.pocket_id in {"lc", "rc"} else "corner" if shot.pocket_id else "none"
    attack = is_attack(shot)
    rails = route["cue_rails_before_contact"]
    groups = []
    if attack and route["family"] == "direct":
        groups.append(f"direct:{'easy' if easy else 'hard'}:{stance}")
    if attack and route["family"] == "bank":
        groups.append(f"bank:{pocket}")
        groups.append(f"bank:pocket:{shot.pocket_id}")
    if rails and not attack:
        groups.append(f"escape:{rails if rails < 3 else '3+'}")
    return dict(
        protocol=PROTOCOL,
        selected_attack=attack,
        planned_route=route,
        difficulty=diagnostic,
        stance=stance,
        distance_band="short"
        if float(f.get("cue_distance_m") or 1e6) <= table.length / 2
        else "long",
        cut_band="small"
        if f.get("cut_angle_deg") is not None and f["cut_angle_deg"] <= 35
        else "large",
        difficulty_band="easy" if easy else "hard",
        nominated_pocket=shot.pocket_id,
        pocket_type=pocket,
        groups=groups,
    )


def aggregate(cases, *, min_cases=30, min_samples=32, seed=20261102):
    if min_cases < 2 or min_samples < 1:
        raise ValueError(
            "Acceptance needs at least two independent cases and positive sample counts"
        )
    groups = {name: [] for name in REQUIRED}
    routes, cells = Counter(), {}
    errors = 0
    attacks = defenses = 0
    identities = set()
    for case in cases:
        identity = str(case.get("case_id", case.get("case", "")))
        if not identity or identity in identities:
            raise ValueError("Each independent case needs a unique case_id")
        identities.add(identity)
        context = case.get("stratum") or case.get("validation", {}).get("stratum")
        validation = case.get("validation", case)
        rows = validation.get("executions", [])
        if not context or context.get("protocol") != PROTOCOL or not rows:
            raise ValueError(
                "Missing event/difficulty evidence; legacy tag summaries cannot be certified"
            )
        if validation.get("samples") != len(rows):
            raise ValueError("Execution denominator differs from requested sample count")
        if len({row.get("sample") for row in rows}) != len(rows):
            raise ValueError("Duplicate execution samples")
        attack = context["selected_attack"]
        attacks += attack
        defenses += not attack
        success = sum(
            bool(row.get("scored_legally")) if attack else bool(row.get("legal_contact"))
            for row in rows
        )
        case_errors = sum(bool(row.get("simulation_error")) for row in rows)
        errors += case_errors
        foul = sum(bool(row.get("foul")) for row in rows)
        entry = dict(
            case_id=identity,
            rate=success / len(rows),
            samples=len(rows),
            errors=case_errors,
            foul_rate=foul / len(rows),
        )
        for group in context["groups"]:
            groups.setdefault(group, []).append(entry)
        cell = "|".join(
            (
                context["planned_route"]["family"],
                context["difficulty_band"],
                context["stance"],
                context["distance_band"],
                context["cut_band"],
                str(context["nominated_pocket"]),
                "attack" if attack else "defense",
            )
        )
        cells.setdefault(cell, []).append(entry)
        for row in rows:
            route = row.get("actual_route", {}).get("family", "simulation-error")
            routes[route] += 1

    def summarize(name, entries):
        rates = np.array([row["rate"] for row in entries])
        enough = len(entries) >= min_cases and all(row["samples"] >= min_samples for row in entries)
        ci = None
        bootstrap_ci = None
        if len(rates) >= 2:
            rng = np.random.default_rng(seed)
            means = rates[rng.integers(0, len(rates), (4096, len(rates)))].mean(axis=1)
            ci = [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]
            bootstrap_ci = list(ci)
            # Case bootstrap alone has zero width when every sample succeeds.
            # Also account for finite independent Monte Carlo executions.
            from .planner import wilson

            n = sum(row["samples"] for row in entries)
            successes = round(sum(row["rate"] * row["samples"] for row in entries))
            finite = wilson(successes, n)
            ci = [min(ci[0], finite[0]), max(ci[1], finite[1])]
        target = REQUIRED.get(name)
        rate = float(rates.mean()) if len(rates) else None
        issues = []
        if not enough:
            issues.append("insufficient_independent_cases_or_executions")
        if any(row["errors"] for row in entries):
            issues.append("simulation_errors")
        if target is not None and rate is not None and rate < target:
            issues.append("below_reference_target")
        if target is not None and enough and (ci is None or ci[0] < target):
            issues.append("lower95_below_target")
        return dict(
            cases=len(entries),
            executions=sum(row["samples"] for row in entries),
            success_rate=rate,
            case_bootstrap95=bootstrap_ci,
            success_interval95=ci,
            reference_target=target,
            interval_method="envelope of case bootstrap and finite-execution Wilson",
            worst_case_foul_rate=max((row["foul_rate"] for row in entries), default=None),
            status="insufficient" if not enough else "failed" if issues else "passed",
            reasons=issues,
        )

    report = {name: summarize(name, rows) for name, rows in groups.items()}
    required_pockets = ["bank:pocket:" + p for p in ("lb", "rb", "lt", "rt", "lc", "rc")]
    for group in required_pockets:
        report.setdefault(group, summarize(group, []))
    passed = all(report[name]["status"] == "passed" for name in (*REQUIRED, *required_pockets))
    return dict(
        protocol=PROTOCOL,
        training_ready=passed and not errors,
        independent_cases=len(identities),
        selected_attacks=attacks,
        selected_defenses=defenses,
        simulation_errors=errors,
        groups=report,
        actual_execution_route_counts=dict(routes),
        cells={name: summarize(name, rows) for name, rows in cells.items()},
        note="Reference targets are configurable acceptance goals, not physical guarantees; no retry-independence claim",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--cases", required=True, help="JSONL validation records or directory of per-case JSON"
    )
    p.add_argument("--out", required=True)
    p.add_argument("--min-cases", type=int, default=30)
    p.add_argument("--min-samples", type=int, default=32)
    p.add_argument("--variant", help="Select exactly one variant when reading factorial case files")
    args = p.parse_args()
    if args.min_cases < 2 or args.min_samples < 1:
        p.error("At least two independent cases and one execution are required")
    path = Path(args.cases)
    records = (
        [json.loads(f.read_text(encoding="utf-8")) for f in sorted(path.glob("*.json"))]
        if path.is_dir()
        else [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    )
    if args.variant:
        records = [record for record in records if record.get("variant") == args.variant]
    from .recording import atomic_json

    result = aggregate(records, min_cases=args.min_cases, min_samples=args.min_samples)
    atomic_json(Path(args.out), result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
