"""Interactive route safeguards and explicit next-stroke comfort diagnostics.

These do not change the network, learning target, replay schema or physics.
Comfort is an uncalibrated positional heuristic, separate from pot probability.
"""
from __future__ import annotations

from types import SimpleNamespace

from .model import State
from .route_quality import route_diagnostics
from .safety import DEFENSIVE_STROKES
from .shot_quality import (
    continuation_profile,
    corner_rejection_reasons,
    corner_routes,
    potted_routes,
)
from .shot_quality import position_bonus as position_bonus


def annotate_plan(plan, before, table, physics, uncertainty):
    """Apply identical autoplay eligibility to early, refined and full-search plans."""
    nominal, risk = plan.get("nominal", {}), plan.get("robustness", {})
    tactical = plan.setdefault("tactical_decision", {})
    selected = tactical.setdefault("selected", {})
    route = route_diagnostics(SimpleNamespace(events=nominal.get("events", [])),
                              plan["shot"].get("target_id")) if "events" in nominal else {}
    # Retain diagnostic facts from planners that already supplied them.
    route = {**selected.get("nominal_route", {}), **route}
    selected["nominal_route"] = route
    selected["potted_routes"] = potted_routes(SimpleNamespace(events=nominal.get("events", [])))
    scoring = bool(nominal.get("points") and not nominal.get("foul_points"))
    if scoring and nominal.get("next_state"):
        selected["position"] = continuation_profile(State.from_dict(nominal["next_state"]),
                                                      table, physics, uncertainty)
    reasons = []
    execution_screen=selected.get("execution_screen", {})
    if execution_screen and execution_screen.get("decision") != "retained_observed":
        reasons.append("shared_execution_screen_not_verified")
    if nominal.get("foul_points") or not plan.get("executable_recommendation", True):
        reasons.append("nominal_foul_or_blocked")
    two_way = (plan["shot"].get("technique") == "two_way"
               and selected.get("branches", {}).get("two_way_supported") is True)
    if (not scoring and plan["shot"].get("intent") in ("attack", "bank", "multi_bank", "plant")
            and not two_way):
        reasons.append("nominal_attack_miss")
    samples = risk.get("samples", 0)
    if scoring or two_way:
        if samples < 2:
            reasons.append("awaiting_execution_checks")
        elif risk.get("legal_scoring_rate", 0) <= 0:
            reasons.append("no_scoring_execution_sample")
        if risk.get("foul_or_failure_rate", 0) > .25:
            reasons.append("high_foul_or_failure_rate")
    elif (plan["shot"].get("intent") in DEFENSIVE_STROKES
          and (risk.get("foul_or_failure_rate") or 0) > .25):
        reasons.append("high_foul_or_failure_rate")
    reasons.extend(corner_rejection_reasons(
        corner_routes(route, selected["potted_routes"]), samples,
        risk.get("legal_scoring_rate"), risk.get("foul_or_failure_rate")))
    plan["automatic_eligible"] = not reasons
    plan["automatic_rejection_reasons"] = reasons
    return plan


def recommendation_rank(plan):
    risk, thinking = plan.get("robustness", {}), plan.get("thinking", {})
    checked = risk.get("samples", 0) >= 2
    reliable = checked and (risk.get("foul_or_failure_rate") or 0) <= .15
    comfort = plan.get("tactical_decision", {}).get("selected", {}).get("position", {}).get("comfort_score", 0)
    return (bool(thinking.get("simple_verified")), 1 if reliable else -1 if checked else 0,
            float(risk.get("robust_score", 0)) + 2 * comfort)
