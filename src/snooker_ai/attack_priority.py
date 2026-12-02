"""Conservative simple-pot preference, separate from learned value and search cost.

Analytic priors and a few noisy trials are screening evidence, not calibrated
human success rates. No new simulations are introduced by these helpers.
"""

from __future__ import annotations

import math

from .strategy import score_context


def simple_attack(candidate, before, physics):
    """Identify direct, moderate-distance pots with a usable next shot."""
    shot, tr, tactics = candidate.shot, candidate.transition, candidate.tactics
    if shot.decision or not tr.points or tr.foul_points:
        return False
    if score_context(before).needs_penalties:
        # Potting away the remaining balls can destroy a needed snooker comeback.
        return False
    if tactics.get("verified_simple_attack", {}).get("passed"):
        return True
    route = tactics.get("nominal_route", {})
    geometry = tactics.get("pocket_difficulty") or {}
    if (shot.intent != "attack" or not route.get("target_potted")
            or any(route.get(key) for key in (
                "target_rail_before_pot",
                "cue_cushion_before_first_ball"))):
        return False
    if route.get("target_rail_before_pot", route.get("target_cushion_before_pot", False)):
        return False
    if route.get("target_jaw_before_pot"):
        evidence=tactics.get("execution_screen", {})
        if not (evidence.get("samples",0)>=8 and evidence.get("legal_score",0)>=.875
                and evidence.get("foul",1)==0 and evidence.get("simulation_error",1)==0):
            return False
    cue_distance = geometry.get("cue_distance_m", float("inf"))
    object_distance = geometry.get("object_distance_m", float("inf"))
    if not (geometry.get("direct_route_available")
            and max(0.12, 4 * physics.radius) <= cue_distance <= 1.2
            and object_distance <= 1.2 and cue_distance + object_distance <= 1.9
            and geometry.get("cut_cos", -1) >= math.cos(math.radians(35))):
        return False
    prior = tactics.get("attack_success_prior")
    if (prior is None or prior < 0.90 or tactics.get("cueing_multiplier", 99) > 1.7
            or shot.elevation_deg > 6 or math.hypot(shot.side, shot.top) > 0.45
            or not 0.2 <= shot.cue_speed_mps <= 2.2):
        return False
    if tr.state.phase != "finished" and tr.state.legal_ids:
        following = tactics.get("next_pot_success_prior")
        if following is None or following < 0.20:
            return False
    return True


def reserve_simple_attack(candidates, chosen, before, physics):
    """Keep one good simple pot from being lost to a finite final shortlist."""
    simple = [c for c in candidates if simple_attack(c, before, physics)]
    if not simple or not chosen or any(c is s for c in chosen for s in simple):
        return chosen
    best = max(simple, key=lambda c: (
        c.tactics["attack_success_prior"]
        * (c.tactics.get("next_pot_success_prior") or 1.0), c.value))
    return [*chosen[:-1], best]


def verified_simple_row(row, before, physics):
    """Require geometric ease AND the existing noisy execution checks."""
    candidate = row["candidate"]
    if not simple_attack(candidate, before, physics):
        return False
    if (row["samples"] < 2 or row["simulation_failures"]
            or row["foul_or_failure_rate"] > 0.05
            or row["legal_scoring_rate"] < 0.85
            or row["tactics"].get("effective_scoring_estimate", 0) < 0.80):
        return False
    following = row["tactics"].get("mean_next_pot_prior_given_score")
    return candidate.transition.state.phase == "finished" or (
        following is not None and following >= 0.20
    )


def policy_simple_attacks(choices, before, physics, noise):
    """Optional training/evaluation slate restriction using already-run trials."""
    preferred = []
    for candidate in choices:
        if not simple_attack(candidate, before, physics):
            continue
        if candidate.tactics.get("verified_simple_attack", {}).get("passed"):
            preferred.append(candidate)
            continue
        screen = candidate.tactics.get("policy_risk_screen", {})
        execution = candidate.tactics.get("execution_screen", {})
        observed = (execution.get("samples", 0) >= 8
                    and execution.get("legal_score", 0) >= .875
                    and execution.get("foul", 1) == 0
                    and execution.get("simulation_error", 1) == 0)
        if noise:
            # A two-trial lucky result cannot override a larger contradictory
            # execution screen. Use the strongest evidence available.
            legacy_observed=(screen.get("screened") and screen.get("samples",0)>=2
                and screen.get("successes",0)/max(1,screen.get("samples",0))>=.85
                and screen.get("foul_samples",0)==0 and screen.get("failed_simulations",0)==0)
            if not (observed if execution else legacy_observed):
                continue
        preferred.append(candidate)
    return preferred or choices
