"""Shared candidate quality for training, evaluation and interactive planning.

Position comfort and the corner envelope are engineering priors, not measured
human pot probabilities. They do not change the rules or learning reward.
"""
from __future__ import annotations

import math
from functools import lru_cache

from .route_quality import route_diagnostics
from .tactics import pocket_difficulties

PLANNING_VERSION = "shared_shot_quality_v7_corner_entry"
CORNER_SAMPLES = 12
CORNER_TEST_LIMIT = 2


@lru_cache(maxsize=2048)
def continuation_profile(state, table, physics, uncertainty):
    if state.phase == "finished":
        return {"terminal": True, "comfort_score": 1.0, "options": []}
    options = []
    for row in pocket_difficulties(state, table, physics, uncertainty):
        if not row["direct_route_available"]:
            continue
        distance = row["cue_distance_m"]
        spacing = min(1.0, distance / .20) * math.exp(-.65 * max(0, distance-1.2))
        cut = max(0, row["cut_cos"]) ** .75
        stance = 1 / (1 + .35 * max(0, row["cueing_multiplier"]-1))
        quality = row["success_prior"] * spacing * cut * stance
        options.append({"target_id": row["target_id"], "pocket_id": row["pocket_id"],
                        "comfort_score": quality, "pot_success_prior": row["success_prior"],
                        "cue_distance_m": distance, "cut_angle_deg": math.degrees(math.acos(
                            max(-1, min(1, row["cut_cos"])))),
                        "cueing_multiplier": row["cueing_multiplier"]})
    options.sort(key=lambda row: row["comfort_score"], reverse=True)
    return {"terminal": False, "comfort_score": options[0]["comfort_score"] if options else 0.0,
            "options": options[:3]}


def position_bonus(profile):
    return 0.0 if profile.get("terminal") else 2 * profile["comfort_score"] - 1


def potted_routes(outcome):
    identities = {event["ids"][0] for event in getattr(outcome, "events", ())
                  if "ball_pocket" in str(event.get("type", "")).lower()
                  and event.get("ids") and event["ids"][0] != "cue"}
    return {identity: route_diagnostics(outcome, identity) for identity in sorted(identities)}


def corner_routes(route, actual_routes):
    return [row for row in [route, *actual_routes.values()]
            if row.get("same_side_cushion_before_corner_pot") or row.get("corner_jaw_rebound")]


def corner_entry(target_id, route):
    """Group comparable object-ball entries. Keep deliberate cross-table banks separate."""
    pocket = route.get("target_pocket_id")
    if not target_id or pocket not in ("lb", "lt", "rb", "rt"):
        return None
    adjacent = route.get("same_side_cushion_before_corner_pot")
    if route.get("target_rail_before_pot") and not adjacent:
        return None
    if route.get("cue_cushion_before_first_ball"):
        return None
    return (target_id, pocket), bool(adjacent or route.get("target_jaw_before_pot"))


def corner_rejection_reasons(routes, samples=0, scoring_rate=0.0, foul_rate=1.0):
    if not routes:
        return []
    reasons = []
    if any(row.get("same_side_cushion_before_corner_pot") and
           not row.get("same_side_slow_graze") for row in routes):
        reasons.append("same_side_corner_contact_outside_conservative_envelope")
    if any(row.get("corner_jaw_rebound") and not row.get("same_side_slow_graze") for row in routes):
        reasons.append("corner_jaw_large_deflection")
    if (samples < CORNER_SAMPLES or scoring_rate is None or scoring_rate < .8
            or foul_rate is None or foul_rate > 0):
        reasons.append("same_side_corner_needs_stronger_execution_evidence")
    return reasons


def transition_position_bonus(before, transition, table, physics, uncertainty):
    if (not transition.points or transition.foul_points
            or not transition.kept_turn or transition.state.player != before.player):
        return 0.0
    return position_bonus(continuation_profile(transition.state, table, physics, uncertainty))


def reserve_spin_candidates(pool, selected):
    """Keep useful, verified spin alternatives visible; never force their choice."""
    if len(selected) < 4:
        return selected
    selected = list(selected)
    attacks = [c for c in pool if c.transition.points and not c.transition.foul_points
               and not corner_routes(c.tactics.get("nominal_route", {}),
                                     c.tactics.get("potted_routes", {}))]
    if not attacks:
        return selected
    best = max(c.value for c in attacks)

    def family(candidate):
        shot = candidate.shot
        if abs(shot.side) > .05:
            return "left" if shot.side > 0 else "right"
        if abs(shot.top) > .05:
            return "follow" if shot.top > 0 else "draw"
        return "centre"

    # Preserve the best overall action and the sole defense/attack in a slate.
    for wanted in ("draw", "follow", "left", "right"):
        # A draw safety does not expose a draw POT to the actor. Defensive
        # families previously prevented all corresponding pot reservations.
        if any(c.transition.points and not c.transition.foul_points
               and family(c) == wanted for c in selected):
            continue
        candidate = next((c for c in attacks if family(c) == wanted and c.value >= best-4), None)
        if candidate is None:
            continue
        counts = {f: sum(bool(c.transition.points) and family(c) == f for c in selected) for f in
                  ("draw", "follow", "left", "right", "centre")}
        defenses = sum(not c.transition.points and not c.transition.foul_points for c in selected)
        indices = [i for i, c in enumerate(selected) if i > 0
                   and ((c.transition.points and counts[family(c)] > 1)
                        or (not c.transition.points and not c.transition.foul_points and defenses > 1))]
        if not indices:
            continue
        index = min(indices, key=lambda i: selected[i].value)
        selected[index] = candidate
    return sorted(selected, key=lambda c: c.value, reverse=True)


def reserve_defense_candidates(pool, selected):
    """Expose distinct legal defensive leaves without prescribing a baulk spot."""
    if len(selected) < 4:
        return selected
    selected = list(selected)
    defenses = [c for c in pool if not c.transition.points and not c.transition.foul_points
                and not c.tactics.get("nominal_attack_miss") and c.tactics.get("defense")]
    reserved = []
    for candidate in sorted(defenses, key=lambda c: c.value, reverse=True):
        cue = candidate.transition.state.cue
        if any(math.hypot(cue.x-c.transition.state.cue.x, cue.y-c.transition.state.cue.y) < .35
               for c in reserved):
            continue
        reserved.append(candidate)
        if len(reserved) >= 2:
            break
    for candidate in reserved:
        if any(candidate is c for c in selected):
            continue
        indices = [i for i, c in enumerate(selected) if i > 0
                   and all(c is not r for r in reserved)
                   and (not c.transition.points or sum(bool(s.transition.points) for s in selected) > 1)]
        if indices:
            selected[min(indices, key=lambda i: selected[i].value)] = candidate
    return sorted(selected, key=lambda c: c.value, reverse=True)
