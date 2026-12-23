"""Target-aware in-hand placement. No ball is moved outside legal placement."""

from __future__ import annotations

import math
from dataclasses import replace
from functools import lru_cache

import numpy as np

from .cueing import assess_cueing, make_executable
from .model import Shot
from .planning_budget import check_planning_budget
from .rules import free_position, in_hand_positions


@lru_cache(maxsize=512)
def placement_options(state, table, physics, limit=12):
    """Rank sampled/adaptive D positions by best reachable legal target.

    Both cue-to-contact and object-to-pocket corridors must be clear. Nearby
    spots/balls behind the cue are tested against the swept tapered cue. The
    fallback contains legal placements only and never claims a clear pot.
    """
    from .geometry import angle, direct_aim_point, effective_pocket_width, option_tolerance, path_clear, unit

    if not state.cue_in_hand:
        return ()
    r = physics.radius
    off = [b for b in state.balls if b.id != "cue"]
    positions = list(in_hand_positions(off, table, physics, state.hand_area))
    if state.hand_area == "d":
        # Interior and boundary-near polar points plus exact straight-in ray/D
        # intersections. This resolves gaps between the old 15 fixed points.
        center = np.array((table.width / 2, table.baulk_y))
        for radius_fraction in (0.2, 0.45, 0.7, 0.9, 0.98):
            for phi in np.linspace(math.pi, 2 * math.pi, 17):
                positions.append(
                    tuple(
                        center
                        + table.d_radius
                        * radius_fraction
                        * np.array((math.cos(phi), math.sin(phi)))
                    )
                )
        for identity in state.legal_ids:
            target = state.by_id[identity]
            for pocket_id in table.pockets:
                direction = unit(direct_aim_point(target.xy, pocket_id, table, r) - target.xy)
                contact = target.xy - 2 * r * direction
                delta = contact - center
                b = float(delta @ direction)
                c = float(delta @ delta) - table.d_radius**2
                disc = b * b - c
                if disc < 0:
                    continue
                low, high = b - math.sqrt(disc), b + math.sqrt(disc)
                for fraction in (0.15, 0.35, 0.5, 0.65, 0.85):
                    distance = low + fraction * (high - low)
                    if distance <= 2 * r:
                        continue
                    xy = contact - distance * direction
                    for shift in (0.0, -0.012, 0.012):
                        positions.append(
                            tuple(xy + shift * np.array((-direction[1], direction[0])))
                        )
    unique = {tuple(round(float(v), 7) for v in xy) for xy in positions}
    positions = [
        xy
        for xy in sorted(unique)
        if (state.hand_area != "d" or table.in_d(xy)) and free_position(xy, off, table, r)
    ]
    if not positions:
        return ()
    # Vectorized broad phase: at most 96 positions and six clear corridors per
    # position reach the more expensive 3D cue test.
    from .table_geometry import ball_position_allowed

    array = np.asarray(positions)
    corridors = []
    columns = []
    for identity in state.legal_ids:
        target = state.by_id[identity]
        for pocket_id, pocket in table.pockets.items():
            aim = direct_aim_point(target.xy, pocket_id, table, r)
            direction = unit(aim - target.xy)
            contact = target.xy - 2 * r * direction
            width = effective_pocket_width(target.xy, pocket_id, table, r)
            if width <= 0 or not ball_position_allowed(contact, table, r):
                continue
            if not path_clear(state, target.xy, aim, {"cue", identity}, r):
                continue
            incoming = contact - array
            distance = np.linalg.norm(incoming, axis=1)
            cut = incoming @ direction / np.maximum(distance, 1e-9)
            clear = cut > 0.1
            length2 = np.maximum((incoming * incoming).sum(axis=1), 1e-12)
            for obstacle in off:
                if obstacle.id == identity:
                    continue
                delta = obstacle.xy - array
                along = np.clip((delta * incoming).sum(axis=1) / length2, 0, 1)
                # Preserve several millimetres for observed ball-position and
                # cue-direction error, rather than barely clearing a D colour.
                clear &= np.linalg.norm(delta - along[:, None] * incoming, axis=1) >= 2 * r + 0.004
            do = float(np.linalg.norm(np.asarray(pocket) - target.xy))
            merits = np.minimum(
                0.1, r * np.maximum(cut, 0) * width / np.maximum(distance * do, 0.0025)
            ) / (1 + 0.15 * do)
            columns.append(np.where(clear, merits, 0.0))
            corridors.append((identity, pocket_id, contact, do))
    matrix = np.column_stack(columns) if columns else np.zeros((len(array), 0))
    rough = matrix.max(axis=1) if columns else np.zeros(len(array))
    indices = np.argsort(-rough, kind="stable")[:96]
    ranked = []
    fallback = positions
    for index in indices:
        xy = positions[index]
        check_planning_budget()
        placed = replace(
            state,
            balls=tuple(replace(b, x=xy[0], y=xy[1]) if b.id == "cue" else b for b in state.balls),
            cue_in_hand=False,
        )
        cue = np.asarray(xy)
        best = None
        for column in np.argsort(-matrix[index], kind="stable")[:6]:
            if matrix[index, column] <= 0:
                continue
            identity, pocket_id, contact, do = corridors[column]
            target = state.by_id[identity]
            direction = unit(direct_aim_point(target.xy, pocket_id, table, r) - target.xy)
            dc = float(np.linalg.norm(contact - cue))
            cut = float(unit(contact - cue) @ direction)
            shot = make_executable(
                placed,
                Shot(
                    angle(contact - cue),
                    0.8,
                    target_id=identity,
                    pocket_id=pocket_id,
                    intent="attack",
                ),
                table,
                physics,
            )
            if shot is None:
                continue
            assessment = assess_cueing(placed, shot, table, physics)
            tolerance = option_tolerance(
                cut, dc, do, effective_pocket_width(target.xy, pocket_id, table, r), r
            )
            merit = tolerance / (assessment.noise_multiplier * (1 + 0.15 * do))
            merit *= 1 / (1 + max(0, shot.elevation_deg - 2) / 4)
            record = {
                "cue_position": xy,
                "target_id": identity,
                "pocket_id": pocket_id,
                "merit": merit,
                "cue_distance_m": dc,
                "object_distance_m": do,
                "cut_cos": cut,
                "angular_tolerance_rad": tolerance,
                "cueing_clearance_m": assessment.clearance_m,
                "stance": assessment.stance,
                "elevation_deg": shot.elevation_deg,
                "direct_corridors_clear": True,
            }
            if best is None or merit > best["merit"]:
                best = record
        if best is not None:
            ranked.append(best)
    free = [row for row in ranked if row["stance"] == "free" and row["elevation_deg"] <= 3]
    ranked = free or ranked
    ranked.sort(key=lambda x: (x["merit"], x["cueing_clearance_m"]), reverse=True)
    selected = []
    # Reserve distinct placements/target-pocket choices, not many millimetre
    # variants of the same shot. All available budget may focus on the sole red.
    for minimum_separation in (0.035, 0.008, 0.0):
        for row in ranked:
            if any(row is old for old in selected):
                continue
            if any(
                np.linalg.norm(np.asarray(row["cue_position"]) - old["cue_position"])
                < minimum_separation
                for old in selected
            ):
                continue
            selected.append(row)
            if len(selected) >= limit:
                return tuple(selected)
    for xy in fallback:
        if any(np.linalg.norm(np.asarray(xy) - row["cue_position"]) < 0.02 for row in selected):
            continue
        selected.append(
            {
                "cue_position": xy,
                "merit": 0.0,
                "direct_corridors_clear": False,
                "scope": "legal fallback; no verified direct attack",
            }
        )
        if len(selected) >= limit:
            break
    return tuple(selected)


def candidate_placements(state, table, physics, limit=12):
    return [row["cue_position"] for row in placement_options(state, table, physics, limit)]


def prefer_in_hand_attacks(choices, state, table, physics, *, noise=True):
    """Prefer the easiest observed low-risk red/pocket before neural sampling."""
    if not state.cue_in_hand or state.phase != "red" or state.pending_choices or state.free_ball:
        return choices
    from .strategy import score_context

    if score_context(state).needs_penalties:
        return choices
    ranked = []
    for candidate in choices:
        if not candidate.transition.points or candidate.transition.foul_points:
            continue
        if state.by_id[candidate.shot.target_id].colour != "red":
            continue
        screen = candidate.tactics.get("execution_screen", {})
        if noise and not screen:
            continue
        if screen.get("decision") == "fallback_unverified":
            continue
        if screen and (
            screen.get("samples", 0) < 8
            or screen.get("foul", 1) > 0.01
            or screen.get("simulation_error", 1) > 0
        ):
            continue
        row = candidate.tactics.get("pocket_difficulty") or {}
        if not row.get("direct_route_available"):
            continue
        route = candidate.tactics.get("nominal_route", {})
        if route.get("cue_cushion_before_first_ball") or route.get("target_rail_before_pot"):
            continue
        # Prior is tied to this actual placement; observed legality takes
        # precedence over the geometric ease estimate.
        observed = screen.get("legal_score", 1.0)
        merit = observed * row.get("success_prior", 0.0)
        ranked.append((merit, candidate))
    if not ranked:
        return choices
    best = max(ranked, key=lambda x: (x[0], x[1].value))[1]
    key = (best.shot.target_id, best.shot.pocket_id)
    for _, candidate in ranked:
        candidate.tactics["in_hand_priority"] = {
            "target_id": key[0],
            "pocket_id": key[1],
            "source": "clear corridors, per-placement ease and observed execution; not calibrated",
            "applied": (candidate.shot.target_id, candidate.shot.pocket_id) == key,
        }
    # A safe target/pocket does not make every speed/spin/placement variant safe.
    return [best]


def ensure_hand_evidence(planner, state, choices, noise=True, *, pool=None):
    """Bounded independent evidence, also used when the Phase2 flag is off."""
    if not state.cue_in_hand or state.phase != "red" or state.pending_choices or not noise:
        return choices
    from .candidate_risk import assess_candidate

    attacks = [
        c
        for c in (pool if pool is not None else choices)
        if c.transition.points
        and not c.transition.foul_points
        and (c.tactics.get("pocket_difficulty") or {}).get("direct_route_available")
    ]
    attacks.sort(
        key=lambda c: ((c.tactics.get("pocket_difficulty") or {}).get("success_prior", 0), c.value),
        reverse=True,
    )
    tried = calls = 0
    screened = []
    for candidate in attacks:
        if tried >= planner.search.in_hand_assess_top_k:
            break
        if (
            candidate.tactics.get("execution_screen", {}).get("samples", 0)
            >= planner.search.in_hand_assess_samples
        ):
            screened.append(candidate)
            continue
        n = planner.search.in_hand_assess_samples
        risk = assess_candidate(
            state,
            candidate.shot,
            planner.table,
            planner.physics,
            planner.uncertainty,
            samples=n,
            seed=planner.search.seed + 814271,
            noise=True,
        )
        risk.update(
            decision="retained_observed",
            decision_basis="in_hand_independent_screen",
            scope="observed trials, not calibrated reliability",
        )
        candidate.tactics["execution_screen"] = risk
        screened.append(candidate)
        tried += 1
        calls += n
    screened.sort(
        key=lambda c: (
            c.tactics["execution_screen"].get("simulation_error", 1),
            c.tactics["execution_screen"].get("foul", 1),
            -c.tactics["execution_screen"].get("legal_score", 0),
        ),
        reverse=False,
    )
    confirmed = []
    for candidate in screened[: planner.search.in_hand_confirm_top_k]:
        old = candidate.tactics["execution_screen"]
        n = planner.search.in_hand_confirm_samples
        risk = assess_candidate(
            state,
            candidate.shot,
            planner.table,
            planner.physics,
            planner.uncertainty,
            samples=n,
            seed=planner.search.seed + 1739447,
            noise=True,
        )
        risk.update(
            initial_screen=old,
            decision="retained_observed",
            decision_basis="independent_in_hand_confirmation",
            scope="observed trials; not a reliability guarantee",
        )
        candidate.tactics["execution_screen"] = risk
        calls += n
        if risk["foul"] <= 0.01 and not risk["simulation_error"]:
            confirmed.append(candidate)
    if confirmed:
        choices = confirmed
    else:
        # Safe contact alternatives may be preferable to an unverified attack.
        from .cueing import make_executable
        from .geometry import angle
        from .tactical_routes import route_speed

        candidates = list(
            c for c in choices if not c.transition.foul_points and not c.transition.points
        )
        for placement in placement_options(state, planner.table, planner.physics, 4):
            target = state.by_id.get(placement.get("target_id"))
            if target is None:
                continue
            xy = np.asarray(placement["cue_position"])
            delta = target.xy - xy
            for top in (0.0, -0.25):
                action = Shot(
                    angle(delta),
                    route_speed(float(np.linalg.norm(delta)), 0, planner.physics) * 1.15,
                    top=top,
                    target_id=target.id,
                    intent="safety",
                    cue_position=tuple(xy),
                )
                action = make_executable(state, action, planner.table, planner.physics)
                if action is None:
                    continue
                candidate = planner.evaluate(state, action)
                if candidate is not None and not candidate.transition.foul_points:
                    candidates.append(candidate)
        alternatives = []
        for c in candidates[:4]:
            n = planner.search.in_hand_confirm_samples
            risk = assess_candidate(
                state,
                c.shot,
                planner.table,
                planner.physics,
                planner.uncertainty,
                samples=n,
                seed=planner.search.seed + 1739447,
                noise=True,
            )
            calls += n
            c.tactics["execution_screen"] = {
                **risk,
                "decision": "retained_observed",
                "decision_basis": "in_hand_contact_fallback",
            }
            alternatives.append(c)
        if alternatives:
            choices = [
                min(
                    alternatives,
                    key=lambda c: (
                        c.tactics["execution_screen"]["simulation_error"],
                        c.tactics["execution_screen"]["foul"],
                        -c.value,
                    ),
                )
            ]
    planner.last_candidate_diagnostics["in_hand_execution_simulations"] = calls
    planner.quality_simulations_total = getattr(planner, "quality_simulations_total", 0) + calls
    return choices
