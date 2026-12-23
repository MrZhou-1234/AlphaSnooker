"""Directed safety proposals. Reflections and speed estimates only seed physics.

No ball is moved to a desired endpoint: every proposed stroke is simulated and
adjudicated. Long separation is useful only together with a difficult reply.
"""

import math
from dataclasses import replace
from functools import lru_cache

import numpy as np

from .model import Shot
from .planning_budget import check_planning_budget
from .tactical_reward import DEFENSIVE


DEFENSIVE_STROKES = DEFENSIVE | {"breakoff"}
BAULK_COLOURS = frozenset({"yellow", "green", "brown"})
EASY_REPLY_LIMITS = {
    "mid_cue_m": 1.20, "mid_object_m": 1.20, "mid_total_m": 1.90,
    "mid_cut_deg": 35, "close_contact_m": 0.20, "close_contact_far_cut_deg": 25,
    "near_pocket_m": 0.50, "near_pocket_max_cut_deg": 65, "max_cueing_restriction": 1.70,
}
HIGH_QUALITY_THREAT = 0.26
ATTACKABLE_THREAT = 0.46


def easy_reply(state, table, physics, uncertainty):
    """Return one playable direct pot that a safety must avoid leaving."""
    from .tactics import pocket_difficulties

    return _easy_reply(pocket_difficulties(state, table, physics, uncertainty))


def _easy_reply(options):
    limits = EASY_REPLY_LIMITS
    for option in options:
        restriction = option.get("cueing_restriction", option.get("cueing_multiplier"))
        if (not option["direct_route_available"] or restriction is None
                or restriction > limits["max_cueing_restriction"]):
            continue
        cue_distance = option.get("cue_center_distance_m", option["cue_distance_m"])
        pocket_distance = option["object_distance_m"]
        mid_angle = limits["mid_cut_deg"]
        allowed_cut = 0
        if (cue_distance <= limits["mid_cue_m"] and pocket_distance <= limits["mid_object_m"]
                and cue_distance + pocket_distance <= limits["mid_total_m"]):
            allowed_cut = mid_angle
        if cue_distance <= limits["close_contact_m"]:
            # A nearby ball can still be a dangerous leave far from its pocket.
            allowed_cut = max(allowed_cut, mid_angle if pocket_distance <= limits["mid_object_m"]
                              else limits["close_contact_far_cut_deg"])
        if pocket_distance <= limits["near_pocket_m"]:
            span = limits["near_pocket_max_cut_deg"] - mid_angle
            allowed_cut = max(allowed_cut, mid_angle + span * (1 - pocket_distance / limits["near_pocket_m"]))
        if allowed_cut and option["cut_cos"] >= math.cos(math.radians(allowed_cut)):
            return {
                "target_id": option.get("target_id"), "pocket_id": option.get("pocket_id"),
                "cue_target_distance_m": cue_distance, "target_pocket_distance_m": pocket_distance,
                "cut_deg": math.degrees(math.acos(min(1.0, option["cut_cos"]))),
                "max_cut_deg": allowed_cut,
            }
    return None


@lru_cache(maxsize=2048)
def direct_reply_profile(state, table, physics, uncertainty):
    """Rank available scoring routes by aperture, cut, travel and cue access."""
    from .tactics import pocket_difficulties

    options = pocket_difficulties(state, table, physics, uncertainty)
    routes = []
    for option in options:
        if not (option["direct_route_available"] and "angular_tolerance_rad" in option):
            continue
        restriction = option.get("cueing_restriction") or option["cueing_multiplier"]
        cue_distance = option["cue_distance_m"]
        object_distance = option["object_distance_m"]
        cut = option["cut_cos"]
        # Keep long straight shots in play when their effective pocket entrance is
        # wide. An unclipped prior alone can saturate under precise robot noise.
        tolerance = math.degrees(option["angular_tolerance_rad"])
        aperture = min(1.0, max(0.0, tolerance / 0.16))
        travel = math.exp(-0.13 * max(0.0, cue_distance - .45)
                          - 0.36 * max(0.0, object_distance - .35))
        stance = 1 / (1 + .65 * max(0.0, restriction - 1))
        threat = (.46 + .54 * aperture) * cut**.68 * travel * stance
        routes.append((threat, option["target_id"], option["pocket_id"]))
    routes.sort(reverse=True)
    easy = _easy_reply(options)
    if easy:
        # Close and hanging pots existed as explicit safety vetoes in V5.
        routes = [(max(threat, .72) if (target, pocket) ==
                   (easy["target_id"], easy["pocket_id"]) else threat, target, pocket)
                  for threat, target, pocket in routes]
        routes.sort(reverse=True)
    risk = max(.72 if easy else 0.0, routes[0][0] if routes else 0.0)
    alternatives = len({target for threat, target, _ in routes if threat >= .34})
    return (min(1.0, risk + .065 * min(2, max(0, alternatives - 1))), tuple(routes), easy)


def _risk_fields(threat):
    if threat >= ATTACKABLE_THREAT:
        grade = "attack_left"
    elif threat > HIGH_QUALITY_THREAT:
        grade = "containing"
    else:
        grade = "high_quality"
    return {"opponent_reply_threat": threat, "defense_grade": grade,
            "opponent_attack_available": grade == "attack_left"}


@lru_cache(maxsize=1024)
def defensive_metrics(state, table, physics, uncertainty):
    from .snookers import snooker_assessment

    if (state.phase == "finished" or not state.legal_ids or state.pending_choices
            or state.referee_required or state.cue_in_hand):
        return {}
    cue = state.cue
    distance = min(float(np.linalg.norm(state.by_id[i].xy - cue.xy)) for i in state.legal_ids)
    gap = max(0.0, min(cue.x, table.width - cue.x, cue.y, table.length - cue.y) - physics.radius)
    snooker = snooker_assessment(state, table, physics)
    risk, _, easy = direct_reply_profile(state, table, physics, uncertainty)
    from .tactical_reward import table_opportunity
    observable = table_opportunity(state, table, physics, uncertainty)
    visible_distance = observable["nearest_visible_distance_m"]
    separation = min(1.0, visible_distance / (0.65 * table.length)) if visible_distance is not None else 1.
    rail = math.exp(-gap / physics.radius)
    reds_far = bool(state.reds) and all(red.y >= table.length / 2 for red in state.reds)
    hidden_by = set(snooker.blocking_ids)
    baulk_cover = reds_far and bool(hidden_by & BAULK_COLOURS)
    baulk_rail = math.exp(-max(0.0, cue.y - physics.radius) / physics.radius) if reds_far else 0.0
    # Reward obstruction and control only to the extent that they restrict practical pots.
    snooker_quality = (1.7 if not snooker.full_ball_available else .65) if snooker.snookered else 0.
    position = (1.5 * separation + snooker_quality + 0.65 * (1 - observable["visible_fraction"])
                + 0.55 * rail + 0.7 * baulk_rail + 0.6 * baulk_cover)
    quality = position * (1 - risk)**2 - 5 * risk
    return {
        "opponent_nearest_on_distance_m": distance,
        "opponent_nearest_visible_on_distance_m": visible_distance,
        "opponent_visible_on_count": observable["visible_count"],
        "opponent_visible_on_fraction": observable["visible_fraction"],
        "opponent_feasible_pocket_exposure": observable["feasible_pocket_exposure"],
        "opponent_attack_prior": risk,
        "opponent_snookered": snooker.snookered,
        "opponent_full_ball_available": snooker.full_ball_available,
        "opponent_easy_direct_pot": easy is not None,
        "opponent_easy_reply": easy,
        **_risk_fields(risk),
        "cue_baulk_colour_cover": baulk_cover,
        "cue_rail_gap_m": gap,
        "cue_in_baulk": cue.y <= table.baulk_y,
        "defensive_separation_value": quality,
        "scope": "reply exposure estimate based on executable geometry; not a human win or pot rate",
    }


def _reply_shots(state, table, physics, routes, *, include_indirect=True):
    from .cueing import make_executable
    from .geometry import angle, effective_pocket_width, path_clear, unit
    from .shot_seeds import attack_speed_seed
    from .table_geometry import ball_position_allowed

    r, cue = physics.radius, state.cue.xy
    checked = {(target, pocket) for _, target, pocket in routes}
    # Test usable jaw-side lines on nearby balls when the pocket centre is blocked.
    near = sorted((math.dist(state.by_id[target].xy, xy), target, pocket)
                  for target in state.legal_ids for pocket, xy in table.pockets.items()
                  if (target, pocket) not in checked)
    proposals = [(target, pocket, (.0, -.26, .26)) for _, target, pocket in routes[:2]]
    proposals += [(target, pocket, (-.30, .30))
                  for distance, target, pocket in near[:4] if distance <= .65]
    variants = []
    for target, pocket, offsets in proposals:
        check_planning_budget()
        ball = state.by_id[target].xy
        mouth = np.asarray(table.pockets[pocket])
        normal = unit(mouth - ball)
        width = effective_pocket_width(ball, pocket, table, r)
        if width <= 0:
            continue
        group = []
        for offset in offsets:
            destination = mouth + offset * width * np.array((-normal[1], normal[0]))
            direction = unit(destination - ball)
            ghost = ball - 2 * r * direction
            approach = ghost - cue
            cut = float(unit(approach) @ direction)
            if (cut < .14 or not ball_position_allowed(ghost, table, r)
                    or not path_clear(state, cue, ghost, {"cue", target}, r)
                    or not path_clear(state, ball, destination, {"cue", target}, r)):
                continue
            speed = attack_speed_seed(physics, math.hypot(*approach), math.dist(ball, destination), cut)
            shot = Shot(angle(approach), min(physics.max_cue_speed, 1.26 * speed),
                        target_id=target, pocket_id=pocket, intent="attack")
            shot = make_executable(state, shot, table, physics)
            if shot is not None:
                group.append(shot)
        if group:
            variants.append(group)
    if include_indirect and (not routes or routes[0][0] < .30):
        if len(state.reds) > 1:
            plant = _packed_reply(state, table, physics)
            if plant is not None:
                variants.insert(2, [plant])
        elif len(state.legal_ids) <= 2:
            from .tactical_routes import bank_seeds

            for bank in bank_seeds(state, table, physics, limit=2):
                bank = make_executable(state, bank, table, physics)
                if bank is not None:
                    variants.insert(2, [bank])
                    break
    # Spend the budget on distinct lines before testing variants of one route.
    for i in range(max(map(len, variants), default=0)):
        yield from (group[i] for group in variants if i < len(group))


def _packed_reply(state, table, physics):
    """Check one near-aligned two-red contact in a congested, apparently safe leave."""
    from .cueing import make_executable
    from .geometry import angle, path_clear, unit
    from .shot_seeds import attack_speed_seed
    from .table_geometry import ball_position_allowed

    cue, radius = state.cue.xy, physics.radius
    reds = state.reds
    legal = set(state.legal_ids)
    pairs = sorted((math.dist(first.xy, last.xy), first.id, last.id)
                   for first in reds if first.id in legal for last in reds if first.id != last.id)
    best = None
    for distance, target, second in pairs[:12]:
        if distance > 3.5 * radius:
            break
        check_planning_budget()
        first, last = state.by_id[target].xy, state.by_id[second].xy
        for pocket, xy in sorted(table.pockets.items(), key=lambda item: math.dist(last, item[1]))[:2]:
            pocket_distance = math.dist(last, xy)
            if pocket_distance > 1.3 or not path_clear(state, last, np.asarray(xy), {"cue", target, second}, radius):
                continue
            pocket_direction = unit(np.asarray(xy) - last)
            collision_direction = unit(last - 2 * radius * pocket_direction - first)
            if distance <= 2.05 * radius:
                collision_direction = unit(last - first)
            efficiency = float(collision_direction @ pocket_direction)
            ghost = first - 2 * radius * collision_direction
            cut = float(unit(ghost - cue) @ collision_direction)
            quality = cut * efficiency
            if (cut < .38 or efficiency < .55 or best is not None and quality <= best[0]
                    or not ball_position_allowed(ghost, table, radius)
                    or not path_clear(state, cue, ghost, {"cue", target}, radius)):
                continue
            speed = attack_speed_seed(physics, math.dist(cue, ghost) + distance, pocket_distance, quality)
            shot = Shot(angle(ghost - cue), min(physics.max_cue_speed, speed * 1.5),
                        target_id=target, pocket_id=pocket, intent="plant",
                        contact_sequence=(target, second), technique="safety_reply_plant")
            executable = make_executable(state, shot, table, physics)
            if executable is not None:
                best = quality, executable
    return None if best is None else best[1]


def assess_reply(state, table, physics, uncertainty, *, simulator=None, max_trials=3):
    """Upgrade a safety's threat if an actual legal scoring reply is found.

    The return value distinguishes a confirmed scoring reply from an unknown
    reply.  A failed/limited probe is not evidence that the position is safe.
    """
    from itertools import islice

    from .physics import SimulationFailure
    from .planning_budget import planning_stage
    from .rules import adjudicate

    base = defensive_metrics(state, table, physics, uncertainty)
    if not base or simulator is None or max_trials <= 0 or base["opponent_attack_available"]:
        if base is not None:
            base = {**base, "reply_evidence": "not_probed" if max_trials <= 0 else "unknown"}
        return base
    _, routes, _ = direct_reply_profile(state, table, physics, uncertainty)
    trials = errors = 0
    with planning_stage("reply_review"):
        for shot in islice(_reply_shots(state, table, physics, routes), max_trials):
            check_planning_budget()
            trials += 1
            try:
                outcome = simulator.simulate(state, shot)
                if outcome is None:
                    raise SimulationFailure("Reply simulator returned no outcome")
                reply = adjudicate(state, shot, outcome, table, physics)
            except (SimulationFailure, ValueError):
                errors += 1
                continue
            if reply.points and not reply.foul_points:
                return confirmed_scoring_reply(base, {
                    "attempts": trials, "errors": errors, "target_id": shot.target_id,
                    "pocket_id": shot.pocket_id,
                })
    return {
        **base,
        "physical_reply": {"attempts": trials, "errors": errors, "scoring": None},
        "reply_evidence": "unknown",
    }


def defense_evidence_status(defense):
    """Three-state reply evidence; absence of a probe is not safety."""
    physical = (defense or {}).get("physical_reply") or {}
    if physical.get("scoring") is True:
        return "confirmed_leak"
    if physical.get("scoring") is False:
        return "confirmed_no_leak"
    return "unknown"


def confirmed_scoring_reply(base, evidence):
    threat = max(base["opponent_reply_threat"], .56)
    return {**base, **_risk_fields(threat), "opponent_attack_prior": threat,
            "defensive_separation_value": min(-2.0, base["defensive_separation_value"]),
            "physical_reply": {**evidence, "scoring": True},
            "reply_evidence": "confirmed_leak"}


def prefer_no_leak(candidates):
    """Keep attacks and verified routes. Drop leaking defenses when a safe one exists."""
    def assessment(candidate):
        if (getattr(candidate.shot, "intent", None) not in DEFENSIVE_STROKES or candidate.transition.foul_points
                or candidate.transition.points):
            return None
        defense = getattr(candidate, "tactics", {}).get("defense", {})
        evidence = defense_evidence_status(defense)
        if evidence == "confirmed_leak":
            return True
        if evidence == "confirmed_no_leak":
            return False
        return defense.get("opponent_attack_available", defense.get("opponent_easy_direct_pot"))

    if any(assessment(c) is False for c in candidates):
        return [c for c in candidates if assessment(c) is not True]
    return candidates


def directed_safety_seeds(state, table, physics):
    from .geometry import angle, path_clear, unit
    from .table_geometry import ball_position_allowed

    r = physics.radius
    cue = state.cue.xy
    # Keep tight rail goals away from the pocket openings.
    goals = [
        (np.array((x, y)), "safety")
        for y in (r + 0.006, table.baulk_y * 0.72)
        for x in (0.19, table.width / 2, table.width - 0.19)
    ]
    reds_far = bool(state.reds) and all(red.y >= table.length / 2 for red in state.reds)
    if not reds_far:
        goals.extend((np.array((x, y)), "safety") for x in (r + 0.006, table.width - r - 0.006)
                     for y in (table.length * 0.24, table.length * 0.76))
    fractions = np.linspace(-0.985, 0.985, 61)
    buckets = [[] for _ in goals]
    targets = sorted(
        (state.by_id[i] for i in state.legal_ids), key=lambda b: float(np.linalg.norm(b.xy - cue))
    )[:8]
    for target in targets:
        check_planning_budget()
        delta = target.xy - cue
        distance = float(np.linalg.norm(delta))
        if distance <= 2 * r + 1e-6:
            continue
        half = math.asin(min(0.999, 2 * r / distance))
        headings = math.atan2(delta[1], delta[0]) + fractions * half
        incoming = np.column_stack((np.cos(headings), np.sin(headings)))
        along = incoming @ delta
        perpendicular2 = np.maximum(0, distance**2 - along**2)
        contact_distance = along - np.sqrt(np.maximum(0, (2 * r) ** 2 - perpendicular2))
        contacts = cue + contact_distance[:, None] * incoming
        normals = (target.xy - contacts) / (2 * r)
        outgoing = incoming - (incoming * normals).sum(axis=1)[:, None] * normals
        magnitudes = np.linalg.norm(outgoing, axis=1)
        directions = outgoing / np.maximum(magnitudes[:, None], 1e-9)
        off = sorted(
            (b for b in state.balls if b.colour not in {"red", "white"} and b.id not in state.on_ids),
            key=lambda b: (reds_far and b.id not in BAULK_COLOURS, float(np.linalg.norm(b.xy - cue))),
        )
        local_goals = list(goals)
        for obstacle in off[:6]:
            goal = obstacle.xy + unit(obstacle.xy - target.xy) * (2 * r + 0.018)
            if ball_position_allowed(goal, table, r):
                local_goals.append((goal, "snooker"))
                if len(buckets) < len(local_goals):
                    buckets.append([])
        for goal_index, (goal, intent) in enumerate(local_goals):
            check_planning_budget()
            # Unfold zero, one and two cushion paths; pockets/jaws are checked by
            # the simulator, rather than treated as ideal reflecting rectangles.
            images = [
                np.array((x, y))
                for x in (goal[0], 2 * r - goal[0], 2 * (table.width - r) - goal[0])
                for y in (goal[1], 2 * r - goal[1], 2 * (table.length - r) - goal[1])
            ]
            for image in images:
                desired = image - contacts
                travel = np.linalg.norm(desired, axis=1)
                align = (directions * desired / np.maximum(travel[:, None], 1e-9)).sum(axis=1)
                align[magnitudes < 0.2] = -2
                index = int(align.argmax())
                if align[index] < 0.985 or not path_clear(
                    state, cue, contacts[index], {"cue", target.id}, r
                ):
                    continue
                # Include the incoming travel and tangent collision speed loss.
                equivalent = contact_distance[index] + travel[index] / max(
                    magnitudes[index] ** 2, 0.04
                )
                transfer = 2 * physics.cue_mass / (physics.cue_mass + physics.mass)
                speed = math.sqrt(2 * physics.rolling_friction * physics.gravity * equivalent) / (
                    transfer * 0.72
                )
                rails = int(image[0] != goal[0]) + int(image[1] != goal[1])
                speed *= 1 / max(physics.cushion_restitution ** (rails * 0.6), 0.45)
                phi = math.degrees(headings[index]) % 360
                for factor in (1.0, 0.82, 1.2):
                    shot = Shot(
                        phi,
                        min(physics.max_cue_speed, max(0.25, speed * factor)),
                        target_id=target.id,
                        intent=intent,
                    )
                    buckets[goal_index].append((float(align[index]) - 0.01 * rails, shot))
            # Draw-back routes can return from a full/thick contact without a rail.
            if float((goal - target.xy) @ unit(delta)) < -0.2 and path_clear(
                state, cue, target.xy, {"cue", target.id}, r
            ):
                for speed in (1.2, 1.8, 2.4):
                    buckets[goal_index].append(
                        (
                            0.96,
                            Shot(
                                angle(delta),
                                min(speed, physics.max_cue_speed),
                                top=-0.5,
                                target_id=target.id,
                                intent=intent,
                            ),
                        )
                    )
    ranked = [sorted(bucket, key=lambda x: x[0], reverse=True) for bucket in buckets]
    first_cover = len(goals)
    ranked = [*ranked[:1], *ranked[first_cover:first_cover + 2],
              *ranked[1:first_cover], *ranked[first_cover + 2:]]
    seen = set()
    for index in range(max((len(b) for b in ranked), default=0)):
        for bucket in ranked:
            if index >= len(bucket):
                continue
            shot = bucket[index][1]
            key = (round(shot.phi_deg, 3), round(shot.cue_speed_mps, 2), shot.top, shot.target_id)
            if key not in seen:
                seen.add(key)
                yield shot


def augment_safeties(planner, state, goal=None, budget=32):
    from .cueing import make_executable
    from .placement import candidate_placements

    placements = (
        candidate_placements(state,planner.table,planner.physics)[:3]
        if state.cue_in_hand
        else [None]
    )
    streams = []
    for xy in placements:
        check_planning_budget()
        placed = (
            replace(
                state,
                balls=tuple(
                    replace(b, x=xy[0], y=xy[1]) if b.id == "cue" else b for b in state.balls
                ),
                cue_in_hand=False,
            )
            if xy
            else state
        )
        streams.append((xy, directed_safety_seeds(placed, planner.table, planner.physics)))
    candidates = []
    generated = 0
    attempted = 0
    while streams and generated < budget - 8 and attempted < budget * 8:
        for xy, stream in list(streams):
            check_planning_budget()
            if planner.budget is not None:
                planner.budget.check()
            try:
                shot = replace(next(stream), cue_position=xy)
            except StopIteration:
                streams.remove((xy, stream))
                continue
            attempted += 1
            shot = make_executable(state, shot, planner.table, planner.physics)
            if shot is None:
                continue
            generated += 1
            candidate = planner.evaluate(state, shot, goal)
            if candidate is not None:
                candidates.append(candidate)
            if generated >= budget - 8:
                break
    legal = sorted(
        (c for c in candidates if not c.transition.foul_points and not c.transition.points),
        key=lambda c: c.value + c.tactics.get("defense", {}).get("defensive_separation_value", 0),
        reverse=True,
    )
    for parent in legal[:4]:
        for factor in (0.88, 1.12):
            if planner.budget is not None:
                planner.budget.check()
            shot = replace(
                parent.shot,
                cue_speed_mps=min(
                    planner.physics.max_cue_speed, parent.shot.cue_speed_mps * factor
                ),
            )
            shot = make_executable(state, shot, planner.table, planner.physics)
            if shot is not None:
                generated += 1
                candidate = planner.evaluate(state, shot, goal)
                if candidate is not None:
                    candidates.append(candidate)
    return candidates, {
        "directed_safety_evaluated": generated,
        "directed_safety_legal": sum(not c.transition.foul_points for c in candidates),
        "directed_safety_baulk": sum(
            not c.transition.foul_points and c.transition.state.cue.y <= planner.table.baulk_y
            for c in candidates
        ),
    }
