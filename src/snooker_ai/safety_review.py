"""Optional review of forced defensive choices. Only the simulator can confirm a pot."""

from __future__ import annotations

import math
from dataclasses import asdict, replace
from itertools import islice, zip_longest

import numpy as np

from .cueing import ExecutionBlocked, make_executable
from .geometry import angle, effective_pocket_width, path_clear, unit
from .model import Shot
from .physics import SimulationFailure
from .planning_budget import check_planning_budget
from .rules import adjudicate
from .safety import (
    DEFENSIVE_STROKES,
    _packed_reply,
    _reply_shots,
    defensive_metrics,
    direct_reply_profile,
)
from .shot_seeds import attack_speed_seed
from .table_geometry import ball_position_allowed
from .tactical_routes import rail_route


def _near_targets(state):
    balls = state.by_id
    cue = state.cue.xy
    return sorted((balls[k] for k in state.legal_ids), key=lambda b: (math.dist(b.xy, cue), b.id))[
        :4
    ]


def bank_replies(state, table, physics):
    """One main rail, all six pockets. Split effort between routes before variants."""
    r, cue = physics.radius, state.cue.xy
    proposals = []
    for ball in _near_targets(state):
        if math.dist(ball.xy, cue) > 1.45:
            continue
        ignored = {"cue", ball.id}
        for pocket, xy in table.pockets.items():
            check_planning_budget()
            for rail in range(4):
                pts = rail_route(ball.xy, np.asarray(xy), (rail,), table, r)
                if pts is None:
                    continue
                hit = pts[1]
                width = effective_pocket_width(hit, pocket, table, r)
                if width <= 0 or not path_clear(state, hit, pts[2], ignored, r):
                    continue
                axis = rail // 2
                if abs(xy[axis] - hit[axis]) < 3 * r:
                    continue
                variants = []
                # Different speeds, spin and rail losses shorten the mirror angle.
                # These are geometric proposal factors, not new physical constants.
                for factor in (2.25 if pocket.endswith("c") else 1.6, 1.0, 2.65):
                    mirror = np.array(xy, dtype=float)
                    mirror[axis] = hit[axis] - (xy[axis] - hit[axis]) / factor
                    direction = unit(mirror - ball.xy)
                    if abs(direction[axis]) < 0.15:
                        continue
                    distance = (hit[axis] - ball.xy[axis]) / direction[axis]
                    bounce = ball.xy + distance * direction
                    ghost = ball.xy - 2 * r * direction
                    cut = float(unit(ghost - cue) @ direction)
                    if (
                        distance <= 0
                        or cut < 0.32
                        or not ball_position_allowed(ghost, table, r)
                        or min(math.dist(bounce, p) for p in table.pockets.values()) < 0.085
                        or not path_clear(state, cue, ghost, ignored, r)
                        or not path_clear(state, ball.xy, bounce, ignored, r)
                        or not path_clear(state, bounce, pts[2], ignored, r)
                    ):
                        continue
                    shot = make_executable(
                        state,
                        Shot(
                            angle(ghost - cue),
                            min(physics.max_cue_speed, 2.6),
                            target_id=ball.id,
                            pocket_id=pocket,
                            intent="bank",
                            technique="reply_one_rail",
                        ),
                        table,
                        physics,
                    )
                    if shot:
                        quality = (
                            width
                            * cut
                            / (0.35 + math.dist(cue, ghost) + distance + math.dist(bounce, xy))
                        )
                        variants.append((quality, shot))
                if variants:
                    proposals.append(variants)
    proposals.sort(key=lambda group: group[0][0], reverse=True)
    for wave in zip_longest(*proposals[:3]):
        for row in wave:
            if row:
                yield row[1]


def plant_replies(state, table, physics):
    """Look for both near-touching packs and separated two-red plants."""
    if state.phase != "red" or len(state.reds) < 2:
        return
    packed = _packed_reply(state, table, physics)
    if packed:
        yield packed
    r, cue = physics.radius, state.cue.xy
    routes = []
    for first in _near_targets(state):
        check_planning_budget()
        if first.colour != "red" or math.dist(cue, first.xy) > 1.7:
            continue
        others = sorted(
            (b for b in state.reds if b.id != first.id),
            key=lambda b: (math.dist(first.xy, b.xy), b.id),
        )
        for last in others[:4]:
            if math.dist(first.xy, last.xy) > 0.95:
                break
            for pocket, xy in table.pockets.items():
                direction = unit(np.asarray(xy) - last.xy)
                contact = last.xy - 2 * r * direction
                first_dir = unit(contact - first.xy)
                ghost = first.xy - 2 * r * first_dir
                cut, transfer = (
                    float(unit(ghost - cue) @ first_dir),
                    float(first_dir @ direction),
                )
                if (
                    cut < 0.35
                    or transfer < 0.60
                    or not ball_position_allowed(ghost, table, r)
                    or effective_pocket_width(last.xy, pocket, table, r) <= 0
                    or not path_clear(state, cue, ghost, {"cue", first.id}, r)
                    or not path_clear(state, first.xy, contact, {"cue", first.id, last.id}, r)
                    or not path_clear(state, last.xy, np.asarray(xy), {"cue", first.id, last.id}, r)
                ):
                    continue
                d = math.dist(cue, ghost) + math.dist(first.xy, contact)
                carry = math.dist(last.xy, xy)
                speed = attack_speed_seed(physics, d, carry, cut * transfer)
                shot = Shot(
                    angle(ghost - cue),
                    min(physics.max_cue_speed, speed * 1.45),
                    target_id=first.id,
                    pocket_id=pocket,
                    intent="plant",
                    technique="reply_two_red",
                    contact_sequence=(first.id, last.id),
                )
                routes.append((cut * transfer / (0.25 + d + carry), shot))
    for _, raw in sorted(routes, key=lambda row: -row[0])[:3]:
        shot = make_executable(state, raw, table, physics)
        if shot:
            yield shot


def reply_seeds(state, table, physics, routes):
    direct = _reply_shots(state, table, physics, routes, include_indirect=False)
    streams = (
        direct,
        plant_replies(state, table, physics),
        bank_replies(state, table, physics),
    )
    seen = set()
    for wave in zip_longest(*streams):
        for shot in wave:
            if shot is None:
                continue
            key = (
                round(shot.phi_deg % 360, 6),
                shot.cue_speed_mps,
                shot.side,
                shot.top,
                shot.elevation_deg,
            )
            if key not in seen:
                seen.add(key)
                yield shot


def probe_reply(planner, state, limit):
    """Return observed scoring evidence. A miss or an exhausted budget remains unknown."""
    info = {"attempts": 0, "valid": 0, "errors": 0, "scoring": None}
    if (
        limit <= 0
        or not state.legal_ids
        or state.phase == "finished"
        or state.pending_choices
        or (state.cue_in_hand or state.referee_required or state.free_ball)
    ):
        return info
    t, p = planner.table, planner.physics
    _, routes, _ = direct_reply_profile(state, t, p, planner.uncertainty)
    for shot in islice(reply_seeds(state, t, p, routes), limit):
        check_planning_budget()
        info["attempts"] += 1
        try:
            result = planner.simulator.simulate(state, shot)
            tr = adjudicate(state, shot, result, t, p)
        except (SimulationFailure, ExecutionBlocked, ValueError):
            info["errors"] += 1
            continue
        if tr.foul_points:
            continue
        info["valid"] += 1
        if tr.points:
            info.update(
                scoring=True,
                shot=asdict(shot),
                potted=list(result.potted),
                first=list(result.first_contacts),
                banked=any(
                    e.get("cushion_side")
                    and "linear_cushion" in e["type"]
                    and e["ids"][0] in result.potted
                    for e in result.events
                ),
            )
            break
    return info


def _handover(state, c):
    tr = c.transition
    return (
        not tr.foul_points
        and not tr.points
        and tr.state.player != state.player
        and tr.state.phase == "red"
        and not tr.state.pending_choices
        and not tr.state.cue_in_hand
        and not tr.state.referee_required
        and not tr.state.free_ball
        and not c.shot.decision
        and c.shot.intent in DEFENSIVE_STROKES - {"breakoff"}
        and not c.shot.cue_position
        and not c.tactics.get("nominal_attack_miss")
    )


def _variants(state, parent, planner):
    """Vary contact thickness in ball radii and vary speed independently."""
    from .escape_control import _approach_length

    shot = parent.shot
    p = planner.physics
    length = _approach_length(state, parent)
    step = math.degrees(math.atan2(0.27 * p.radius, length))
    # A soft kick can leave the balls almost touching. Vary both thickness
    # and outgoing travel, keeping the cueing constraints of the parent.
    for delta, factor, top in [
        (0, 1.32, 0),
        (2, 1.6, 0),
        (-2, 1.6, 0),
        (1, 1.13, 0),
        (-1, 1.13, 0),
        (2, 1.32, 0),
        (-2, 1.32, 0),
        (0, 0.87, 0),
        (0, 1, 0.24),
        (0, 1, -0.24),
        (3, 1.32, 0),
        (-3, 1.32, 0),
    ]:
        check_planning_budget()
        proposed = replace(
            shot,
            phi_deg=(shot.phi_deg + step * delta) % 360,
            cue_speed_mps=shot.cue_speed_mps * factor,
            top=shot.top + top,
            technique="safety_adjustment",
            contact_spin=None,
        )
        fixed = make_executable(state, proposed, planner.table, p)
        if fixed:
            yield fixed


def _quality(c):
    d = c.tactics["defense"]
    near = d.get("opponent_nearest_visible_on_distance_m")
    penalty = 0 if near is None else max(0.0, 0.7 - near) * 3
    return d["defensive_separation_value"] - penalty


def _id(c):
    s = c.shot
    return (s.phi_deg % 360, s.cue_speed_mps, s.side, s.top, s.elevation_deg)


def _paired_decision(rows):
    """Return a veto reason unless there is positive evidence for switching.

    A snooker may still leave a playable cut. Track both the referee's edge
    test and the absence of a line to the centre, separately from actual pots.
    """
    old, new = rows["original"], rows["alternative"]
    if new["fouls"]:
        return "alternative_foul"
    if new["easy"] > old["easy"]:
        return "more_easy_replies"
    if new["pots_found"] > old["pots_found"] + old["fouls"]:
        return "more_scoring_replies"
    # A pot keeps possession. Credit it only in the matched trial where
    # the old shot actually obstructed the opponent.
    for field in ("blocked_centre", "snookers"):
        kept_turn = sum(
            pair["original"].get(field, 0) * pair["alternative"].get("own_points", 0)
            for pair in rows["pairs"]
        )
        lost = old[field] - new[field] - kept_turn
        if lost >= 2 or (lost > 0 and old[field] == len(rows["pairs"])):
            return "lost_cover"
    # No valid reply is inconclusive. Require independent geometric evidence
    # for unprobed leaves, just as for the earlier three disturbance checks.
    if new["unsupported"]:
        return "unverified_leave"
    if new["exposed"] * 2 > len(rows["pairs"]):
        return "frequent_exposure"
    # A short probe can miss a bank observed by the initial challenge.
    # Require consistent geometric improvement to break a tie.
    if new["exposed"] < old["exposed"] or (
        new["exposed"] == old["exposed"]
        and (
            new["blocked_centre"] >= old["blocked_centre"] + 2
            or (
                old["exposed"] == 0
                and new["snookers"] >= old["snookers"]
                and all(p.get("more_separation") for p in rows["pairs"])
            )
        )
    ):
        return "accepted"
    return "no_paired_gain"


def compare_defenses(planner, state, original, alternative, remaining):
    """Paired veto for a previously confirmed replacement; never invent a safe label."""
    from .planner import sample_execution_shot

    t, p, u = planner.table, planner.physics, planner.uncertainty
    limit = min(2, planner.search.reply_probe_budget)
    if remaining < 18:
        limit = min(limit, 1)
    # Both sides get the same number of disturbances and the same reply budget.
    samples = min(4, remaining // (2 * (1 + limit)))
    result = {"calls": 0, "pairs": [], "reason": "insufficient_pair_budget", "probe_limit": limit}
    if samples < 3 or not limit:
        return result
    for side in ("original", "alternative"):
        result[side] = dict.fromkeys(
            (
                "snookers",
                "blocked_centre",
                "easy",
                "pots_found",
                "exposed",
                "own_points",
                "fouls",
                "no_probe",
                "unsupported",
            ),
            0,
        )

    def inspect(shot, index):
        check_planning_budget()
        rng = np.random.default_rng([int(planner.search.seed), 193621, index])
        result["calls"] += 1
        actual, _ = sample_execution_shot(shot, state, t, p, u, rng)
        out = planner.simulator.simulate(state, actual, execution=True)
        tr = adjudicate(state, actual, out, t, p, intended_shot=shot)
        if tr.foul_points:
            return {"fouls": 1, "exposed": 1}
        if tr.points:
            return {"own_points": 1}
        after = tr.state
        if (
            after.player == state.player
            or after.phase != "red"
            or after.free_ball
            or after.cue_in_hand
            or after.pending_choices
            or after.referee_required
        ):
            return None
        d = defensive_metrics(after, t, p, u)
        if not d:
            return None
        reply = probe_reply(planner, after, limit)
        result["calls"] += reply["attempts"]
        if reply["errors"]:
            return None
        easy = d["opponent_easy_direct_pot"] or d["opponent_attack_available"]
        return {
            "visible_m": d["opponent_nearest_visible_on_distance_m"],
            "snookers": int(d["opponent_snookered"]),
            "blocked_centre": int(
                d["opponent_snookered"] and not d["opponent_full_ball_available"]
            ),
            "easy": int(easy),
            "pots_found": int(bool(reply["scoring"])),
            "exposed": int(bool(easy or reply["scoring"])),
            "no_probe": int(not reply["valid"]),
            "unsupported": int(
                not reply["valid"]
                and not d["opponent_snookered"]
                and (d["opponent_nearest_visible_on_distance_m"] or 0.0) < 0.80
            ),
        }

    for i in range(samples):
        pair = {}
        for side, shot in (("original", original), ("alternative", alternative)):
            try:
                row = inspect(shot, i)
            except (SimulationFailure, ExecutionBlocked, ValueError):
                row = None
            if row is None:
                result["reason"] = "unknown_pair"
                return result
            pair[side] = row
            for name, n in row.items():
                if name in result[side]:
                    result[side][name] += n
        d0 = pair["original"].get("visible_m")
        d1 = pair["alternative"].get("visible_m")
        # Require a gain of at least a quarter of a table width and a final
        # distance of at least half the width to the nearest visible ball.
        pair["more_separation"] = bool(
            d0 is not None and d1 is not None and d1 >= t.width / 2 and d1 - d0 >= t.width / 4
        )
        result["pairs"].append(pair)
    result["reason"] = _paired_decision(result)
    return result


def review_defense(planner, state, screened, selected, *, noise=True, goal=None):
    """Challenge a forced defensive choice only. No change to mixed or scoring slates."""
    from .candidate_risk import assess_candidate
    from .planner import sample_execution_shot

    settings = planner.search
    budget = settings.safety_review_budget
    info = {
        "calls": 0,
        "generated": 0,
        "legal": 0,
        "alternatives": 0,
        "reason": "ineligible",
        "changed": False,
    }
    if (
        not budget
        or not noise
        or not settings.directed_safety
        or not settings.escape_risk_screen
        or not planner.uncertainty.fixed_world
        or state.phase != "red"
        or state.cue_in_hand
        or state.pending_choices
        or state.referee_required
        or state.free_ball
        or state.stroke == 0
        or goal is not None
        or settings.reply_probe_budget == 0
        or len(selected) != 1
        or not _handover(state, selected[0])
    ):
        return selected, info
    parent = selected[0]
    sim, t, p, u = (
        planner.simulator,
        planner.table,
        planner.physics,
        planner.uncertainty,
    )
    start = parent.transition.state
    seed = int(settings.seed)
    nominal = parent.tactics.get("defense") or defensive_metrics(start, t, p, u)
    info["reason"] = "no_confirmed_risk"
    if not nominal:
        return selected, info

    def probe(after, n):
        result = probe_reply(
            planner, after, min(n, budget - info["calls"], settings.reply_probe_budget)
        )
        info["calls"] += result["attempts"]
        return result

    def perturb(c, index):
        check_planning_budget()
        rng = np.random.default_rng([seed, 182897, index])
        info["calls"] += 1
        try:
            action, _ = sample_execution_shot(c.shot, state, t, p, u, rng)
            out = sim.simulate(state, action, execution=True)
            tr = adjudicate(state, action, out, t, p, intended_shot=c.shot)
            if (
                tr.foul_points
                or tr.points
                or tr.state.player == state.player
                or tr.state.phase != "red"
                or tr.state.pending_choices
                or tr.state.cue_in_hand
                or tr.state.referee_required
            ):
                return None
            return tr.state
        except (SimulationFailure, ExecutionBlocked, ValueError):
            return None

    danger = nominal.get("opponent_attack_available") or nominal.get("physical_reply", {}).get(
        "scoring"
    )
    if not danger:
        info["primary"] = probe(start, 5)
        danger = info["primary"]["scoring"]
    if not danger and info["calls"] < budget:
        after = perturb(parent, 0)
        if after is not None:
            risk = defensive_metrics(after, t, p, u)
            if risk.get("opponent_attack_available"):
                danger = True
            else:
                info["perturbed"] = probe(after, 3)
                danger = info["perturbed"]["scoring"]
    if not danger:
        return selected, info

    # Hold back a complete independent confirmation batch, even if only one
    # alternative remains. Never substitute based on nominal geometry alone.
    confirm = 32
    info["reason"] = "no_verified_alternative"
    if budget - info["calls"] < confirm + 6:
        info["reason"] = "insufficient_confirmation_budget"
        return selected, info

    def eligible(c):
        d = c.tactics.get("defense", {})
        return (
            _handover(state, c)
            and d
            and not d.get("opponent_attack_available")
            and not d.get("physical_reply", {}).get("scoring")
            and (
                d.get("opponent_snookered")
                or d.get("opponent_nearest_visible_on_distance_m") is None
                or d["opponent_nearest_visible_on_distance_m"] >= 0.36
            )
        )

    pool = [
        c
        for c in screened
        if c.tactics.get("execution_screen", {}).get("decision") == "retained_observed"
        and eligible(c)
        and _id(c) != _id(parent)
    ]
    seen = {_id(c) for c in screened} | {_id(parent)}
    if (
        parent.shot.target_id in state.legal_ids
        and parent.shot.technique not in {"masse", "swerve"}
        and settings.shot_feedback_budget
    ):
        for shot in islice(_variants(state, parent, planner), settings.shot_feedback_budget):
            if budget - info["calls"] <= confirm + 6:
                break
            info["calls"] += 1
            info["generated"] += 1
            c = planner.evaluate(state, shot, goal, announce=False)
            if c is not None and _id(c) not in seen and _handover(state, c):
                seen.add(_id(c))
                info["legal"] += 1
                if eligible(c):
                    c.value += c.tactics["defense"]["defensive_separation_value"]
                    pool.append(c)
    info["alternatives"] = len(pool)
    for c in sorted(pool, key=_quality, reverse=True):
        if budget - info["calls"] < confirm + 6:
            break
        evidence = probe(c.transition.state, 3)
        if evidence["scoring"] or evidence["errors"]:
            continue
        # Empty probe sets never count as evidence. Demand a substantial physical
        # benefit such as occlusion or distance, and check it with perturbed shots.
        useful = True
        for i in range(3):
            after = perturb(c, i)
            if after is None:
                useful = False
                break
            d = defensive_metrics(after, t, p, u)
            if (
                not d
                or d["opponent_reply_threat"] > 0.30
                or (
                    not d["opponent_snookered"]
                    and (d.get("opponent_nearest_visible_on_distance_m") or 0.0) < 0.80
                )
            ):
                useful = False
                break
        if not useful:
            continue
        if budget - info["calls"] >= confirm + 3:
            check = probe(after, 3)
            if check["scoring"] or check["errors"]:
                continue
        risk = assess_candidate(
            state,
            c.shot,
            t,
            p,
            u,
            samples=confirm,
            seed=(seed + 963143) % 2**32,
            noise=True,
        )
        info["calls"] += confirm
        info["confirmation"] = risk
        if risk["foul"] or risk["simulation_error"] or risk["legal_any"] < 1:
            info["reason"] = "confirmation_failed"
            break
        paired = compare_defenses(planner, state, parent.shot, c.shot, budget - info["calls"])
        info["paired"] = paired
        info["calls"] += paired["calls"]
        if paired["reason"] != "accepted":
            info["reason"] = "paired_veto"
            return selected, info
        info.update(
            changed=True,
            reason="replaced",
            source="new" if c.shot.technique == "safety_adjustment" else "screened",
        )
        c.tactics["execution_screen"] = {
            **risk,
            "decision": "retained_observed",
            "decision_basis": "independent_safety_confirmation",
        }
        c.tactics["reviewed_defense"] = {
            "reply_evidence": "unknown",
            "simulations": info["calls"],
            "previous_target": parent.shot.target_id,
        }
        return [c], info
    return selected, info
