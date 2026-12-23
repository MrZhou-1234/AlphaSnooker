"""Observed short/aim/pocket failures and bounded, causal shot corrections."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import replace

import numpy as np

from .cueing import make_executable
from .model import EscapeAttempt
from .planning_budget import check_planning_budget


def position_key(state):
    geometry = {
        "balls": [
            (b.id, b.colour, round(b.x, 7), round(b.y, 7))
            for b in sorted(state.balls, key=lambda b: b.id)
        ],
        "phase": state.phase,
        "on": state.clearance_on,
        "in_hand": state.cue_in_hand,
        "hand_area": state.hand_area,
        "legal": sorted(state.legal_ids),
        "player": state.player,
    }
    return hashlib.sha256(json.dumps(geometry, sort_keys=True).encode()).hexdigest()


def event_point(event, identity):
    value = (event.get("balls") or {}).get(identity, {}).get("position_m")
    if value is None and event.get("ids") and event["ids"][0] == identity:
        value = event.get("position_m")
    return np.asarray(value[:2], float) if value is not None else None


def ball_path(state, shot, outcome, identity, stop_at_first=False):
    start = np.asarray(
        shot.cue_position
        if identity == "cue" and state.cue_in_hand and shot.cue_position is not None
        else state.by_id[identity].xy,
        float,
    )
    events = sorted(outcome.events, key=lambda e: e.get("time", 0))
    first = next(
        (
            e
            for e in events
            if "ball_ball" in str(e.get("type", "")).lower() and "cue" in e.get("ids", ())
        ),
        None,
    )
    stop = float(first["time"]) if first is not None and stop_at_first else math.inf
    rows = [(0.0, start)]
    for time, x, y, *_ in outcome.trajectories.get(identity, ()):
        if time <= stop + 1e-9:
            rows.append((time, np.array((x, y))))
    for event in events:
        if identity not in event.get("ids", ()) or event.get("time", 0) > stop + 1e-9:
            continue
        point = event_point(event, identity)
        if point is not None:
            rows.append((event.get("time", 0), point))
    if (not stop_at_first or first is None) and identity in outcome.final_positions:
        rows.append(
            (min(stop, outcome.duration), np.asarray(outcome.final_positions[identity], float))
        )
    rows.sort(key=lambda x: x[0])
    points = []
    for _, point in rows:
        if not points or np.linalg.norm(point - points[-1]) > 1e-8:
            points.append(point)
    return points


def cue_rails(outcome):
    first = next(
        (
            e
            for e in sorted(outcome.events, key=lambda e: e.get("time", 0))
            if "ball_ball" in str(e.get("type", "")).lower() and "cue" in e.get("ids", ())
        ),
        None,
    )
    stop = first["time"] if first else math.inf
    return sum(
        "linear_cushion" in str(e.get("type", "")).lower()
        and e.get("ids", [None])[0] == "cue"
        and e.get("time", 0) < stop
        for e in outcome.events
    )


def _closest(points, target):
    best = (math.inf, 0.0, np.array((1.0, 0.0)), 0.0)
    travelled = 0.0
    for a, b in zip(points, points[1:]):
        delta = b - a
        length = float(np.linalg.norm(delta))
        if length < 1e-9:
            continue
        direction = delta / length
        along = float((target - a) @ direction)
        t = float(np.clip(along, 0, length))
        difference = target - (a + t * direction)
        distance = float(np.linalg.norm(difference))
        signed = float(direction[0] * difference[1] - direction[1] * difference[0])
        if distance < best[0]:
            best = (distance, signed, direction, max(0.0, along - length))
        travelled += length
    return best, travelled


def diagnose_shot(state, shot, outcome, table, physics):
    """Use observed events/path; never infer a short shot just from no pot."""
    if shot.decision or shot.target_id not in state.by_id:
        return {"kind": "not_applicable"}
    target = state.by_id[shot.target_id].xy
    cue = ball_path(state, shot, outcome, "cue", True)
    (distance, signed, direction, shortfall), travelled = _closest(cue, target)
    legal_contact = bool(outcome.first_contacts) and set(outcome.first_contacts) <= set(
        state.legal_ids
    )
    hit_target = shot.target_id in outcome.first_contacts
    result = {
        "kind": "unknown",
        "target_contact": hit_target,
        "cue_rails": cue_rails(outcome),
        "signed_miss_m": signed,
        "closest_cue_target_gap_m": max(0.0, distance - 2 * physics.radius)
        if math.isfinite(distance)
        else None,
        "shortfall_m": max(0.0, shortfall - 2 * physics.radius),
        "cue_path_m": travelled,
    }
    if not legal_contact:
        if outcome.first_contacts:
            result["kind"] = "wrong_first_contact"
        elif shortfall > 2 * physics.radius + 0.025 and abs(signed) <= 2 * physics.radius:
            result["kind"] = "cue_underhit"
        else:
            result["kind"] = "cue_aim_error"
        return result
    if "cue" in outcome.potted or "cue" in outcome.off_table:
        result["kind"] = "cue_pocket_risk"
        return result
    if shot.target_id in outcome.potted:
        result["kind"] = "potted"
        return result
    if not shot.pocket_id:
        result["kind"] = "legal_contact"
        return result
    pocket = np.asarray(table.pockets[shot.pocket_id])
    desired = pocket - target
    intended = float(np.linalg.norm(desired))
    unit = desired / max(intended, 1e-9)
    path = ball_path(state, shot, outcome, shot.target_id)
    (gap, lateral, last_direction, _), _ = _closest(path, pocket)
    progress = max((float((p - target) @ unit) for p in path), default=0.0)
    hit = next(
        (
            e
            for e in outcome.events
            if "ball_ball" in str(e.get("type", "")).lower()
            and "cue" in e.get("ids", ())
            and shot.target_id in e.get("ids", ())
        ),
        None,
    )
    velocity = ((hit or {}).get("balls") or {}).get(shot.target_id, {}).get("velocity_after_mps")
    launch = (
        np.asarray(velocity[:2], float)
        if velocity is not None
        else (path[1] - path[0] if len(path) > 1 else unit)
    )
    angle = math.degrees(
        math.atan2(float(unit[0] * launch[1] - unit[1] * launch[0]), float(unit @ launch))
    )
    from .geometry import effective_pocket_width

    width = effective_pocket_width(target, shot.pocket_id, table, physics.radius)
    angular_tol = math.degrees(math.atan2(max(width / 2, 0.003), max(intended, 0.03)))
    contacts = [
        e
        for e in outcome.events
        if e.get("ids")
        and e["ids"][0] == shot.target_id
        and (
            "cushion" in str(e.get("type", "")).lower()
            or "pocket_rejection" in str(e.get("type", "")).lower()
        )
    ]
    near_pocket = any(
        (p := event_point(e, shot.target_id)) is not None and np.linalg.norm(p - pocket) < 0.18
        for e in contacts
    )
    result.update(
        object_shortfall_m=max(0.0, intended - progress),
        object_progress_m=progress,
        object_route_m=intended,
        launch_error_deg=angle,
        aim_tolerance_deg=angular_tol,
        pocket_gap_m=gap if math.isfinite(gap) else None,
        object_lateral_m=lateral,
    )
    if near_pocket:
        result["kind"] = "pocket_jaw_or_lip"
    elif progress < intended - 0.04 and abs(angle) <= max(0.3, angular_tol):
        result["kind"] = "object_underhit"
    elif progress < intended - 0.04 and abs(angle) > max(0.3, angular_tol):
        result["kind"] = "combined_short_and_aim"
    else:
        result["kind"] = "object_aim_error"
    return result


def direct_corner_correction(state, shot, outcome, table, physics):
    """Rotate the observed contact normal to offset object-ball throw.

    The result is a search seed only. Keep the speed, spin and placement and
    resimulate before accepting it. Do not straighten designed banks or kicks.
    """
    if (shot.pocket_id not in ("lb", "rb", "lt", "rt") or shot.intent not in ("attack", "bank")
            or shot.technique == "two_way" or shot.target_id not in state.by_id):
        return None
    from .geometry import direct_aim_point
    from .route_quality import route_diagnostics

    route = route_diagnostics(outcome, shot.target_id)
    if (route["cue_cushion_before_first_ball"]
            or (route["target_rail_before_pot"] and not route["same_side_cushion_before_corner_pot"])
            or (route["target_potted"] and not route["target_cushion_before_pot"])
            or (not route["target_potted"] and shot.intent == "bank")):
        return None
    hit = next((e for e in outcome.events if "ball_ball" in str(e.get("type", ""))
                and "cue" in e.get("ids", ())), {})
    balls = hit.get("balls", {})
    contact = balls.get("cue", {}).get("position_m")
    launch = balls.get(shot.target_id, {}).get("velocity_after_mps")
    if contact is None or launch is None or math.hypot(*launch[:2]) < 1e-6:
        return None
    target = state.by_id[shot.target_id].xy
    aim = direct_aim_point(target, shot.pocket_id, table, physics.radius)
    dx, dy = aim - target
    vx, vy = launch[:2]
    delta = math.atan2(vx*dy-vy*dx, vx*dx+vy*dy)
    if abs(delta) > math.radians(12):
        return None
    x, y = np.asarray(contact[:2])-target
    c, s = math.cos(delta), math.sin(delta)
    corrected = target + (c*x-s*y, s*x+c*y)
    origin = np.asarray(shot.cue_position if shot.cue_position is not None else state.cue.xy)
    ax, ay = contact[:2]-origin
    bx, by = corrected-origin
    offset = math.degrees(math.atan2(ax*by-ay*bx, ax*bx+ay*by))
    if not .0001 < abs(offset) <= 2:
        return None
    return replace(shot, intent="attack", phi_deg=(shot.phi_deg+offset) % 360)


def verified_direct_pot(candidate, pocket_id):
    if candidate is None or not candidate.transition.points or candidate.transition.foul_points:
        return False
    route = candidate.tactics["nominal_route"]
    return (route["target_pocket_id"] == pocket_id and not route["target_cushion_before_pot"]
            and not route["cue_cushion_before_first_ball"])


def attack_corrections(state, parent, table, physics):
    feedback = parent.tactics.get("shot_feedback") or diagnose_shot(
        state, parent.shot, parent.outcome, table, physics
    )
    kind = feedback["kind"]
    shot = parent.shot
    if kind in ("potted", "object_aim_error", "combined_short_and_aim", "pocket_jaw_or_lip"):
        correction = direct_corner_correction(state, shot, parent.outcome, table, physics)
        if correction is not None:
            yield correction
    if not shot.pocket_id or kind in ("potted", "legal_contact", "wrong_first_contact", "unknown"):
        return
    if kind in ("cue_underhit", "object_underhit", "combined_short_and_aim"):
        travelled = max(0.05, feedback.get("object_progress_m", feedback.get("cue_path_m", 0.05)))
        required = feedback.get("object_route_m", travelled + feedback.get("shortfall_m", 0.1))
        factor = float(np.clip(math.sqrt(max(1.0, required / travelled)), 1.08, 1.35))
        from .shot_seeds import attack_speed_seed

        pocket = np.asarray(table.pockets[shot.pocket_id])
        target = state.by_id[shot.target_id].xy
        direction = (pocket - target) / max(float(np.linalg.norm(pocket - target)), 1e-9)
        contact = target - 2 * physics.radius * direction
        origin = np.asarray(
            shot.cue_position
            if state.cue_in_hand and shot.cue_position is not None
            else state.cue.xy
        )
        dc = float(np.linalg.norm(contact - origin))
        cut = float((contact - origin) @ direction) / max(dc, 1e-9)
        physical_seed = attack_speed_seed(physics, dc, float(np.linalg.norm(pocket - target)), cut)
        yield replace(
            shot,
            cue_speed_mps=min(
                physics.max_cue_speed, max(shot.cue_speed_mps * factor, physical_seed)
            ),
        )
        yield replace(
            shot, cue_speed_mps=min(physics.max_cue_speed, shot.cue_speed_mps * factor * 1.08)
        )
    if kind in ("object_aim_error", "combined_short_and_aim", "cue_aim_error", "pocket_jaw_or_lip"):
        # This is an inverse seed, not an assumed exact correction. Physics
        # verifies both sides and bounded speed variation below.
        delta = float(np.clip(-feedback.get("launch_error_deg", 0.0) * 0.45, -0.6, 0.6))
        if abs(delta) < 0.03:
            dc = max(0.1, feedback.get("cue_path_m", 0.5))
            delta = float(
                np.clip(math.degrees(math.atan2(feedback.get("signed_miss_m", 0), dc)), -0.6, 0.6)
            )
        for offset in (delta, -0.12, 0.12):
            yield replace(shot, phi_deg=(shot.phi_deg + offset) % 360)
    if kind == "cue_pocket_risk" or kind in (
        "object_underhit",
        "object_aim_error",
        "pocket_jaw_or_lip",
    ):
        from .stroke_control import fine_seeds

        yield from fine_seeds(shot, state, physics)


def refine_attacks(planner, state, candidates, goal=None):
    budget = getattr(planner.search, "shot_feedback_budget", 0)
    if not budget or state.pending_choices:
        return [], {"feedback_simulations": 0}
    parents = []
    seen_families = set()
    for c in sorted(candidates, key=lambda c: c.value, reverse=True):
        f = getattr(c, "tactics", {}).get("shot_feedback", {})
        key = (c.shot.target_id, c.shot.pocket_id, c.shot.cue_position, f.get("kind"))
        if not c.shot.pocket_id or f.get("kind") in ("legal_contact", "unknown", None):
            continue
        if f["kind"] == "potted":
            from .shot_quality import corner_entry
            entry = corner_entry(c.shot.target_id, c.tactics.get("nominal_route", {}))
            if not entry or not entry[1]:
                continue
        if key not in seen_families:
            parents.append(c)
            seen_families.add(key)
        if len(parents) >= 3:
            break
    streams = [iter(attack_corrections(state, c, planner.table, planner.physics)) for c in parents]
    seen = {c.shot for c in candidates}
    extra = []
    attempts = 0
    while streams and attempts < budget:
        for stream in list(streams):
            check_planning_budget()
            try:
                shot = next(stream)
            except StopIteration:
                streams.remove(stream)
                continue
            if shot in seen:
                continue
            seen.add(shot)
            shot = make_executable(state, shot, planner.table, planner.physics)
            if shot is None:
                continue
            attempts += 1
            c = planner.evaluate(state, shot, goal)
            if c is not None:
                c.tactics["feedback_refinement"] = {
                    "source": "observed nominal short/aim/pocket residual",
                    "verified_by_physics": True,
                }
                extra.append(c)
            if attempts >= budget:
                break
    return extra, {
        "feedback_simulations": attempts,
        "failure_kinds": dict(Counter(c.tactics["shot_feedback"]["kind"] for c in parents)),
    }


def remember_escape(state, shot, outcome, legal, table, physics):
    if shot.intent not in ("escape", "multi_escape") and not cue_rails(outcome):
        return ()
    f = diagnose_shot(state, shot, outcome, table, physics)
    if legal:
        return ()
    intended_rails = re.search(r"(\d+)_rail_escape", shot.technique)
    record = EscapeAttempt(
        position_key(state),
        shot.target_id,
        (shot.phi_deg, shot.cue_speed_mps, shot.side, shot.top, shot.elevation_deg),
        int(intended_rails[1]) if intended_rails else f["cue_rails"],
        f.get("signed_miss_m", 0.0),
        f.get("shortfall_m", 0.0),
        f["kind"],
        False,
        shot.cue_position,
        f.get("cue_path_m", 0.0),
    )
    history = [r for r in state.escape_history if r.position_key == record.position_key]
    return tuple([*history, record][-6:])
