"""Uncalibrated geometry diagnostics; legal-pot and legal-contact are separate.

Event/trajectory data describe observed routes. Missing traces are explicitly
geometric proxies. These metadata do not rank actions or modify rewards.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace

import numpy as np

from .cueing import assess_cueing


@dataclass(frozen=True)
class DifficultyWeights:
    bias: float = 3.2
    cue_distance: float = 1.0
    object_distance: float = 0.8
    cut_angle: float = 1.5
    blocked: float = 1.2
    cue_cushion: float = 1.0
    restricted: float = 0.8
    elevation: float = 0.04
    pocket_angle: float = 0.35


@dataclass(frozen=True)
class DifficultyResult:
    # Compatibility field: unknown until a calibrated model has been fitted.
    success_probability: float | None
    difficulty: float | None
    band: str
    features: dict = field(default_factory=dict)
    heuristic_success_score: float | None = None
    objective: str = "unspecified"
    calibrated: bool = False

    def to_dict(self):
        return asdict(self)


def _number(value, default=0.0):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


def _point(value):
    try:
        array = np.asarray(value, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return None
    return array[:2] if len(array) >= 2 and np.isfinite(array[:2]).all() else None


def _angle(first, second):
    denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
    if denominator <= 1e-12:
        return None
    return math.degrees(math.acos(float(np.clip(first @ second / denominator, -1.0, 1.0))))


def _pocket_axis(identity):
    return _point(
        {
            "lc": (-1, 0),
            "rc": (1, 0),
            "lb": (-1, -1),
            "rb": (1, -1),
            "lt": (-1, 1),
            "rt": (1, 1),
        }.get(identity)
    )


def _blocked_path(state, start, end, keep_ids, radius):
    delta = end - start
    for ball in state.balls:
        if ball.id in keep_ids:
            continue
        t = float((ball.xy - start) @ delta / max(float(delta @ delta), 1e-12))
        if np.linalg.norm(ball.xy - start - np.clip(t, 0, 1) * delta) < 2 * radius:
            return True
    return False


def score_features(features, weights=None):
    """A monotone heuristic in [0, 1], not a measured success probability."""
    w = weights or DifficultyWeights()

    def get(key):
        return max(0, _number(features.get(key)))

    z = (
        w.bias
        - w.cue_distance * get("cue_distance_m") / 1.5
        - w.object_distance * get("object_distance_m") / 1.2
        - w.cut_angle * (get("cut_angle_deg") / 60) ** 1.5
        - w.blocked * get("blocked")
        - w.cue_cushion * get("cue_cushion")
        - w.restricted * get("restricted")
        - w.elevation * get("elevation_deg") / 10
        - w.pocket_angle * get("pocket_angle_deg") / 45
    )
    score = 1 / (1 + math.exp(-z)) if z >= 0 else math.exp(z) / (1 + math.exp(z))
    return min(1 - 1e-4, max(1e-4, score))


def classify_band(features, score):
    if (
        not features.get("has_target", True)
        or features.get("objective") == "legal_contact"
        or features.get("intent") in {"escape", "multi_escape"}
    ):
        return "escape"
    if (
        features.get("cueing_feasible") is False
        or _number(features.get("cue_cushion")) >= 0.75
        or _number(features.get("blocked")) >= 0.5
    ):
        return "explore"
    dc = _number(features.get("cue_distance_m"), math.inf)
    do = _number(features.get("object_distance_m"), math.inf)
    cut = _number(features.get("cut_angle_deg"), math.inf)
    if dc <= 1 and do <= 1 and cut <= 20:
        return "easy" if score >= 0.85 else "medium"
    return "hard" if dc >= 1.8 or do >= 1.5 or cut >= 45 else "medium"


def _event_position(event, identity):
    data = (event.get("balls") or {}).get(identity, {})
    if data:
        return _point(data.get("position_m"))
    ids = event.get("ids", ())
    return _point(event.get("position_m")) if ids and ids[0] == identity else None


def _trace(outcome, identity, initial, stop_time, endpoint=None):
    """Bounded polyline, excluding post-contact/post-pot trajectory samples."""
    rows = [(0.0, initial)]
    samples = (getattr(outcome, "trajectories", None) or {}).get(identity, ()) or ()
    for row in samples:
        if isinstance(row, (list, tuple, np.ndarray)) and len(row) >= 3:
            time, point = _number(row[0], math.inf), _point(row[1:3])
            if point is not None and 0 <= time <= stop_time + 1e-9:
                rows.append((time, point))
    for event in getattr(outcome, "events", ()) or ():
        if not isinstance(event, dict):
            continue
        time = _number(event.get("time"), math.inf)
        if identity in (event.get("ids") or ()) and 0 <= time <= stop_time + 1e-9:
            point = _event_position(event, identity)
            if point is not None:
                rows.append((time, point))
    if endpoint is not None:
        rows.append((stop_time, endpoint))
    rows.sort(key=lambda item: item[0])
    if len(rows) > 512:
        rows = [rows[i] for i in np.unique(np.linspace(0, len(rows) - 1, 512, dtype=int))]
    return [p for _, p in rows], "trajectory_polyline" if len(samples) > 2 else "event_polyline"


def _length(points):
    return sum(float(np.linalg.norm(b - a)) for a, b in zip(points, points[1:]))


def estimate_shot_difficulty(state, shot, table, physics, route=None, weights=None, outcome=None):
    """Describe a nominal objective, with explicit trace provenance and unknowns.

    Event-only outcomes omit pocket-entry coordinates. Their final segment to
    the pocket centre is marked as a proxy, not as an observed pocket entry.
    """
    route = route if isinstance(route, dict) else {}
    identity, pocket_id = getattr(shot, "target_id", None), getattr(shot, "pocket_id", None)
    target_ball = state.by_id.get(identity)
    pocket = _point(table.pockets.get(pocket_id)) if pocket_id else None
    placement = _point(getattr(shot, "cue_position", None)) if state.cue_in_hand else None
    cue = placement if placement is not None else np.asarray(state.cue.xy, float)
    placed = replace(
        state,
        balls=tuple(
            replace(b, x=float(cue[0]), y=float(cue[1])) if b.id == "cue" else b
            for b in state.balls
        ),
    )
    radius = float(physics.radius)
    intent = getattr(shot, "intent", "")
    objective = (
        "decision"
        if getattr(shot, "decision", None)
        else "unspecified"
        if target_ball is None
        else "legal_contact"
        if intent in {"escape", "multi_escape"} or pocket is None
        else "legal_pot"
    )
    gap = min(cue[0], table.width - cue[0], cue[1], table.length - cue[1])
    features = {
        "has_target": target_ball is not None,
        "has_pocket": pocket is not None,
        "intent": intent,
        "objective": objective,
        "cue_position_m": cue.tolist(),
        "cue_distance_m": None,
        "object_distance_m": None,
        "cut_angle_deg": None,
        "pocket_angle_deg": None,
        "blocked": 0.0,
        "cue_cushion": float(np.clip((radius + 0.02 - gap) / 0.02, 0, 1)),
        "restricted": 0.0,
        "elevation_deg": _number(getattr(shot, "elevation_deg", 0)),
        "cue_distance_source": "unavailable",
        "object_distance_source": "not_applicable",
    }
    if objective == "decision":
        return DifficultyResult(None, None, "not_applicable", features, objective=objective)
    try:
        assessment = assess_cueing(placed, shot, table, physics)
        features.update(
            cueing_feasible=assessment.feasible,
            cueing_obstacle=assessment.obstacle,
            cueing_clearance_m=assessment.clearance_m,
        )
        features["restricted"] = math.exp(-max(0, assessment.clearance_m) / 0.015)
    except (ValueError, TypeError, FloatingPointError):
        features.update(cueing_feasible=None, cueing_obstacle=None, cueing_clearance_m=None)
    if target_ball is None or (state.cue_in_hand and placement is None):
        features["unavailable_reason"] = "no_target" if target_ball is None else "missing_placement"
        return DifficultyResult(None, None, "escape", features, objective=objective)
    if pocket_id and pocket is None:
        features["unavailable_reason"] = "unknown_pocket"
        return DifficultyResult(None, None, "explore", features, objective=objective)
    target = np.asarray(target_ball.xy, float)
    outgoing = pocket - target if pocket is not None else None
    direction = outgoing if outgoing is not None else target - cue
    contact = target - 2 * radius * direction / max(float(np.linalg.norm(direction)), 1e-12)
    features.update(
        cue_distance_m=float(np.linalg.norm(contact - cue)),
        cue_distance_source="direct_contact_proxy",
    )
    if outgoing is not None:
        features.update(
            object_distance_m=float(np.linalg.norm(outgoing)),
            object_distance_source="direct_pocket_proxy",
            cut_angle_deg=_angle(contact - cue, outgoing),
        )
        axis = _pocket_axis(pocket_id)
        features["pocket_angle_deg"] = _angle(outgoing, axis) if axis is not None else None
    blocked = _blocked_path(placed, cue, contact, {"cue", identity}, radius)
    complex_route = bool(
        route.get("cue_cushion_before_first_ball")
        or route.get("target_cushion_before_pot")
        or intent in {"bank", "multi_bank", "plant"}
        or getattr(shot, "technique", "") in {"swerve", "masse"}
    )
    features.update(
        direct_path_blocked=blocked,
        route_complex=complex_route,
        blocked=float(bool(route.get("blocked") or (blocked and not complex_route))),
    )
    if outcome is not None:
        events = sorted(
            (e for e in (getattr(outcome, "events", None) or ()) if isinstance(e, dict)),
            key=lambda e: _number(e.get("time")),
        )
        hit = next(
            (
                e
                for e in events
                if "ball_ball" in str(e.get("type", "")) and "cue" in (e.get("ids") or ())
            ),
            None,
        )
        if hit is not None:
            points, source = _trace(
                outcome, "cue", cue, _number(hit.get("time")), _event_position(hit, "cue")
            )
            if len(points) > 1:
                features.update(cue_distance_m=_length(points), cue_distance_source=source)
            vin = _point((hit.get("balls") or {}).get("cue", {}).get("velocity_before_mps"))
            vout = _point((hit.get("balls") or {}).get(identity, {}).get("velocity_after_mps"))
            if vin is not None and vout is not None and outgoing is not None:
                actual_cut = _angle(vin, vout)
                if actual_cut is not None:
                    features["cut_angle_deg"] = actual_cut
        if outgoing is not None:
            pot = next(
                (
                    e
                    for e in events
                    if "ball_pocket" in str(e.get("type", ""))
                    and e.get("ids")
                    and e["ids"][0] == identity
                ),
                None,
            )
            stop = _number(pot.get("time")) if pot else _number(getattr(outcome, "duration", 0))
            endpoint = (
                None if pot else _point(getattr(outcome, "final_positions", {}).get(identity))
            )
            points, source = _trace(outcome, identity, target, stop, endpoint)
            features["object_observed_polyline_m"] = _length(points)
            if pot and source == "event_polyline":
                points.append(pocket)
                source += "_pocket_centre_proxy"
            elif not pot:
                # A stopped object has travelled only part of the intended pot
                # route. Do not turn an underhit into a zero-distance easy pot.
                points.append(pocket)
                source += "_remaining_pocket_proxy"
            if len(points) > 1:
                features.update(object_distance_m=_length(points), object_distance_source=source)
                final_direction = next(
                    (
                        b - a
                        for a, b in reversed(list(zip(points, points[1:])))
                        if np.linalg.norm(b - a) > 1e-8
                    ),
                    None,
                )
                axis = _pocket_axis(pocket_id)
                if final_direction is not None and axis is not None:
                    features["pocket_angle_deg"] = _angle(final_direction, axis)
    if complex_route and features["cue_distance_source"] == "direct_contact_proxy":
        features["cue_distance_source"] = "route_unknown_direct_lower_bound"
        if features["object_distance_source"] == "direct_pocket_proxy":
            features["object_distance_source"] = "route_unknown_direct_lower_bound"
            features["pocket_angle_deg"] = None
        features["unavailable_reason"] = "unobserved_complex_route"
        return DifficultyResult(
            None,
            None,
            "escape" if objective == "legal_contact" else "explore",
            features,
            objective=objective,
        )
    score = 0.0 if features.get("cueing_feasible") is False else score_features(features, weights)
    return DifficultyResult(
        None, 1 - score, classify_band(features, score), features, score, objective
    )
