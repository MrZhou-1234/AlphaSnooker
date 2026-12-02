"""Finite-ball ray geometry used by the referee, separately from potting heuristics."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class SnookerAssessment:
    snookered: bool
    full_ball_available: bool
    visible_edges: tuple[tuple[str, bool, bool], ...]
    blocking_ids: tuple[str, ...]
    in_hand_sampled: bool = False


def _ray_blockers(origin, direction, distance, blockers, radius):
    result = []
    for b in blockers:
        delta = b.xy - origin
        along = float(delta @ direction)
        perpendicular = float(np.linalg.norm(delta - along * direction))
        if 0 < along < distance and perpendicular < 2 * radius - 1e-8:
            result.append((along, b.id))
    return [i for _, i in sorted(result)]


def _at(state, xy, physics):
    r = physics.radius
    on = set(state.on_ids)
    blockers = [b for b in state.balls if b.id not in on | {"cue"}]
    edges = []
    all_blockers = set()
    full = False
    for target in state.balls:
        if target.id not in on:
            continue
        delta = target.xy - np.asarray(xy)
        distance = float(np.linalg.norm(delta))
        if distance < 2 * r + 1e-8:
            edges.append((target.id, True, True))
            full = True
            continue
        angle = math.atan2(delta[1], delta[0])
        half = math.asin(min(1, 2 * r / distance))
        views = []
        for a in (angle - half, angle + half):
            blocked = _ray_blockers(
                np.asarray(xy),
                np.array((math.cos(a), math.sin(a))),
                math.sqrt(distance**2 - (2 * r) ** 2),
                blockers,
                r,
            )
            all_blockers.update(blocked[:1])
            views.append(not blocked)
        edges.append((target.id, *views))
        full |= not _ray_blockers(np.asarray(xy), delta / distance, distance, blockers, r)
    return SnookerAssessment(
        not any(left and right for _, left, right in edges),
        full,
        tuple(edges),
        tuple(sorted(all_blockers)),
    )


def snooker_assessment(state, table, physics):
    if not state.on_ids or state.phase == "finished":
        return SnookerAssessment(False, False, (), ())
    if not state.cue_in_hand:
        return _at(state, state.cue.xy, physics)
    from .rules import free_position

    points = []
    if state.hand_area == "table":
        for x in np.linspace(physics.radius, table.width - physics.radius, 17):
            for y in np.linspace(physics.radius, table.length - physics.radius, 33):
                points.append((x, y))
    else:
        points.append((table.width / 2, table.baulk_y))
        for rho in np.linspace(0.02, 1, 10):
            for a in np.linspace(math.pi, 2 * math.pi, 65):
                points.append(
                    (
                        table.width / 2 + rho * table.d_radius * math.cos(a),
                        table.baulk_y + rho * table.d_radius * math.sin(a),
                    )
                )
    balls = [b for b in state.balls if b.id != "cue"]
    chosen = None
    for xy in points:
        if not free_position(xy, balls, table, physics.radius):
            continue
        test = _at(state, np.asarray(xy), physics)
        if chosen is None or (test.full_ball_available and not chosen.full_ball_available):
            chosen = test
        if not test.snookered:
            return replace(test, in_hand_sampled=True)
    if chosen is None:
        return SnookerAssessment(True, False, (), (), True)
    # A sampled D search is not proof: the referee may override using measured facts.
    return replace(chosen, snookered=True, in_hand_sampled=True)
