"""Headless swept-cue geometry, shared by search, training and manual strokes.

The tapered shaft is checked in 3D through the full backstroke. This is a
geometric executability model, not a human posture or airborne-ball model.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace

import numpy as np


class CueingError(ValueError):
    pass


class ExecutionBlocked(CueingError):
    """An unsupported cue/rail or cue/cloth intersection, not a rules foul."""


def rail_gap(xy, table, radius):
    x, y = xy
    return max(0.0, min(x, table.width - x, y, table.length - y) - radius)


@dataclass(frozen=True)
class CueingAssessment:
    feasible: bool
    clearance_m: float
    obstacle: str | None
    noise_multiplier: float
    support_clearance_m: float = 1.0
    support_obstacle: str | None = None
    ball_contacts: tuple[str, ...] = ()
    back_clearance_m: float = 1.0
    comfort: float = 0.0
    stance: str = "restricted"

    def to_dict(self):
        return asdict(self)


def cue_axis(state, shot, physics):
    phi, theta = math.radians(shot.phi_deg), math.radians(shot.elevation_deg)
    forward = np.array((math.cos(phi), math.sin(phi), 0.0))
    left = np.array((-math.sin(phi), math.cos(phi), 0.0))
    backward = -math.cos(theta) * forward + np.array((0.0, 0.0, math.sin(theta)))
    up = math.sin(theta) * forward + np.array((0.0, 0.0, math.cos(theta)))
    xy = shot.cue_position if shot.cue_position is not None else state.cue.xy
    center = np.array((*xy, physics.radius))
    # pooltool Cue.a/b describe the contact normal in the cue frame.
    normal_depth = math.sqrt(max(0.0, 1 - shot.side**2 - shot.top**2))
    tip = center + physics.radius * (normal_depth * backward + shot.side * left + shot.top * up)
    return tip, backward


def execution_noise_multiplier(assessment, uncertainty):
    """Actuator noise only; never reduce world/vision/cloth uncertainty."""
    gain = uncertainty.difficulty_noise_gain
    restriction = 1 + gain * (assessment.noise_multiplier - 1)
    comfort = getattr(assessment, "comfort", 0.0)
    free_scale = getattr(uncertainty, "free_stance_noise_scale", 1.0)
    # gain=0 remains the documented geometry-independent actuator profile.
    return max(0.05, restriction * (1 - min(1.0, gain) * comfort * (1 - free_scale)))


def assess_cueing(state, shot, table, physics):
    tip, axis = cue_axis(state, shot, physics)
    sweep_length = physics.cue_length + physics.cue_backstroke
    taper = (physics.cue_butt_radius - physics.cue_shaft_radius) / physics.cue_length

    # The widest shaft section that passes each point during the backstroke.
    def shaft_radius(t):
        return physics.cue_shaft_radius + taper * min(t, physics.cue_length)

    clearance, obstacle = float("inf"), None
    support_clearance, support_obstacle = float("inf"), None
    ball_contacts = []
    r = physics.radius
    for ball in state.balls:
        if ball.id == "cue":
            continue
        center = np.array((ball.x, ball.y, r))
        delta = center - tip
        projection = float(np.dot(delta, axis))
        # Minimise distance to a linearly tapered capsule analytically.
        perpendicular = math.sqrt(max(0.0, float(np.dot(delta, delta)) - projection**2))
        taper_t = float(
            np.clip(
                projection + taper * perpendicular / math.sqrt(1 - taper**2), 0, physics.cue_length
            )
        )
        butt_t = float(np.clip(projection, physics.cue_length, sweep_length))
        gap = min(
            float(np.linalg.norm(center - tip - t * axis)) - r - shaft_radius(t)
            for t in (taper_t, butt_t)
        )
        if gap < clearance:
            clearance, obstacle = gap, f"ball:{ball.id}"
        if gap < -1e-9:
            ball_contacts.append(ball.id)
    back_clearance = min(clearance, 1.0)
    # Check the full top-rail strip, including shaft radius before the
    # centreline reaches the edge. Pocket openings are conservatively included.
    cloth_checks = [0.0, physics.cue_length, sweep_length]
    for coordinate, boundary, outward, name in (
        (0, 0.0, -1, "left_rail"),
        (0, table.width, 1, "right_rail"),
        (1, 0.0, -1, "bottom_rail"),
        (1, table.length, 1, "top_rail"),
    ):
        if outward * axis[coordinate] <= 1e-10:
            continue
        crossing = (boundary - tip[coordinate]) / axis[coordinate]
        cloth_checks.append(float(np.clip(crossing, 0, sweep_length)))
        t = crossing - shaft_radius(max(0.0, crossing)) / abs(axis[coordinate])
        end = crossing + (table.rail_top_width + physics.cue_butt_radius) / abs(axis[coordinate])
        if t > sweep_length or end < 0:
            continue
        for t in (
            max(0.0, t),
            min(sweep_length, end),
            float(np.clip(physics.cue_length, max(0.0, t), min(sweep_length, end))),
        ):
            gap = tip[2] + t * axis[2] - shaft_radius(t) - table.cushion_height
            if gap < support_clearance:
                support_clearance, support_obstacle = float(gap), name
            if gap < clearance:
                clearance, obstacle = float(gap), name
    for t in cloth_checks:
        point = tip + t * axis
        if 0 <= point[0] <= table.width and 0 <= point[1] <= table.length:
            gap = point[2] - shaft_radius(t)
            if gap < support_clearance:
                support_clearance, support_obstacle = float(gap), "cloth"
            if gap < clearance:
                clearance, obstacle = float(gap), "cloth"
    # Always finite so reports can be strict JSON.
    clearance = min(clearance, 1.0)
    cue_xy = shot.cue_position if shot.cue_position is not None else state.cue.xy
    rail_difficulty = math.exp(-rail_gap(cue_xy, table, r) / r)
    target = state.by_id.get(shot.target_id)
    close = 0.0
    separation = 1.0
    if target:
        separation = max(0.0, float(np.linalg.norm(np.asarray(cue_xy) - target.xy)) - 2 * r)
        close = math.exp(-separation / r)
    # Cloth clearance constrains execution, but an ordinary horizontal stroke
    # always has small cloth clearance. It must not imply a back obstruction.
    # The butt clearing a distant rail by a millimetre is normal cue support,
    # not a back snooker. Near-rail difficulty is handled by cue/rail distance.
    noise_clearance = back_clearance
    restricted = math.exp(-max(noise_clearance, 0.0) / 0.015)
    multiplier = 1 + 1.5 * (shot.elevation_deg / physics.max_elevation_deg) ** 2
    multiplier += 0.8 * rail_difficulty + 0.7 * restricted + 0.5 * close
    comfort = max(0.0, 1 - max(rail_difficulty, restricted, close,
                               min(1.0, max(0.,shot.elevation_deg-3) / 6)))
    if clearance < physics.cue_clearance-1e-9:comfort=0.0
    stance = ("on_cushion" if rail_gap(cue_xy, table, r) < 0.025 else
              "back_obstruction" if back_clearance < 0.015 else
              "close_contact" if separation < 0.05 else
              "elevated" if shot.elevation_deg > 3 else "free")
    feasible = clearance >= physics.cue_clearance - 1e-9
    return CueingAssessment(
        feasible,
        clearance,
        obstacle if not feasible else None,
        multiplier,
        min(support_clearance, 1.0),
        support_obstacle,
        tuple(ball_contacts),
        back_clearance,
        comfort,
        stance,
    )


def make_executable(state, shot, table, physics):
    """Raise the cue only as much as needed; never repair an executed stroke."""
    from .planning_budget import check_planning_budget

    check_planning_budget()
    try:
        shot.validate(physics)
    except ValueError:
        return None
    if assess_cueing(state, shot, table, physics).feasible:
        return shot
    # A narrow scan is stable around ball and cushion transitions, where the
    # active obstacle can change. Resolution is a configurable model limit.
    for elevation in np.arange(max(0.5, shot.elevation_deg), physics.max_elevation_deg + 0.01, 0.5):
        check_planning_budget()
        raised = replace(shot, elevation_deg=float(elevation))
        if elevation > 5:
            raised = replace(
                raised, cue_speed_mps=min(raised.cue_speed_mps, physics.max_elevated_cue_speed)
            )
        if assess_cueing(state, raised, table, physics).feasible:
            return raised
    return None


def require_executable(state, shot, table, physics, collision_only=False):
    assessment = assess_cueing(state, shot, table, physics)
    margin = 0.0 if collision_only else physics.cue_clearance
    if assessment.clearance_m < margin - 1e-9:
        raise CueingError(
            f"Cue obstructed by {assessment.obstacle}; clearance={assessment.clearance_m * 1000:.2f} mm. "
            "Adjust direction, tip contact or elevation before previewing."
        )
    return assessment
