"""Calibratable shelf/lip approximation on top of pooltool's jaw collisions.

The free-fall test applies only to paths that would cross the unsupported mouth
and return onto the table. Deep entries still use the pocket capture resolver.
This is a reduced model, not a 3D mesh simulation of the pocket liner.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np


@dataclass(frozen=True)
class PocketEntry:
    accepted: bool
    speed_mps: float
    incidence_cos: float
    unsupported_time_s: float
    fall_distance_m: float
    returns_to_table: bool


def pocket_entry(rvw, pocket, table, radius, gravity, sliding_friction):
    position, velocity, omega = np.asarray(rvw, dtype=float)
    center = np.asarray(pocket.center[:2])
    delta = position[:2] - center
    distance = float(np.linalg.norm(delta))
    normal = delta / max(distance, 1e-12)
    speed = float(np.linalg.norm(velocity[:2]))
    inward = max(0.0, -float(np.dot(velocity[:2], normal)))
    cosine = inward / max(speed, 1e-12)
    shelf = table.side_shelf_depth if pocket.id in {"lc", "rc"} else table.corner_shelf_depth
    # Short supported shelf travel changes the entry velocity according to the
    # bottom-contact slip (therefore both spin and linear speed matter).
    slip = velocity[:2] + np.array((-radius * omega[1], radius * omega[0]))
    slip_speed = float(np.linalg.norm(slip))
    effective = velocity[:2].copy()
    if slip_speed > 1e-12 and speed > 1e-12:
        dv = min(sliding_friction * gravity * shelf / speed, slip_speed / 3.5)
        effective -= dv * slip / slip_speed
    effective_speed = float(np.linalg.norm(effective))
    direction = effective / max(effective_speed, 1e-12)
    chord = max(0.0, -2 * float(np.dot(delta, direction)))
    exit_xy = position[:2] + chord * direction
    # Only a skim that exits toward supported slate can be rejected by this
    # shelf model. The far wall/liner of a deep pocket is not a slate ledge.
    returns = bool(0 <= exit_xy[0] <= table.width and 0 <= exit_xy[1] <= table.length)
    unsupported = max(0.0, chord - 2 * shelf)
    time = unsupported / max(effective_speed, 1e-9)
    fall = 0.5 * gravity * time**2
    accepted = not returns or effective_speed < 0.02 or fall >= table.pocket_drop_clearance
    return PocketEntry(accepted, speed, cosine, time, fall, returns)


class ShelfPocketResolver:
    def __init__(self, table):
        self.table = table
        self.interactions = []

    def resolve(self, ball, pocket, inplace=False):
        from pooltool import constants
        from pooltool.objects.ball.datatypes import BallState
        from pooltool.physics.resolve.ball_pocket import CanonicalBallPocket

        if not inplace:
            ball, pocket = ball.copy(), pocket.copy()
        p = ball.params
        entry = pocket_entry(ball.state.rvw, pocket, self.table, p.R, p.g, p.u_s)
        self.interactions.append(dict(ball_id=ball.id, pocket_id=pocket.id, **asdict(entry)))
        if entry.accepted:
            return CanonicalBallPocket().resolve(ball, pocket, inplace=True)
        rvw = ball.state.rvw.copy()
        normal = np.array((*((rvw[0, :2] - pocket.center[:2]) / pocket.radius), 0.0))
        normal /= max(float(np.linalg.norm(normal)), 1e-12)
        vn = float(np.dot(rvw[1], normal))
        normal_dv = max(0.0, -(1 + self.table.pocket_lip_restitution) * vn)
        slip = rvw[1] + np.cross(rvw[2], -p.R * normal)
        tangential = slip - np.dot(slip, normal) * normal
        tangent_speed = float(np.linalg.norm(tangential))
        tangent_dv = min(tangent_speed / 3.5, self.table.pocket_lip_friction * normal_dv)
        friction = -tangent_dv * tangential / max(tangent_speed, 1e-12)
        rvw[1] += normal_dv * normal + friction
        rvw[2] += (2.5 / p.R) * np.cross(-normal, friction)
        rvw[1, 2] = 0.0
        # Move to the supported side of the boundary; otherwise the event
        # detector can rediscover the same rejected entry at t=0.
        rvw[0, :2] = pocket.center[:2] + (pocket.radius + 1e-7) * normal[:2]
        rvw[0, 2] = p.R
        ball.state = BallState(rvw, constants.sliding)
        return ball, pocket


def perturb_table(table, uncertainty, rng):
    """Correlated aperture uncertainty; reject impossible sampled geometries."""
    if uncertainty.fixed_world:
        return table
    sigma = uncertainty.pocket_geometry_relative_std
    if sigma == 0:
        return table
    scale = float(np.clip(np.exp(rng.normal(0, sigma)), 0.85, 1.15))
    return replace(
        table,
        corner_pocket_width=table.corner_pocket_width * scale,
        side_pocket_width=table.side_pocket_width * scale,
        corner_jaw_radius=table.corner_jaw_radius / scale,
        side_jaw_radius=table.side_jaw_radius / scale,
        corner_shelf_depth=table.corner_shelf_depth / scale,
        side_shelf_depth=table.side_shelf_depth / scale,
    )
