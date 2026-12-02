"""Constructive seeds for plants, development, containment and multi-rail routes.

Every seed must still pass the actual collision simulation and referee.
"""

from __future__ import annotations

import math

import numpy as np

from .model import Shot
from .planning_budget import check_planning_budget


def advanced_proposals(state, table, physics):
    from .geometry import angle, path_clear, pot_options, unit
    from .shot_seeds import squirt_correction
    from .strategy import score_context

    r = physics.radius
    cue = state.cue.xy
    c = score_context(state)
    result = []
    # Red-red plants. The nominated first red and the potted second red can differ.
    if state.phase == "red":
        for first in state.reds:
            check_planning_budget()
            for second in state.reds:
                if first.id == second.id:
                    continue
                for pocket, xy in table.pockets.items():
                    check_planning_budget()
                    aim = second.xy - 2 * r * unit(np.asarray(xy) - second.xy)
                    direction = unit(aim - first.xy)
                    ghost = first.xy - 2 * r * direction
                    if np.dot(unit(ghost - cue), direction) < 0.15:
                        continue
                    if not path_clear(state, cue, ghost, {"cue", first.id}, r):
                        continue
                    if not path_clear(state, first.xy, aim, {first.id, second.id}, r):
                        continue
                    if not path_clear(
                        state, second.xy, np.asarray(xy), {first.id, second.id, "cue"}, r
                    ):
                        continue
                    for speed in (0.7, 1.25, 2.0):
                        result.append(
                            Shot(
                                angle(ghost - cue),
                                speed,
                                target_id=first.id,
                                pocket_id=pocket,
                                intent="plant",
                            )
                        )
    # Deliberate pot-and-develop families, including a stun/draw/follow choice.
    for _, target, pocket, ghost, *_ in pot_options(state, table, physics)[:12]:
        if len(state.reds) > 1:
            for top in (-0.55, -0.15, 0.2, 0.55):
                for side in (-0.25, 0, 0.25):
                    for speed in (1.0, 1.8, 2.8):
                        result.append(
                            Shot(
                                (angle(ghost - cue) - squirt_correction(physics, side)) % 360,
                                min(speed, physics.max_cue_speed),
                                side,
                                top,
                                target_id=target,
                                pocket_id=pocket,
                                intent="develop",
                            )
                        )
    legal = [state.by_id[i] for i in state.legal_ids]
    for target in legal:
        if target.id == "cue":
            continue
        delta = target.xy - cue
        dist = float(np.linalg.norm(delta))
        half = math.degrees(math.asin(min(0.999, 2 * r / max(dist, 1e-9))))
        if c.mode in ("protect_lead", "consolidate"):
            for fraction in (-0.97, -0.7, 0.7, 0.97):
                for speed in (0.18, 0.35, 0.6):
                    result.append(
                        Shot(
                            angle(delta) + fraction * half,
                            speed,
                            target_id=target.id,
                            intent="contain",
                        )
                    )
            for pocket, xy in table.pockets.items():
                # Stop on the supported table side of the pocket, rather than potting.
                destination = np.asarray(xy) + 0.14 * unit(
                    np.array((table.width / 2, table.length / 2)) - xy
                )
                direction = unit(destination - target.xy)
                ghost = target.xy - 2 * r * direction
                if np.dot(unit(ghost - cue), direction) < 0.2:
                    continue
                if not path_clear(state, cue, ghost, {"cue", target.id}, r):
                    continue
                distance = np.linalg.norm(destination - target.xy)
                base = math.sqrt(2 * physics.rolling_friction * physics.gravity * distance)
                for f in (0.75, 1, 1.3):
                    result.append(
                        Shot(
                            angle(ghost - cue),
                            min(physics.max_cue_speed, max(0.12, base * f)),
                            target_id=target.id,
                            pocket_id=pocket,
                            intent="deny_snooker",
                        )
                    )
        # Controlled rolls behind off-balls; classify only after physical verification.
        off = [b for b in state.balls if b.id not in set(state.on_ids) | {"cue"}]
        for obstacle in off:
            goal = obstacle.xy + unit(obstacle.xy - target.xy) * (
                0.07 if c.needs_penalties else 0.12
            )
            scored = []
            for frac in (-0.96, -0.8, -0.55, 0.55, 0.8, 0.96):
                phi = math.radians(angle(delta) + frac * half)
                vin = np.array((math.cos(phi), math.sin(phi)))
                along = float(delta @ vin)
                perpendicular = np.linalg.norm(delta - along * vin)
                root = math.sqrt(max(0, (2 * r) ** 2 - perpendicular**2))
                impact = cue + (along - root) * vin
                normal = unit(target.xy - impact)
                outgoing = vin - float(vin @ normal) * normal
                desired = unit(goal - impact)
                quality = float(unit(outgoing) @ desired)
                scored.append((quality, frac, impact))
            for _, frac, impact in sorted(scored, key=lambda x: x[0], reverse=True)[:2]:
                for speed in (0.35, 0.65, 1.0, 1.5):
                    result.append(
                        Shot(
                            angle(delta) + frac * half, speed, target_id=target.id, intent="snooker"
                        )
                    )
        # Rectangular unfolding to three/four rail kicks. Real jaw/cushion physics
        # determines acceptance; the unfolded path is not an ideal reflection claim.
        w, length = table.width - 2 * r, table.length - 2 * r
        q = cue - r
        b = target.xy - r
        mirrors = []
        for ix in range(-2, 3):
            for iy in range(-2, 3):
                for sx in (-1, 1):
                    for sy in (-1, 1):
                        p = np.array((2 * ix * w + sx * b[0], 2 * iy * length + sy * b[1]))
                        n = 0
                        for axis, size in ((0, w), (1, length)):
                            lo, hi = sorted((q[axis], p[axis]))
                            n += sum(
                                lo + 1e-7 < k * size < hi - 1e-7
                                for k in range(math.floor(lo / size), math.ceil(hi / size) + 1)
                            )
                        if 3 <= n <= 4:
                            mirrors.append((np.linalg.norm(p - q), p))
        seen = set()
        for _, point in sorted(mirrors, key=lambda x: x[0])[:20]:
            phi = round(angle(point - q), 5)
            if phi in seen:
                continue
            seen.add(phi)
            for side in (-0.25, 0, 0.25):
                result.append(
                    Shot(
                        (phi - squirt_correction(physics, side)) % 360,
                        min(2.4, physics.max_cue_speed),
                        side=side,
                        target_id=target.id,
                        intent="multi_escape",
                    )
                )
        # Two/three cushion object-ball bank seeds.
        for pocket, xy in table.pockets.items():
            for ix, iy, sx, sy in (
                (-1, 0, 1, 1),
                (1, 0, 1, 1),
                (0, -1, 1, 1),
                (0, 1, 1, 1),
                (-1, -1, -1, -1),
                (1, 1, -1, -1),
            ):
                virtual = (
                    np.array((2 * ix * w + sx * (xy[0] - r), 2 * iy * length + sy * (xy[1] - r)))
                    + r
                )
                direction = unit(virtual - target.xy)
                ghost = target.xy - 2 * r * direction
                if np.dot(unit(ghost - cue), direction) > 0.2 and path_clear(
                    state, cue, ghost, {"cue", target.id}, r
                ):
                    result.append(
                        Shot(
                            angle(ghost - cue),
                            min(2.8, physics.max_cue_speed),
                            target_id=target.id,
                            pocket_id=pocket,
                            intent="multi_bank",
                        )
                    )
    return result
