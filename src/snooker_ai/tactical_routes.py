"""Constructive skill routes. Geometry proposes; physics and the referee decide.

All budgets are finite. An absent route is a search failure, never evidence that
the opponent cannot escape. No personal opponent profile is used here.
"""

from __future__ import annotations

import math
from dataclasses import replace
from itertools import product

import numpy as np

from .geometry import angle, path_clear, pot_options, segment_distance, unit
from .model import Shot
from .planning_budget import check_planning_budget
from .shot_seeds import attack_speed_seed, squirt_correction
from .table_geometry import ball_position_allowed


def reflect(point, rail, table, radius):
    point = np.array(point, dtype=float)
    axis, boundary = (
        (0, radius),
        (0, table.width - radius),
        (1, radius),
        (1, table.length - radius),
    )[rail]
    point[axis] = 2 * boundary - point[axis]
    return point


def rail_route(start, end, rails, table, radius):
    """Unfold a specified rail order, then verify every forward intersection."""
    image = np.array(end, dtype=float)
    for rail in reversed(rails):
        image = reflect(image, rail, table, radius)
    position = np.array(start, dtype=float)
    direction = unit(image - position)
    points = [position.copy()]
    bounds = ((0, radius), (0, table.width - radius), (1, radius), (1, table.length - radius))
    for wanted in rails:
        hits = []
        for rail, (axis, boundary) in enumerate(bounds):
            if abs(direction[axis]) < 1e-10:
                continue
            distance = (boundary - position[axis]) / direction[axis]
            if distance > 1e-7:
                hits.append((distance, rail))
        if not hits:
            return None
        distance, actual = min(hits)
        if actual != wanted:
            return None
        position = position + distance * direction
        # Never reflect across an open pocket throat in a geometric seed.
        if min(np.linalg.norm(position - np.asarray(p)) for p in table.pockets.values()) < 0.085:
            return None
        points.append(position.copy())
        direction = direction.copy()
        direction[bounds[wanted][0]] *= -1
    delta = np.asarray(end) - position
    if (
        float(delta @ direction) <= 0
        or abs(float(direction[0] * delta[1] - direction[1] * delta[0])) > 1e-5
    ):
        return None
    points.append(np.asarray(end, dtype=float))
    return points


def rail_paths(start, end, table, radius, min_rails=1, max_rails=4, limit=12):
    routes = []
    for count in range(min_rails, max_rails + 1):
        check_planning_budget()
        for rails in product(range(4), repeat=count):
            if any(a == b for a, b in zip(rails, rails[1:])):
                continue
            points = rail_route(start, end, rails, table, radius)
            if points is not None:
                distance = sum(float(np.linalg.norm(b - a)) for a, b in zip(points, points[1:]))
                routes.append((distance, rails, points))
    groups = [
        [row for row in sorted(routes, key=lambda r: r[0]) if len(row[1]) == count]
        for count in range(min_rails, max_rails + 1)
    ]
    selected = []
    for index in range(limit):
        for group in groups:
            if index < len(group):
                selected.append(group[index])
                if len(selected) >= limit:
                    return selected
    return selected


def clear_segments(state, points, ignored, radius):
    return all(path_clear(state, a, b, ignored, radius) for a, b in zip(points, points[1:]))


def route_speed(distance, rails, physics, transfer=1.0):
    impact = 2 * physics.cue_mass / (physics.cue_mass + physics.mass)
    return float(
        np.clip(
            (0.18 + math.sqrt(2 * physics.rolling_friction * physics.gravity * distance))
            / max(0.2, impact * 0.72 * transfer * physics.cushion_restitution**rails),
            0.12,
            physics.max_cue_speed,
        )
    )


def escape_routes(state, table, physics, max_rails=4, limit=20):
    """Collision-free centre-line kick seeds, balanced over rail count and target."""
    rows = []
    r = physics.radius
    for identity in state.legal_ids:
        target = state.by_id[identity]
        if path_clear(state, state.cue.xy, target.xy, {"cue", identity}, r):
            points = [state.cue.xy, target.xy]
            rows.append((0, float(np.linalg.norm(points[1] - points[0])), identity, points))
        for distance, rails, points in rail_paths(
            state.cue.xy, target.xy, table, r, max_rails=max_rails, limit=16
        ):
            if clear_segments(state, points, {"cue", identity}, r):
                rows.append((len(rails), distance, identity, points))
    rows.sort(key=lambda x: (x[0], x[1]))
    # Keep longer routes available when shorter paths are blocked or tactically bad.
    selected = []
    for index in range(limit):
        for count in range(max_rails + 1):
            group = [row for row in rows if row[0] == count]
            if index < len(group):
                selected.append(group[index])
                if len(selected) >= limit:
                    return selected
    return selected


def escape_seeds(state, table, physics, limit=24):
    routes = escape_routes(state, table, physics, limit=max(1, limit // 3))
    for rails, distance, identity, points in routes:
        for factor, side in ((1.15, 0), (0.95, -0.2), (1.35, 0.2)):
            yield Shot(
                (angle(points[1] - points[0]) - squirt_correction(physics, side)) % 360,
                min(physics.max_cue_speed, route_speed(distance, rails, physics) * factor),
                side=side,
                target_id=identity,
                intent="multi_escape" if rails > 2 else "escape",
                technique=f"{rails}_rail_escape",
            )


def combination_seeds(state, table, physics, limit=36):
    """Back-chain two/three red contacts; include offset and touching plants."""
    if state.phase != "red" or len(state.reds) < 2:
        return
    r = physics.radius
    proposals = []
    for last in state.reds:
        check_planning_budget()
        for pocket, xy in table.pockets.items():
            predecessors = sorted(
                (b for b in state.reds if b.id != last.id),
                key=lambda b: np.linalg.norm(b.xy - last.xy),
            )[:4]
            chains = [(first, last) for first in predecessors]
            chains += [
                (first, middle, last)
                for middle in predecessors[:2]
                for first in sorted(
                    (b for b in state.reds if b.id not in (middle.id, last.id)),
                    key=lambda b: np.linalg.norm(b.xy - middle.xy),
                )[:2]
            ]
            for chain in chains:
                chain_ids = {"cue", *(b.id for b in chain)}
                if not path_clear(state, last.xy, np.asarray(xy), chain_ids, r):
                    continue
                direction = unit(np.asarray(xy) - last.xy)
                clear = True
                efficiency = 1.0
                for previous, following in reversed(list(zip(chain, chain[1:]))):
                    destination = following.xy - 2 * r * direction
                    delta = destination - previous.xy
                    # A touching plant is aimed through the contact line, not
                    # through a zero-length ghost-vector.
                    if np.linalg.norm(delta) < 1e-5:
                        delta = following.xy - previous.xy
                    incoming = unit(delta)
                    efficiency *= max(0.0, float(incoming @ direction))
                    if not path_clear(state, previous.xy, destination, chain_ids, r):
                        clear = False
                        break
                    direction = incoming
                ghost = chain[0].xy - 2 * r * direction
                cut = float(unit(ghost - state.cue.xy) @ direction)
                if (
                    not clear
                    or efficiency < 0.25
                    or cut < 0.2
                    or not ball_position_allowed(ghost, table, r)
                ):
                    continue
                if not path_clear(state, state.cue.xy, ghost, {"cue", chain[0].id}, r):
                    continue
                distance = float(np.linalg.norm(ghost - state.cue.xy))
                distance += sum(
                    float(np.linalg.norm(b.xy - a.xy)) for a, b in zip(chain, chain[1:])
                )
                distance += float(np.linalg.norm(np.asarray(xy) - last.xy))
                # Each additional collision dissipates energy; a centre-tip
                # single-ball rolling-distance seed systematically underhits.
                speed = route_speed(distance, 0, physics, max(0.3, cut * efficiency)) * (
                    1.4 + 0.4 * (len(chain) - 2)
                )
                touching = any(
                    np.linalg.norm(a.xy - b.xy) < 2 * r + 0.003 for a, b in zip(chain, chain[1:])
                )
                for offset, side in ((0, 0), (-0.15, -0.18), (0.15, 0.18)):
                    shot = Shot(
                        (angle(ghost - state.cue.xy) + offset - squirt_correction(physics, side))
                        % 360,
                        min(physics.max_cue_speed, speed),
                        side=side,
                        target_id=chain[0].id,
                        pocket_id=pocket,
                        intent="plant",
                        technique="squeeze_plant" if touching else f"plant_{len(chain)}",
                        contact_sequence=tuple(b.id for b in chain),
                    )
                    proposals.append((efficiency * cut / (1 + distance), shot))
    # Interleave chain lengths so a dense rack cannot hide all three-ball seeds.
    groups = [
        [
            s
            for _, s in sorted(proposals, key=lambda x: x[0], reverse=True)
            if len(s.contact_sequence) == n
        ]
        for n in (2, 3)
    ]
    count = 0
    for index in range(limit):
        for group in groups:
            if index < len(group):
                yield group[index]
                count += 1
                if count >= limit:
                    return


def bank_seeds(state, table, physics, limit=24):
    proposals = []
    r = physics.radius
    for identity in state.legal_ids:
        check_planning_budget()
        target = state.by_id[identity]
        for pocket, xy in table.pockets.items():
            for distance, rails, points in rail_paths(target.xy, np.asarray(xy), table, r, 2, 3, 4):
                direction = unit(points[1] - points[0])
                ghost = target.xy - 2 * r * direction
                cut = float(unit(ghost - state.cue.xy) @ direction)
                if cut < 0.3 or not ball_position_allowed(ghost, table, r):
                    continue
                if not path_clear(
                    state, state.cue.xy, ghost, {"cue", identity}, r
                ) or not clear_segments(state, points, {"cue", identity}, r):
                    continue
                speed = route_speed(
                    distance + float(np.linalg.norm(ghost - state.cue.xy)), len(rails), physics, cut
                )
                for factor in (0.9, 1.15):
                    proposals.append(
                        (
                            distance / max(cut, 0.1),
                            Shot(
                                angle(ghost - state.cue.xy),
                                min(physics.max_cue_speed, speed * factor),
                                target_id=identity,
                                pocket_id=pocket,
                                intent="multi_bank",
                                technique=f"{len(rails)}_rail_bank",
                            ),
                        )
                    )
    # Cover all six pockets before spending the rest on variants of one pocket.
    ordered = sorted(proposals, key=lambda x: x[0])
    buckets = {pocket: [shot for _, shot in ordered if shot.pocket_id == pocket]
               for pocket in table.pockets}
    emitted = 0
    while emitted < limit and any(buckets.values()):
        for bucket in buckets.values():
            if bucket and emitted < limit:
                yield bucket.pop(0)
                emitted += 1


def curved_seeds(state, table, physics, limit=24):
    """Aim around an identified blocker; curvature is always physically checked."""
    r = physics.radius
    rows = []
    for identity in state.legal_ids:
        delta = state.by_id[identity].xy - state.cue.xy
        distance = float(np.linalg.norm(delta))
        blockers = [
            b
            for b in state.balls
            if b.id not in ("cue", identity)
            and segment_distance(b.xy, state.cue.xy, state.by_id[identity].xy) < 2 * r + 0.002
        ]
        if not blockers:
            continue
        blocker = min(blockers, key=lambda b: np.linalg.norm(b.xy - state.cue.xy))
        bd = float(np.linalg.norm(blocker.xy - state.cue.xy))
        clearance = math.degrees(math.asin(min(0.95, (2 * r + 0.008) / max(bd, 2 * r + 0.001))))
        elevations = [e for e in (10.0, 20.0, 40.0, 60.0, 75.0) if e <= physics.max_elevation_deg]
        for elevation in elevations:
            for side in (-0.45, 0.45):
                # Both bend signs are tested: the actual backend owns the
                # side/elevation convention; never assume a clear curve.
                # Bounds are centred on the actual obstacle, which can cover
                # only one edge of the target. Centring on the target itself
                # incorrectly makes every partial snooker a full-ball swerve.
                for offset in (-clearance, clearance):
                    rows.append(
                        Shot(
                            (
                                angle(blocker.xy - state.cue.xy)
                                + offset
                                - squirt_correction(physics, side)
                            )
                            % 360,
                            min(
                                physics.max_elevated_cue_speed,
                                route_speed(distance, 0, physics) * 1.6,
                            ),
                            side=side,
                            top=-0.15,
                            elevation_deg=elevation,
                            target_id=identity,
                            intent="escape",
                            technique="masse" if elevation > 25 else "swerve",
                            contact_sequence=(identity,),
                        )
                    )
    rows.sort(
        key=lambda s: abs(
            (
                s.phi_deg
                + squirt_correction(physics, s.side)
                - angle(state.by_id[s.target_id].xy - state.cue.xy)
                + 180
            )
            % 360
            - 180
        )
    )
    # Small angular brackets are essential: a useful legal curve can lie
    # between an obstacle contact and a clean miss. Interleave high/low
    # elevation families so the optional 3D profile can actually try massé.
    groups = [[s for s in rows if s.technique == kind] for kind in ("swerve", "masse")]
    count = 0
    for index in range(max((len(g) for g in groups), default=0)):
        for offset in (0.0, 1.0, -1.0):
            for group in groups:
                if index < len(group):
                    yield replace(group[index], phi_deg=(group[index].phi_deg + offset) % 360)
                    count += 1
                    if count >= limit:
                        return


def controlled_seeds(state, table, physics, limit=32):
    """Roll-up, cross-double, two-way and specified second-contact proposals."""
    from .stroke_control import tip_seed

    r = physics.radius
    rows = []
    for identity in state.legal_ids[:8]:
        target = state.by_id[identity]
        delta = target.xy - state.cue.xy
        distance = float(np.linalg.norm(delta))
        if path_clear(state, state.cue.xy, target.xy, {"cue", identity}, r):
            speed = route_speed(max(0.0, distance - 2 * r), 0, physics)
            for f in (0.8, 1.0, 1.15):
                rows.append(
                    Shot(
                        angle(delta),
                        max(0.08, speed * f),
                        top=0.3,
                        target_id=identity,
                        intent="contain",
                        technique="roll_up",
                    )
                )
        if target.y > table.length * 0.5:
            # Send the red across the top half; cue endpoint is scored separately.
            for end in (
                (r + 0.03, table.length * 0.8),
                (table.width - r - 0.03, table.length * 0.8),
            ):
                for d, rails, points in rail_paths(target.xy, np.array(end), table, r, 1, 1, 2):
                    direction = unit(points[1] - target.xy)
                    ghost = target.xy - 2 * r * direction
                    cut = float(unit(ghost - state.cue.xy) @ direction)
                    if cut < 0.15 or not path_clear(
                        state, state.cue.xy, ghost, {"cue", identity}, r
                    ):
                        continue
                    for top in (-0.4, 0, 0.35):
                        rows.append(
                            Shot(
                                angle(ghost - state.cue.xy),
                                route_speed(d + distance, len(rails), physics, max(0.3, cut)),
                                top=top,
                                target_id=identity,
                                intent="safety",
                                technique="cross_double",
                                object_goal=end,
                            )
                        )
    for _, identity, pocket, ghost, cut, dc, do in pot_options(state, table, physics)[:4]:
        base = attack_speed_seed(physics, dc, do, cut)
        incoming = unit(ghost - state.cue.xy)
        normal = unit(state.by_id[identity].xy - ghost)
        tangent = incoming - float(incoming @ normal) * normal
        for top in (-0.4, 0, 0.35):
            rows.append(
                Shot(
                    angle(ghost - state.cue.xy),
                    min(physics.max_cue_speed, base * 1.15),
                    top=top,
                    target_id=identity,
                    pocket_id=pocket,
                    intent="attack",
                    technique="two_way",
                )
            )
        others = sorted(
            (b for b in state.balls if b.id not in ("cue", identity)),
            key=lambda b: np.linalg.norm(b.xy - ghost),
        )[:8]
        for second in others:
            desired = unit(second.xy - ghost)
            # Follow/draw changes the normal component of the stun tangent.
            for ratio in (0.3, 0.8, -0.3, -0.7):
                outgoing = unit(tangent + 0.7 * ratio * incoming)
                if float(outgoing @ desired) < 0.93:
                    continue
                for factor in (1.35, 1.0):
                    speed = min(physics.max_cue_speed, base * factor)
                    rows.append(
                        Shot(
                            angle(ghost - state.cue.xy),
                            speed,
                            top=tip_seed(dc, speed, physics, ratio),
                            target_id=identity,
                            pocket_id=pocket,
                            intent="develop",
                            technique="develop_cannon",
                            contact_sequence=(identity, second.id),
                            contact_spin=ratio,
                        )
                    )
    # Independent non-pot cannon: full/thin legal hit followed by an off-ball.
    for identity in state.legal_ids[:3]:
        target = state.by_id[identity]
        delta = target.xy - state.cue.xy
        distance = float(np.linalg.norm(delta))
        half = math.degrees(math.asin(min(0.99, 2 * r / max(distance, 2 * r))))
        for fraction in (-0.9, -0.65, 0.65, 0.9):
            phi = angle(delta) + fraction * half
            direction = np.array((math.cos(math.radians(phi)), math.sin(math.radians(phi))))
            along = float(delta @ direction)
            offset2 = max(0.0, distance * distance - along * along)
            contact = state.cue.xy + direction * (along - math.sqrt(max(0.0, 4 * r * r - offset2)))
            if not path_clear(state, state.cue.xy, contact, {"cue", identity}, r):
                continue
            normal = unit(target.xy - contact)
            tangent = direction - float(direction @ normal) * normal
            for second in state.balls:
                if (
                    second.id in ("cue", identity)
                    or float(unit(tangent) @ unit(second.xy - contact)) < 0.97
                ):
                    continue
                speed = (
                    route_speed(distance + float(np.linalg.norm(second.xy - contact)), 0, physics)
                    * 1.3
                )
                speed = min(speed, physics.max_cue_speed)
                rows.append(
                    Shot(
                        phi,
                        speed,
                        top=tip_seed(distance - 2 * r, speed, physics),
                        target_id=identity,
                        intent="safety",
                        technique="cannon_safety",
                        contact_sequence=(identity, second.id),
                        contact_spin=0.0,
                    )
                )
    # Round robin prevents many rolls from exhausting all development slots.
    families = {s.technique for s in rows}
    groups = []
    for kind in sorted(families):
        group = [s for s in rows if s.technique == kind]
        if kind == "develop_cannon":
            # Nearby reds are useful development goals; a distant colour on
            # the same approximate tangent must not consume every small slot.
            group.sort(
                key=lambda s: (
                    state.by_id[s.contact_sequence[1]].colour != "red",
                    np.linalg.norm(
                        state.by_id[s.contact_sequence[0]].xy
                        - state.by_id[s.contact_sequence[1]].xy
                    ),
                )
            )
        groups.append(group)
    count = 0
    for index in range(limit):
        for group in groups:
            if index < len(group):
                yield group[index]
                count += 1
                if count >= limit:
                    return


def multi_return_seeds(state, table, physics, limit=12):
    """Three/four-cushion figure-eight returns after a thin legal first contact."""
    r = physics.radius
    proposals = []
    goals = [np.array((x, table.baulk_y * 0.45)) for x in (0.14, table.width - 0.14)]
    for identity in state.legal_ids[:4]:
        check_planning_budget()
        delta = state.by_id[identity].xy - state.cue.xy
        distance = float(np.linalg.norm(delta))
        half = math.asin(min(0.999, 2 * r / max(distance, 2 * r)))
        for fraction in (-0.95, -0.75, 0.75, 0.95):
            phi = math.atan2(delta[1], delta[0]) + fraction * half
            incoming = np.array((math.cos(phi), math.sin(phi)))
            along = float(delta @ incoming)
            offset2 = max(0.0, distance * distance - along * along)
            contact = state.cue.xy + (along - math.sqrt(max(0.0, 4 * r * r - offset2))) * incoming
            normal = unit(state.by_id[identity].xy - contact)
            tangent = incoming - float(incoming @ normal) * normal
            if not path_clear(state, state.cue.xy, contact, {"cue", identity}, r):
                continue
            for goal in goals:
                for travel, rails, points in rail_paths(contact, goal, table, r, 3, 4, 8):
                    align = float(unit(tangent) @ unit(points[1] - contact))
                    if align < 0.97:
                        continue
                    speed = route_speed(
                        distance + travel,
                        len(rails),
                        physics,
                        max(0.3, float(np.linalg.norm(tangent))),
                    )
                    for side in (0.0, -0.25, 0.25):
                        proposals.append(
                            (
                                align,
                                Shot(
                                    (math.degrees(phi) - squirt_correction(physics, side)) % 360,
                                    speed,
                                    side=side,
                                    target_id=identity,
                                    intent="safety",
                                    technique="figure_eight",
                                ),
                            )
                        )
    yield from (s for _, s in sorted(proposals, key=lambda item: item[0], reverse=True)[:limit])


def endgame_seeds(state, table, physics):
    """Explicit black/pink containment and safe black-in-hand opening families."""
    if state.phase not in ("clearance", "respotted_black") or state.clearance_on not in (
        "pink",
        "black",
    ):
        return
    r = physics.radius
    for identity in state.legal_ids:
        target = state.by_id[identity]
        delta = target.xy - state.cue.xy
        half = math.degrees(math.asin(min(0.999, 2 * r / max(float(np.linalg.norm(delta)), 2 * r))))
        for fraction in (-0.97, 0.97, -0.5, 0.5):
            for speed, top in ((0.5, 0), (0.9, -0.4), (1.5, 0.3)):
                yield Shot(
                    angle(delta) + fraction * half,
                    min(speed, physics.max_cue_speed),
                    top=top,
                    target_id=identity,
                    intent="safety",
                    technique="respotted_black"
                    if state.phase == "respotted_black"
                    else "pink_black_safety",
                )
