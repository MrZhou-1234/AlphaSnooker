from __future__ import annotations

import math
from dataclasses import replace
from functools import lru_cache

import numpy as np

from .cueing import assess_cueing, make_executable, rail_gap
from .model import VALUES, Shot
from .planning_budget import check_planning_budget
from .rules import in_hand_positions
from .table_geometry import ball_position_allowed


def unit(v):
    return v / max(float(np.linalg.norm(v)), 1e-12)


def angle(v):
    return math.degrees(math.atan2(v[1], v[0])) % 360


def segment_distance(p, a, b):
    v = b - a
    t = float(np.clip(np.dot(p - a, v) / max(np.dot(v, v), 1e-12), 0, 1))
    return float(np.linalg.norm(p - a - t * v))


def path_clear(state, a, b, ignored, radius):
    return all(
        segment_distance(ball.xy, a, b) > 2 * radius + 0.0003
        for ball in state.balls
        if ball.id not in ignored
    )


@lru_cache(maxsize=32768)
def _corner_aim(x, y, pocket_id, table, radius):
    """Bisect the angular window between the two ball-centre tangents.

    Reflect each corner into the lower left. The jaw offsets follow pooltool's
    pocket layout, without loading the simulator for geometry-only queries.
    A closed window gives a best-effort seed, never a guaranteed pot.
    """
    left, bottom = pocket_id[0] == "l", pocket_id[1] == "b"
    x, y = x if left else table.width-x, y if bottom else table.length-y
    depth = table.corner_pocket_depth / math.sqrt(2)
    dx, dy = -depth-x, -depth-y
    distance = math.hypot(dx, dy)
    if distance <= table.corner_pocket_radius:
        return table.pockets[pocket_id]
    jaw = table.corner_jaw_radius
    offset = table.corner_pocket_width / math.sqrt(2) + jaw / math.tan(
        math.radians((135 + table.corner_pocket_angle) / 2))

    def tangent(jx, jy, side):
        u, v = jx-x, jy-y
        bearing = math.atan2(dx*v-dy*u, dx*u+dy*v)
        return bearing + side * math.asin(min(1, (jaw+radius)/max(1e-12, math.hypot(u, v))))

    half = math.asin(table.corner_pocket_radius / distance)
    lo = max(-half, tangent(-jaw, offset, 1))
    hi = min(half, tangent(offset, -jaw, -1))
    delta = max(-half, min(half, (lo+hi)/2))
    c, s = math.cos(delta), math.sin(delta)
    ax, ay = x + dx*c-dy*s, y + dx*s+dy*c
    return ax if left else table.width-ax, ay if bottom else table.length-ay


def direct_aim_point(target_xy, pocket_id, table, radius):
    if pocket_id in ("lc", "rc"):
        return np.asarray(table.pockets[pocket_id])
    return np.asarray(_corner_aim(*target_xy, pocket_id, table, radius))


def effective_pocket_width(target_xy, pocket_id, table, radius):
    pocket = np.asarray(table.pockets[pocket_id])
    if pocket_id in {"lc", "rc"}:
        outward = np.array((-1.0, 0.0) if pocket_id == "lc" else (1.0, 0.0))
        width, jaw = table.side_pocket_width, table.side_jaw_radius
    else:
        outward = unit(
            np.array((-1.0 if pocket_id[0] == "l" else 1.0, -1.0 if pocket_id[1] == "b" else 1.0))
        )
        width, jaw = table.corner_pocket_width, table.corner_jaw_radius
    alignment = max(0.0, float(np.dot(unit(pocket - target_xy), outward)))
    # Projected aperture and rounded-jaw loss: a proposal/tolerance estimate.
    # Actual acceptance is always decided by collision and shelf simulation.
    return max(0.0, width * alignment - 2 * radius - min(jaw, radius) * (1 - alignment) ** 2)


def option_tolerance(cut, dc, do, width, radius):
    return min(0.1, radius * max(cut, 0.0) * width / max(dc * do, 0.0025))


@lru_cache(maxsize=32768)
def cueing_for_route(state, target_id, pocket, table, physics):
    target = state.by_id[target_id]
    direction = unit(direct_aim_point(target.xy, pocket, table, physics.radius) - target.xy)
    ghost = target.xy - 2 * physics.radius * direction
    probe = make_executable(
        state, Shot(angle(ghost - state.cue.xy), 0.6, target_id=target_id), table, physics
    )
    return assess_cueing(state, probe, table, physics) if probe else None


@lru_cache(maxsize=2048)
def pot_options(state, table, physics):
    r = physics.radius
    cue = state.cue.xy
    options = []
    for i in state.legal_ids:
        check_planning_budget()
        target = state.by_id[i]
        for pocket, xy in table.pockets.items():
            check_planning_budget()
            width = effective_pocket_width(target.xy, pocket, table, r)
            if width <= 0:
                continue
            p = direct_aim_point(target.xy, pocket, table, r)
            direction = unit(p - target.xy)
            ghost = target.xy - 2 * r * direction
            if not ball_position_allowed(ghost, table, r):
                continue
            cut = float(np.dot(unit(ghost - cue), direction))
            if cut < 0.10:
                continue
            if not path_clear(state, cue, ghost, {"cue", i}, r):
                continue
            if not path_clear(state, target.xy, p, {i, "cue"}, r):
                continue
            dc, do = float(np.linalg.norm(ghost - cue)), float(np.linalg.norm(p - target.xy))
            cueing = cueing_for_route(state, i, pocket, table, physics)
            if cueing is None:
                continue
            tolerance = option_tolerance(cut, dc, do, width, r)
            angle_scale = math.radians(0.06) * cueing.noise_multiplier
            # Tolerance quality is an uncalibrated heuristic, not a pot probability.
            difficulty = math.erf(tolerance / (math.sqrt(2) * angle_scale))
            difficulty *= math.exp(-0.12 * dc - 0.15 * do) * cut**0.5
            gap = rail_gap(target.xy, table, r)
            difficulty /= 1 + 0.5 * math.exp(-gap / r) * (1 - cut)
            options.append((difficulty * VALUES[target.colour], i, pocket, ghost, cut, dc, do))
    return sorted(options, key=lambda v: v[0], reverse=True)


def visibility(state, physics):
    if not state.legal_ids:
        return 0.0
    visible = 0
    r = physics.radius
    for i in state.legal_ids:
        b = state.by_id[i]
        normal = unit(b.xy - state.cue.xy)
        tangent = np.array((-normal[1], normal[0]))
        if any(
            path_clear(state, state.cue.xy, b.xy + d * r * tangent, {"cue", i}, r)
            for d in (-1, 0, 1)
        ):
            visible += 1
    return visible / len(state.legal_ids)


def leaf_value(state, table, physics):
    options = pot_options(state, table, physics)
    opportunity = options[0][0] if options else 0.0
    # Distinct accessible targets reward a useful positional zone, rather than
    # one exact nominal landing with no alternative if execution drifts.
    alternatives = len({o[1] for o in options if o[0] >= 0.5 * opportunity}) if opportunity else 0
    return 2.0 * opportunity + 0.15 * min(alternatives, 3) - 1.5 * (1 - visibility(state, physics))


def position_metrics(state, table, physics):
    options = pot_options(state, table, physics) if state.phase != "finished" else []
    if not options:
        return {
            "quality": 0.0,
            "tolerance_rad": 0.0,
            "cut_cos": 0.0,
            "cue_distance_m": 0.0,
            "accessible_targets": 0,
        }
    quality, target, pocket, _, cut, dc, do = options[0]
    width = effective_pocket_width(state.by_id[target].xy, pocket, table, physics.radius)
    return {
        "quality": float(quality),
        "tolerance_rad": option_tolerance(cut, dc, do, width, physics.radius),
        "cut_cos": cut,
        "cue_distance_m": dc,
        "accessible_targets": len({o[1] for o in options}),
    }


def _proposals_one(state, table, physics):
    from .shot_seeds import attack_speed_seed, squirt_correction

    attack, safety, escape = [], [], []
    p = physics
    cue = state.cue.xy
    for _, target_id, pocket, ghost, cut, dc, do in pot_options(state, table, p):
        base = attack_speed_seed(p, dc, do, cut)
        for factor, top, side in (
            (1.3, 0, 0),
            (1.3, -0.35, 0),
            (1.3, 0.35, 0),
            (1.0, 0, 0),
            (1.3, 0.10, -0.25),
            (1.3, 0.10, 0.25),
            (1.6, 0, 0),
            (0.6, 0, 0),
        ):
            base_shot = Shot(
                (angle(ghost - cue) - squirt_correction(p, side)) % 360,
                float(np.clip(base * factor, 0.18, p.max_cue_speed)),
                side,
                top,
                target_id=target_id,
                pocket_id=pocket,
                intent="attack",
            )
            attack.append(base_shot)
            # Aim across the usable mouth, rather than always at one centre
            # line. CEM then refines each angle/force/spin family physically.
            width = effective_pocket_width(state.by_id[target_id].xy, pocket, table, p.radius)
            for offset in (-0.22, 0.22):
                destination = direct_aim_point(state.by_id[target_id].xy, pocket, table, p.radius)
                direction = unit(destination - state.by_id[target_id].xy)
                destination = destination + offset * width * np.array((-direction[1], direction[0]))
                adjusted = state.by_id[target_id].xy - 2 * p.radius * unit(
                    destination - state.by_id[target_id].xy
                )
                attack.append(replace(base_shot,
                    phi_deg=(angle(adjusted - cue) - squirt_correction(p, side)) % 360))
    for i in state.legal_ids:
        b = state.by_id[i]
        delta = b.xy - cue
        dist = float(np.linalg.norm(delta))
        half = math.degrees(math.asin(min(0.999, 2 * p.radius / max(dist, 1e-8))))
        for frac in (0.0, -0.65, 0.65, -0.94, 0.94):
            for speed, top in ((0.45, 0), (1.0, -0.4), (1.8, 0.35), (2.6, 0)):
                safety.append(
                    Shot(
                        angle(delta) + frac * half,
                        min(speed, p.max_cue_speed),
                        0,
                        top,
                        target_id=i,
                        intent="safety",
                    )
                )
        # Unfolded one- and two-cushion kick seeds. Physical search resolves real
        # cushion losses, spin and jaw geometry; reflected lines are only seeds.
        x, y = b.x, b.y
        r, w, length = p.radius, table.width, table.length
        mirrors = [
            (-x + 2 * r, y),
            (2 * (w - r) - x, y),
            (x, -y + 2 * r),
            (x, 2 * (length - r) - y),
            (-x + 2 * r, -y + 2 * r),
            (2 * (w - r) - x, -y + 2 * r),
            (-x + 2 * r, 2 * (length - r) - y),
            (2 * (w - r) - x, 2 * (length - r) - y),
        ]
        for mirror_index, xy in enumerate(mirrors):
            for speed in (1.2, 2.2):
                escape.append(
                    Shot(
                        angle(np.array(xy) - cue),
                        min(speed, p.max_cue_speed),
                        target_id=i,
                        intent="escape",
                        technique=f"{1 if mirror_index < 4 else 2}_rail_escape_mirror",
                    )
                )
        # One-cushion object-ball bank proposals.
        for pocket, xy in table.pockets.items():
            for mirrored, axis, rail in (
                ((2 * r - xy[0], xy[1]), 0, r),
                ((2 * (w - r) - xy[0], xy[1]), 0, w - r),
                ((xy[0], 2 * r - xy[1]), 1, r),
                ((xy[0], 2 * (length - r) - xy[1]), 1, length - r),
            ):
                unfolded = np.asarray(mirrored) - b.xy
                fraction = (
                    (rail - b.xy[axis]) / unfolded[axis] if abs(unfolded[axis]) > 1e-9 else -1
                )
                if not 0 < fraction < 1:
                    continue
                crossing = b.xy + fraction * unfolded
                if not r < crossing[1 - axis] < (length if axis == 0 else w) - r:
                    continue
                direction = unit(unfolded)
                ghost = b.xy - 2 * r * direction
                if np.dot(unit(ghost - cue), direction) > 0.25:
                    escape.append(
                        Shot(
                            angle(ghost - cue),
                            min(1.8, p.max_cue_speed),
                            target_id=i,
                            pocket_id=pocket,
                            intent="bank",
                        )
                    )
    return attack, safety, escape


def _spread(items, n):
    if len(items) <= n:
        return items
    return [items[i] for i in np.linspace(0, len(items) - 1, n, dtype=int)]


def generate_candidates(state, table, physics, limit=96, *, placement_limit=12):
    if state.phase == "finished":
        return []
    from .placement import candidate_placements
    placements = (
        candidate_placements(state,table,physics,placement_limit)
        if state.cue_in_hand
        else [None]
    )
    buckets = [[], [], []]
    for xy in placements:
        check_planning_budget()
        s = (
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
        for bucket, proposals in zip(buckets, _proposals_one(s, table, physics)):
            bucket.extend(replace(a, cue_position=xy) for a in proposals)
    from .advanced_geometry import advanced_proposals

    # Bound construction work for large hand-in-table placement sets.
    for xy in placements[:3]:
        s = (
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
        buckets.append([replace(a, cue_position=xy) for a in advanced_proposals(s, table, physics)])
    if not any(buckets):
        raise ValueError("No valid in-hand placement or candidate stroke")
    # Round-robin coverage keeps safety/escapes in the budget even in dense racks.
    quota = max(1, limit // len(buckets))
    chosen = []
    seen = set()
    if state.cue_in_hand:
        # Reserve physically executable target-aware placement/attack pairs
        # before spreading the remaining budget over defensive families.
        from .placement import placement_options
        from .shot_seeds import attack_speed_seed
        from .stroke_control import tip_seed
        for row in placement_options(state,table,physics,placement_limit)[:4]:
            if not row.get('direct_corridors_clear'):continue
            xy=row['cue_position'];identity=row['target_id'];pocket_id=row['pocket_id']
            direction=unit(direct_aim_point(state.by_id[identity].xy,pocket_id,table,physics.radius)-state.by_id[identity].xy)
            contact=state.by_id[identity].xy-2*physics.radius*direction
            speed=attack_speed_seed(physics,row['cue_distance_m'],row['object_distance_m'],row['cut_cos'])
            top=tip_seed(row['cue_distance_m'],speed,physics,0.)
            for offset in (top,0.):
                shot=make_executable(state,Shot(angle(contact-np.asarray(xy)),speed,top=offset,
                    target_id=identity,pocket_id=pocket_id,intent='attack',cue_position=xy),table,physics)
                if shot is not None and shot not in seen:
                    chosen.append(shot);seen.add(shot)
                if len(chosen)>=max(1,limit//3):break
            if len(chosen)>=max(1,limit//3):break
    for bucket in buckets:
        if len(chosen)>=limit:break
        count = 0
        for action in _spread(bucket, min(len(bucket), quota * 4)):
            if action in seen:
                continue
            seen.add(action)
            executable = make_executable(state, action, table, physics)
            if executable:
                chosen.append(executable)
                count += 1
            if count >= quota:
                break
    if len(chosen) < limit:
        for bucket in buckets:
            for a in bucket:
                if a not in seen:
                    seen.add(a)
                    executable = make_executable(state, a, table, physics)
                    if executable is None:
                        continue
                    chosen.append(executable)
                    if len(chosen) >= limit:
                        break
            if len(chosen) >= limit:
                break
    if not chosen:
        # A direct hit may be blocked from behind; search other executable cue
        # directions for a rail escape instead of emitting an impossible shot.
        for phi in np.arange(0, 360, 5):
            a = Shot(float(phi), 0.6, top=0.25, target_id=state.legal_ids[0], intent="escape")
            feasible = make_executable(state, a, table, physics)
            if feasible:
                chosen.append(feasible)
                if len(chosen) >= limit:
                    break
    if not chosen:
        raise ValueError("No executable stroke within the supported cue elevation range")
    return chosen[:limit]
