"""Position zones, arrival direction, ball roles and explicit development goals."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from .geometry import path_clear, unit
from .model import COLOURS
from .planning_budget import check_planning_budget
from .strategy import score_context
from .table_geometry import ball_position_allowed


def cue_path(outcome):
    """Event-resolved segments, supplemented by continuous samples when present."""
    continuous = outcome.trajectories.get("cue", ())
    if len(continuous) > 2:
        return [np.asarray(p[1:3], dtype=float) for p in continuous]
    points = []
    for event in outcome.events:
        if "cue" not in event.get("ids", ()):
            continue
        data = event.get("balls", {}).get("cue", {})
        position = data.get("position_m", event.get("position_m"))
        if position is not None:
            points.append(np.asarray(position[:2]))
    if "cue" in outcome.final_positions:
        points.append(np.asarray(outcome.final_positions["cue"]))
    return points


def arrival_direction(outcome):
    points = cue_path(outcome)
    for a, b in reversed(list(zip(points, points[1:]))):
        if np.linalg.norm(b - a) > 0.003:
            return unit(b - a)
    return None


@lru_cache(maxsize=1024)
def position_zones(state, table, physics):
    """Finite elongated approach zones for the actual next ball-on, after respots.

    They describe useful regions, not an assertion that a shot can reach them.
    Both sides of an object ball are retained; the continuation search decides
    which side connects to the following red/colour.
    """
    if state.phase == "finished":
        return ()
    zones = []
    r = physics.radius
    for identity in state.legal_ids:
        check_planning_budget()
        target = state.by_id[identity]
        pockets = sorted(
            table.pockets.items(), key=lambda item: np.linalg.norm(np.asarray(item[1]) - target.xy)
        )
        for pocket, xy in pockets[:3]:
            outgoing = unit(np.asarray(xy) - target.xy)
            if not path_clear(state, target.xy, np.asarray(xy), {"cue", identity}, r):
                continue
            for degrees in (0, -20, 20, -35, 35):
                theta = math.radians(degrees)
                incoming = np.array(
                    (
                        math.cos(theta) * outgoing[0] - math.sin(theta) * outgoing[1],
                        math.sin(theta) * outgoing[0] + math.cos(theta) * outgoing[1],
                    )
                )
                centre = target.xy - 0.65 * incoming
                ghost = target.xy - 2 * r * outgoing
                if not ball_position_allowed(centre, table, r) or not path_clear(
                    state, centre, ghost, {"cue", identity}, r
                ):
                    continue
                if any(
                    np.linalg.norm(centre - b.xy) < 2 * r + 0.02
                    for b in state.balls
                    if b.id != "cue"
                ):
                    continue
                zones.append(
                    {
                        "target_id": identity,
                        "pocket_id": pocket,
                        "centre": centre.tolist(),
                        "axis": incoming.tolist(),
                        "long_radius_m": 0.34,
                        "short_radius_m": 0.09,
                        "cut_deg": degrees,
                        "side": "high" if centre[1] > target.y else "low",
                    }
                )
    return tuple(zones)


def zone_profile(state, outcome, table, physics):
    if state.phase == "finished":
        return {
            "terminal": True,
            "zone_score": 1.0,
            "inside": True,
            "arrival_alignment": 0.0,
            "zone": None,
        }
    cue = state.cue.xy
    arrival = arrival_direction(outcome)
    ranked = []
    for zone in position_zones(state, table, physics):
        axis = np.asarray(zone["axis"])
        delta = cue - np.asarray(zone["centre"])
        normal = np.array((-axis[1], axis[0]))
        q = (float(delta @ axis) / zone["long_radius_m"]) ** 2 + (
            float(delta @ normal) / zone["short_radius_m"]
        ) ** 2
        alignment = abs(float(arrival @ axis)) if arrival is not None else 0.0
        # An arrival parallel to the long axis tolerates more speed error.
        score = math.exp(-0.5 * min(q, 100)) * (0.8 + 0.2 * alignment)
        ranked.append((score, q, alignment, zone))
    if not ranked:
        return {
            "terminal": False,
            "zone_score": 0.0,
            "inside": False,
            "arrival_alignment": 0.0,
            "zone": None,
        }
    score, q, alignment, zone = max(ranked, key=lambda x: x[0])
    return {
        "terminal": False,
        "zone_score": score,
        "inside": q <= 1.0,
        "arrival_alignment": alignment,
        "zone": zone,
        "available_zone_targets": len(
            {z["target_id"] for z in position_zones(state, table, physics)}
        ),
    }


@lru_cache(maxsize=1024)
def red_roles(state, table, physics):
    r = physics.radius
    result = {}
    for red in state.reds:
        clear_pockets = []
        for pocket, xy in table.pockets.items():
            if path_clear(state, red.xy, np.asarray(xy), {"cue", red.id}, r):
                clear_pockets.append(pocket)
        tied = any(
            np.linalg.norm(red.xy - other.xy) < 4 * r for other in state.reds if other.id != red.id
        )
        rail = min(red.x, table.width - red.x, red.y, table.length - red.y) < 2.5 * r
        links = [
            b.id
            for b in state.balls
            if b.colour in COLOURS
            and 0.25 < np.linalg.norm(b.xy - red.xy) < 0.9
            and path_clear(state, red.xy, b.xy, {red.id, b.id, "cue"}, r)
        ]
        result[red.id] = {
            "open": bool(clear_pockets) and not tied,
            "tied": tied,
            "insurance": rail or tied,
            "connecting_colours": links,
            "pockets": clear_pockets,
        }
    return result


def contact_sequence(outcome, shot):
    contacts = [e for e in outcome.events if "ball_ball" in str(e.get("type", ""))]
    cue_contacts = [
        next(i for i in e["ids"] if i != "cue") for e in contacts if "cue" in e.get("ids", ())
    ]
    expected = shot.contact_sequence
    if not expected:
        verified = None
    elif shot.intent == "plant":
        index = 0
        pairs = [("cue", expected[0]), *zip(expected, expected[1:])]
        for event in contacts:
            if index < len(pairs) and set(event["ids"]) == set(pairs[index]):
                index += 1
        verified = index == len(pairs) and expected[-1] in outcome.potted
    else:
        verified = tuple(cue_contacts[: len(expected)]) == tuple(expected)
    repeats = sum(a == b for a, b in zip(cue_contacts, cue_contacts[1:]))
    return {
        "expected": list(expected),
        "actual_cue_contacts": cue_contacts,
        "verified": verified,
        "double_kiss_count": repeats,
    }


def development_profile(before, transition, shot, outcome, table, physics):
    a = red_roles(before, table, physics)
    b = red_roles(transition.state, table, physics)
    sequence = contact_sequence(outcome, shot)
    open_before = {i for i, v in a.items() if v["open"]}
    open_after = {i for i, v in b.items() if v["open"]}
    moved = {
        i
        for i in a
        if i in transition.state.by_id
        and np.linalg.norm(before.by_id[i].xy - transition.state.by_id[i].xy) > 0.025
    }
    backups = sorted(
        (open_before & open_after) - moved - set(shot.contact_sequence) - set(outcome.potted)
    )
    # Red equivalents needed after conservatively allowing a colour average of
    # five. This is a planning prior, never an assertion of a guaranteed break.
    context = score_context(before)
    points_to_secure = max(0, math.ceil((context.available - context.margin + 1) / 2))
    needed = math.ceil(points_to_secure / 6)
    needed = min(len(before.reds), needed)
    useful = max(0, min(needed, len(open_after)) - min(needed, len(open_before)))
    unnecessarily_opened = max(0, len(open_after - open_before) - max(0, needed - len(open_before)))
    protected = [i for i, v in a.items() if v["insurance"] and i in b and b[i]["insurance"]]
    links_lost = sum(
        bool(v["connecting_colours"]) and i in b and not b[i]["connecting_colours"]
        for i, v in a.items()
    )
    bonus = 0.0
    if not transition.foul_points and transition.kept_turn:
        bonus = 0.6 * useful - 0.45 * unnecessarily_opened - 0.25 * links_lost
        if shot.technique == "develop_cannon":
            bonus += (
                0.5 * bool(sequence["verified"]) + 0.35 * bool(backups) - 0.7 * bool(not open_after)
            )
        if context.opponent_needs_penalties:
            bonus -= 0.5 * len(open_after - open_before)
    return {
        "open_before": len(open_before),
        "open_after": len(open_after),
        "needed_red_equivalents": needed,
        "backup_reds": backups,
        "insurance_reds": protected,
        "connecting_balls_lost": links_lost,
        "unnecessarily_opened": unnecessarily_opened,
        "contact_sequence": sequence,
        "bonus": float(bonus),
    }


def endpoint_tactics(before, shot, transition, outcome, table, physics):
    result = {"technique": shot.technique, "contact_sequence": contact_sequence(outcome, shot)}
    from .stroke_control import contact_motion

    motion = contact_motion(outcome, physics.radius)
    if motion is not None:
        result["stroke_control"] = motion
        if shot.contact_spin is not None:
            error = motion["spin_ratio"] - shot.contact_spin
            result["stroke_control"] = {
                **motion,
                "requested_spin_ratio": shot.contact_spin,
                "spin_error": error,
                "verified": abs(error) <= 0.06 and motion["target_id"] == shot.target_id,
                "technique": shot.technique,
            }
    bonus = 0.0
    if not transition.foul_points and transition.points and transition.kept_turn:
        result["position_zone"] = zone_profile(transition.state, outcome, table, physics)
        bonus += 0.8 * result["position_zone"]["zone_score"]
    if before.reds:
        result["development"] = development_profile(
            before, transition, shot, outcome, table, physics
        )
        bonus += result["development"]["bonus"]
    sequence = result["contact_sequence"]
    if shot.technique == "cannon_safety":
        bonus += 0.3 * bool(sequence["verified"])
    if sequence["double_kiss_count"] and not shot.contact_sequence:
        bonus -= 0.4 * sequence["double_kiss_count"]
    if shot.technique == "cross_double" and not transition.foul_points:
        target = transition.state.by_id.get(shot.target_id)
        ok = (
            target is not None
            and target.y > table.length / 2
            and transition.state.cue.y <= table.baulk_y
        )
        result["cross_double_endpoints_met"] = bool(ok)
        bonus += 0.5 * bool(ok)
    if shot.technique == "roll_up" and not transition.foul_points:
        target = transition.state.by_id.get(shot.target_id)
        gap = (
            float(np.linalg.norm(target.xy - transition.state.cue.xy)) - 2 * physics.radius
            if target
            else None
        )
        result["roll_up_gap_m"] = gap
        bonus += 0.35 * bool(gap is not None and 0 <= gap < 0.025)
    if shot.technique == "figure_eight":
        first = next(
            (
                e["time"]
                for e in outcome.events
                if "ball_ball" in str(e.get("type", "")) and "cue" in e.get("ids", ())
            ),
            float("inf"),
        )
        rails = sum(
            "cushion" in str(e.get("type", ""))
            and e.get("ids", [None])[0] == "cue"
            and e.get("time", 0) > first
            for e in outcome.events
        )
        ok = rails >= 3 and transition.state.cue.y <= table.baulk_y and not transition.foul_points
        result["multi_return"] = {"rails_after_contact": rails, "endpoints_met": bool(ok)}
        bonus += 0.4 * bool(ok)
    result["tactical_bonus"] = float(bonus)
    return result
