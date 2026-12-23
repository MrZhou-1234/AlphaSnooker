"""Event-based diagnostics for brittle snooker attack trajectories.

This identifies CONTACT SEQUENCES, not true pocket success probabilities.
In particular, a circular cushion event is a reason to verify an attack under
execution noise, not proof that a legal jaw-assisted pot is impossible.
"""

import math


def _kind(event):
    return str(event.get("type", "")).lower()


def _rail_incidence(contact):
    velocity = contact.get("velocity_before_mps")
    if velocity is None:
        return None, None
    vx, vy = velocity[:2]
    normal, tangent = (vx, vy) if contact["cushion_side"] in ("left", "right") else (vy, vx)
    return math.hypot(vx, vy), math.degrees(math.atan2(abs(normal), abs(tangent)))


def _jaw_turn(contact):
    before, after = contact.get("velocity_before_mps"), contact.get("velocity_after_mps")
    if before is None or after is None:
        return 0.0
    x, y = before[:2]
    u, v = after[:2]
    return math.degrees(math.atan2(abs(x*v-y*u), x*u+y*v))


def route_diagnostics(outcome, target_id):
    events = sorted(getattr(outcome, "events", ()) or (), key=lambda e: e.get("time", 0))
    target_pot = next(
        (e for e in events if "ball_pocket" in _kind(e)
         and e.get("ids") and e["ids"][0] == target_id), None
    )
    first_cue_ball = next(
        (e for e in events if "ball_ball" in _kind(e) and "cue" in e.get("ids", ())), None
    )
    pot_time = float(target_pot["time"]) if target_pot is not None else float("inf")
    hit_time = (
        float(first_cue_ball["time"]) if first_cue_ball is not None else float("inf")
    )
    target_contacts = [
        e for e in events if e.get("ids") and e["ids"][0] == target_id
        and "cushion" in _kind(e) and float(e.get("time", 0)) < pot_time
    ]
    cue_contacts = [
        e for e in events if e.get("ids") and e["ids"][0] == "cue"
        and "cushion" in _kind(e) and float(e.get("time", 0)) < hit_time
    ]
    pocket_id = target_pot["ids"][1] if target_pot is not None and len(target_pot["ids"]) > 1 else None
    adjacent_sides = {"lb": {"left", "bottom"}, "rb": {"right", "bottom"},
                      "lt": {"left", "top"}, "rt": {"right", "top"}}.get(pocket_id, set())
    # A jaw touch during normal pocket entry is distinct from rebounding off
    # the adjacent straight rail. Preserve legacy all-cushion flags below.
    rail_contacts = [e for e in target_contacts if "linear_cushion" in _kind(e)]
    adjacent = [e for e in rail_contacts if e.get("cushion_side") in adjacent_sides]
    contacts = [_rail_incidence(e) for e in adjacent]
    # A later graze must not hide an earlier hard rebound.
    speed, incidence = max(contacts, key=lambda pair: float("inf") if None in pair else
                           max(pair[0]/.45, pair[1]/8), default=(None, None))
    jaws = [e for e in target_contacts if adjacent_sides and "circular_cushion" in _kind(e)
            and e.get("cushion_corner") == pocket_id]
    turn = sum(_jaw_turn(e) for e in jaws)
    return {
        "same_side_cushion_before_corner_pot": bool(adjacent),
        "corner_jaw_deflection_deg": turn,
        # A planning threshold only. Never change an actual pot or its score.
        "corner_jaw_rebound": turn >= 25,
        "same_side_contact_speed_mps": speed,
        "same_side_incidence_deg": incidence,
        # Conservative interactive screening envelope, not a physical law or
        # a measured human probability. An ordinary cross-table bank is distinct.
        "same_side_slow_graze": bool(adjacent and speed is not None and incidence is not None
                                     and speed <= .45 and incidence <= 8),
        "target_potted": target_pot is not None,
        "target_pocket_id": (
            target_pot["ids"][1]
            if target_pot is not None and len(target_pot.get("ids", ())) > 1 else None
        ),
        "target_rail_before_pot": bool(target_pot is not None and rail_contacts),
        "target_cushion_before_pot": bool(target_pot is not None and target_contacts),
        "target_jaw_before_pot": bool(
            target_pot is not None
            and any("circular_cushion" in _kind(e) for e in target_contacts)
        ),
        "target_cushion_count": len(target_contacts) if target_pot is not None else 0,
        "cue_cushion_before_first_ball": bool(cue_contacts and first_cue_ball is not None),
    }
