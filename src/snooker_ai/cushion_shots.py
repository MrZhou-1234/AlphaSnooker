"""Finite direct-contact proposals from a rail; physics still determines safety.

Blocked targets are left to the escape constructor. The feature stays opt-in.
"""

from __future__ import annotations

import math

import numpy as np

from .cueing import make_executable
from .geometry import path_clear
from .model import Shot
from .tactical_routes import route_speed


def cue_rail_gap(state, table):
    cue = state.cue
    return min(cue.x, table.width - cue.x, cue.y, table.length - cue.y)


def is_cue_on_cushion(state, table, physics, margin=0.02):
    return cue_rail_gap(state, table) < float(physics.radius) + margin


def cushion_rest_shots(state, table, physics, max_shots=12):
    if max_shots <= 0 or state.cue_in_hand or not is_cue_on_cushion(state, table, physics):
        return []
    cue, radius = state.cue.xy, float(physics.radius)
    targets = []
    for identity in state.legal_ids:
        target = state.by_id.get(identity)
        if target is None:
            continue
        delta = target.xy - cue
        distance = float(np.linalg.norm(delta))
        if distance <= 2 * radius + 0.001:
            continue
        contact = target.xy - 2 * radius * delta / distance
        if not path_clear(state, cue, contact, {"cue", identity}, radius):
            continue
        targets.append((distance, identity, math.degrees(math.atan2(delta[1], delta[0]))))
    targets.sort()
    top = min(0.18, physics.max_tip_offset)
    shots = []
    # Central contact on each visible target first. Offsets are fractions of the
    # angular contact aperture, not +/-12 degrees which miss distant targets.
    for factor, side in ((1.0, 0), (1.2, 0), (1.0, -1), (1.0, 1), (1.2, -1), (1.2, 1)):
        for distance, identity, base in targets[:max_shots]:
            offset = min(4.0, 0.35 * math.degrees(math.asin(min(1.0, 2 * radius / distance))))
            speed = min(physics.max_cue_speed, factor * route_speed(distance, 0, physics))
            proposed = Shot(
                (base + side * offset) % 360.0,
                speed,
                top=top,
                elevation_deg=min(4.0, physics.max_elevation_deg),
                target_id=identity,
                intent="safety",
                technique="cushion_rest",
            )
            executable = make_executable(state, proposed, table, physics)
            if executable is None or executable in shots:
                continue
            shots.append(executable)
            if len(shots) >= max_shots:
                return shots
    return shots


def cushion_attack_shots(state, table, physics, max_shots=12):
    """Six-pocket rail-supported attacks with high/centre/low tip proposals.

    A low tip is only a proposal: the swept-cue check must find a legal elevation.
    This models cue geometry, not human reach or a particular mechanical rest.
    """
    from .geometry import cueing_for_route, direct_aim_point, angle, unit
    if state.cue_in_hand or not is_cue_on_cushion(state, table, physics):
        return []
    proposals = []
    for identity in state.legal_ids:
        target = state.by_id[identity]
        for pocket, xy in table.pockets.items():
            support = cueing_for_route(state, identity, pocket, table, physics)
            if support is None:
                continue
            aim = direct_aim_point(target.xy, pocket, table, physics.radius)
            outgoing = unit(aim-target.xy)
            ghost = target.xy-2*physics.radius*outgoing
            incoming = unit(ghost-state.cue.xy)
            cut = float(incoming@outgoing)
            if (cut <= .1 or not path_clear(state,target.xy,aim,{"cue",identity},physics.radius)
                    or not path_clear(state,state.cue.xy,ghost,{"cue",identity},physics.radius)):
                continue
            distance = float(np.linalg.norm(ghost-state.cue.xy))+float(np.linalg.norm(np.asarray(xy)-target.xy))/max(cut*cut,.05)
            speed = min(physics.max_cue_speed,route_speed(distance,0,physics))
            for top in (.18, 0., -.25):
                shot=make_executable(state,Shot(angle(incoming),speed,top=top,
                    target_id=identity,pocket_id=pocket,intent="attack",technique="cushion_attack"),table,physics)
                if shot is not None:
                    proposals.append((distance,shot))
    buckets={pocket:[] for pocket in table.pockets}
    for _,shot in sorted(proposals,key=lambda row:row[0]): buckets[shot.pocket_id].append(shot)
    selected=[]
    while len(selected)<max_shots and any(buckets.values()):
        for bucket in buckets.values():
            if bucket and len(selected)<max_shots: selected.append(bucket.pop(0))
    return selected
