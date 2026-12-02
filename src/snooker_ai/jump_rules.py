"""WPBSA jump-shot exceptions applied to observed airborne crossings."""

from __future__ import annotations

import numpy as np


def illegal_crossings(state, shot, crossings, events, radius):
    touching = {
        b.id
        for b in state.balls
        if b.id != "cue" and np.linalg.norm(b.xy - state.cue.xy) <= 2 * radius + 1e-6
    }
    contacts = [e for e in events if e["type"] == "ball_ball" and "cue" in e["ids"]]
    first = contacts[0] if contacts else None
    first_ids = set(first["ids"]) - {"cue"} if first else set()
    legal = set(state.on_ids) if state.phase == "red" else {shot.target_id}
    if state.free_ball:
        legal.add(shot.target_id)
    illegal = []
    for crossing in crossings:
        identity = crossing["ball_id"]
        time = crossing["time"]
        allowed = False
        if first and first["time"] < time and not first_ids & touching:
            if identity not in first_ids:
                allowed = True  # 2.20(a): an earlier hit, then over another ball.
            elif first_ids <= legal:
                allowed = any(
                    first["time"] < e["time"] < time
                    and "cue" in e["ids"]
                    and (
                        e["type"] in ("ball_linear_cushion", "ball_circular_cushion")
                        or e["type"] == "ball_ball"
                        and identity not in e["ids"]
                    )
                    for e in events
                )
        if not allowed and identity not in touching and crossing.get("landing_xy") is not None:
            hit = any(
                identity in e["ids"] and e["time"] <= crossing["landing_time"] for e in contacts
            )
            target = np.asarray(crossing["object_landing_xy"])
            entry = np.asarray(crossing["entry_xy"])
            landing = np.asarray(crossing["landing_xy"])
            if hit and float((entry - target) @ (landing - target)) >= -1e-9:
                allowed = True
        if not allowed:
            illegal.append(identity)
    return tuple(sorted(set(illegal)))
