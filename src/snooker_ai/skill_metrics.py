"""Observable skill criteria, independent of a proposal's technique label.

Thresholds describe software exercises, not professional or human success rates.
"""

from __future__ import annotations

import numpy as np

from .position_play import endpoint_tactics
from .stroke_control import contact_motion


def skill_result(name, before, shot, outcome, transition, table, physics, uncertainty):
    legal = not transition.foul_points
    details = endpoint_tactics(before, shot, transition, outcome, table, physics)
    contact = contact_motion(outcome, physics.radius)
    events = outcome.events
    first = next(
        (
            e.get("time", 0)
            for e in events
            if "ball_ball" in str(e.get("type", "")) and "cue" in e.get("ids", ())
        ),
        float("inf"),
    )
    pre_rails = sum(
        "cushion" in str(e.get("type", ""))
        and "cue" in e.get("ids", ())
        and e.get("time", 0) < first
        for e in events
    )
    post_rails = sum(
        "cushion" in str(e.get("type", ""))
        and "cue" in e.get("ids", ())
        and e.get("time", 0) > first
        for e in events
    )
    success = False
    if name in ("stun", "stun_run_through", "stun_screw", "drag") and contact:
        desired = {"stun": 0.0, "stun_run_through": 0.15, "stun_screw": -0.15, "drag": 0.9}[name]
        success = abs(contact["spin_ratio"] - desired) <= (0.15 if name == "drag" else 0.06)
        if name == "drag":
            success = success and shot.top < -0.02
    elif name in ("plant_2", "plant_3", "squeeze_plant"):
        # Check the actual red collision chain, even for an older unlabelled seed.
        chain = ["cue"]
        for event in events:
            ids = event.get("ids", ())
            if "ball_ball" not in str(event.get("type", "")) or chain[-1] not in ids:
                continue
            other = next((i for i in ids if i != chain[-1]), None)
            if other in before.by_id and before.by_id[other].colour == "red" and other not in chain:
                chain.append(other)
        required = 3 if name == "plant_3" else 2
        success = len(chain) - 1 >= required and chain[-1] in outcome.potted
        if name == "squeeze_plant":
            success = success and any(
                np.linalg.norm(before.by_id[a].xy - before.by_id[b].xy)
                <= 2 * physics.radius + 0.003
                for a, b in zip(chain[1:], chain[2:])
            )
    elif name in ("develop_cannon", "cannon_safety"):
        sequence = details["contact_sequence"]
        success = len(sequence["actual_cue_contacts"]) >= 2 and sequence["verified"] is True
        if name == "develop_cannon":
            success = success and transition.points > 0
    elif name == "position_zone":
        success = bool(transition.points and details.get("position_zone", {}).get("inside"))
    elif name == "insurance":
        development = details.get("development", {})
        success = bool(
            transition.points
            and development.get("backup_reds")
            and development.get("unnecessarily_opened", 0) == 0
        )
    elif name == "cross_double":
        target = transition.state.by_id.get(shot.target_id)
        object_rails = sum(
            "cushion" in str(e.get("type", "")) and shot.target_id in e.get("ids", ())
            for e in events
        )
        success = bool(
            target
            and target.y > table.length / 2
            and object_rails
            and transition.state.cue.y <= table.baulk_y
        )
    elif name == "figure_eight":
        success = post_rails >= 3 and transition.state.cue.y <= table.baulk_y
    elif name == "multi_escape":
        success = pre_rails >= 3 and bool(outcome.first_contacts)
    elif name in ("swerve", "masse"):
        # A rail rebound does not count as a curve. Measure departure from the
        # initial trajectory before first ball/rail contact, using real samples.
        cutoff = min(
            (
                e.get("time", float("inf"))
                for e in events
                if "cushion" in str(e.get("type", "")) and "cue" in e.get("ids", ())
            ),
            default=first,
        )
        path = [
            np.asarray(row[1:3])
            for row in outcome.trajectories.get("cue", ())
            if row[0] <= min(first, cutoff)
        ]
        if len(path) >= 3:
            direction = path[1] - path[0]
            direction /= max(np.linalg.norm(direction), 1e-9)
            normal = np.array((-direction[1], direction[0]))
            deviation = max(abs(float((point - path[0]) @ normal)) for point in path)
            success = deviation >= 0.005 and pre_rails == 0 and bool(outcome.first_contacts)
            details["curve_departure_m"] = deviation
        if name == "masse":
            success = success and shot.elevation_deg > 25
    elif name == "clearance":
        success = transition.points > 0
    elif name in ("pink_black", "respotted_black"):
        from .tactics import best_attack_prior

        success = transition.points > 0 or (
            not transition.kept_turn
            and best_attack_prior(transition.state, table, physics, uncertainty) <= 0.3
        )
    elif name == "two_way":
        # A two-way objective is evaluated across both outcome branches, below.
        return {"success": None, "scope": "requires joint pot/miss samples"}
    return {
        "success": bool(legal and success),
        "legal": legal,
        "spin_at_contact": contact,
        "rails_before_contact": pre_rails,
        "rails_after_contact": post_rails,
        "curve_departure_m": details.get("curve_departure_m"),
        "scope": "engineering exercise criterion, not a professional standard",
    }
