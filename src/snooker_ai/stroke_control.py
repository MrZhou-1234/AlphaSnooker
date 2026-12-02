"""Solve spin AT object contact, rather than equating centre-tip with stun."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from .cueing import make_executable
from .planning_budget import check_planning_budget


def contact_motion(outcome, radius):
    for event in outcome.events:
        if "ball_ball" not in str(event.get("type", "")) or "cue" not in event.get("ids", ()):
            continue
        data = event.get("balls", {}).get("cue")
        if not data:
            return None
        velocity = np.asarray(data["velocity_before_mps"])[:2]
        speed = float(np.linalg.norm(velocity))
        if speed < 1e-5:
            return None
        omega = np.asarray(data["omega_before_rps"])
        rolling_axis = np.array((-velocity[1], velocity[0])) / speed
        ratio = radius * float(omega[:2] @ rolling_axis) / speed
        after = np.asarray(data.get("velocity_after_mps", [0, 0, 0]))
        return {
            "spin_ratio": ratio,
            "speed_mps": speed,
            "post_contact_speed_mps": float(np.linalg.norm(after)),
            "contact_time": event["time"],
            "position_m": data["position_m"][:2],
            "target_id": next(i for i in event["ids"] if i != "cue"),
        }
    return None


def tip_seed(distance, speed, physics, ratio=0.0):
    """Sliding-friction inverse seed; the actual collision state closes the loop."""
    top = -0.2
    for _ in range(5):
        v0 = (
            2 * physics.cue_mass / (physics.cue_mass + physics.mass) * speed / (1 + 2.5 * top * top)
        )
        v = math.sqrt(
            max(0.02, v0 * v0 - 2 * physics.sliding_friction * physics.gravity * distance)
        )
        top = float(
            np.clip(
                (ratio * v - 2.5 * (v0 - v)) / (2.5 * max(v0, 0.01)),
                -physics.max_tip_offset,
                physics.max_tip_offset,
            )
        )
    return top


def fine_seeds(parent, state, physics):
    target = state.by_id[parent.target_id]
    distance = max(0.0, float(np.linalg.norm(target.xy - state.cue.xy)) - 2 * physics.radius)
    for kind, ratio in (
        ("stun", 0.0),
        ("stun_run_through", 0.15),
        ("stun_screw", -0.15),
        ("drag", 0.9),
    ):
        for factor in (1.0, 1.3):
            speed = min(physics.max_cue_speed, parent.cue_speed_mps * factor)
            if parent.elevation_deg > 5:
                speed = min(speed, physics.max_elevated_cue_speed)
            top = tip_seed(distance, speed, physics, ratio)
            limit = math.sqrt(max(0.0, physics.max_tip_offset**2 - parent.side**2))
            yield replace(
                parent,
                top=float(np.clip(top, -limit, limit)),
                cue_speed_mps=speed,
                technique=kind,
                contact_spin=ratio,
            )
    # Extreme strokes remain inside the configured execution envelope.
    for top in (-physics.max_tip_offset * 0.92, physics.max_tip_offset * 0.92):
        yield replace(
            parent,
            top=top,
            side=0,
            cue_speed_mps=min(
                physics.max_cue_speed,
                physics.max_elevated_cue_speed
                if parent.elevation_deg > 5
                else parent.cue_speed_mps * 1.5,
            ),
            technique="power_draw" if top < 0 else "power_follow",
        )


def solve_contact_spin(planner, state, parent, budget=10):
    """Bounded secant refinement using measured spin at the first collision."""
    candidates = []
    attempts = 0
    seed = parent.shot
    limit = math.sqrt(max(0.0, planner.physics.max_tip_offset**2 - seed.side**2))
    distance = max(
        0.0,
        float(np.linalg.norm(state.by_id[seed.target_id].xy - state.cue.xy))
        - 2 * planner.physics.radius,
    )
    for kind, desired in (("stun", 0.0), ("stun_run_through", 0.15), ("stun_screw", -0.15)):
        samples = []
        top = tip_seed(distance, seed.cue_speed_mps, planner.physics, desired)
        for iteration in range(4):
            if attempts >= budget:
                return candidates, attempts
            check_planning_budget()
            proposal = replace(
                seed, top=float(np.clip(top, -limit, limit)), technique=kind, contact_spin=desired
            )
            proposal = make_executable(state, proposal, planner.table, planner.physics)
            if proposal is None:
                break
            attempts += 1
            candidate = planner.evaluate(state, proposal)
            if candidate is None:
                break
            candidates.append(candidate)
            motion = contact_motion(candidate.outcome, planner.physics.radius)
            if motion is None or motion["target_id"] != seed.target_id:
                break
            error = motion["spin_ratio"] - desired
            candidate.tactics["stroke_control"] = {
                **motion,
                "requested_spin_ratio": desired,
                "spin_error": error,
                "verified": abs(error) <= 0.06,
                "technique": kind,
            }
            samples.append((proposal.top, error))
            if abs(error) <= 0.06:
                break
            if len(samples) > 1 and abs(samples[-1][1] - samples[-2][1]) > 1e-5:
                a, fa = samples[-2]
                b, fb = samples[-1]
                top = b - fb * (b - a) / (fb - fa)
            else:
                top = proposal.top - float(np.clip(error / 3.0, -0.12, 0.12))
            if abs(float(np.clip(top, -limit, limit)) - proposal.top) < 1e-5:
                break
    return candidates, attempts
