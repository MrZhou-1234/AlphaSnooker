"""Bounded actuator errors in arcminutes, millimetres and cue-ball cm/s.

These are configured simulation assumptions, not measured player statistics.
Only controls are perturbed; no ball velocity/position is rewritten after strike.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

MODEL_VERSION = "fixed-table-physical-units-v1"


def launch_gain(shot, physics):
    """Exact horizontal speed/V0 for pooltool InstantaneousPoint's cue strike.

    Its cue-frame rotation cancels in the lever-arm squared term. Squirt is a
    rotation, so it changes direction, not horizontal speed magnitude.
    """
    if physics.backend != "pooltool":
        raise ValueError(
            "Physical-unit launch-speed control currently requires the pooltool backend; MuJoCo needs a separately calibrated launch map"
        )
    mass = physics.mass * physics.variation("cue").mass_scale
    return (
        2
        * math.cos(math.radians(shot.elevation_deg))
        / (1 + mass / physics.cue_mass + 2.5 * (shot.side**2 + shot.top**2))
    )


def launch_speed(shot, physics):
    return launch_gain(shot, physics) * shot.cue_speed_mps


def actuator_scales(uncertainty, physics, multiplier=1.0):
    """Nominal sigma and HARD bounds; posture cannot enlarge hard bounds."""
    return dict(
        aim_std_deg=uncertainty.aim_std_arcmin / 60 * multiplier,
        aim_max_deg=uncertainty.aim_max_arcmin / 60,
        tip_std_normalized=uncertainty.tip_position_std_mm / 1000 / physics.radius * multiplier,
        tip_max_normalized=uncertainty.tip_position_max_mm / 1000 / physics.radius,
        ball_speed_std_mps=uncertainty.ball_speed_std_cms / 100 * math.sqrt(multiplier),
        ball_speed_max_mps=uncertainty.ball_speed_max_cms / 100,
        elevation_std_deg=uncertainty.elevation_std_arcmin / 60 * multiplier,
        elevation_max_deg=uncertainty.elevation_max_arcmin / 60,
    )


def _bounded(value, bound):
    return float(np.clip(value, -bound, bound))


def match_launch_speed(intended, proposed, physics, target_speed, maximum_delta):
    """Map the sampled ball-speed target to a feasible cue speed.

    Sampling ball speed and contact point defines a JOINT control distribution;
    it does not assume that a player observes and corrects their own tip error.
    """
    baseline = launch_speed(intended, physics)
    minimum_cue_speed = min(0.08, intended.cue_speed_mps)
    cap = physics.max_elevated_cue_speed if proposed.elevation_deg > 5 else physics.max_cue_speed
    gain = launch_gain(proposed, physics)
    low = max(baseline - maximum_delta, minimum_cue_speed * gain)
    high = min(baseline + maximum_delta, cap * gain)
    if low > high + 1e-12:
        # A tip/elevation proposal cannot meet both speed and physical limits.
        # Retain executable nominal contact; report this conditioning explicitly.
        proposed = replace(
            proposed, side=intended.side, top=intended.top, elevation_deg=intended.elevation_deg
        )
        gain = launch_gain(proposed, physics)
        cap = (
            physics.max_elevated_cue_speed if proposed.elevation_deg > 5 else physics.max_cue_speed
        )
        low = max(baseline - maximum_delta, minimum_cue_speed * gain)
        high = min(baseline + maximum_delta, cap * gain)
    if low > high + 1e-12:
        raise ValueError("No physically feasible cue speed inside the cue-ball speed bound")
    return replace(proposed, cue_speed_mps=float(np.clip(target_speed, low, high) / gain))


def perturb_controls(shot, physics, uncertainty, rng, multiplier=1.0):
    scales = actuator_scales(uncertainty, physics, multiplier)
    z = rng.normal(size=5)
    phi = _bounded(z[0] * scales["aim_std_deg"], scales["aim_max_deg"])
    tip = np.array(z[1:3]) * scales["tip_std_normalized"]
    length = float(np.linalg.norm(tip))
    if length > scales["tip_max_normalized"]:
        tip *= scales["tip_max_normalized"] / max(length, 1e-15)
    speed_error = _bounded(z[3] * scales["ball_speed_std_mps"], scales["ball_speed_max_mps"])
    elevation = _bounded(z[4] * scales["elevation_std_deg"], scales["elevation_max_deg"])
    proposed = shot.with_vector(
        [
            shot.phi_deg + phi,
            shot.cue_speed_mps,
            shot.side + tip[0],
            shot.top + tip[1],
            shot.elevation_deg + elevation,
        ],
        physics,
    )
    target = launch_speed(shot, physics) + speed_error
    return match_launch_speed(shot, proposed, physics, target, scales["ball_speed_max_mps"])


def error_record(intended, executed, physics, uncertainty):
    return dict(
        execution_model=uncertainty.execution_model,
        fixed_world=uncertainty.fixed_world,
        aim_error_arcmin=((executed.phi_deg - intended.phi_deg + 180) % 360 - 180) * 60,
        aim_bound_arcmin=uncertainty.aim_max_arcmin,
        tip_error_mm=1000
        * physics.radius
        * math.hypot(executed.side - intended.side, executed.top - intended.top),
        tip_bound_mm=uncertainty.tip_position_max_mm,
        ball_launch_error_cms=100
        * (launch_speed(executed, physics) - launch_speed(intended, physics)),
        ball_launch_bound_cms=uncertainty.ball_speed_max_cms,
        nominal_launch_speed_mps=launch_speed(intended, physics),
        executed_launch_speed_mps=launch_speed(executed, physics),
    )
