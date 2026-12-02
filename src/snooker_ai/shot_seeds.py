"""Common draw/follow/side-spin proposals; simulation still decides potting."""
from __future__ import annotations

import math
from dataclasses import replace
from functools import lru_cache


def attack_speed_seed(physics, cue_distance, object_distance, cut_cos):
    """Starting speed with travel headroom; real pocket physics validates it."""
    travel = cue_distance + object_distance / max(cut_cos*cut_cos, .08)
    return .55 + math.sqrt(2*physics.rolling_friction*physics.gravity*travel)


@lru_cache(maxsize=256)
def squirt_correction(physics, side):
    if not side or physics.backend != "pooltool":
        return 0.0
    from .physics import import_pooltool

    import_pooltool()
    from pooltool.physics.resolve.stick_ball.squirt import get_squirt_angle

    return math.degrees(get_squirt_angle(physics.mass, physics.cue_end_mass, side, 1.0))


def spin_variations(shot, physics, offsets=(0, -.12, .12)):
    # Undo the parent's compensation first: a non-centre parent must not be
    # compensated twice. Swerve, throw and pocket acceptance need real rollouts.
    base_phi = shot.phi_deg + squirt_correction(physics, shot.side)
    for top, side in ((-.35, 0), (.35, 0), (.10, -.25), (.10, .25)):
        correction = squirt_correction(physics, side)
        for offset in offsets:
            yield replace(shot, top=top, side=side, phi_deg=(base_phi-correction+offset) % 360)
