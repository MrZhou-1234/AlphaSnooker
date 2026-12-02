"""Small, diverse interactive proposals, always checked by the real simulator."""
from __future__ import annotations

import math

import numpy as np

from .geometry import angle, path_clear
from .model import Shot
from .shot_seeds import spin_variations as spin_variations


def kick_seeds(state, table, physics, budget, cue_position=None):
    """One-rail contacts include normal restitution, unlike a mirror-only ray."""
    cue, r = state.cue.xy, physics.radius
    for identity in sorted(state.legal_ids, key=lambda i: np.linalg.norm(state.by_id[i].xy-cue)):
        ball = state.by_id[identity]
        for restitution in (physics.cushion_restitution, 1.0, .72):
            for axis, wall in ((0, r), (0, table.width-r), (1, r), (1, table.length-r)):
                budget.check()
                other = 1-axis
                a, b = abs(cue[axis]-wall), abs(ball.xy[axis]-wall) / max(.1, restitution)
                bounce = cue.copy()
                bounce[axis] = wall
                bounce[other] = (a*ball.xy[other]+b*cue[other]) / max(a+b, 1e-9)
                if not r < bounce[other] < (table.length if axis == 0 else table.width)-r:
                    continue
                if not (path_clear(state, cue, bounce, {"cue", identity}, r)
                        and path_clear(state, bounce, ball.xy, {"cue", identity}, r)):
                    continue
                length = float(np.linalg.norm(bounce-cue)+np.linalg.norm(ball.xy-bounce))
                speed = min(2.6, .55+math.sqrt(2*physics.rolling_friction*physics.gravity*length)*1.3)
                for offset in (0, -.35, .35, -.8, .8):
                    for factor in (1.0, 1.35):
                        yield Shot((angle(bounce-cue)+offset) % 360,
                                   min(physics.max_cue_speed, speed*factor), top=.20,
                                   target_id=identity, intent="escape", cue_position=cue_position)
        # Two-rail seeds remain useful when every single-rail corridor is blocked.
        for mx, my in ((2*r-ball.x, 2*r-ball.y), (2*(table.width-r)-ball.x, 2*r-ball.y),
                       (2*r-ball.x, 2*(table.length-r)-ball.y),
                       (2*(table.width-r)-ball.x, 2*(table.length-r)-ball.y)):
            for offset in (0, -.6, .6):
                budget.check()
                yield Shot((angle(np.asarray((mx, my))-cue)+offset) % 360, 2.2, top=.20,
                           target_id=identity, intent="escape", cue_position=cue_position)
