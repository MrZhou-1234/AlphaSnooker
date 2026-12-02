"""Manual game controls, separate from candidate generation and PPO training."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from .cueing import CueingError, assess_cueing, make_executable


def aim_target(state, shot, physics, practice=False):
    """Infer the first geometric contact; coloured/free-ball nominations stay explicit."""
    direction = np.array(
        (math.cos(math.radians(shot.phi_deg)), math.sin(math.radians(shot.phi_deg)))
    )
    origin = np.asarray(shot.cue_position if shot.cue_position is not None else state.cue.xy)
    hits = []
    for ball in state.balls:
        if ball.id == "cue":
            continue
        delta = ball.xy - origin
        along = float(delta @ direction)
        perpendicular2 = float(delta @ delta) - along * along
        if along > 0 and perpendicular2 <= (2 * physics.radius) ** 2:
            distance = along - math.sqrt(max(0, (2 * physics.radius) ** 2 - perpendicular2))
            if distance >= -1e-7:
                hits.append((max(0, distance), ball.id))
    first = min(hits)[1] if hits else None
    if state.free_ball or (state.phase == "colour" and not practice):
        return shot.target_id if shot.target_id in state.legal_ids else state.legal_ids[0]
    if first and (practice or first in state.legal_ids):
        return first
    return state.legal_ids[0] if state.legal_ids else None


def constrain_manual(state, shot, table, physics):
    """Keep direction/contact fixed, visibly raise a supported manual cue if possible."""
    if shot.elevation_deg > 5:
        shot = replace(shot, cue_speed_mps=min(shot.cue_speed_mps, physics.max_elevated_cue_speed))
    fixed = make_executable(state, shot, table, physics)
    if fixed is None:
        assessment = assess_cueing(state, shot, table, physics)
        obstacle = assessment.obstacle or "当前架杆位置"
        names = {
            "left_rail": "左库",
            "right_rail": "右库",
            "bottom_rail": "底库",
            "top_rail": "顶库",
            "cloth": "台呢",
        }
        obstacle = names.get(obstacle, "后方球体" if obstacle.startswith("ball:") else obstacle)
        raise CueingError(
            f"球杆受到{obstacle}阻挡；当前击打点在允许仰角内无法出杆。请提高击打点或调整方向。"
        )
    return fixed
