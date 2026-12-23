"""Per-ball/per-pocket difficulty and attack/position/risk diagnostics.

The analytic success prior is a model estimate. Physical noisy rollouts are the
final check; real-player probabilities require measured execution calibration.
"""

from __future__ import annotations

import math
from dataclasses import replace
from functools import lru_cache

import numpy as np

from .cueing import assess_cueing, execution_noise_multiplier, rail_gap
from .geometry import cueing_for_route, direct_aim_point, effective_pocket_width, option_tolerance, path_clear, unit
from .physics import apply_placement
from .planning_budget import check_planning_budget
from .snookers import snooker_assessment
from .table_geometry import ball_position_allowed


@lru_cache(maxsize=2048)
def pocket_difficulties(state, table, physics, uncertainty):
    if state.phase == "finished":
        return ()
    if state.cue_in_hand:
        from .placement import candidate_placements
        rows = []
        for xy in candidate_placements(state,table,physics):
            placed = replace(
                state,
                balls=tuple(
                    replace(b, x=xy[0], y=xy[1]) if b.id == "cue" else b for b in state.balls
                ),
                cue_in_hand=False,
            )
            rows.extend(
                dict(row, cue_position=xy)
                for row in pocket_difficulties(placed, table, physics, uncertainty)
            )
        best = {}
        for row in rows:
            key = (row["target_id"], row["pocket_id"])
            if key not in best or row["success_prior"] > best[key]["success_prior"]:
                best[key] = row
        return tuple(best.values())
    rows = []
    r = physics.radius
    for identity in state.legal_ids:
        check_planning_budget()
        target = state.by_id[identity]
        cue_center_distance = float(np.linalg.norm(target.xy - state.cue.xy))
        for pocket, xy in table.pockets.items():
            check_planning_budget()
            aim = direct_aim_point(target.xy, pocket, table, r)
            direction = unit(aim - target.xy)
            ghost = target.xy - 2 * r * direction
            cut = float(unit(ghost - state.cue.xy) @ direction)
            dc = float(np.linalg.norm(ghost - state.cue.xy))
            do = float(np.linalg.norm(np.asarray(xy) - target.xy))
            width = effective_pocket_width(target.xy, pocket, table, r)
            clear = (
                width > 0
                and cut > 0.10
                and ball_position_allowed(ghost, table, r)
                and path_clear(state, state.cue.xy, ghost, {"cue", identity}, r)
                and path_clear(state, target.xy, aim, {"cue", identity}, r)
            )
            cueing = cueing_for_route(state, identity, pocket, table, physics) if clear else None
            tolerance = option_tolerance(cut, dc, do, width, r) if clear else 0.0
            multiplier = execution_noise_multiplier(cueing, uncertainty) if cueing else 4.0
            physical_units = uncertainty.execution_model == "physical_units_v1"
            if physical_units:
                from .execution_units import actuator_scales
                scales = actuator_scales(uncertainty, physics, multiplier)
                aim_std = scales["aim_std_deg"]
                tip_std = scales["tip_std_normalized"]
                # This remains an analytic aperture prior; MC uses bounded
                # physical-unit controls and is the actual acceptance evidence.
                relative_speed_std = scales["ball_speed_std_mps"] / max(.2, math.sqrt(2*physics.rolling_friction*physics.gravity*(dc+do)))
            else:
                aim_std = uncertainty.aim_std_deg * multiplier
                tip_std = uncertainty.tip_std * multiplier
                relative_speed_std = uncertainty.speed_relative_std
            aim_variance = math.radians(aim_std) ** 2
            aim_variance += (uncertainty.position_std_m * math.sqrt(2) / max(dc, 0.03)) ** 2
            aim_variance += (tip_std * 0.012) ** 2
            if uncertainty.execution_covariance:
                jac = np.array((math.pi / 180, 0.0, 0.012, 0.0, 0.0))
                aim_variance = (
                    float(jac @ np.asarray(uncertainty.execution_covariance) @ jac) * multiplier**2
                    + (uncertainty.position_std_m * math.sqrt(2) / max(dc, 0.03)) ** 2
                )
            bias = (
                math.radians(uncertainty.execution_bias[0]) + uncertainty.execution_bias[2] * 0.012
            )
            denominator = math.sqrt(max(2 * aim_variance, 1e-16))
            prior = (
                0.5
                * (
                    math.erf((tolerance - bias) / denominator)
                    - math.erf((-tolerance - bias) / denominator)
                )
                if cueing
                else 0.0
            )
            prior *= math.exp(-relative_speed_std * do * 2 / max(cut, 0.12))
            prior /= 1 + 0.4 * math.exp(-max(0, rail_gap(target.xy, table, r)) / r) * (
                1 - max(0, cut)
            )
            rows.append(
                {
                    "target_id": identity,
                    "pocket_id": pocket,
                    "aim_point_m": aim.tolist(),
                    "success_prior": float(np.clip(prior, 0, 1)),
                    "difficulty": float(1 - np.clip(prior, 0, 1)),
                    "usable_mouth_m": width,
                    "angular_tolerance_rad": tolerance,
                    "cut_cos": cut,
                    "cue_distance_m": dc,
                    "cue_center_distance_m": cue_center_distance,
                    "object_distance_m": do,
                    "cueing_multiplier": multiplier,
                    "cueing_restriction": cueing.noise_multiplier if cueing else None,
                    "direct_route_available": cueing is not None,
                }
            )
    return tuple(rows)


def best_attack_prior(state, table, physics, uncertainty):
    if state.phase == "finished":
        return 1.0
    return max(
        (r["success_prior"] for r in pocket_difficulties(state, table, physics, uncertainty)),
        default=0.0,
    )


def candidate_difficulty(before, shot, transition, table, physics, uncertainty):
    if shot.decision:
        return {"decision": shot.decision}
    placed = apply_placement(before, shot, table, physics)
    rows = pocket_difficulties(placed, table, physics, uncertainty)
    row = next(
        (r for r in rows if (r["target_id"], r["pocket_id"]) == (shot.target_id, shot.pocket_id)),
        None,
    )
    after = transition.state
    scoring = bool(transition.points and not transition.foul_points)
    following = best_attack_prior(after, table, physics, uncertainty) if scoring else None
    direct = (
        shot.intent not in ("bank", "multi_bank", "plant") and row and row["direct_route_available"]
    )
    # A bank/plant is assessed through noisy physical outcomes, rather than a
    # straight-line aperture formula that cannot describe its contact sequence.
    prior = row["success_prior"] if direct else None
    cueing = assess_cueing(placed, shot, table, physics)
    if prior is not None:
        spin_scale = 1 + 1.5 * math.hypot(shot.side, shot.top) + shot.elevation_deg / 25
        prior = float(np.clip(prior**spin_scale, 0, 1))
    opponent = (
        best_attack_prior(after, table, physics, uncertainty)
        if after.player != before.player and after.phase != "finished"
        else 0.0
    )
    return {
        "attack_success_prior": prior,
        "next_pot_success_prior": following,
        "combined_pot_and_position_prior": prior * following
        if prior is not None and following is not None
        else None,
        "opponent_best_attack_prior": opponent,
        "cueing_multiplier": cueing.noise_multiplier,
        "pocket_difficulty": row,
        "after_snookered": snooker_assessment(after, table, physics).snookered
        if after.phase != "finished"
        else False,
        "source": "analytic aperture and measured/configured execution-noise prior; checked by physical rollouts",
    }


def attack_is_dominated(
    points,
    pot_rate,
    next_easy_rate,
    foul_rate,
    safety_foul_rate,
    score,
    safety_score,
    terminal=False,
):
    """Reject low-yield speculative attacks when a legal defense is available."""
    if terminal:
        return False
    return bool(
        score < safety_score
        or (points <= 1 and pot_rate < 0.2)
        or (pot_rate < 0.35 and foul_rate > safety_foul_rate + 0.15 and next_easy_rate < 0.2)
    )
