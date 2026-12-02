"""Shared, bounded acting-seat rewards. No fitted diagnostic q is used here.

The positional term is a signed potential difference: a closed safety cycle
cannot earn repeatable undiscounted rewards. Event bonuses intentionally change
the objective; they are small aids to learning, not policy-invariance claims.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

REWARD_VERSION = "tactical-v1"
DEFENSIVE = {"safety", "escape", "multi_escape", "contain", "snooker", "deny_snooker"}


@dataclass(frozen=True)
class RewardConfig:
    profile: str = REWARD_VERSION
    position_weight: float = 0.035
    pot_bonus: float = 0.020
    point_weight: float = 0.008
    break_weight: float = 0.008
    continuation_weight: float = 0.010
    two_way_weight: float = 0.006
    miss_weight: float = 0.045
    foul_weight: float = 0.080
    positive_pot_floor: float = 0.001

    def __post_init__(self):
        if self.profile not in {REWARD_VERSION, "legacy"}:
            raise ValueError("Unknown reward profile")
        for key, value in asdict(self).items():
            if key != "profile" and (not math.isfinite(value) or not 0 <= value <= 0.2):
                raise ValueError(f"Invalid bounded reward coefficient: {key}")


def load_reward_config(path=None):
    data = json.loads(Path(path).read_text(encoding="utf-8-sig")) if path else {}
    return RewardConfig(**data.get("reward", {}))


def is_attack(shot):
    return bool(
        not shot.decision and shot.target_id and shot.pocket_id and shot.intent not in DEFENSIVE
    )


@lru_cache(maxsize=2048)
def table_opportunity(state, table, physics, uncertainty):
    """Observable reply quality. Distances consider visible legal balls only.

    A red phase uses reds; colour/clearance phases use the actual ball-on.
    Feasible-pocket exposure is never the distance to a blocked nearest pocket.
    This is an analytic prior, not a measured human success probability.
    """
    from .geometry import path_clear, unit
    from .safety import direct_reply_profile
    from .snookers import snooker_assessment
    from .tactics import pocket_difficulties

    empty = dict(
        opportunity=0.5,
        visible_count=0,
        legal_count=0,
        visible_fraction=0.0,
        nearest_visible_distance_m=None,
        feasible_pocket_exposure=0.0,
        best_attack_prior=0.0,
        reply_threat=0.0,
        snookered=False,
        pending=True,
    )
    if (
        state.phase == "finished"
        or state.pending_choices
        or state.referee_required
        or state.cue_in_hand
        or not state.legal_ids
    ):
        return empty
    r, cue = physics.radius, state.cue.xy
    visible = []
    for identity in state.legal_ids:
        target = state.by_id[identity]
        direction = unit(target.xy - cue)
        tangent = np.array((-direction[1], direction[0]))
        if any(
            path_clear(state, cue, target.xy + offset * r * tangent, {"cue", identity}, r)
            for offset in (-1, 0, 1)
        ):
            visible.append(identity)
    distance = min((float(np.linalg.norm(state.by_id[i].xy - cue)) for i in visible), default=None)
    rows = [
        row
        for row in pocket_difficulties(state, table, physics, uncertainty)
        if row["target_id"] in visible and row["direct_route_available"]
    ]
    prior = max((row["success_prior"] for row in rows), default=0.0)
    exposure = max(
        (row["success_prior"] * math.exp(-row["object_distance_m"] / 0.65) for row in rows),
        default=0.0,
    )
    fraction = len(visible) / len(state.legal_ids)
    proximity = math.exp(-distance / (0.65 * table.length)) if distance is not None else 0.0
    snookered = bool(snooker_assessment(state, table, physics).snookered)
    threat, _, _ = direct_reply_profile(state, table, physics, uncertainty)
    accessibility = 0.16 * fraction + 0.10 * proximity + 0.10 * exposure
    if snookered:
        accessibility *= 0.35
    opportunity = 0.64 * threat + accessibility
    return dict(
        opportunity=float(opportunity),
        visible_count=len(visible),
        legal_count=len(state.legal_ids),
        visible_fraction=fraction,
        nearest_visible_distance_m=distance,
        feasible_pocket_exposure=exposure,
        best_attack_prior=prior,
        reply_threat=threat,
        snookered=snookered,
        pending=False,
    )


def difficulty_context(state, shot, outcome, table, physics):
    from .cueing import assess_cueing
    from .route_quality import route_diagnostics
    from .shot_difficulty import estimate_shot_difficulty

    estimate = estimate_shot_difficulty(
        state,
        shot,
        table,
        physics,
        route=route_diagnostics(outcome, shot.target_id) if outcome is not None else {},
        outcome=outcome,
    )
    # Full shaft/cloth clearance is NOT back-snooker severity. A normal level
    # cue is always close to the cloth; use ball-behind-cue clearance instead.
    from .shot_difficulty import score_features

    placed = (
        replace(
            state,
            balls=tuple(
                replace(b, x=shot.cue_position[0], y=shot.cue_position[1]) if b.id == "cue" else b
                for b in state.balls
            ),
            cue_in_hand=False,
        )
        if shot.cue_position
        else state
    )
    support = assess_cueing(placed, shot, table, physics)
    features = dict(
        estimate.features,
        stance=support.stance,
        back_clearance_m=support.back_clearance_m,
        restricted=math.exp(-max(0.0, support.back_clearance_m) / 0.015),
    )
    result = estimate.to_dict()
    result["features"] = features
    if estimate.difficulty is not None:
        score = score_features(features) if support.feasible else 0.0
        result.update(difficulty=1 - score, heuristic_success_score=score)
    result["difficulty_schema"] = "tactical-back-clearance-v1"
    return result


def compute_reward(
    before,
    transition,
    shot,
    table,
    physics,
    uncertainty,
    gamma,
    config=None,
    nominal_outcome=None,
    branches=None,
    safety_detail=None,
    reply_to_defense=False,
):
    """Use true transition endpoints and PRE-execution intended-shot difficulty.

    Referee actions receive base and signed potential terms, never physical
    stroke bonuses. A terminal loss remains negative even if scoring.
    """
    from .breakoff import opening_shaping
    from .shot_quality import continuation_profile
    from .strategy import frame_potential

    config = config or RewardConfig()
    after = transition.state
    terminal = after.phase == "finished"
    discount = 1.0 if terminal else gamma
    parts = {
        "frame": discount * frame_potential(after, before.player)
        - frame_potential(before, before.player),
        "opening": opening_shaping(before, after, table, physics, uncertainty, gamma),
    }
    detail = {"version": config.profile, "components": parts}
    if config.profile == "legacy":
        detail["total"] = sum(parts.values())
        return detail["total"], detail
    old = table_opportunity(before, table, physics, uncertainty)
    new = table_opportunity(after, table, physics, uncertainty)
    sign = 1 if after.player == before.player else -1
    phi_before = (
        config.position_weight * (2 * old["opportunity"] - 1) if not old["pending"] else 0.0
    )
    phi_after = config.position_weight * (2 * new["opportunity"] - 1) if not new["pending"] else 0.0
    parts["position_potential"] = gamma * sign * phi_after - phi_before
    if shot.decision:
        # Referee choices also connect states in signed GAE/Q backups. Omitting
        # their potential term would break telescoping across restore/accept.
        detail.update(total=float(sum(parts.values())), before=old, after=new)
        return detail["total"], detail
    difficulty = difficulty_context(before, shot, nominal_outcome, table, physics)
    d = difficulty.get("difficulty")
    # Unknown complex routes get a moderate penalty, never an invented p=1.
    ease = 0.5 if d is None else 1 - float(d)
    scoring = transition.points > 0 and not transition.foul_points
    parts.update(pot=0.0, break_progress=0.0, continuation=0.0, two_way=0.0, miss=0.0, foul=0.0)
    if scoring:
        parts["pot"] = config.pot_bonus + config.point_weight * min(1.0, transition.points / 7)
        previous = max(0, before.break_points)
        # Convex progress prefers one sustained visit to many short visits.
        # Bounded at 147 for standard play; extraordinary free-ball breaks do
        # not create unbounded rewards or replace the frame-win objective.
        def progress(points):
            return (min(147.0, points) / 147.0) ** 2
        parts["break_progress"] = config.break_weight * (
            progress(previous + transition.points) - progress(previous)
        )
        if not terminal and transition.kept_turn:
            comfort = continuation_profile(after, table, physics, uncertainty)["comfort_score"]
            parts["continuation"] = config.continuation_weight * (2 * comfort - 1)
        branches = branches or {}
        miss_prior = branches.get("miss_opponent_attack_prior")
        if (
            branches.get("two_way_supported")
            and branches.get("legal_misses", 0) > 0
            and miss_prior is not None
        ):
            parts["two_way"] = config.two_way_weight * (1 - float(miss_prior))
    elif transition.foul_points:
        parts["foul"] = -config.foul_weight * max(1.0, transition.foul_points / 7)
    elif is_attack(shot):
        parts["miss"] = -config.miss_weight * (0.25 + 0.75 * ease)
    physical_reply = (safety_detail or {}).get("physical_reply", {})
    parts["verified_concession"] = -0.65 * config.position_weight if physical_reply.get("scoring") else 0.0
    # Reward belongs to the replying seat. Signed GAE / Double-Q propagate
    # that advantage as a loss to the preceding defender.
    parts["realized_reply_concession"] = 0.65 * config.position_weight if reply_to_defense and scoring else 0.0
    total = sum(parts.values())
    parts["pot_floor_adjustment"] = 0.0
    if scoring and not (terminal and after.winner is not None and after.winner != before.player):
        parts["pot_floor_adjustment"] = max(0.0, config.positive_pot_floor - total)
        total += parts["pot_floor_adjustment"]
    detail.update(
        total=float(total),
        before=old,
        after=new,
        difficulty=difficulty,
        difficulty_source="pre-execution nominal geometry; heuristic, not calibrated q",
    )
    return float(total), detail


class RewardMetrics:
    """Window sums/counts for audit, separately labelled by acting role."""

    def __init__(self):
        self.groups = {}

    def observe(self, info):
        if info.get("worker_recovered") or not info.get("reward_detail"):
            return
        role = "learner" if info.get("learning_action", True) else "opponent"
        row = self.groups.setdefault(role, {"decisions": 0, "components": {}, "total": 0.0})
        row["decisions"] += 1
        row["total"] += info["reward_detail"]["total"]
        for key, value in info["reward_detail"]["components"].items():
            row["components"][key] = row["components"].get(key, 0.0) + value

    def report(self):
        return {
            role: {**row, "mean": row["total"] / row["decisions"]}
            for role, row in self.groups.items()
        }
