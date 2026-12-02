"""Game-only statistics and a transparent, uncalibrated win estimate.

This module does not participate in training, rewards or action selection.
"""
from __future__ import annotations

import math

from .match_metrics import ShotMetrics, stroke_metrics
from .model import Outcome, Shot, State, TableConfig, UncertaintyConfig, physics_from_dict
from .rules import Transition
from .strategy import remaining_points


class MatchStatistics:
    def __init__(self):
        self.metrics = [ShotMetrics(), ShotMetrics()]
        self.strokes = [0, 0]
        self.fouls = [0, 0]
        self.points = [0, 0]
        self.visits = [0, 0]
        self.visit_points = [0, 0]
        self.max_break = [0, 0]
        self.unassessed = [0, 0]
        self.safety_replies = [0, 0]
        self.safety_conceded = [0, 0]
        self.pending_defender = None

    def observe(self, before, plan, actual, *, detail=None):
        p = before.player
        if not {"points", "foul_points", "foul_reasons", "outcome", "executed_shot"} <= actual.keys():
            # Legacy/incomplete records can advance the game but provide no evidence for rates.
            self.unassessed[p] += 1
            self.pending_defender = None
            return
        after = State.from_dict(actual["next_state"])
        transition = Transition(after, actual["points"], actual["foul_points"],
                                tuple(actual["foul_reasons"]), after.player == p)
        if detail is None:
            detail = actual.get("shot_metrics")
        if detail is None:
            table = TableConfig(**actual.get("table", {}))
            physics = physics_from_dict(actual.get("physics", {}))
            uncertainty = UncertaintyConfig(**actual.get("uncertainty", {}))
            detail = stroke_metrics(before, Shot(**plan["shot"]), Shot(**actual["executed_shot"]),
                                    Outcome(**actual["outcome"]), transition, table, physics, uncertainty)
        self.metrics[p].observe(detail)
        if self.pending_defender is not None and self.pending_defender != p:
            defender = self.pending_defender
            scored_reply = bool(transition.points > 0 and not transition.foul_points)
            self.safety_replies[defender] += 1
            self.safety_conceded[defender] += scored_reply
            self.metrics[defender].observe_reply(scored_reply)
        self.pending_defender = p if detail.get("reply_assessment") == "actual_final_positions" else None
        self.strokes[p] += 1
        self.fouls[p] += bool(transition.foul_points)
        self.points[p] += transition.points
        if not transition.foul_points and transition.points:
            self.max_break[p] = max(self.max_break[p], before.break_points + transition.points)
        if after.player != p or after.phase == "finished":
            self.visits[p] += 1
            self.visit_points[p] += before.break_points + (transition.points if not transition.foul_points else 0)
        return detail

    def report(self):
        return [{**self.metrics[p].report(), "physical_strokes": self.strokes[p],
                 "fouls": self.fouls[p], "foul_rate": self.fouls[p]/self.strokes[p] if self.strokes[p] else None,
                 "scoring_points": self.points[p], "completed_visits": self.visits[p],
                 "unassessed_records": self.unassessed[p],
                 "defensive_reply_count": self.safety_replies[p],
                 "defensive_replies_scored": self.safety_conceded[p],
                 "max_break": self.max_break[p],
                 "mean_completed_visit": self.visit_points[p]/self.visits[p] if self.visits[p] else None}
                for p in (0, 1)]


def _skill(row):
    # Pseudocounts prevent one successful shot from implying perfect ability.
    pot = (row.get("attack_pots", 0) + 6) / (row.get("attack_strokes", 0) + 10)
    safety = (row.get("safety_successes", 0) + 5) / (row.get("defensive_strokes", 0) + 10)
    replies = row.get("defensive_reply_count", 0)
    hold = (replies - row.get("defensive_replies_scored", 0) + 5) / (replies + 10)
    foul = (row.get("fouls", 0) + .5) / (row.get("physical_strokes", 0) + 20)
    long = (row.get("long_pot_successes", 0) + 3) / (row.get("long_pot_attempts", 0) + 6)
    visits = row.get("completed_visits", 0)
    # Only completed visits are used: the active break is handled as a board factor.
    mean = row.get("mean_completed_visit")
    mean = ((mean or 0) * visits + 15) / (visits + 5)
    return .5*pot + .1*safety + .1*hold - .35*foul + .1*long + .1*math.tanh(mean/15)


def _logistic(x):
    return 1 / (1 + math.exp(-max(-30, min(30, x))))


def board_factors(state, table, physics, uncertainty):
    from .snookers import snooker_assessment
    from .tactics import pocket_difficulties

    if state.phase == "finished" or state.pending_choices or state.referee_required:
        return {"best_direct_prior": 0.0, "snookered": False, "unresolved": bool(state.pending_choices or state.referee_required)}
    rows = pocket_difficulties(state, table, physics, uncertainty)
    return {"best_direct_prior": max((r["success_prior"] for r in rows if r["direct_route_available"]), default=0.0),
            "snookered": bool(snooker_assessment(state, table, physics).snookered),
            "unresolved": False, "cue_in_hand": state.cue_in_hand}


def estimate_win(state, statistics, board):
    """Estimate the current frame from its score, position, and play so far."""
    skill_delta = _skill(statistics[0]) - _skill(statistics[1])
    available = remaining_points(state, include_free_ball=True)
    margin = state.scores[0] - state.scores[1]
    scale = max(4.0, .35*math.sqrt(available+1) + .10*available)
    shape = .6*board["best_direct_prior"] - .65*int(board["snookered"])
    shape += .15*min(30, state.break_points)/30 if board["best_direct_prior"] else 0
    shape *= 1 if state.player == 0 else -1
    logit = margin/scale + 2.5*skill_delta + shape
    if abs(margin) > available:
        # Snookers and penalty points keep recovery possible until adjudicated.
        logit += math.copysign(.8 + min(2, (abs(margin)-available)/16), margin)
    frame_a = min(.99, max(.01, _logistic(logit)))
    if state.phase == "finished":
        frame_a = float(state.winner == 0) if state.winner is not None else .5
    return {"method": "frame_score_shape_performance_v2", "scope": "frame", "calibrated": False,
            "frame_probabilities": [frame_a, 1-frame_a],
            "margin_player0": margin, "remaining_points": available,
            "board": board, "statistics": statistics,
            "factors": {"score_scale": scale, "shape_logit": shape,
                        "performance_logit": 2.5*skill_delta},
            "description": "根据本局分差、剩余分数、进攻机会、斯诺克、连续得分和本局表现估算。未经实战校准。"}
