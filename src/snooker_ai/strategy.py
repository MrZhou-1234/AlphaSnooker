"""Score-aware frame strategy. Estimates are explicitly not calibrated probabilities."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from .model import VALUES


def remaining_points(state, *, include_free_ball=False):
    if state.phase == "finished":
        return 0
    colours = sum(VALUES[b.colour] for b in state.balls if b.colour in VALUES and b.colour != "red")
    if state.phase in ("clearance", "respotted_black"):
        value = colours
    else:
        value = 8 * len(state.reds) + colours
        if state.phase == "colour":
            value += max(
                (VALUES[b.colour] for b in state.balls if b.colour not in ("red", "white")),
                default=0,
            )
    if include_free_ball and state.free_ball:
        value += 8 if state.phase == "red" else VALUES.get(state.clearance_on, 0)
    return int(value)


@dataclass(frozen=True)
class ScoreContext:
    margin: int
    available: int
    points_to_tie: int
    penalty_to_tie: int
    penalty_to_win: int
    opponent_penalty_to_tie: int
    snookers_at_four: int
    snookers_at_seven: int
    opponent_needs_penalties: bool
    needs_penalties: bool
    mode: str
    risk_scale: float

    def to_dict(self):
        return asdict(self)


def score_context(state, player=None):
    player = state.player if player is None else player
    margin = int(state.scores[player] - state.scores[1 - player])
    available = remaining_points(state, include_free_ball=player == state.player)
    deficit = max(0, -margin)
    need = max(0, deficit - available)
    need_win = max(0, deficit + 1 - available)
    other = max(0, margin - remaining_points(state))
    mode = (
        "chase_snookers"
        if need
        else "protect_lead"
        if other
        else "consolidate"
        if margin > max(8, available * 0.45)
        else "recover"
        if margin < -max(8, available * 0.45)
        else "balanced"
    )
    risk = {
        "chase_snookers": 0.75,
        "protect_lead": 1.8,
        "consolidate": 1.35,
        "recover": 0.8,
        "balanced": 1.0,
    }[mode]
    return ScoreContext(
        margin,
        available,
        deficit,
        need,
        need_win,
        other,
        math.ceil(need / 4),
        math.ceil(need / 7),
        bool(other),
        bool(need),
        mode,
        risk,
    )


def frame_potential(state, player=None):
    player = state.player if player is None else player
    if state.phase == "finished":
        winner = state.winner
        if winner is None:
            margin = state.scores[player] - state.scores[1 - player]
            return float(np.sign(margin))
        return 1.0 if winner == player else -1.0
    c = score_context(state, player)
    return float(0.45 * np.tanh(c.margin / (8 + 0.45 * c.available)))


def cluster_metrics(state, table, physics):
    reds = state.reds
    if not reds:
        return {"tied": 0, "rail": 0, "pocket_threats": 0, "spread": 0.0}
    r = physics.radius
    tied = sum(
        any(o.id != b.id and np.linalg.norm(o.xy - b.xy) < 4.5 * r for o in reds) for b in reds
    )
    rail = sum(min(b.x, table.width - b.x, b.y, table.length - b.y) < 2.2 * r for b in reds)
    near = sum(
        min(np.linalg.norm(b.xy - np.asarray(p)) for p in table.pockets.values()) < 0.22
        for b in reds
    )
    xy = np.array([b.xy for b in reds])
    spread = float(np.mean(np.linalg.norm(xy - xy.mean(0), axis=1)))
    return {"tied": tied, "rail": rail, "pocket_threats": near, "spread": spread}


def strategic_adjustment(before, transition, table, physics):
    from .snookers import snooker_assessment

    c = score_context(before)
    after = transition.state
    if after.phase == "finished":
        return 0.0
    a, b = cluster_metrics(before, table, physics), cluster_metrics(after, table, physics)
    opponent_turn = after.player != before.player
    snooker = snooker_assessment(after, table, physics).snookered if opponent_turn else False
    value = 0.0
    if c.mode == "protect_lead":
        value += 0.65 * (b["tied"] - a["tied"]) + 0.45 * (b["rail"] - a["rail"])
        value += 0.45 * (b["pocket_threats"] - a["pocket_threats"])
        value -= 0.8 * max(0, b["spread"] - a["spread"])
    if c.needs_penalties:
        value += 4.0 * bool(opponent_turn and snooker)
        value -= 0.75 * max(0, a["tied"] - b["tied"])
    elif c.mode in ("recover", "balanced") and transition.kept_turn:
        value += 0.25 * max(0, a["tied"] - b["tied"])
    return float(value)
