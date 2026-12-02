"""Position editing rules for the standard 15-red analysis table."""

from __future__ import annotations

import math

from .model import COLOURS, Ball, State

MAX_REDS = 15
PHASES = ("red", "colour", "clearance")


def coordinates(xy):
    if (not isinstance(xy, (list, tuple)) or len(xy) != 2 or
            any(type(value) not in (float, int) or not math.isfinite(value) for value in xy)):
        raise ValueError("球位必须是两个有限数值")
    return tuple(float(value) for value in xy)


def available_colours(balls):
    present = {ball.colour for ball in balls}
    colours = [colour for colour in COLOURS if colour not in present]
    if sum(ball.colour == "red" for ball in balls) < MAX_REDS:
        colours.insert(0, "red")
    return colours


def added_ball(balls, colour, xy):
    if colour not in available_colours(balls):
        raise ValueError("红球最多 15 颗，每种彩球最多 1 颗")
    identity = colour
    if colour == "red":
        used = {ball.id for ball in balls}
        identity = next(f"red{i}" for i in range(1, MAX_REDS + 1) if f"red{i}" not in used)
    return Ball(identity, colour, *coordinates(xy))


def layout_issue(state):
    if state.phase == "finished":
        return "本局已结束，调整球形或重置后可重新规划"
    if not state.legal_ids:
        return "请添加该阶段的活球"
    if state.pending_choices or state.referee_required or state.cue_in_hand:
        # These are actual in-game rule states, handled by the controller.
        return None
    colours = tuple(c for c in COLOURS if any(ball.colour == c for ball in state.balls))
    if state.phase in ("red", "colour") and colours != COLOURS:
        return "红球或选彩阶段需要六颗彩球。可补齐彩球，或移除红球后切换清彩"
    if state.phase == "clearance" and colours != COLOURS[COLOURS.index(state.clearance_on):]:
        return "清彩阶段应保留从当前活球到黑球的所有彩球"
    return None


def edited_state(previous, balls, table, physics, *, player=None, scores=None, phase=None):
    if player is None:
        player = previous.player
    if type(player) is not int or player not in (0, 1):
        raise ValueError("击球方必须为玩家 1 或玩家 2")
    if scores is None:
        scores = previous.scores
    if (not isinstance(scores, (list, tuple)) or len(scores) != 2 or
            any(type(score) is not int or not 0 <= score <= 100_000 for score in scores)):
        raise ValueError("双方局分必须为 0 到 100000 的整数")

    reds = any(ball.colour == "red" for ball in balls)
    colours = tuple(c for c in COLOURS if any(ball.colour == c for ball in balls))
    if phase is None:
        if reds:
            phase = "colour" if previous.phase == "colour" else "red"
        else:
            phase = "colour" if previous.phase == "colour" else "clearance"
    if phase not in PHASES:
        raise ValueError("请选择打红、选彩或清彩")
    if phase == "clearance" and reds:
        raise ValueError("请移除红球后再切换到清彩")

    state = State(tuple(balls), phase=phase, player=player, scores=tuple(scores),
                  clearance_on=colours[0] if colours else "yellow", stroke=1)
    # A draft is allowed without a ball on; overlap and legal table geometry
    # still go through the core validation and are rejected before commit.
    if not state.legal_ids:
        from dataclasses import replace

        replace(state, phase="finished").validate(table, physics)
    else:
        state.validate(table, physics)
    return state
