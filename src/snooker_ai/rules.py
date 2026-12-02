from __future__ import annotations

import json
from dataclasses import dataclass, replace

import numpy as np

from .model import COLOURS, VALUES, Ball, Outcome, PhysicsConfig, Shot, State, TableConfig

FOUL_CATEGORIES = (
    "cue_contact",
    "cue_pocketed_or_off_table",
    "ball_off_table",
    "wrong_first_contact",
    "wrong_ball_potted",
    "no_object_contact",
    "other",
)


def foul_category(reasons):
    """One primary category per fouled stroke; the full reasons remain logged."""
    if not reasons:
        return None
    if any(reason.startswith("cue_obstruction:ball:") for reason in reasons):
        return "cue_contact"
    return next((name for name in FOUL_CATEGORIES if name in reasons), "other")


@dataclass(frozen=True)
class Transition:
    state: State
    points: int
    foul_points: int
    reasons: tuple[str, ...]
    kept_turn: bool


def free_position(xy, balls, table, radius):
    return (
        radius <= xy[0] <= table.width - radius
        and radius <= xy[1] <= table.length - radius
        and all(np.linalg.norm(np.asarray(xy) - b.xy) >= 2 * radius + 1e-6 for b in balls)
    )


def respot(ball, balls, table, radius):
    own = table.spots[ball.colour]
    spots = [own] + [table.spots[c] for c in reversed(COLOURS) if c != ball.colour]
    for xy in spots:
        if free_position(xy, balls, table, radius):
            return replace(ball, x=xy[0], y=xy[1])
    # When all spots are occupied, find the exact first free interval on its
    # longitudinal line, towards the top cushion. Pink/black can go below.
    x, start = own
    intervals = []
    for b in balls:
        dx = abs(b.x - x)
        if dx < 2 * radius + 2e-6:
            dy = np.sqrt(max(0.0, (2 * radius + 2e-6) ** 2 - dx**2))
            intervals.append((b.y - dy, b.y + dy))
    y = start
    for lo, hi in sorted(intervals):
        if lo <= y <= hi:
            y = hi + 1e-7
    if free_position((x, y), balls, table, radius):
        return replace(ball, x=x, y=y)
    if ball.colour in ("pink", "black"):
        y = start
        for lo, hi in sorted(intervals, reverse=True):
            if lo <= y <= hi:
                y = lo - 1e-7
        if free_position((x, y), balls, table, radius):
            return replace(ball, x=x, y=y)
    raise ValueError("Cannot respot colour: referee resolution required")


def in_hand_positions(balls, table, physics, area="d"):
    balls = [b for b in balls if b.id != "cue"]
    if area == "table":
        for x in np.linspace(2 * physics.radius, table.width - 2 * physics.radius, 7):
            for y in np.linspace(2 * physics.radius, table.length - 2 * physics.radius, 11):
                if free_position((x, y), balls, table, physics.radius):
                    yield (float(x), float(y))
        return
    # Deterministic placements; planner jointly optimizes placement and stroke.
    for yfrac in (0.40, 0.05, 0.75):
        for xfrac in (0.0, -0.55, 0.55, -0.85, 0.85):
            xy = (table.width / 2 + xfrac * table.d_radius, table.baulk_y - yfrac * table.d_radius)
            if table.in_d(xy) and free_position(xy, balls, table, physics.radius):
                yield xy


def on_value(state, shot=None):
    if state.phase == "red":
        return 1
    if state.phase in ("clearance", "respotted_black"):
        return VALUES["black" if state.phase == "respotted_black" else state.clearance_on]
    return VALUES[state.by_id[shot.target_id].colour] if shot else 7


def _snapshot(state):
    clean = replace(state, pending_choices=(), foul_before=None, referee_required=None)
    return json.dumps(clean.to_dict(), sort_keys=True, separators=(",", ":"))


def resolve_decision(state, decision, table=TableConfig(), physics=PhysicsConfig()):
    if decision == "claim_frame":
        if not (
            state.phase in ("clearance", "respotted_black")
            and state.clearance_on == "black"
            and state.scores[state.player] - state.scores[1 - state.player] > 7
        ):
            raise ValueError("Frame cannot be claimed")
        return replace(
            state,
            phase="finished",
            winner=state.player,
            result_reason="claimed",
            pending_choices=(),
        )
    if decision == "offer_concession":
        from .strategy import score_context

        if not (
            score_context(state).needs_penalties
            or score_context(state, 1 - state.player).needs_penalties
        ):
            raise ValueError("Concession before penalty points are required is not permitted")
        return replace(
            state,
            player=1 - state.player,
            pending_choices=("accept_concession", "decline_concession"),
            fouler=state.player,
        )
    if decision not in state.pending_choices:
        raise ValueError(f"Decision {decision} not available: {state.pending_choices}")
    clear = dict(
        pending_choices=(), foul_before=None, fouler=None, miss_called=False, referee_required=None
    )
    if decision == "decline_concession":
        return replace(state, **clear, player=state.fouler)
    if decision == "accept":
        return replace(state, **clear, miss_count=0, miss_warned=False, miss_key=None,escape_history=())
    if decision == "accept_concession":
        return replace(
            state, **clear, phase="finished", winner=state.player, result_reason="conceded"
        )
    if decision in ("choose_self", "choose_opponent"):
        return replace(
            state, **clear, player=state.player if decision == "choose_self" else 1 - state.player
        )
    if decision == "ball_in_hand":
        return replace(
            state,
            **clear,
            cue_in_hand=True,
            hand_area="table",
            free_ball=False,
            miss_count=0,
            miss_warned=False,
            miss_key=None,
            escape_history=(),
        )
    if decision == "play_again":
        original = State.from_dict(json.loads(state.foul_before)) if state.foul_before else state
        return replace(
            state,
            **clear,
            player=state.fouler,
            phase=original.phase if original.phase == "colour" else state.phase,
            free_ball=False,
            miss_count=0,
            miss_warned=False,
            miss_key=None,
            escape_history=(),
        )
    if decision == "replace":
        before = State.from_dict(json.loads(state.foul_before))
        return replace(
            before,
            scores=state.scores,
            stroke=state.stroke,
            pending_choices=(),
            foul_before=None,
            fouler=None,
            free_ball=False,
            miss_count=state.miss_count,
            miss_warned=state.miss_warned,
            miss_key=state.miss_key,
            referee_required=None,
            break_points=0,
            escape_history=state.escape_history,
        )
    raise ValueError("Unknown referee decision")


def adjudicate(
    state: State, shot: Shot, outcome: Outcome, table=TableConfig(), physics=PhysicsConfig(),
    *, intended_shot=None,
):
    if shot.decision:
        return Transition(resolve_decision(state, shot.decision, table, physics), 0, 0, (), False)
    if state.ruleset == "shootout" and not outcome.referee_facts.get("_shootout_base"):
        from .shootout import shootout_adjudicate

        return shootout_adjudicate(
            state, shot, outcome, table, physics, bool(outcome.referee_facts.get("time_foul"))
        )
    if state.phase == "finished" or state.referee_required:
        raise ValueError("State cannot accept a stroke")
    by_id = state.by_id
    if shot.target_id not in state.legal_ids:
        raise ValueError("A legal ball must be nominated")
    from .snookers import snooker_assessment
    from .strategy import score_context

    free_id = shot.target_id if state.free_ball and shot.target_id not in state.on_ids else None
    legal = set(state.on_ids) if state.phase == "red" else {shot.target_id}
    if free_id:
        legal = set(state.on_ids) | {free_id}
    removed = set(outcome.potted) | set(outcome.off_table)
    if not removed <= set(by_id) or not set(outcome.first_contacts) <= set(by_id) - {"cue"}:
        raise ValueError("Unknown ball in outcome")
    reasons = list(outcome.execution_fouls)
    touching = [
        b.id
        for b in state.balls
        if b.id != "cue" and abs(np.linalg.norm(b.xy - state.cue.xy) - 2 * physics.radius) < 1e-7
    ]
    touching_on = set(touching) & (
        {free_id} if free_id else set(state.on_ids) if state.phase == "red" else {shot.target_id}
    )
    played_away = bool(touching_on) and all(
        np.linalg.norm(np.asarray(outcome.final_positions.get(i, by_id[i].xy)) - by_id[i].xy) < 1e-7
        for i in touching
    )
    if not outcome.first_contacts and not outcome.execution_fouls and not played_away:
        reasons.append("no_object_contact")
    elif not set(outcome.first_contacts) <= legal:
        reasons.append("wrong_first_contact")
    if "cue" in removed:
        reasons.append("cue_pocketed_or_off_table")
    if outcome.off_table:
        reasons.append("ball_off_table")
    if set(outcome.potted) - {"cue"} - legal:
        reasons.append("wrong_ball_potted")
    if free_id and outcome.first_contacts and free_id not in outcome.first_contacts:
        reasons.append("wrong_first_contact")
    if outcome.referee_facts.get("push_stroke") or outcome.referee_facts.get("double_hit"):
        reasons.append("push_stroke" if outcome.referee_facts.get("push_stroke") else "double_hit")
    for name in (
        "jump_shot",
        "both_feet_off_floor",
        "balls_moving",
        "spotting_incomplete",
        "nonstandard_cue",
        "improper_in_hand",
        "body_contact",
        "equipment_contact",
        "failed_declaration",
        "foul_before_colour_nomination",
        "measuring_object",
        "wrong_cue_ball",
        "successive_reds",
        "intentional_ball_move",
    ):
        if outcome.referee_facts.get(name):
            reasons.append(name)
    if (
        touching_on
        and not played_away
        and not outcome.referee_facts.get("touching_movement_external", False)
    ):
        reasons.append("push_stroke")
    foul = bool(reasons)

    def ball_value(i):
        return on_value(state, shot) if i == free_id else VALUES[by_id[i].colour]

    points = 0 if foul else sum(ball_value(i) for i in outcome.potted)
    if (
        free_id
        and state.phase in ("clearance", "respotted_black")
        and set(outcome.potted) & set(state.on_ids)
    ):
        points = 0 if foul else on_value(state, shot)
    penalty_ids = set(outcome.first_contacts) | (removed - {"cue"}) | {shot.target_id}
    penalty_ids.update(
        reason.rsplit(":", 1)[-1]
        for reason in outcome.execution_fouls
        if reason.rsplit(":", 1)[-1] in by_id and reason.rsplit(":", 1)[-1] != "cue"
    )
    penalty_ids.update(
        i for i in outcome.referee_facts.get("involved_balls", ()) if i in by_id and i != "cue"
    )
    foul_points = (
        max(4, on_value(state, shot), *(ball_value(i) for i in penalty_ids)) if foul else 0
    )
    if foul and any(
        outcome.referee_facts.get(k)
        for k in (
            "failed_declaration",
            "foul_before_colour_nomination",
            "measuring_object",
            "wrong_cue_ball",
            "successive_reds",
        )
    ):
        foul_points = 7
    scores = list(state.scores)
    scores[state.player] += points
    scores[1 - state.player] += foul_points
    kept = bool(points) and not foul
    balls = []
    to_spot = []
    for b in state.balls:
        if b.id in removed:
            if b.colour in COLOURS and (
                foul or b.id == free_id or state.phase in ("red", "colour")
            ):
                to_spot.append(b)
            continue
        if b.id not in outcome.final_positions:
            raise ValueError(f"Missing final position for {b.id}")
        xy = outcome.final_positions[b.id]
        balls.append(replace(b, x=xy[0], y=xy[1]))
    for b in sorted(to_spot, key=lambda b: VALUES[b.colour], reverse=True):
        balls.append(respot(b, balls, table, physics.radius))
    in_hand = "cue" in removed
    if in_hand:
        xy = next(in_hand_positions(balls, table, physics), None)
        if xy is None:
            raise ValueError("No sampled in-hand placement; referee resolution required")
        balls.append(Ball("cue", "white", *xy))
    phase, on = state.phase, state.clearance_on
    reds_remain = any(b.colour == "red" for b in balls)
    if phase == "red":
        phase = "colour" if kept else ("red" if reds_remain else "clearance")
    elif phase == "colour":
        phase = "red" if reds_remain else "clearance"
    elif (
        phase in ("clearance", "respotted_black")
        and kept
        and not (free_id and not (set(outcome.potted) & set(state.on_ids)))
    ):
        remaining = [c for c in COLOURS if any(b.colour == c for b in balls)]
        if remaining:
            on = remaining[0]
        else:
            phase = "finished"
    # On the final black, the first pot OR foul ends the frame; a tie re-spots it.
    black_only = state.phase == "respotted_black" or (
        state.phase == "clearance" and state.clearance_on == "black"
    )
    referee_required = None
    if black_only and (points or foul):
        if scores[0] != scores[1]:
            phase = "finished"
        else:
            phase, on, in_hand = "respotted_black", "black", True
            black = next((b for b in state.balls if b.colour == "black"), None)
            balls = [b for b in balls if b.colour not in ("black", "white")]
            balls.append(respot(black, balls, table, physics.radius))
            xy = next(in_hand_positions(balls, table, physics))
            balls.append(Ball("cue", "white", *xy))
            referee_required = "respotted_black_player_selection"
    from .shot_feedback import remember_escape
    history = remember_escape(state,intended_shot or shot,outcome,not foul,table,physics)
    next_state = State(
        tuple(balls),
        phase,
        state.player if kept else 1 - state.player,
        tuple(scores),
        on,
        in_hand,
        state.break_points + points if kept else 0,
        state.stroke + 1,
        referee_required,
        ruleset=state.ruleset,
        opponent_profile=state.opponent_profile,
        learner_seat=state.learner_seat,
        match_frames=state.match_frames,
        match_best_of=state.match_best_of,
        aggregate_margin=state.aggregate_margin,
        aggregate_frames_left=state.aggregate_frames_left,
        escape_history=history,
    )
    if phase == "finished":
        winner = 0 if scores[0] > scores[1] else 1 if scores[1] > scores[0] else None
        next_state = replace(next_state, winner=winner, result_reason="final_black")
    elif referee_required == "respotted_black_player_selection":
        next_state = replace(next_state, pending_choices=("choose_self", "choose_opponent"))
    elif foul:
        assessment = snooker_assessment(state, table, physics)
        miss_failure = (
            bool({"no_object_contact", "wrong_first_contact"} & set(reasons))
            and not outcome.execution_fouls
        )
        needs = score_context(state).needs_penalties or score_context(next_state).needs_penalties
        repeat = state.miss_count > 0 and state.miss_key is not None
        legal_possible = outcome.referee_facts.get(
            "legal_attempt_exists",
            assessment.full_ball_available
            or any(left or right for _, left, right in assessment.visible_edges),
        )
        called = bool(
            miss_failure
            and (
                (repeat and assessment.full_ball_available)
                or outcome.referee_facts.get("intentional_miss", False)
                or (
                    not needs
                    and legal_possible
                    and not outcome.referee_facts.get("impossible_to_hit", False)
                )
            )
        )
        if "miss" in outcome.referee_facts:
            called = bool(outcome.referee_facts["miss"]) and miss_failure
        count = state.miss_count + 1 if called and repeat else int(called)
        warned = state.miss_warned or bool(
            called
            and (
                count >= 2
                and assessment.full_ball_available
                or state.ruleset == "six_red"
                and count >= 4
            )
        )
        if called and count >= 3 and state.miss_warned and assessment.full_ball_available:
            next_state = replace(
                next_state, phase="finished", winner=1 - state.player, result_reason="three_misses"
            )
        else:
            options = ["accept", "play_again"]
            if (
                called
                or outcome.referee_facts.get("stroke_made") is False
                or outcome.referee_facts.get("intentional_ball_move")
            ):
                options.append("replace")
            if state.ruleset == "six_red" and count >= 5:
                options = ["accept", "play_again"] + ([] if needs else ["ball_in_hand"])
            after_assessment = snooker_assessment(next_state, table, physics)
            free = outcome.referee_facts.get(
                "free_ball", after_assessment.snookered and not after_assessment.in_hand_sampled
            )
            key = (
                state.miss_key
                if repeat
                else _snapshot(replace(state, scores=(0, 0), stroke=0, break_points=0))
            )
            next_state = replace(
                next_state,
                pending_choices=tuple(options),
                foul_before=_snapshot(state),
                fouler=state.player,
                free_ball=bool(free),
                miss_called=called,
                miss_count=count,
                miss_warned=warned,
                miss_key=key,
            )
    if (
        not foul
        and not points
        and (free_id or state.ruleset == "six_red" and state.phase == "colour")
    ):
        assessment = snooker_assessment(next_state, table, physics)
        forbidden = free_id or shot.target_id
        if (
            assessment.snookered
            and forbidden in assessment.blocking_ids
            and not (free_id and len([b for b in next_state.balls if b.id != "cue"]) == 2)
        ):
            facts = dict(outcome.referee_facts, forbidden_snooker=True)
            return adjudicate(
                state,
                shot,
                replace(
                    outcome,
                    execution_fouls=(*outcome.execution_fouls, "forbidden_snooker"),
                    referee_facts=facts,
                ),
                table,
                physics,
                intended_shot=intended_shot,
            )
    return Transition(next_state, points, foul_points, tuple(reasons), kept)
