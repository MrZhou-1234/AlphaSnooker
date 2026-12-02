"""Explicit Shoot Out timing, foul hand-in-table and blue-ball sudden death."""

from __future__ import annotations

from dataclasses import replace

from .model import Ball, Outcome, State
from .rules import adjudicate, on_value


class ShootoutClock:
    def __init__(self):
        self.elapsed = 0.0
        self.shot_elapsed = 0.0
        self.started = False
        self.match_paused = False
        self.shot_paused = False
        self.stroke_in_progress = False

    @property
    def shot_limit(self):
        return 15.0 if self.elapsed < 300 else 10.0

    def advance(self, seconds):
        if seconds < 0:
            raise ValueError("Clock cannot run backwards")
        if self.started and not self.match_paused:
            self.elapsed += seconds
        if not self.stroke_in_progress and not self.shot_paused:
            self.shot_elapsed += seconds

    def strike(self):
        if self.elapsed >= 600:
            raise ValueError("Match clock expired before the stroke")
        valid = self.shot_elapsed <= self.shot_limit
        self.started = True
        self.stroke_in_progress = True
        return valid

    def complete(self):
        self.stroke_in_progress = False
        self.shot_elapsed = 0.0
        return self.elapsed >= 600

    def timeout(self, pause_match=False, reset_shot=False):
        self.shot_paused = True
        self.match_paused = pause_match
        if reset_shot:
            self.shot_elapsed = 0.0

    def restart(self):
        self.shot_paused = False
        self.match_paused = False


def shootout_adjudicate(state, shot, outcome, table, physics, time_foul=False):
    facts = dict(outcome.referee_facts)
    facts["_shootout_base"] = True
    if time_foul:
        facts["time_foul"] = True
    cushion = any(
        e.get("type") in ("ball_linear_cushion", "ball_circular_cushion") for e in outcome.events
    )
    violation = time_foul or not cushion and not outcome.potted
    out = replace(
        outcome,
        execution_fouls=(
            *outcome.execution_fouls,
            *(("time_foul" if time_foul else "no_cushion_or_pot",) if violation else ()),
        ),
        referee_facts=facts,
    )
    tr = adjudicate(replace(state, ruleset="shootout"), shot, out, table, physics)
    if tr.state.phase == "respotted_black":
        tr = replace(
            tr,
            state=replace(
                tr.state,
                phase="finished",
                referee_required="blue_shootout",
                pending_choices=(),
                winner=None,
                result_reason="blue_shootout_required",
            ),
        )
    if tr.foul_points:
        minimum = 5 if violation else 4
        penalty = max(minimum, tr.foul_points, on_value(state, shot))
        scores = list(tr.state.scores)
        scores[1 - state.player] += penalty - tr.foul_points
        after = replace(
            tr.state,
            scores=tuple(scores),
            cue_in_hand=True,
            hand_area="table",
            free_ball=False,
            pending_choices=(),
            foul_before=None,
            miss_called=False,
            miss_count=0,
            miss_warned=False,
            miss_key=None,
            fouler=None,
        )
        return replace(tr, state=after, foul_points=penalty)
    return tr


class BlueShootout:
    def __init__(self, table, first_player):
        self.table = table
        self.first = first_player
        self.attempts = [0, 0]
        self.pots = [0, 0]
        self.player = first_player
        self.winner = None

    def state(self):
        return State(
            (
                Ball("cue", "white", self.table.width / 2, self.table.baulk_y - 0.1),
                Ball("blue", "blue", *self.table.spots["blue"]),
            ),
            phase="clearance",
            clearance_on="blue",
            player=self.player,
            cue_in_hand=True,
            ruleset="shootout",
        )

    def attempt(self, outcome: Outcome):
        if self.winner is not None:
            raise ValueError("Blue shootout is finished")
        # Main cushion faces exclude curved faces adjoining the attempted pocket.
        from .table_geometry import render_geometry

        geometry = render_geometry(self.table)
        attempted = next(
            (
                e["ids"][1]
                for e in outcome.events
                if e["type"] == "ball_pocket" and e["ids"][0] == "blue"
            ),
            None,
        )
        main_contact = any(e.get("type") == "ball_linear_cushion" for e in outcome.events)
        for event in outcome.events:
            if event.get("type") == "ball_circular_cushion":
                jaw = next(
                    (j for j in geometry["circular"] if j["id"] == str(event["ids"][1])), None
                )
                nearest = (
                    min(
                        geometry["pockets"],
                        key=lambda p: sum((a - b) ** 2 for a, b in zip(p["center"], jaw["center"])),
                    )["id"]
                    if jaw
                    else None
                )
                main_contact |= attempted is None or nearest != attempted
        valid = (
            "blue" in outcome.potted
            and "cue" not in outcome.potted
            and not outcome.execution_fouls
            and not main_contact
        )
        self.attempts[self.player] += 1
        self.pots[self.player] += int(valid)
        if self.attempts[0] == self.attempts[1] and self.pots[0] != self.pots[1]:
            self.winner = int(self.pots[1] > self.pots[0])
        self.player = 1 - self.player
        return self.winner


def lag_result(first, second, table, tie_tolerance_m=0.0005):
    from .table_geometry import render_geometry

    geometry = render_geometry(table)
    allowed = {
        s["id"]
        for s in geometry["linear"]
        if abs(s["p1"][1] - s["p2"][1]) < 1e-7
        and (abs(s["p1"][1]) < 1e-7 or abs(s["p1"][1] - table.length) < 1e-7)
    }
    top = {
        s["id"]
        for s in geometry["linear"]
        if abs(s["p1"][1] - table.length) < 1e-7 and abs(s["p2"][1] - table.length) < 1e-7
    }
    valid = []
    for outcome in (first, second):
        cushions = [
            e
            for e in outcome.events
            if e["type"] in ("ball_linear_cushion", "ball_circular_cushion")
        ]
        valid.append(
            not (outcome.potted or outcome.off_table or outcome.execution_fouls)
            and "cue" in outcome.final_positions
            and any(
                e["type"] == "ball_linear_cushion" and str(e["ids"][1]) in top for e in cushions
            )
            and all(
                e["type"] == "ball_linear_cushion" and str(e["ids"][1]) in allowed for e in cushions
            )
            and not any(e["type"] == "ball_ball" for e in outcome.events)
        )
    if valid[0] != valid[1]:
        return 0 if valid[0] else 1
    if not all(valid):
        return None
    a, b = first.final_positions["cue"][1], second.final_positions["cue"][1]
    return None if abs(a - b) <= tie_tolerance_m else int(b < a)
