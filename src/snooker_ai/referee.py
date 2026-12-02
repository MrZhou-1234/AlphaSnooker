"""Event-sourced referee workflow for incidents beyond a simulated stroke.

Human observations are explicit facts, never inferred from nonexistent sensors.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

from .model import VALUES, Ball, Outcome, PhysicsConfig, Shot, State, TableConfig, write_json
from .rules import adjudicate, on_value, resolve_decision, respot


class RefereeSession:
    def __init__(self, state, table=TableConfig(), physics=PhysicsConfig()):
        self.state, self.table, self.physics = state, table, physics
        self.history = []
        self.cleaning = {}
        self.warnings = {"unsporting": [0, 0], "time_wasting": [0, 0]}
        self.deputies = {}
        self.opener = state.player
        self.stalemate_deadline = None
        self.before_stroke = None
        self.last_transition = None

    def _record(self, kind, before, details):
        self.history.append(
            {
                "sequence": len(self.history) + 1,
                "kind": kind,
                "before": before.to_dict(),
                "after": self.state.to_dict(),
                "details": details,
            }
        )
        return self.state

    def stroke(self, shot, outcome):
        if self.cleaning:
            raise ValueError("A ball is being cleaned")
        if self.state.pending_choices and not shot.decision:
            raise ValueError("Resolve the referee decision before playing")
        before = self.state
        self.before_stroke = before
        tr = adjudicate(before, shot, outcome, self.table, self.physics)
        self.last_transition = tr
        self.state = tr.state
        if self.state.referee_required == "respotted_black_player_selection":
            # Caller supplies the fair draw winner through choose_black_draw.
            pass
        return self._record(
            "stroke",
            before,
            {
                "shot": asdict(shot),
                "outcome": asdict(outcome),
                "points": tr.points,
                "penalty": tr.foul_points,
                "reasons": tr.reasons,
            },
        )

    def event(self, kind, **facts):
        before = self.state
        actor = int(facts.get("actor", before.player))
        if actor not in (0, 1):
            raise ValueError("Invalid actor")
        if kind == "decision":
            self.state = resolve_decision(before, facts["decision"], self.table, self.physics)
        elif kind == "declare_free_ball":
            self.state = replace(before, free_ball=bool(facts.get("awarded", True)))
        elif kind == "choose_black_draw":
            if before.referee_required != "respotted_black_player_selection":
                raise ValueError("No black draw is pending")
            self.state = replace(
                before,
                player=actor,
                referee_required=None,
                pending_choices=("choose_self", "choose_opponent"),
            )
        elif kind == "correct_score":
            scores = tuple(int(x) for x in facts["scores"])
            if len(scores) != 2 or min(scores) < 0:
                raise ValueError("Invalid corrected score")
            self.state = replace(before, scores=scores)
        elif kind == "clean_start":
            ball = before.by_id[facts["ball_id"]]
            self.cleaning[ball.id] = asdict(ball)
            self.state = replace(before, referee_required="cleaning")
        elif kind == "clean_end":
            ball_id = facts["ball_id"]
            b = Ball(**self.cleaning.pop(ball_id))
            self.state = replace(
                before,
                balls=tuple(b if old.id == ball_id else old for old in before.balls),
                referee_required="cleaning" if self.cleaning else None,
            )
        elif kind in ("external_movement", "faulty_borrowed_equipment"):
            positions = facts.get("restore_positions")
            if not positions:
                raise ValueError("Referee restoration coordinates are required")
            balls = tuple(
                replace(b, x=float(positions[b.id][0]), y=float(positions[b.id][1]))
                if b.id in positions
                else b
                for b in before.balls
            )
            self.state = replace(before, balls=balls)
            self.state.validate(self.table, self.physics)
        elif kind == "ball_on_edge_fell":
            ball_id = facts["ball_id"]
            if not facts.get("stroke_in_progress", False):
                data = facts.get("original_ball")
                b = Ball(**data) if data else before.by_id[ball_id]
                self.state = replace(
                    before, balls=tuple(x for x in before.balls if x.id != ball_id) + (b,)
                )
            elif facts.get("would_have_been_hit", False):
                if self.before_stroke is None:
                    raise ValueError("Pre-stroke snapshot is required")
                restore = self.before_stroke
                penalty = self.last_transition.foul_points if self.last_transition else 0
                if penalty:
                    self.state = replace(
                        before,
                        balls=restore.balls,
                        phase=restore.phase,
                        clearance_on=restore.clearance_on,
                    )
                else:
                    self.state = replace(restore, stroke=before.stroke)
            # A momentarily balancing ball that falls during a stroke remains potted.
        elif kind == "correct_spot":
            ball_id = facts["ball_id"]
            if facts.get("erroneous_red", False):
                if facts.get("identifiable", True) and ball_id in before.by_id:
                    self.state = replace(
                        before, balls=tuple(b for b in before.balls if b.id != ball_id)
                    )
            else:
                colour = facts.get("colour", ball_id)
                if colour not in VALUES or colour == "red":
                    raise ValueError("A colour must be specified")
                if facts.get("cleared_in_order", False):
                    if not facts.get("subsequent_stroke", False):
                        self.state = replace(
                            before, balls=tuple(b for b in before.balls if b.id != ball_id)
                        )
                elif ball_id not in before.by_id:
                    b = respot(
                        Ball(ball_id, colour, *self.table.spots[colour]),
                        list(before.balls),
                        self.table,
                        self.physics.radius,
                    )
                    self.state = replace(before, balls=(*before.balls, b))
                elif not facts.get("subsequent_stroke", False):
                    balls = [b for b in before.balls if b.id != ball_id]
                    self.state = replace(
                        before,
                        balls=(
                            *balls,
                            respot(before.by_id[ball_id], balls, self.table, self.physics.radius),
                        ),
                    )
        elif kind in ("warn_unsporting", "warn_time_wasting"):
            category = "unsporting" if kind == "warn_unsporting" else "time_wasting"
            self.warnings[category][actor] += 1
            count = self.warnings[category][actor]
            severity = facts.get("severity")
            if severity in ("frame", "match") or count >= 2:
                match = severity == "match" or category == "unsporting" and count >= 3
                self.state = replace(
                    before,
                    phase="finished",
                    winner=1 - actor,
                    result_reason="match_forfeit" if match else category + "_forfeit",
                )
        elif kind == "stalemate_offer":
            if before.ruleset == "shootout":
                raise ValueError("Shoot Out has no re-rack")
            if facts.get("both_accept", False):
                return self.event("rerack")
            self.stalemate_deadline = before.stroke + int(facts.get("additional_strokes", 6))
        elif kind == "stalemate_check":
            if (
                self.stalemate_deadline is not None
                and before.stroke >= self.stalemate_deadline
                and facts.get("basically_unchanged", False)
            ):
                return self.event("rerack")
        elif kind == "rerack":
            if before.ruleset == "shootout":
                raise ValueError("Shoot Out has no re-rack")
            if before.phase == "respotted_black":
                black = next(b for b in before.balls if b.colour == "black")
                self.state = replace(
                    before,
                    balls=(
                        respot(black, [], self.table, self.physics.radius),
                        Ball("cue", "white", self.table.width / 2, self.table.baulk_y - 0.1),
                    ),
                    player=self.opener,
                    cue_in_hand=True,
                    stroke=0,
                    pending_choices=(),
                    foul_before=None,
                )
            else:
                from .scenarios import initial_rack

                s = initial_rack(self.table, self.physics)
                if before.ruleset == "six_red":
                    ids = {b.id for b in s.reds[:6]}
                    s = replace(
                        s, balls=tuple(b for b in s.balls if b.colour != "red" or b.id in ids)
                    )
                self.state = replace(s, player=self.opener, ruleset=before.ruleset)
            self.stalemate_deadline = None
        elif kind == "absence":
            deputy = facts.get("deputy")
            if not deputy:
                raise ValueError("Name the appointed deputy")
            self.deputies[str(actor)] = str(deputy)
        elif kind == "incident":
            involved = tuple(facts.get("involved_balls", ()))
            nomination = facts.get("target_id")
            if nomination is None:
                nomination = before.on_ids[0]
            violation = str(facts["violation"])
            if violation == "both_feet_off_floor" and facts.get("wheelchair", False):
                return before
            if actor != before.player or facts.get("consultation_period", False):
                value = max(
                    4,
                    on_value(before, Shot(0, 0.1, target_id=nomination)),
                    *(
                        VALUES[before.by_id[i].colour]
                        for i in involved
                        if i in before.by_id and i != "cue"
                    ),
                )
                if facts.get("consultation_period") or violation in (
                    "measuring_object",
                    "ball_off_table_used",
                ):
                    value = 7
                scores = list(before.scores)
                scores[1 - actor] += value
                self.state = replace(before, scores=tuple(scores))
            else:
                out = Outcome(
                    {b.id: (b.x, b.y) for b in before.balls},
                    execution_fouls=(violation,),
                    referee_facts={**facts, "stroke_made": False, violation: True},
                )
                self.state = adjudicate(
                    replace(before, referee_required=None),
                    Shot(0, 0.1, target_id=nomination),
                    out,
                    self.table,
                    self.physics,
                ).state
                self.state = replace(
                    self.state, stroke=before.stroke, referee_required=before.referee_required
                )
        else:
            raise ValueError(f"Unknown referee event: {kind}")
        return self._record(kind, before, facts)

    def query(self, kind, ball_id=None):
        if kind == "ball":
            b = self.state.by_id[ball_id]
            return {"colour": b.colour, "position": [b.x, b.y]}
        if kind == "in_hand_position":
            return self.table.in_d(self.state.cue.xy) if self.state.hand_area == "d" else True
        raise ValueError("The referee cannot provide tactical advice or a score-difference opinion")

    def to_dict(self):
        return {
            "state": self.state.to_dict(),
            "table": asdict(self.table),
            "physics": asdict(self.physics),
            "history": self.history,
            "cleaning": self.cleaning,
            "warnings": self.warnings,
            "deputies": self.deputies,
            "opener": self.opener,
            "stalemate_deadline": self.stalemate_deadline,
            "before_stroke": self.before_stroke.to_dict() if self.before_stroke else None,
        }

    @classmethod
    def from_dict(cls, data):
        obj = cls(
            State.from_dict(data["state"]),
            TableConfig(**data.get("table", {})),
            PhysicsConfig(**data.get("physics", {})),
        )
        for key in ("history", "cleaning", "warnings", "deputies", "opener", "stalemate_deadline"):
            if key in data:
                setattr(obj, key, data[key])
        if data.get("before_stroke"):
            obj.before_stroke = State.from_dict(data["before_stroke"])
        return obj


def main():
    p = argparse.ArgumentParser(description="Apply an explicit referee event to a saved session")
    p.add_argument("--session", required=True)
    p.add_argument("--event", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    session = RefereeSession.from_dict(
        json.loads(Path(args.session).read_text(encoding="utf-8-sig"))
    )
    event = json.loads(Path(args.event).read_text(encoding="utf-8-sig"))
    kind = event.pop("kind")
    session.event(kind, **event)
    write_json(args.out, session.to_dict())


if __name__ == "__main__":
    main()
