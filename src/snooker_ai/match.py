"""Multi-frame matches, alternate opening and four-handed player rotation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np

from .model import VALUES, Ball, PhysicsConfig, State, TableConfig
from .referee import RefereeSession
from .scenarios import initial_rack


@dataclass(frozen=True)
class MatchConfig:
    best_of: int = 9
    aggregate_frames: int = 0
    handicap: tuple[int, int] = (0, 0)
    ruleset: str = "standard"
    teams: tuple[tuple[str, ...], tuple[str, ...]] = (("player_1",), ("player_2",))

    def __post_init__(self):
        if self.best_of < 1 or self.best_of % 2 != 1 or self.aggregate_frames < 0:
            raise ValueError("Invalid match length")
        if (
            len(self.teams) != 2
            or any(len(t) not in (1, 2) for t in self.teams)
            or len(self.teams[0]) != len(self.teams[1])
        ):
            raise ValueError("Use two single players or two teams of two")
        players = [p for t in self.teams for p in t]
        if len(set(players)) != len(players):
            raise ValueError("Player identities must be unique")


class MatchSession:
    def __init__(self, config=MatchConfig(), table=TableConfig(), physics=PhysicsConfig(), seed=42):
        self.config, self.table, self.physics = config, table, physics
        self.draw_winner = int(np.random.default_rng(seed).integers(2))
        self.first_opener = None
        self.frame_index = 0
        self.frame_wins = [0, 0]
        self.aggregate = [0, 0]
        self.frames = []
        self.winner = None
        self.referee = None
        self.team_next = [0, 0]
        self.active_player = None
        self.last_fouler = None
        self.frame_recorded = False
        self.aggregate_tie = False
        self.turn_reserved = False

    def choose_opening(self, chooser, side):
        if self.first_opener is not None or chooser != self.draw_winner or side not in (0, 1):
            raise ValueError("Only the draw winner can select the opening side")
        self.first_opener = side
        return self.start_frame()

    def start_frame(self):
        if self.winner is not None:
            raise ValueError("Match is finished")
        if self.first_opener is None:
            raise ValueError("Opening choice is required")
        if self.referee is not None and self.referee.state.phase != "finished":
            raise ValueError("Current frame is not finished")
        s = initial_rack(self.table, self.physics)
        if self.config.ruleset == "six_red":
            ids = {b.id for b in s.reds[:6]}
            s = replace(s, balls=tuple(b for b in s.balls if b.colour != "red" or b.id in ids))
        s = replace(
            s,
            player=(self.first_opener + self.frame_index) % 2,
            scores=self.config.handicap,
            ruleset=self.config.ruleset,
            match_frames=tuple(self.frame_wins), match_best_of=self.config.best_of,
            aggregate_margin=self.aggregate[0]-self.aggregate[1],
            aggregate_frames_left=max(0, self.config.aggregate_frames-self.frame_index),
        )
        self.referee = RefereeSession(s, self.table, self.physics)
        self.frame_recorded = False
        self.turn_reserved = False
        self.team_next = [0, 0]
        self.active_player = self.config.teams[s.player][0]
        self.team_next[s.player] = 1 % len(self.config.teams[s.player])
        return s

    def set_team_order(self, side, order):
        if self.referee and self.referee.state.stroke:
            raise ValueError("Team order can only change at frame start")
        if set(order) != set(self.config.teams[side]):
            raise ValueError("Team members do not match")
        teams = list(self.config.teams)
        teams[side] = tuple(order)
        self.config = replace(self.config, teams=tuple(teams))

    def correct_opening(self, actual_opener, infringement_since_start=False):
        if self.referee is None or actual_opener not in (0, 1):
            raise ValueError("A current frame and actual opening side are required")
        correct = (self.first_opener + self.frame_index) % 2
        if actual_opener == correct:
            return self.referee.state
        if self.referee.state.stroke <= 1 and not infringement_since_start:
            self.referee.state = replace(self.referee.state, phase="finished")
            return self.start_frame()
        # Once another stroke or infringement occurred, the frame continues;
        # the scheduled opening order resumes in the next frame.
        self.referee.history.append(
            {
                "kind": "wrong_opening_condoned",
                "actual_opener": actual_opener,
                "scheduled_opener": correct,
            }
        )
        return self.referee.state

    def stroke(self, player, shot, outcome):
        if self.referee is None:
            raise ValueError("Start the match first")
        before = self.referee.state
        if player != self.active_player:
            side = next(i for i, t in enumerate(self.config.teams) if player in t)
            self.referee.event(
                "incident",
                actor=next(i for i, t in enumerate(self.config.teams) if player in t),
                violation="out_of_turn",
                target_id=shot.target_id,
            )
            if side == before.player:
                self.last_fouler = player
                team = self.config.teams[side]
                self.team_next[side] = (team.index(player) + 1) % len(team)
                after = self.referee.state
                team = self.config.teams[after.player]
                self.active_player = team[self.team_next[after.player]]
                self.turn_reserved = True
            return self.referee.state
        if self.turn_reserved and not shot.decision:
            team = self.config.teams[before.player]
            self.team_next[before.player] = (self.team_next[before.player] + 1) % len(team)
            self.turn_reserved = False
        after = self.referee.stroke(shot, outcome)
        if self.referee.last_transition.foul_points:
            self.last_fouler = player
        if after.player != before.player:
            team = self.config.teams[after.player]
            self.active_player = team[self.team_next[after.player]]
            self.turn_reserved = bool(after.pending_choices)
            if not self.turn_reserved:
                self.team_next[after.player] = (self.team_next[after.player] + 1) % len(team)
        if after.phase == "finished":
            self.finish_frame()
        return after

    def decision(self, decision):
        before = self.referee.state
        after = self.referee.event("decision", decision=decision)
        if decision in ("play_again", "replace"):
            self.active_player = self.last_fouler
            self.turn_reserved = False
        elif after.player != before.player:
            team = self.config.teams[after.player]
            index = self.team_next[after.player]
            self.active_player = team[index]
            self.team_next[after.player] = (index + 1) % len(team)
        if after.phase == "finished":
            self.finish_frame()
        return after

    def finish_frame(self):
        state = self.referee.state
        if state.phase != "finished":
            raise ValueError("Frame has not finished")
        if self.frame_recorded:
            return
        if self.aggregate_tie:
            self.winner = state.winner
            self.frame_recorded = True
            self.frames[-1]["aggregate_tiebreak_winner"] = self.winner
            return
        winner = (
            state.winner
            if state.winner is not None
            else (
                0
                if state.scores[0] > state.scores[1]
                else 1
                if state.scores[1] > state.scores[0]
                else None
            )
        )
        scores = list(state.scores)
        if self.config.aggregate_frames and state.result_reason in (
            "conceded",
            "unsporting_forfeit",
            "time_wasting_forfeit",
            "match_forfeit",
        ):
            available = 8 * len(state.reds) + sum(
                VALUES[b.colour] for b in state.balls if b.colour not in ("white", "red")
            )
            if winner is not None:
                scores[winner] += available
            if state.result_reason != "conceded" and winner is not None:
                scores[1 - winner] = 0
        if winner is not None:
            self.frame_wins[winner] += 1
        self.aggregate = [a + b for a, b in zip(self.aggregate, scores)]
        self.frames.append(
            {
                "frame": self.frame_index + 1,
                "winner": winner,
                "scores": scores,
                "reason": state.result_reason,
            }
        )
        self.frame_index += 1
        self.frame_recorded = True
        if state.result_reason == "match_forfeit":
            self.winner = winner
        elif self.config.aggregate_frames and self.frame_index >= self.config.aggregate_frames:
            if self.aggregate[0] != self.aggregate[1]:
                self.winner = int(self.aggregate[1] > self.aggregate[0])
            else:
                black = Ball("black", "black", *self.table.spots["black"])
                cue = Ball("cue", "white", self.table.width / 2, self.table.baulk_y - 0.1)
                self.referee.state = State(
                    (cue, black),
                    phase="respotted_black",
                    scores=tuple(self.aggregate),
                    cue_in_hand=True,
                    clearance_on="black",
                    referee_required="respotted_black_player_selection",
                    pending_choices=("choose_self", "choose_opponent"),
                    match_frames=tuple(self.frame_wins), match_best_of=self.config.best_of,
                    aggregate_margin=0, aggregate_frames_left=0,
                )
                self.aggregate_tie = True
                self.frame_recorded = False
        elif (
            not self.config.aggregate_frames
            and max(self.frame_wins) >= self.config.best_of // 2 + 1
        ):
            self.winner = int(self.frame_wins[1] > self.frame_wins[0])

    def to_dict(self):
        return {
            "config": asdict(self.config),
            "draw_winner": self.draw_winner,
            "first_opener": self.first_opener,
            "frame_index": self.frame_index,
            "frame_wins": self.frame_wins,
            "aggregate": self.aggregate,
            "frames": self.frames,
            "winner": self.winner,
            "active_player": self.active_player,
            "team_next": self.team_next,
            "last_fouler": self.last_fouler,
            "frame_recorded": self.frame_recorded,
            "aggregate_tie": self.aggregate_tie,
            "turn_reserved": self.turn_reserved,
            "referee": self.referee.to_dict() if self.referee else None,
        }

    @classmethod
    def from_dict(cls, data):
        config = dict(data["config"])
        config["teams"] = tuple(tuple(t) for t in config["teams"])
        config["handicap"] = tuple(config["handicap"])
        referee = RefereeSession.from_dict(data["referee"]) if data.get("referee") else None
        obj = cls(
            MatchConfig(**config),
            referee.table if referee else TableConfig(),
            referee.physics if referee else PhysicsConfig(),
        )
        for key in (
            "draw_winner",
            "first_opener",
            "frame_index",
            "frame_wins",
            "aggregate",
            "frames",
            "winner",
            "active_player",
            "team_next",
            "last_fouler",
            "frame_recorded",
            "aggregate_tie",
            "turn_reserved",
        ):
            if key in data:
                setattr(obj, key, data[key])
        obj.referee = referee
        return obj
