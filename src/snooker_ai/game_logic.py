from __future__ import annotations

from dataclasses import asdict, replace

import numpy as np

from .game_estimate import MatchStatistics, board_factors, estimate_win
from .game_layout import MAX_REDS, added_ball, available_colours, coordinates, edited_state, layout_issue
from .model import PhysicsConfig, Shot, State, TableConfig
from .scenarios import example_states, fixed_curriculum_start

MODES = {"ai_ai": "AI VS AI", "human_ai": "玩家 VS AI", "practice": "玩家自由练习",
         "layout_lab": "自由摆球"}
LAYOUTS = {
    "breakoff": "标准开局",
    "attack": "进攻练习",
    "safety": "防守练习",
    "clearance": "清彩练习",
}


class GameSession:
    """UI-independent turn and preview gate. A stroke cannot run without a preview."""

    def __init__(
        self, mode="human_ai", layout="breakoff", table=TableConfig(), physics=PhysicsConfig(),
        *, first_breaker=0, best_of=1, fixed_match_layout=False
    ):
        if mode not in MODES or layout not in LAYOUTS:
            raise ValueError("Unknown game mode or layout")
        if type(first_breaker) is not int or first_breaker not in (0, 1):
            raise ValueError("首局开球方必须是玩家 1 或玩家 2")
        if type(best_of) is not int or not 1 <= best_of <= 35 or best_of % 2 == 0:
            raise ValueError("比赛最多局数必须是 1—35 之间的奇数（例如 5 局 3 胜）")
        if mode == "layout_lab":
            best_of = 1
        self.mode, self.table, self.physics = mode, table, physics
        self.layout, self.first_breaker, self.best_of = layout, first_breaker, best_of
        self.fixed_match_layout = fixed_match_layout
        self.frame_number, self.frame_scores, self.frame_results = 1, [0, 0], []
        self.match_winner = None
        self.statistics = MatchStatistics()
        self.frame_statistics = MatchStatistics()
        self._estimate_key, self._estimate = None, None
        initial = self.initial_state()
        self.state = replace(initial, player=first_breaker, match_best_of=best_of,
                             cue_in_hand=False if self.layout_mode else initial.cue_in_hand)
        self.revision = 0
        self.preview = None
        self.history = []
        self.placement_locked = not self.state.cue_in_hand

    def initial_state(self):
        if self.layout == "breakoff" and self.fixed_match_layout:
            return fixed_curriculum_start("full", self.table, self.physics)
        return example_states(self.table, self.physics)[self.layout]

    @property
    def human_turn(self):
        return self.mode in ("practice", "layout_lab") or (self.mode == "human_ai" and self.state.player == 0)

    @property
    def layout_mode(self):
        return self.mode == "layout_lab"

    def layout_status(self):
        issue = layout_issue(self.state) if self.layout_mode else None
        return dict(enabled=self.layout_mode,
                    available_colours=available_colours(self.state.balls) if self.layout_mode else [],
                    max_reds=MAX_REDS, red_count=len(self.state.reds),
                    can_plan=self.layout_mode and issue is None, plan_error=issue)

    def _require_layout(self):
        if not self.layout_mode:
            raise ValueError("请在自由摆球模式中编辑球形")

    def _commit_layout(self, balls, **context):
        self._require_layout()
        updated = edited_state(self.state, balls, self.table, self.physics, **context)
        self.state = updated
        self.frame_number, self.frame_scores, self.frame_results = 1, [0, 0], []
        self.match_winner = None
        self.history = []
        self.statistics = MatchStatistics()
        self.frame_statistics = MatchStatistics()
        self.placement_locked = True
        self._estimate_key = None
        self.invalidate()

    def layout_add(self, colour, xy):
        self._require_layout()
        self._commit_layout((*self.state.balls, added_ball(self.state.balls, colour, xy)))

    def layout_remove(self, identity):
        self._require_layout()
        if identity == "cue" or identity not in self.state.by_id:
            raise ValueError("母球必须保留，请选择一颗台面上的目标球")
        self._commit_layout(tuple(ball for ball in self.state.balls if ball.id != identity))

    def layout_context(self, **context):
        self._commit_layout(self.state.balls, **context)

    def layout_import(self, raw):
        self._require_layout()
        state = State.from_dict(raw)
        if state.phase not in ("red", "colour", "clearance") or state.pending_choices or state.ruleset != "standard":
            raise ValueError("仅可导入可直接分析的标准斯诺克球形")
        state.validate(self.table, self.physics)
        if issue := layout_issue(state):
            raise ValueError(issue)
        self._commit_layout(state.balls, player=state.player, scores=state.scores, phase=state.phase)
        self.state = replace(state, match_frames=(0, 0), match_best_of=1)
        self.placement_locked = not state.cue_in_hand

    def layout_reset(self, preset):
        self._require_layout()
        if preset not in ("empty", "breakoff"):
            raise ValueError("请选择清空台面或标准开局")
        state = fixed_curriculum_start("full", self.table, self.physics)
        balls = (state.cue,) if preset == "empty" else state.balls
        self._commit_layout(balls, scores=(0, 0), phase="clearance" if preset == "empty" else "red")

    def require_plannable(self):
        if self.layout_mode:
            issue = layout_issue(self.state)
            if issue:
                raise ValueError(issue)

    @property
    def targets(self):
        if self.mode == "practice":
            return tuple(b.id for b in self.state.balls if b.id != "cue")
        return self.state.legal_ids

    def invalidate(self):
        self.revision += 1
        self.preview = None

    def choose_practice_target(self, target_id):
        if self.state.free_ball:
            return
        if self.mode == "practice" and target_id in self.state.by_id:
            colour = self.state.by_id[target_id].colour
            self.state = replace(
                self.state,
                phase="red" if colour == "red" else "colour",
                referee_required=None,
                pending_choices=(),
                foul_before=None,
                free_ball=False,
            )

    def move_ball(self, ball_id, xy, *, edit_layout=True):
        if self.layout_mode and edit_layout:
            if ball_id not in self.state.by_id:
                raise ValueError("请选择台面上的一颗球")
            x, y = coordinates(xy)
            self._commit_layout(tuple(replace(b, x=x, y=y) if b.id == ball_id else b
                                      for b in self.state.balls))
            return
        if self.mode != "practice" and not (ball_id == "cue" and self.state.cue_in_hand):
            raise ValueError("Only practice layout edits or in-hand cue placement are allowed")
        if self.state.cue_in_hand and self.state.hand_area == "d" and not self.table.in_d(xy):
            raise ValueError("母球必须摆在 D 区内")
        updated = replace(
            self.state,
            balls=tuple(
                replace(b, x=float(xy[0]), y=float(xy[1])) if b.id == ball_id else b
                for b in self.state.balls
            ),
        )
        updated.validate(self.table, self.physics)
        self.state = updated
        self.invalidate()

    def place_cue(self, xy=None, locked=True):
        if not self.human_turn or not self.state.cue_in_hand or self.state.pending_choices:
            raise ValueError("当前不能自由摆放母球")
        if xy is not None:
            self.move_ball("cue", xy, edit_layout=False)
        else:
            self.invalidate()
        self.placement_locked = bool(locked)

    def accept_preview(self, revision, plan):
        if revision != self.revision:
            return False
        if not plan.get("nominal", {}).get("trajectories"):
            raise ValueError("Preview must contain physically simulated ideal trajectories")
        self.preview = plan
        return True

    def action_to_execute(self):
        if self.preview is None:
            raise ValueError("必须先规划并显示理想路径，再出杆")
        return Shot(**self.preview["shot"])

    def finish_stroke(self, result):
        self.action_to_execute()
        before = self.state
        detail = self.statistics.observe(before, self.preview, result)
        self.frame_statistics.observe(before, self.preview, result, detail=detail)
        if detail is not None:
            result = dict(result, shot_metrics=detail)
        record = {
            "number": len(self.history) + 1,
            "frame_number": self.frame_number,
            "before": before.to_dict(),
            "ideal": self.preview,
            "actual": result,
        }
        self.history.append(record)
        self.state = State.from_dict(result["next_state"])
        self.settle_frame()
        # Exported next_state must match the following before-state, including frame wins.
        record["actual"] = dict(result, next_state=self.state.to_dict())
        self.placement_locked = not self.state.cue_in_hand
        self.invalidate()
        return record

    def settle_frame(self):
        """Count an adjudicated result exactly once, including referee decisions."""
        if (self.state.phase != "finished" or self.state.winner not in (0, 1)
                or len(self.frame_results) >= self.frame_number):
            return
        winner = self.state.winner
        self.frame_scores[winner] += 1
        self.frame_results.append(dict(frame=self.frame_number, winner=winner,
                                       scores=list(self.state.scores), reason=self.state.result_reason))
        if self.frame_scores[winner] >= self.best_of // 2 + 1:
            self.match_winner = winner
        self.state = replace(self.state, match_frames=tuple(self.frame_scores))

    def match_status(self):
        return dict(first_breaker=self.first_breaker, best_of=self.best_of,
                    target_wins=self.best_of // 2 + 1, frame_number=self.frame_number,
                    frame_scores=list(self.frame_scores), winner=self.match_winner,
                    finished=self.match_winner is not None,
                    next_frame_available=self.state.phase == "finished" and self.match_winner is None
                    and len(self.frame_results) == self.frame_number,
                    frame_results=list(self.frame_results))

    def next_frame(self):
        self.settle_frame()
        if not self.match_status()["next_frame_available"]:
            raise ValueError("当前不能进入下一局：本局未结束或整场比赛已结束")
        self.frame_number += 1
        self.statistics.pending_defender = None
        self.frame_statistics = MatchStatistics()
        breaker = (self.first_breaker + self.frame_number - 1) % 2
        self.state = replace(self.initial_state(), player=breaker,
                             ruleset=self.state.ruleset, match_frames=tuple(self.frame_scores),
                             match_best_of=self.best_of)
        self.placement_locked = not self.state.cue_in_hand
        self.invalidate()

    def win_estimate(self, uncertainty):
        # Polling and planning updates must not repeatedly assess the same board.
        key = (self.state, len(self.history), uncertainty)
        if key != self._estimate_key:
            board = board_factors(self.state, self.table, self.physics, uncertainty)
            self._estimate = estimate_win(self.state, self.frame_statistics.report(), board)
            self._estimate_key = key
        return self._estimate

    def to_dict(self):
        return {
            "mode": self.mode,
            "table": asdict(self.table),
            "physics": asdict(self.physics),
            "current_state": self.state.to_dict(),
            "match": self.match_status(),
            "match_statistics": self.statistics.report(),
            "strokes": self.history,
            "actual_path_source": "pooltool simulation with configured execution/physics noise",
        }


def trajectory_position(path, time):
    if not path:
        return None
    times = [p[0] for p in path]
    j = min(max(0, int(np.searchsorted(times, time, side="right")) - 1), len(path) - 1)
    a, b = path[j], path[min(j + 1, len(path) - 1)]
    fraction = min(1.0, max(0.0, (time - a[0]) / (b[0] - a[0]))) if b[0] > a[0] else 0.0
    return (a[1] + fraction * (b[1] - a[1]), a[2] + fraction * (b[2] - a[2]))
