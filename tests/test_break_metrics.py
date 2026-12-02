import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from snooker_ai.break_metrics import (
    BreakMetrics, aggregate_break_reports, training_break_report,
)


def test_break_tracking():
    m = BreakMetrics()
    for points in (8, 24, 61, 0):
        m.observe(points)
    m.observe(12, terminal=True)
    r = m.report()
    assert r["max_break"] == 61
    assert r["breaks"] == 2
    assert r["fifty_plus"] == 1
    assert r["centuries"] == 0
    assert abs(r["mean_break"] - 36.5) < 1e-9


def test_terminal_flushes_current_break():
    m = BreakMetrics()
    m.observe(37, terminal=True)
    assert m.report()["max_break"] == 37
    assert m.report()["breaks"] == 1


def test_actors_do_not_end_or_merge_each_others_visits():
    trackers = [BreakMetrics(), BreakMetrics()]
    for a, b in [(8, 0), (16, 0), (24, 0), (0, 0)]:
        trackers[0].observe(a)
        trackers[1].observe(b)
    report = training_break_report(trackers)
    assert (report["max_break"], report["mean_break"], report["breaks"]) == (24, 24, 1)
    for a, b in [(50, 8), (51, 9), (0, 0)]:
        trackers[0].observe(a)
        trackers[1].observe(b)
    report = training_break_report(trackers)
    assert (report["max_break"], report["mean_break"], report["breaks"]) == (51, 30, 2)
    assert report["fifty_plus"] == 1


def test_single_visit_crosses_update_once_and_survives_drain():
    tracker = BreakMetrics()
    tracker.observe(61)
    first = training_break_report([tracker])
    assert first["breaks"] == 0 and first["fifty_plus"] == 0
    assert first["active_breaks"] == 1 and first["active_max_break"] == 61
    tracker.observe(62)
    tracker.observe(0)
    second = training_break_report([tracker])
    assert second["breaks"] == 1 and second["mean_break"] == 62
    assert second["fifty_plus"] == 1 and second["active_breaks"] == 0
    assert training_break_report([tracker])["breaks"] == 0


def test_foul_finishes_previous_break_without_adding_penalty():
    tracker = BreakMetrics()
    tracker.observe_info({"break_points": 8, "is_stroke": True})
    tracker.observe_info({"break_points": 0, "points": 0, "foul_points": 7, "is_stroke": True})
    tracker.observe_info({"break_points": 0, "is_stroke": False})
    assert tracker.report()["mean_break"] == 8 and tracker.report()["breaks"] == 1


def test_terminal_includes_final_ball_and_never_double_counts():
    tracker = BreakMetrics()
    tracker.observe(93)
    tracker.observe(100, terminal=True)
    tracker.observe(0, terminal=True)
    assert tracker.report()["centuries"] == 1
    assert tracker.report()["breaks"] == 1
    assert tracker.report()["max_break"] == 100


def test_time_limit_and_worker_reset_do_not_invent_completed_breaks():
    tracker = BreakMetrics()
    tracker.observe(51)
    tracker.observe(55, truncated=True)
    report = tracker.drain()
    assert report["breaks"] == 0 and report["truncated_breaks"] == 1
    tracker.observe(30)
    tracker.observe_info({"worker_recovered": True, "break_points": None}, False, True)
    report = tracker.drain()
    assert report["breaks"] == 0 and report["aborted_breaks"] == 1
    tracker.observe(8, terminal=True)
    assert tracker.report()["mean_break"] == 8


def test_merge_uses_weighted_counts_and_maximum():
    a, b = BreakMetrics(), BreakMetrics()
    for value in (51, 0, 9, 0):
        a.observe(value)
    b.observe(100, terminal=True)
    merged = aggregate_break_reports([a.report(), b.report()])
    assert merged["break_points_sum"] == 160 and merged["breaks"] == 3
    assert merged["mean_break"] == pytest.approx(160 / 3)
    assert merged["max_break"] == 100


def test_distributed_report_sums_counts_and_reduces_maxima(monkeypatch):
    torch = pytest.importorskip("torch")
    from torch import distributed as dist

    tracker = BreakMetrics()
    tracker.observe(60, terminal=True)
    def reduce(tensor, op):
        if op == dist.ReduceOp.SUM:
            # Remote rank completed two breaks, 8 and 100, plus an active 16.
            tensor += torch.tensor([2, 1, 1, 108, 1, 0, 0])
        elif op == dist.ReduceOp.MAX:
            tensor.copy_(torch.maximum(tensor, torch.tensor([100, 16])))
        else:
            raise AssertionError(op)
    monkeypatch.setattr(dist, "all_reduce", reduce)
    report = training_break_report([tracker], device="cpu", distributed=True)
    assert report["breaks"] == 3 and report["mean_break"] == 56
    assert report["max_break"] == 100 and report["active_max_break"] == 16
    assert report["fifty_plus"] == 2 and report["centuries"] == 1


def test_worker_gap_does_not_propagate_fake_reward_or_next_frame_gae():
    from snooker_ai.train import signed_gae

    rewards = np.array([[1.], [999.], [2.]], dtype=np.float32)
    values = np.array([[3.], [4.], [5.]], dtype=np.float32)
    next_values = np.array([[4.], [999.], [0.]], dtype=np.float32)
    ended = np.array([[0.], [0.], [1.]], dtype=np.float32)
    zero = np.zeros_like(ended)
    advantages, _ = signed_gae(rewards, values, next_values, ended, zero,
                               np.ones_like(ended), 1., 1.,
                               valid=np.array([[True], [False], [True]]))
    assert advantages[:, 0].tolist() == [2., 0., -3.]


def _observation():
    from snooker_ai.features import BALL_DIM, CANDIDATE_DIM, GLOBAL_DIM, MAX_BALLS

    rng = np.random.default_rng(42)
    return {
        "balls": rng.normal(size=(MAX_BALLS, BALL_DIM)).astype(np.float32),
        "ball_mask": np.arange(MAX_BALLS) < 3,
        "global": np.zeros(GLOBAL_DIM, np.float32),
        "candidates": rng.normal(size=(2, CANDIDATE_DIM)).astype(np.float32),
        "candidate_mask": np.ones(2, bool),
        "successor_balls": rng.normal(size=(2, MAX_BALLS, BALL_DIM)).astype(np.float32),
        "successor_mask": np.broadcast_to(np.arange(MAX_BALLS) < 3, (2, MAX_BALLS)).copy(),
    }


@pytest.mark.parametrize("algorithm", ["ppo", "double_q"])
def test_training_worker_recovery_is_not_a_visit_frame_or_experience(
    algorithm, monkeypatch, tmp_path,
):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    if algorithm == "ppo":
        from snooker_ai import train as training
    else:
        from snooker_ai import train_q as training
    obs = _observation()
    class Pool:
        def __init__(self, *_args, **_kwargs):
            self.calls = 0
        def reset(self):
            return [copy.deepcopy(obs)]
        def step(self, _actions):
            self.calls += 1
            recovered = self.calls == 2
            terminal = self.calls == 3
            info = {
                "actual_action": 0, "turn_sign": 1, "points": 0 if recovered else self.calls,
                "foul_points": 0, "is_stroke": not recovered,
                "learning_action": not recovered, "worker_recovered": recovered,
                "break_points": None if recovered else (2 if terminal else 1),
            }
            return [(copy.deepcopy(obs), copy.deepcopy(obs), 0. if recovered else 1.,
                     terminal, recovered, info)]
        def close(self):
            pass
    monkeypatch.setattr(training, "ActorPool", Pool)
    argv = ["--device", "cpu", "--actors", "1", "--rollout-steps", "3",
            "--candidates", "2", "--search-iterations", "0", "--hidden", "16",
            "--layers", "1", "--updates", "1", "--checkpoint-every", "1",
            "--best-eval-every", "0", "--out", str(tmp_path)]
    argv += (["--epochs", "1", "--minibatch", "3"] if algorithm == "ppo" else
             ["--learning-starts", "99", "--batch-size", "2", "--n-step", "3"])
    training.run(training.parser().parse_args(argv))
    metrics = json.loads((tmp_path / "metrics.jsonl").read_text().splitlines()[0])
    assert metrics["worker_recoveries"] == 1
    assert metrics["completed_frames"] == 1 and metrics["time_limit_truncations"] == 0
    assert metrics["mean_break"] == 2 and metrics["breaks"] == 1
    assert metrics["aborted_breaks"] == 1
    if algorithm == "double_q":
        checkpoint = torch.load(tmp_path / "latest.pt", weights_only=True)
        # The pre-failure pending n-step path and synthetic reset are discarded.
        assert len(checkpoint["replay_state"]["items"]) == 1
        assert checkpoint["replay_state"]["items"][0]["reward"] == 1.


@pytest.mark.parametrize("stroke_limit", [1, 3])
def test_evaluation_counts_completed_visits_per_identity_and_preserves_best_break(
    monkeypatch, tmp_path, stroke_limit,
):
    from dataclasses import replace
    from snooker_ai import evaluate as evaluation
    from snooker_ai.model import Ball, Shot, State

    initial = State(balls=(Ball("cue", "white", .5, 1.), Ball("red1", "red", .5, 2.)))
    class Planner:
        def __init__(self, *_args):
            self.last_candidate_diagnostics = {}
        def policy_candidates(self, *_args, **_kwargs):
            return [SimpleNamespace(shot=Shot(90., .5, target_id="red1"), tactics={},
                                    transition=SimpleNamespace(points=1))]
    class Simulator:
        def __init__(self, *_args):
            pass
        def simulate(self, *_args, **_kwargs):
            return None
    def adjudicate(state, *_args, **_kwargs):
        points, cum, following = [(8, 8, 0), (0, 0, 1), (9, 9, 1)][state.stroke]
        scores = list(state.scores)
        scores[state.player] += points
        after = replace(state, scores=tuple(scores), player=following, break_points=cum,
                        stroke=state.stroke + 1, phase="finished" if state.stroke == 2 else "red")
        return SimpleNamespace(state=after, points=points, foul_points=0, reasons=[])
    monkeypatch.setattr(evaluation, "curriculum_state", lambda *_args: initial)
    monkeypatch.setattr(evaluation, "Planner", Planner)
    monkeypatch.setattr(evaluation, "PooltoolSimulator", Simulator)
    monkeypatch.setattr(evaluation, "adjudicate", adjudicate)
    monkeypatch.setattr(evaluation, "sample_execution_shot", lambda shot, *_args: (shot, {}))
    args = SimpleNamespace(frames=2, max_strokes=stroke_limit, candidates=2, search_iterations=0,
                           config=None, policy_a="heuristic", policy_b="random", device="cpu",
                           out=str(tmp_path), seed=1, stage="one_red", noise=False,
                           workers=1, register_rating=False)
    report = evaluation.run(args)
    assert report["break_metrics_available"]
    if stroke_limit == 3:
        assert report["a_b_break_counts"] == [2, 2]
        assert report["a_b_mean_breaks"] == [8.5, 8.5]
        assert report["a_b_best_breaks"] == [9, 9]
    else:
        assert report["a_b_break_counts"] == [0, 0]
        assert report["a_b_mean_breaks"] == [0., 0.]
        assert report["a_b_best_breaks"] == [8, 8]
        assert [r["truncated_breaks"] for r in report["a_b_break_metrics"]] == [1, 1]
