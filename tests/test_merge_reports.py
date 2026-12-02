from snooker_ai.evaluate import merge_reports, paired_evidence
from snooker_ai.break_metrics import BreakMetrics


def _row(frame, seed, seat, outcome):
    return {
        "frame": frame, "paired_seed": seed, "a_seat": seat, "complete": True,
        "a_outcome": outcome, "scores": [50, 40], "initial_scores": [0, 0],
        "strokes": 40, "a_margin": 10, "max_stroke_limit": 300,
    }


def _report(results, frames, wins, losses, counters):
    return {
        "policy_identities": [{"id": "builtin:heuristic"}, {"id": "builtin:random"}],
        "rating_protocol": {"schema": 1, "unit": "frame", "stage": "full"},
        "frames": frames, "completed": frames,
        "incomplete_excluded_from_win_rate": 0,
        "a_wins": wins, "a_losses": losses, "a_draws": 0,
        "a_scored_win_rate_completed": (wins + 0.5 * 0) / frames,
        "a_win_rate_completed": wins / frames,
        "a_win_rate_wilson95": [0.0, 1.0],
        **paired_evidence(results, 1),
        "a_b_scoring_stroke_counts": [counters, counters],
        "a_b_physical_strokes": [frames * 2, frames * 2],
        "a_b_foul_counts": [1, 1],
        "a_b_best_breaks": [31, 29],
        "a_b_decision_seconds": [1.25, 2.5],
        "a_b_decision_counts": [frames, frames],
        "a_b_scoring_stroke_rates": [counters / (frames * 2)] * 2,
        "a_b_foul_rates": [0.01, 0.01],
        "selected_scoring_route_diagnostics": {"total_scoring_intent": counters},
        "config": {"seed": 7},
        "results": results,
    }


def test_merge_reports_sums_counters_and_pairs():
    first = [_row(0, 10, 0, "win"), _row(1, 10, 1, "win"),
             _row(2, 11, 0, "loss"), _row(3, 11, 1, "loss")]
    second = [_row(0, 20, 0, "win"), _row(1, 20, 1, "loss"),
              _row(2, 21, 0, "win"), _row(3, 21, 1, "win")]
    merged = merge_reports([
        _report(first, 4, 2, 2, 6),
        _report(second, 4, 3, 1, 4),
    ])
    assert merged["frames"] == 8
    assert merged["completed"] == 8
    assert merged["paired_completed_pairs"] == 4
    assert merged["a_wins"] == 5
    assert merged["a_losses"] == 3
    assert merged["paired_a_win_rate"] == 0.625
    assert merged["a_b_scoring_stroke_counts"] == [10, 10]
    assert merged["a_b_best_breaks"] == [31, 29]
    assert merged["a_b_decision_seconds"] == [2.5, 5.0]
    assert merged["selected_scoring_route_diagnostics"]["total_scoring_intent"] == 10
    assert [row["frame"] for row in merged["results"]] == list(range(8))


def test_merge_reports_preserves_weighted_visit_statistics():
    first = _report([_row(0, 10, 0, "win"), _row(1, 10, 1, "loss")], 2, 1, 1, 2)
    second = _report([_row(0, 20, 0, "win"), _row(1, 20, 1, "loss")], 2, 1, 1, 2)
    a, b, c = BreakMetrics(), BreakMetrics(), BreakMetrics()
    for value in (10, 0, 20, 0):
        a.observe(value)
    b.observe(60, terminal=True)
    c.observe(8, terminal=True)
    first["a_b_break_metrics"] = [a.report(), c.report()]
    second["a_b_break_metrics"] = [b.report(), c.report()]
    merged = merge_reports([first, second])
    assert merged["break_metrics_available"]
    assert merged["a_b_mean_breaks"] == [30., 8.]
    assert merged["a_b_break_counts"] == [3, 2]
    assert merged["a_b_fifty_plus"] == [1, 0]
