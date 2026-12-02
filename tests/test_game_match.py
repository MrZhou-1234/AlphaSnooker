from dataclasses import replace

import pytest

from snooker_ai.game_estimate import MatchStatistics, estimate_win
from snooker_ai.game_logic import GameSession
from snooker_ai.model import UncertaintyConfig
from snooker_ai.scenarios import fixed_curriculum_start


def end_frame(session, winner):
    session.state = replace(session.state, phase="finished", winner=winner,
                            result_reason="test_result", scores=(80, 40) if winner == 0 else (40, 80))
    session.settle_frame()


def estimate(session, *, best=0, snookered=False):
    return estimate_win(session.state, session.frame_statistics.report(),
                        dict(best_direct_prior=best, snookered=snookered, unresolved=False))


@pytest.mark.parametrize("count", [0, 2, 4, 36, 1.0, True, "3"])
def test_invalid_match_length_is_rejected(count):
    with pytest.raises(ValueError):
        GameSession(best_of=count)


@pytest.mark.parametrize("breaker", [-1, 2, False, "1"])
def test_invalid_breaker_is_rejected(breaker):
    with pytest.raises(ValueError):
        GameSession(first_breaker=breaker)


def test_best_of_match_counts_once_alternates_break_and_finishes_early():
    session = GameSession(best_of=5, first_breaker=1)
    assert session.state.player == 1 and session.state.cue_in_hand
    for frame in range(1, 4):
        end_frame(session, 0)
        session.settle_frame()
        assert session.frame_scores == [frame, 0]
        assert session.state.match_frames == (frame, 0)
        if frame < 3:
            assert session.match_status()["next_frame_available"]
            session.next_frame()
            assert session.state.player == (1+frame) % 2
            assert session.state.scores == (0, 0) and session.state.break_points == 0
            assert len(session.state.reds) == 15
            assert session.state.match_best_of == 5
    assert session.match_winner == 0 and len(session.frame_results) == 3
    with pytest.raises(ValueError):
        session.next_frame()


def test_cannot_skip_unfinished_frame():
    with pytest.raises(ValueError):
        GameSession(best_of=3).next_frame()


def test_fixed_match_layout_matches_training_on_first_and_next_frame():
    session = GameSession(best_of=3, fixed_match_layout=True)
    opening = fixed_curriculum_start("full", session.table, session.physics)
    assert session.state.balls == opening.balls
    end_frame(session, 0)
    session.next_frame()
    assert session.state.balls == opening.balls
    assert session.state.player == 1


def test_empty_statistics_and_opening_are_neutral():
    session = GameSession(best_of=5)
    result = session.win_estimate(UncertaintyConfig())
    assert result["frame_probabilities"] == [.5, .5]
    assert result["scope"] == "frame"
    assert result["remaining_points"] == 147
    assert result["calibrated"] is False
    assert all(r["pot_success_rate"] is None for r in result["statistics"])
    assert result is session.win_estimate(UncertaintyConfig())


def test_incomplete_legacy_record_does_not_invent_statistics():
    session = GameSession()
    session.statistics.observe(session.state, {}, {"next_state": session.state.to_dict()})
    report = session.statistics.report()[0]
    assert report["unassessed_records"] == 1
    assert report["physical_strokes"] == 0 and report["pot_success_rate"] is None


def test_current_frame_reports_actual_concession_for_the_defender():
    session = GameSession()
    before = session.state
    reply = replace(before, player=1)
    base = {"foul_points": 0, "foul_reasons": [], "outcome": {}, "executed_shot": {}}
    stats = session.frame_statistics
    stats.observe(before, {}, {**base, "next_state": reply.to_dict(), "points": 0},
                  detail={"counts": {"defensive_strokes": 1}, "reply_assessment": "actual_final_positions"})
    stats.observe(reply, {}, {**base, "next_state": reply.to_dict(), "points": 1},
                  detail={"counts": {"attack_strokes": 1, "attack_pots": 1}})
    first, second = stats.report()
    assert first["safety_reply_concession_rate"] == 1
    assert first["defensive_replies_scored"] == 1
    assert second["safety_reply_concession_rate"] is None


def test_game_export_and_replay_keep_the_same_stroke_labels():
    import importlib.util
    from dataclasses import asdict
    from pathlib import Path

    from snooker_ai.model import Ball, Outcome, Shot, State

    session = GameSession()
    before = State((Ball("cue", "white", .4, .4), Ball("red1", "red", .4, 2.4)))
    after = replace(before, player=1)
    shot = asdict(Shot(90, 1, target_id="red1", intent="attack"))
    session.state = before
    outcome = asdict(Outcome({}, trajectories={"cue": [[0, .4, .4], [.2, .4, .5]]}))
    session.preview = {"shot": shot, "nominal": outcome}
    row = session.finish_stroke({"next_state": after.to_dict(), "points": 0, "foul_points": 0,
                                "foul_reasons": [], "executed_shot": shot, "outcome": outcome})
    expected = [{"kind": "attack", "success": False}, {"kind": "long pot", "success": False}]
    assert row["actual"]["shot_metrics"]["labels"] == expected

    project = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("snooker_replay_test", project / "tools/replay_server.py")
    replay_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(replay_module)
    replay = replay_module.Replay(session.to_dict(), project)
    try:
        frame = replay.frame
        assert replay_module.reconstruct(frame, 0)["shot_metrics"]["labels"] == expected
        frame["strokes"][0]["shot_metrics"] = None
        del frame["strokes"][0]["actual"]["shot_metrics"]
        assert replay_module.reconstruct(frame, 0)["shot_metrics"]["labels"] == expected
    finally:
        replay.executor.shutdown()


def test_score_shape_and_performance_change_estimate_with_correct_sign():
    session = GameSession()
    neutral = estimate(session)["frame_probabilities"][0]
    session.state = replace(session.state, scores=(20, 0))
    lead = estimate(session)["frame_probabilities"][0]
    assert lead > neutral
    opportunity = estimate(session, best=.9)["frame_probabilities"][0]
    assert opportunity > lead
    assert estimate(session, snookered=True)["frame_probabilities"][0] < lead
    session.state = replace(session.state, player=1)
    assert estimate(session, best=.9)["frame_probabilities"][0] < lead
    session.frame_statistics.metrics[0].counts.update(attack_strokes=40, attack_pots=35)
    session.frame_statistics.strokes[0] = 40
    assert estimate(session)["frame_probabilities"][0] > lead


def test_complement_and_no_false_certainty_before_frame_end():
    session = GameSession()
    session.state = replace(session.state, scores=(100, 0))
    result = estimate(session)
    assert 0 < result["frame_probabilities"][1] < .5
    assert sum(result["frame_probabilities"]) == pytest.approx(1)
    end_frame(session, 0)
    assert estimate(session)["frame_probabilities"] == [1, 0]


def test_remaining_points_changes_weight_of_lead():
    session = GameSession()
    session.state = replace(session.state, scores=(20, 0))
    full = estimate(session)["frame_probabilities"][0]
    session.state = replace(session.state, phase="clearance", clearance_on="pink",
                            balls=tuple(b for b in session.state.balls if b.colour in ("white", "pink", "black")))
    assert estimate(session)["frame_probabilities"][0] > full


def test_frame_forecast_ignores_completed_frames_and_previous_statistics():
    session = GameSession(best_of=3)
    session.statistics.strokes[0] = session.frame_statistics.strokes[0] = 40
    session.statistics.fouls[0] = session.frame_statistics.fouls[0] = 10
    end_frame(session, 0)
    assert estimate(session)["frame_probabilities"] == [1, 0]
    session.next_frame()
    assert session.match_status()["frame_scores"] == [1, 0]
    assert session.statistics.strokes[0] == 40
    assert estimate(session)["frame_probabilities"] == [.5, .5]
    end_frame(session, 1)
    assert estimate(session)["frame_probabilities"] == [0, 1]


def test_mirrored_score_player_and_statistics_complement():
    session = GameSession()
    session.state = replace(session.state, scores=(12, 5))
    a = estimate(session, best=.8)["frame_probabilities"][0]
    session.state = replace(session.state, scores=(5, 12), player=1)
    b = estimate(session, best=.8)["frame_probabilities"][0]
    assert a+b == pytest.approx(1)


def test_finished_frame_and_entire_match_exported():
    session = GameSession(best_of=3)
    end_frame(session, 1)
    exported = session.to_dict()
    assert exported["match"]["frame_scores"] == [0, 1]
    assert exported["match"]["next_frame_available"]
    assert len(exported["match_statistics"]) == 2


def test_statistics_replay_bundled_evaluation_frame():
    import json
    from pathlib import Path

    from snooker_ai.model import State

    path = Path(__file__).resolve().parents[1] / "tools" / "frame_0002.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    stats = MatchStatistics()
    for stroke in record["strokes"]:
        actual = {
            "next_state": stroke["state_after"],
            "points": stroke["points"],
            "foul_points": stroke["foul_points"],
            "foul_reasons": stroke["foul_reasons"],
            "executed_shot": stroke["shot"],
            "outcome": {},
        }
        stats.observe(
            State.from_dict(stroke["state_before"]),
            stroke["nominal"],
            actual,
            detail=stroke["shot_metrics"],
        )
    a, b = stats.report()
    for actual, recorded in zip((a, b), record["game_metrics"]["players"], strict=True):
        assert actual["physical_strokes"] == recorded["strokes"]
        assert actual["max_break"] == recorded["single_break_max"]
        assert actual["attack_pots"] == recorded["pots"]
        assert actual["scoring_points"] == recorded["total_points"]
    assert (a["defensive_reply_count"], a["defensive_replies_scored"]) == (2, 2)
    assert (b["defensive_reply_count"], b["defensive_replies_scored"]) == (2, 1)
    assert a["mean_completed_visit"] == pytest.approx(38)
    assert b["mean_completed_visit"] == pytest.approx(8.5)


def test_controller_next_frame_retains_model_seats_and_clears_replay(monkeypatch):
    from snooker_ai.game_server import GameController
    game = GameController()
    try:
        # Avoid preloading fake models; no inference should be required to start a frame.
        preloads = []
        monkeypatch.setattr(game.planner_worker, "preload_model", lambda path, device: preloads.append(path))
        game.ai_checkpoints = ["model_a.pt", "model_b.pt"]
        game.ai_model_infos = [{"sha256": "a"}, {"sha256": "b"}]
        status = game.command("new", dict(mode="ai_ai", best_of=3, first_breaker=1))
        assert status["state"]["player"] == 1
        end_frame(game.session, 0)
        status = game.command("next_frame", {})
        assert status["state"]["player"] == 0
        assert status["match"]["frame_scores"] == [1, 0]
        assert status["record"] is None
        assert game.ai_checkpoints == ["model_a.pt", "model_b.pt"]
        assert preloads == ["model_b.pt", "model_a.pt"]
    finally:
        game.close()
