from dataclasses import replace

import numpy as np
import pytest

from snooker_ai.model import COLOURS, Ball, Outcome, PhysicsConfig, Shot, State, TableConfig
from snooker_ai.referee import RefereeSession
from snooker_ai.rules import adjudicate, resolve_decision
from snooker_ai.strategy import remaining_points, score_context

T = TableConfig()
P = PhysicsConfig()


def full_state():
    return State(
        (
            Ball("cue", "white", 0.5, 1),
            Ball("red1", "red", 0.5, 2),
            *(Ball(c, c, *T.spots[c]) for c in COLOURS),
        )
    )


def play(state, target, potted=(), first=None, **facts):
    out = Outcome(
        {b.id: (b.x, b.y) for b in state.balls if b.id not in potted},
        potted=tuple(potted),
        first_contacts=(target,) if first is None else tuple(first),
        referee_facts=facts,
    )
    return adjudicate(state, Shot(0, 0.5, target_id=target), out, T, P)


def test_one_red_can_complete_35_without_claiming():
    s = full_state()
    for target in ("red1", "black", *COLOURS):
        assert s.phase != "finished"
        s = play(s, target, (target,)).state
    assert s.scores == (35, 0) and s.break_points == 35 and s.winner == 0


def test_147_final_black_is_not_skipped():
    s = replace(
        full_state(),
        balls=tuple(b for b in full_state().balls if b.colour in ("white", "pink", "black")),
        phase="clearance",
        clearance_on="pink",
        scores=(134, 0),
        break_points=134,
    )
    s = play(s, "pink", ("pink",)).state
    assert s.phase == "clearance" and s.break_points == 140
    s = play(s, "black", ("black",)).state
    assert s.phase == "finished" and s.break_points == 147


def test_claim_requires_leading_striker_on_final_black():
    s = State(
        (Ball("cue", "white", 0.5, 1), Ball("black", "black", *T.spots["black"])),
        phase="clearance",
        clearance_on="black",
        scores=(60, 50),
    )
    assert resolve_decision(s, "claim_frame").winner == 0
    with pytest.raises(ValueError):
        resolve_decision(replace(s, player=1), "claim_frame")


def test_free_ball_red_scores_one_and_respotted():
    s = replace(full_state(), free_ball=True)
    tr = play(s, "blue", ("blue",))
    assert tr.points == 1 and not tr.foul_points and "blue" in tr.state.by_id
    assert tr.state.phase == "colour" and not tr.state.free_ball


def test_free_ball_and_red_both_score():
    tr = play(
        replace(full_state(), free_ball=True), "blue", ("red1", "blue"), first=("blue", "red1")
    )
    assert tr.points == 2 and "blue" in tr.state.by_id and not tr.state.reds


def test_clearance_free_ball_does_not_skip_actual_ball_on():
    s = replace(
        full_state(),
        balls=tuple(b for b in full_state().balls if b.colour not in ("red", "yellow")),
        phase="clearance",
        clearance_on="green",
        free_ball=True,
    )
    tr = play(s, "blue", ("blue",))
    assert tr.points == 3 and tr.state.clearance_on == "green" and "blue" in tr.state.by_id
    tr = play(s, "blue", ("blue", "green"))
    assert tr.points == 3 and tr.state.clearance_on == "brown" and "green" not in tr.state.by_id


def test_nominated_free_ball_must_be_first_contact():
    tr = play(replace(full_state(), free_ball=True), "blue", first=("red1",))
    assert tr.foul_points == 4 and "wrong_first_contact" in tr.reasons


def test_requested_replay_retains_penalty_and_changes_striker():
    s = full_state()
    foul = play(s, "red1", first=())
    assert foul.state.player == 1 and "play_again" in foul.state.pending_choices
    replay = resolve_decision(foul.state, "play_again")
    assert replay.player == 0 and replay.scores == (0, 4) and not replay.free_ball


def test_miss_replacement_retains_awarded_penalty_and_original_positions():
    tr = play(full_state(), "red1", first=())
    assert tr.state.miss_called and "replace" in tr.state.pending_choices
    restored = resolve_decision(tr.state, "replace")
    assert restored.scores == (0, 4) and restored.player == 0 and restored.miss_count == 1
    assert restored.balls == full_state().balls


def test_three_clear_misses_require_warning_and_award_frame():
    s = full_state()
    for number in range(3):
        tr = play(s, "red1", first=())
        if number < 2:
            s = resolve_decision(tr.state, "replace")
    assert tr.state.phase == "finished" and tr.state.winner == 1
    assert tr.state.result_reason == "three_misses"


def test_no_automatic_miss_when_penalties_required():
    s = replace(full_state(), scores=(0, 80))
    tr = play(s, "red1", first=())
    assert tr.foul_points == 4 and not tr.state.miss_called
    assert "replace" not in tr.state.pending_choices


@pytest.mark.parametrize(
    "phase,red_count,expected",
    [("red", 1, 35), ("colour", 1, 42), ("colour", 0, 34), ("clearance", 0, 27)],
)
def test_remaining_points_is_phase_aware(phase, red_count, expected):
    s = full_state()
    if not red_count:
        s = replace(s, balls=tuple(b for b in s.balls if b.colour != "red"))
    assert remaining_points(replace(s, phase=phase)) == expected


def test_score_context_changes_for_identical_layout():
    s = full_state()
    assert score_context(replace(s, scores=(60, 0))).mode == "protect_lead"
    c = score_context(replace(s, scores=(0, 60)))
    assert c.mode == "chase_snookers" and c.penalty_to_tie == 25
    assert c.snookers_at_four == 7 and c.snookers_at_seven == 4


def test_external_movement_restores_without_penalty():
    ref = RefereeSession(full_state())
    ref.event("external_movement", restore_positions={"red1": [0.6, 2.1]})
    assert ref.state.scores == (0, 0) and ref.state.by_id["red1"].x == 0.6


def test_nonstriker_penalty_does_not_end_strikers_turn():
    ref = RefereeSession(full_state())
    ref.event("incident", actor=1, violation="equipment_contact", involved_balls=["black"])
    assert ref.state.scores == (7, 0) and ref.state.player == 0


def test_cleaning_and_marker_state_survive_serialization():
    ref = RefereeSession(full_state())
    ref.event("clean_start", ball_id="blue")
    ref = RefereeSession.from_dict(ref.to_dict())
    ref.event("clean_end", ball_id="blue")
    assert ref.state.referee_required is None and not ref.cleaning


def test_stalemate_rerack_resets_score_and_retains_opener():
    ref = RefereeSession(replace(full_state(), player=1, scores=(50, 40)))
    ref.event("stalemate_offer", both_accept=True)
    assert ref.state.scores == (0, 0) and ref.state.player == 1 and len(ref.state.reds) == 15


def test_discipline_warnings_then_frame_then_match():
    ref = RefereeSession(full_state())
    ref.event("warn_unsporting", actor=0)
    assert ref.state.phase != "finished"
    ref.event("warn_unsporting", actor=0)
    assert ref.state.winner == 1 and ref.state.result_reason == "unsporting_forfeit"
    ref.event("warn_unsporting", actor=0)
    assert ref.state.result_reason == "match_forfeit"


def test_score_training_covers_both_snooker_required_sides():
    from snooker_ai.scenarios import randomize_score

    rng = np.random.default_rng(13)
    modes = {score_context(randomize_score(full_state(), rng)).mode for _ in range(100)}
    assert {"protect_lead", "chase_snookers", "balanced"} <= modes
