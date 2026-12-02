from dataclasses import replace

import numpy as np
import pytest

from snooker_ai.model import COLOURS, Ball, Outcome, PhysicsConfig, Shot, State, TableConfig
from snooker_ai.rules import adjudicate, respot
from snooker_ai.scenarios import example_states


@pytest.fixture
def state():
    return example_states()["attack"]


def outcome(state, potted=(), first=("red1",)):
    return Outcome(
        {b.id: (b.x, b.y) for b in state.balls if b.id not in potted},
        potted=tuple(potted),
        first_contacts=first,
    )


def shot(target="red1"):
    return Shot(0, 1, target_id=target)


def test_last_red_then_colour_then_clearance(state):
    red = adjudicate(state, shot(), outcome(state, ("red1",)))
    assert red.points == 1 and red.state.phase == "colour" and red.kept_turn
    colour = adjudicate(red.state, shot("black"), outcome(red.state, ("black",), ("black",)))
    assert colour.points == 7 and colour.state.phase == "clearance"
    assert colour.state.clearance_on == "yellow" and "black" in colour.state.by_id
    assert colour.state.scores == (8, 0)
    colour.state.validate()


def test_last_red_potted_with_foul_enters_clearance(state):
    tr = adjudicate(state, shot(), outcome(state, ("red1", "blue")))
    assert tr.points == 0 and tr.foul_points == 5
    assert tr.state.phase == "clearance" and not tr.state.reds
    assert "blue" in tr.state.by_id


def test_scratch_is_in_hand_and_switches_turn(state):
    tr = adjudicate(state, shot(), outcome(state, ("cue",)))
    assert tr.foul_points == 4 and tr.state.cue_in_hand and tr.state.player == 1
    assert TableConfig().in_d(tr.state.cue.xy)
    tr.state.validate()


def test_wrong_colour_contact_penalty(state):
    tr = adjudicate(state, shot(), outcome(state, first=("black",)))
    assert tr.foul_points == 7 and "wrong_first_contact" in tr.reasons


def test_nominated_black_no_contact_penalty(state):
    state = replace(state, phase="colour")
    tr = adjudicate(state, shot("black"), outcome(state, first=()))
    assert tr.foul_points == 7


def test_multiple_reds_are_scored_and_simultaneous_red_contact_legal(state):
    state = replace(state, balls=(*state.balls, Ball("red2", "red", 0.3, 2.5)))
    tr = adjudicate(state, shot(), outcome(state, ("red1", "red2"), ("red1", "red2")))
    assert tr.points == 2 and not tr.foul_points


def test_colour_nomination_enforced(state):
    state = replace(state, phase="colour")
    tr = adjudicate(state, shot("black"), outcome(state, ("pink",), ("pink",)))
    assert tr.foul_points == 7


def test_clearance_order_and_foul_respot(state):
    state = replace(
        state, balls=tuple(b for b in state.balls if b.colour != "red"), phase="clearance"
    )
    tr = adjudicate(state, shot("yellow"), outcome(state, ("yellow",), ("yellow",)))
    assert tr.state.clearance_on == "green" and "yellow" not in tr.state.by_id
    foul = adjudicate(tr.state, shot("green"), outcome(tr.state, ("green", "cue"), ("green",)))
    assert "green" in foul.state.by_id and foul.state.clearance_on == "green"


@pytest.mark.parametrize("foul", [False, True])
def test_final_black_first_score_or_foul_ends_frame(foul):
    balls = (Ball("cue", "white", 0.5, 1), Ball("black", "black", 0.889, 3.245))
    state = State(balls, phase="clearance", clearance_on="black", scores=(50, 49))
    tr = adjudicate(
        state, shot("black"), outcome(state, ("cue",) if foul else ("black",), ("black",))
    )
    assert tr.state.phase == "finished"


def test_tie_on_black_respot():
    balls = (Ball("cue", "white", 0.5, 1), Ball("black", "black", 0.889, 3.245))
    state = State(balls, phase="clearance", clearance_on="black", scores=(40, 47))
    tr = adjudicate(state, shot("black"), outcome(state, ("black",), ("black",)))
    assert tr.state.scores == (47, 47) and tr.state.phase == "respotted_black"
    assert tr.state.cue_in_hand
    assert tr.state.referee_required == "respotted_black_player_selection"
    replace(tr.state, referee_required=None).validate()


def test_occupied_colour_spot_uses_highest_free_spot():
    t, p = TableConfig(), PhysicsConfig()
    pink = Ball("pink", "pink", *t.spots["pink"])
    blocker = Ball("red1", "red", *t.spots["pink"])
    spotted = respot(pink, [blocker], t, p.radius)
    assert (spotted.x, spotted.y) == t.spots["black"]


def test_all_spots_occupied_respot_on_longitudinal_line():
    t, p = TableConfig(), PhysicsConfig()
    blockers = [Ball(f"r{i}", "red", *t.spots[c]) for i, c in enumerate(COLOURS)]
    b = respot(Ball("pink", "pink", 0, 0), blockers, t, p.radius)
    assert b.x == t.width / 2 and b.y > t.spots["pink"][1]
    assert all(np.linalg.norm(b.xy - r.xy) >= 2 * p.radius for r in blockers)


def test_unknown_outcome_ball_rejected(state):
    with pytest.raises(ValueError):
        adjudicate(state, shot(), outcome(state, ("nonexistent",)))
