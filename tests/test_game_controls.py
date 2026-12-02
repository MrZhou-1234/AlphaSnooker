from concurrent.futures import Future
from dataclasses import asdict, replace

import numpy as np
import pytest

from snooker_ai.cueing import CueingError, assess_cueing
from snooker_ai.game_controls import aim_target, constrain_manual
from snooker_ai.game_jobs import preview_job
from snooker_ai.game_logic import GameSession
from snooker_ai.game_server import GameController
from snooker_ai.game_table_mesh import rail_deck
from snooker_ai.model import (
    Ball,
    Outcome,
    PhysicsConfig,
    Shot,
    State,
    TableConfig,
    UncertaintyConfig,
)
from snooker_ai.rules import adjudicate, resolve_decision
from snooker_ai.table_geometry import render_geometry

T, P = TableConfig(), PhysicsConfig()


def test_manual_preview_raises_cue_above_right_rail_and_reports_adjustment():
    state = State((Ball("cue", "white", 1.5, 1.4), Ball("red1", "red", 0.7, 1.4)))
    shot = Shot(180, 0.8, target_id="red1")
    assert not assess_cueing(state, shot, T, P).feasible
    plan = preview_job(
        state.to_dict(),
        asdict(T),
        asdict(P),
        asdict(UncertaintyConfig()),
        7,
        asdict(shot),
        auto_adjust=True,
    )
    fixed = Shot(**plan["shot"])
    assert fixed.phi_deg == shot.phi_deg and fixed.side == shot.side and fixed.top == shot.top
    assert fixed.elevation_deg > shot.elevation_deg
    assert assess_cueing(state, fixed, T, P).feasible
    assert plan["execution"]["manual_adjustment"]
    assert plan["nominal"]["trajectories"]["cue"]


def test_impossible_frozen_draw_still_blocks_instead_of_clipping_through_rail():
    state = State((Ball("cue", "white", P.radius + 0.003, 1.4), Ball("red1", "red", 0.7, 1.4)))
    with pytest.raises(CueingError, match="提高击打点"):
        constrain_manual(state, Shot(0, 0.6, top=-0.5, target_id="red1"), T, P)


def test_red_target_is_inferred_from_direction_without_number_selection():
    state = State(
        (Ball("cue", "white", 0.8, 1), Ball("red1", "red", 1, 2), Ball("red2", "red", 0.8, 1.7))
    )
    assert aim_target(state, Shot(90, 0.8, target_id="red1"), P) == "red2"
    assert aim_target(state, Shot(270, 0.8), P) in state.legal_ids
    nominated = replace(
        state, phase="colour", balls=state.balls + (Ball("black", "black", 0.7, 2),)
    )
    assert aim_target(nominated, Shot(90, 0.8, target_id="black"), P) == "black"


@pytest.mark.parametrize("mode", ["human_ai", "practice"])
def test_d_placement_can_lock_unlock_and_relock_until_stroke(mode):
    game = GameSession(mode, "breakoff")
    assert game.state.cue_in_hand and not game.placement_locked
    with pytest.raises(ValueError, match="D"):
        game.place_cue((T.width / 2, T.baulk_y + 0.02))
    xy = (T.width / 2 + 0.1, T.baulk_y - 0.12)
    game.place_cue(xy)
    assert game.placement_locked and game.state.cue_in_hand
    assert tuple(game.state.cue.xy) == xy
    game.place_cue(locked=False)
    assert not game.placement_locked and game.state.cue_in_hand
    game.place_cue((T.width / 2 - 0.1, T.baulk_y - 0.12))
    assert game.placement_locked


def test_scratch_returns_in_hand_and_human_may_reposition_after_referee_choice():
    game = GameSession("human_ai", "attack")
    state = game.state
    transition = adjudicate(
        state,
        Shot(0, 0.8, target_id="red1"),
        Outcome({b.id: (b.x, b.y) for b in state.balls}, potted=("cue",)),
        T,
        P,
    )
    assert transition.state.cue_in_hand
    incoming = (
        resolve_decision(transition.state, "accept", T, P)
        if transition.state.pending_choices
        else transition.state
    )
    game.state = replace(incoming, player=0)
    game.placement_locked = False
    game.place_cue((T.width / 2 + 0.1, T.baulk_y - 0.12))
    assert game.placement_locked and game.state.cue_in_hand


def test_expected_cue_errors_are_visible_without_remote_traceback_spam(capsys):
    game = GameController(layout="attack")
    try:
        failed = Future()
        failed.set_exception(CueingError("请调整击打点"))
        game.future, game.job_kind, game.job_revision = failed, "preview", game.session.revision
        status = game.status()
        assert status["error"] == "CueingError: 请调整击打点"
        assert status["preview"] is None and not status["busy"]
        assert not capsys.readouterr().err
    finally:
        game.close()


def test_wooden_rail_deck_has_no_triangles_covering_pocket_openings():
    geometry = render_geometry(T)
    triangles = np.asarray(rail_deck(T, geometry))
    assert len(triangles) > 100
    points = triangles.reshape(-1, 2)
    for pocket in geometry["pockets"]:
        assert (
            np.linalg.norm(points - np.asarray(pocket["center"]), axis=1).min()
            >= pocket["radius"] - 1e-7
        )
    assert not np.any(
        (points[:, 0] > 1e-7)
        & (points[:, 0] < T.width - 1e-7)
        & (points[:, 1] > 1e-7)
        & (points[:, 1] < T.length - 1e-7)
    )
