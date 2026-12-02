from dataclasses import asdict

import numpy as np
import pytest

from snooker_ai.game_jobs import execute_job, preview_job
from snooker_ai.game_logic import GameSession, trajectory_position
from snooker_ai.model import PhysicsConfig, Shot, TableConfig, UncertaintyConfig


@pytest.mark.parametrize(
    "mode, human0, human1",
    [("ai_ai", False, False), ("human_ai", True, False), ("practice", True, True)],
)
def test_three_modes_turn_ownership(mode, human0, human1):
    from dataclasses import replace

    session = GameSession(mode, "attack")
    assert session.human_turn == human0
    session.state = replace(session.state, player=1)
    assert session.human_turn == human1


def test_preview_gate_and_stale_result():
    session = GameSession("practice", "attack")
    with pytest.raises(ValueError, match="先规划"):
        session.action_to_execute()
    revision = session.revision
    session.invalidate()
    assert not session.accept_preview(revision, {})


def test_practice_reposition_and_legal_in_hand_gate():
    session = GameSession("practice", "attack")
    session.move_ball("cue", (0.4, 0.5))
    assert session.state.cue.x == 0.4 and session.preview is None
    match = GameSession("human_ai", "breakoff")
    with pytest.raises(ValueError):
        match.move_ball("cue", (0.4, 2))
    with pytest.raises(ValueError):
        match.move_ball("black", (0.4, 2))


@pytest.mark.integration
def test_ideal_then_actual_saved_separately_for_every_stroke():
    session = GameSession("practice", "attack")
    table, physics, noise = (
        asdict(TableConfig()),
        asdict(PhysicsConfig()),
        asdict(UncertaintyConfig()),
    )
    shot = Shot(0, 0.8, top=-0.2, target_id="red1")
    from snooker_ai.cueing import make_executable

    shot = make_executable(session.state, shot, TableConfig(), PhysicsConfig())
    plan = preview_job(session.state.to_dict(), table, physics, noise, 42, asdict(shot))
    assert session.accept_preview(session.revision, plan)
    a = session.action_to_execute()
    actual = execute_job(session.state.to_dict(), asdict(a), table, physics, noise, 77, noise=True)
    record = session.finish_stroke(actual)
    assert len(session.history) == 1 and session.preview is None
    assert record["ideal"]["nominal"]["trajectories"]["cue"]
    assert record["actual"]["outcome"]["trajectories"]["cue"]
    planned = record["ideal"]["nominal"]["cue_destination_m"]
    observed = record["actual"]["outcome"]["final_positions"]["cue"]
    assert np.linalg.norm(np.asarray(planned) - observed) > 1e-5
    with pytest.raises(ValueError):
        session.action_to_execute()


@pytest.mark.integration
def test_noise_off_is_exact_control_case():
    session = GameSession("human_ai", "attack")
    table, physics, noise = (
        asdict(TableConfig()),
        asdict(PhysicsConfig()),
        asdict(UncertaintyConfig()),
    )
    from snooker_ai.cueing import make_executable

    shot = asdict(
        make_executable(
            session.state, Shot(0, 0.8, target_id="red1"), TableConfig(), PhysicsConfig()
        )
    )
    ideal = preview_job(session.state.to_dict(), table, physics, noise, 42, shot)
    actual = execute_job(session.state.to_dict(), shot, table, physics, noise, 42, noise=False)
    assert ideal["nominal"]["trajectories"] == actual["outcome"]["trajectories"]


def test_animation_uses_physical_timestamps():
    path = [[0, 0, 0], [2, 1, 2]]
    assert trajectory_position(path, 1) == (0.5, 1)
