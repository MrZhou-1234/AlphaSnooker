import json
from dataclasses import asdict, replace

import numpy as np
import pytest

from snooker_ai.model import (
    Ball,
    BallVariation,
    Outcome,
    PhysicsConfig,
    Shot,
    State,
    SurfaceConfig,
    TableConfig,
)
from snooker_ai.rules import adjudicate, resolve_decision
from snooker_ai.scenarios import example_states

TABLE = TableConfig()
PHYSICS = PhysicsConfig()


def simple():
    return State((Ball("cue", "white", 0.8, 1.6), Ball("red1", "red", 0.8, 2.3)))


def test_colour_replay_keeps_colour_ball_on():
    before = replace(example_states()["attack"], phase="colour")
    outcome = Outcome({b.id: (b.x, b.y) for b in before.balls}, first_contacts=("red1",))
    tr = adjudicate(before, Shot(0, 0.5, target_id="blue"), outcome)
    after = resolve_decision(tr.state, "play_again")
    assert after.player == before.player and after.phase == "colour" and after.scores[1] == 5


def test_shootout_enforces_cushion_and_whole_table_hand():
    before = replace(simple(), ruleset="shootout")
    out = Outcome({b.id: (b.x, b.y) for b in before.balls}, first_contacts=("red1",))
    tr = adjudicate(before, Shot(90, 0.5, target_id="red1"), out)
    assert tr.foul_points == 5 and tr.state.hand_area == "table" and tr.state.cue_in_hand
    assert not tr.state.pending_choices
    clean = adjudicate(
        before,
        Shot(90, 0.5, target_id="red1"),
        replace(out, events=[{"type": "ball_linear_cushion", "ids": ["red1", "3"], "time": 1}]),
    )
    assert clean.foul_points == 0


def test_shootout_clock_and_blue_pairs():
    from snooker_ai.shootout import BlueShootout, ShootoutClock

    clock = ShootoutClock()
    clock.advance(14)
    assert clock.strike()
    clock.advance(301)
    clock.complete()
    assert clock.shot_limit == 10
    clock.advance(11)
    assert not clock.strike()
    blue = BlueShootout(TABLE, 0)
    assert blue.attempt(Outcome({}, potted=("blue",))) is None
    assert blue.attempt(Outcome({})) == 0


def test_match_finish_idempotent_and_round_trip():
    from snooker_ai.match import MatchConfig, MatchSession

    m = MatchSession(MatchConfig(best_of=3))
    m.choose_opening(m.draw_winner, 0)
    m.referee.state = replace(m.referee.state, phase="finished", winner=0, scores=(50, 20))
    m.finish_frame()
    m.finish_frame()
    assert m.frame_wins == [1, 0] and len(m.frames) == 1
    clone = MatchSession.from_dict(json.loads(json.dumps(m.to_dict())))
    next_state = clone.start_frame()
    assert next_state.player == 1


def test_four_handed_replay_preserves_next_partner():
    from snooker_ai.match import MatchConfig, MatchSession

    m = MatchSession(MatchConfig(teams=(("a", "b"), ("c", "d"))))
    m.choose_opening(m.draw_winner, 0)
    m.referee.state = simple()
    out = Outcome({b.id: (b.x, b.y) for b in simple().balls}, referee_facts={"miss": True})
    m.stroke("a", Shot(90, 0.5, target_id="red1"), out)
    assert m.active_player == "c" and m.team_next[1] == 0
    m.decision("replace")
    assert m.active_player == "a"
    clean = replace(out, first_contacts=("red1",), referee_facts={})
    m.stroke("a", Shot(90, 0.5, target_id="red1"), clean)
    assert m.active_player == "c" and m.team_next[1] == 1


def test_homography_metric_covariance_and_degeneracy():
    from snooker_ai.vision import CameraCalibration, homography

    pixels = np.array([[0, 0], [100, 0], [100, 200], [0, 200]], float)
    h = homography(pixels, pixels * 0.01)
    cal = CameraCalibration(h.tolist())
    assert np.allclose(cal.metric_point((50, 60)), (0.5, 0.6))
    assert np.all(np.linalg.eigvalsh(cal.covariance((50, 60))) > 0)
    with pytest.raises(ValueError):
        homography(np.zeros((4, 2)), np.zeros((4, 2)))


def test_video_identity_and_missing_review():
    from snooker_ai.vision import BallTracker, Detection, observed_state

    tracker = BallTracker()
    first = tracker.update(
        [Detection("white", 0.8, 1.6, 0.99, (0, 0)), Detection("red", 0.8, 2.3, 0.99, (0, 0))], 0
    )
    assert not first["needs_review"]
    assert len(observed_state(first, {}).balls) == 2
    second = tracker.update([Detection("white", 0.81, 1.6, 0.99, (0, 0))], 0.1)
    assert second["missing_ids"] == ["red1"] and second["needs_review"]
    with pytest.raises(ValueError):
        observed_state(second, {})


def test_actuator_preparation_and_acknowledgement():
    from snooker_ai.actuator import execute, prepare

    command = prepare(simple(), Shot(90, 0.7, elevation_deg=3, target_id="red1"), TABLE, PHYSICS)
    assert command["units"]["position"] == "m" and len(command["command_id"]) == 64

    class Mock:
        def request(self, c):
            return {"command_id": c["command_id"], "status": "accepted"}

    assert execute(command, Mock())["status"] == "accepted"


def test_pooltool_rejects_unequal_mass_assumption():
    with pytest.raises(ValueError, match="Unequal"):
        PhysicsConfig(per_ball=(BallVariation("cue", mass_scale=1.05),))
    assert (
        PhysicsConfig(backend="mujoco", per_ball=(BallVariation("cue", mass_scale=1.05),))
        .variation("cue")
        .mass_scale
        == 1.05
    )


@pytest.mark.integration
def test_cloth_field_changes_stop_and_converges():
    from snooker_ai.physics import PooltoolSimulator

    shot = Shot(90, 0.35, elevation_deg=3, target_id="red1")
    state = replace(simple(), balls=(simple().cue, Ball("red1", "red", 1.3, 2.3)))
    base = PooltoolSimulator().simulate(state, shot)
    ends = []
    for dt in (0.004, 0.002):
        p = replace(PHYSICS, surface=SurfaceConfig(nap_strength=0.15, integration_dt=dt))
        ends.append(PooltoolSimulator(physics=p).simulate(state, shot).final_positions["cue"])
    assert abs(ends[1][1] - base.final_positions["cue"][1]) > 0.005
    assert np.linalg.norm(np.array(ends[0]) - ends[1]) < 0.003


@pytest.mark.integration
def test_optional_3d_backend_stops_and_has_xyz():
    pytest.importorskip("mujoco")
    from snooker_ai.physics import PooltoolSimulator

    p = replace(PHYSICS, backend="mujoco", max_shot_seconds=20)
    out = PooltoolSimulator(physics=p).simulate(
        simple(), Shot(90, 0.7, elevation_deg=3, target_id="red1"), True
    )
    assert out.first_contacts == ("red1",) and 0 < out.duration < 20
    assert len(out.trajectories_3d["cue"][0]) == 4
    State(
        tuple(
            Ball(i, "white" if i == "cue" else "red", *xy) for i, xy in out.final_positions.items()
        )
    ).validate(TABLE, p)


def test_v2_checkpoint_expands_without_discarding_weights():
    torch = pytest.importorskip("torch")
    from snooker_ai.network import CandidateActorCritic, load_compatible_weights

    old = CandidateActorCritic(32, 1)
    weights = {
        k: v.clone()
        for k, v in old.state_dict().items()
        if not k.startswith("successor_projection")
    }
    weights["context.0.weight"] = weights["context.0.weight"][:, :44]
    weights["candidate.0.weight"] = weights["candidate.0.weight"][:, :38]
    new = CandidateActorCritic(32, 1)
    report = load_compatible_weights(new, {"model": weights, "feature_version": 2})
    assert report["optimizer_reset_required"]
    assert torch.equal(new.actor[0].weight, old.actor[0].weight)
    assert torch.count_nonzero(new.context[0].weight[:, 44:]) == 0
    assert torch.count_nonzero(new.successor_projection.weight) == 0


def test_controller_referee_workflow_without_running_physics():
    from snooker_ai.game_server import GameController

    game = GameController(layout="attack")
    try:
        state = game.session.state
        tr = adjudicate(
            state,
            Shot(0, 0.5, target_id="red1"),
            Outcome(
                {b.id: (b.x, b.y) for b in state.balls},
                referee_facts={"miss": True, "free_ball": True},
            ),
        )
        game.session.state = tr.state
        assert set(game.status()["state"]["pending_choices"]) == {"accept", "play_again", "replace"}
        with pytest.raises(ValueError, match="裁判"):
            game.command("preview", {"shot": asdict(Shot(0, 0.5, target_id="red1"))})
        game.command("decision", {"decision": "accept"})
        assert game.status()["state"]["free_ball"] and "black" in game.status()["targets"]
    finally:
        game.close()


def test_execution_distribution_fit_and_multiview_fusion():
    from snooker_ai.adaptation import fit_execution_errors, fuse_views
    from snooker_ai.model import UncertaintyConfig

    samples = []
    for i in range(12):
        intended = Shot(359, 0.8, side=0.1, elevation_deg=3, target_id="red1")
        executed = replace(
            intended,
            phi_deg=(359 + 0.5 + i * 0.01) % 360,
            cue_speed_mps=0.8 * (1 + i * 0.001),
            side=0.1 + i * 0.0001,
        )
        samples.append({"intended": asdict(intended), "executed": asdict(executed)})
    fit = fit_execution_errors(samples)
    assert 0.5 < fit.execution_bias[0] < 0.7
    assert np.linalg.eigvalsh(fit.execution_covariance).min() > 0
    assert UncertaintyConfig(**json.loads(json.dumps(asdict(fit)))) == fit
    a = {"id": "cue", "colour": "white", "x": 0.8, "y": 1.6, "covariance": [[1e-6, 0], [0, 1e-6]]}
    fused = fuse_views([{"balls": [a]}, {"balls": [dict(a, x=0.801)]}])
    assert not fused["needs_review"] and fused["balls"][0]["x"] == pytest.approx(0.8005)
    assert fuse_views([{"balls": [a]}, {"balls": [dict(a, x=1.2)]}])["needs_review"]


def test_online_physics_update_uses_observed_stop():
    from snooker_ai.adaptation import OnlinePhysicsEstimator
    from snooker_ai.physics import PooltoolSimulator

    state = replace(simple(), balls=(simple().cue, Ball("red1", "red", 1.3, 2.3)))
    shot = Shot(90, 0.35, elevation_deg=3, target_id="red1")
    truth = PooltoolSimulator(physics=replace(PHYSICS, rolling_friction=0.013)).simulate(
        state, shot
    )
    estimator = OnlinePhysicsEstimator(TABLE, PHYSICS, parameters=("rolling_friction",))
    report = estimator.update(
        {
            "state": state.to_dict(),
            "shot": asdict(shot),
            "observed_final_positions": {"cue": truth.final_positions["cue"]},
        }
    )
    assert report["accepted"] and report["after_rmse_m"] < report["before_rmse_m"]
    assert abs(estimator.physics.rolling_friction - 0.013) < abs(PHYSICS.rolling_friction - 0.013)


def test_score_benchmark_pairs_have_identical_balls():
    from snooker_ai.benchmark import cases

    rows = list(cases(TABLE, PHYSICS))
    assert len(rows) == 12
    for index in range(0, len(rows), 4):
        assert len({tuple(s.balls) for _, s in rows[index : index + 4]}) == 1
        assert len({s.scores for _, s in rows[index : index + 4]}) == 4


def test_win_probability_calibration_is_frame_grouped():
    from snooker_ai.win_probability import fit

    rows = [
        {"frame_id": str(i), "value": (-0.7 if i % 2 else 0.7), "won": int(i % 2 == 0)}
        for i in range(30)
    ]
    calibration, report = fit(rows)
    assert calibration.probability(0.7) > 0.5 > calibration.probability(-0.7)
    assert report["train_frames"] + report["holdout_frames"] == 30 and report["brier_score"] < 0.05


def test_six_red_snookered_fifth_miss_and_warning():
    state = example_states()["attack"]
    state = replace(
        state,
        ruleset="six_red",
        balls=tuple(
            replace(b, x=1.19, y=TABLE.length / 2) if b.id == "blue" else b for b in state.balls
        ),
    )
    for count in range(1, 6):
        out = Outcome({b.id: (b.x, b.y) for b in state.balls}, referee_facts={"miss": True})
        tr = adjudicate(state, Shot(0, 0.5, target_id="red1"), out)
        assert tr.state.miss_count == count
        if count == 4:
            assert tr.state.miss_warned
        if count < 5:
            state = resolve_decision(tr.state, "replace")
    assert set(tr.state.pending_choices) == {"accept", "play_again", "ball_in_hand"}


def test_jump_exceptions_depend_on_hit_timing_and_landing_side():
    from snooker_ai.jump_rules import illegal_crossings

    state = replace(simple(), balls=(*simple().balls, Ball("blue", "blue", 1.3, 2.3)))
    shot = Shot(90, 0.5, target_id="red1")
    hit = {"type": "ball_ball", "ids": ["cue", "red1"], "time": 1.0}
    crossing = {
        "ball_id": "blue",
        "time": 2.0,
        "entry_xy": [0.8, 1.6],
        "landing_xy": [1.3, 2.7],
        "landing_time": 3.0,
        "object_landing_xy": [1.3, 2.3],
    }
    assert not illegal_crossings(state, shot, [crossing], [hit], PHYSICS.radius)
    crossing.update(ball_id="red1", time=0.5, object_landing_xy=[0.8, 2.3], landing_xy=[0.8, 1.9])
    assert not illegal_crossings(state, shot, [crossing], [hit], PHYSICS.radius)
    crossing["landing_xy"] = [0.8, 2.7]
    assert illegal_crossings(state, shot, [crossing], [hit], PHYSICS.radius) == ("red1",)
    crossing["time"] = 2.0
    bounce = {"type": "ball_linear_cushion", "ids": ["cue", "3"], "time": 1.5}
    assert not illegal_crossings(state, shot, [crossing], [hit, bounce], PHYSICS.radius)


def test_opening_correction_and_shootout_miss_reset():
    from snooker_ai.match import MatchConfig, MatchSession

    m = MatchSession(MatchConfig(best_of=3))
    m.choose_opening(m.draw_winner, 0)
    m.referee.state = replace(m.referee.state, stroke=1, player=1)
    assert m.correct_opening(1).player == 0 and m.referee.state.stroke == 0
    state = replace(simple(), ruleset="shootout", miss_count=2, miss_warned=True, miss_key="old")
    tr = adjudicate(
        state,
        Shot(90, 0.5, target_id="red1"),
        Outcome({b.id: (b.x, b.y) for b in state.balls}, referee_facts={"time_foul": True}),
    )
    assert not tr.state.miss_count and not tr.state.miss_key
