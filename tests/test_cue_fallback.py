from snooker_ai.environment import SelfPlayEnv
from snooker_ai.model import Ball, PhysicsConfig, State, TableConfig


def make_env(x, y):
    env = SelfPlayEnv.__new__(SelfPlayEnv)
    env.observed_table = TableConfig()
    env.physics = PhysicsConfig()
    env.state = State(balls=(Ball("cue", "white", x, y), Ball("red1", "red", 0.8, 2.0)))
    return env


def test_legal_frozen_cue_is_not_moved_away_from_any_cushion():
    table = TableConfig()
    radius = PhysicsConfig().radius
    for x, y in (
        (0.0264, 2.0),
        (table.width - 0.0264, 2.0),
        (0.8, 0.0264),
        (0.8, table.length - 0.0264),
    ):
        env = make_env(x, y)
        original = env.state
        assert not env._clamp_cue_from_cushion()
        cue = env.state.cue
        clearance = min(cue.x, table.width - cue.x, cue.y, table.length - cue.y)
        assert env.state == original
        assert radius <= clearance < radius + .0005
        env.state.validate(env.observed_table, env.physics)


def test_normal_position_is_not_changed():
    env = make_env(0.3, 1.5)
    before = env.state.cue
    assert not env._clamp_cue_from_cushion()
    assert env.state.cue == before
