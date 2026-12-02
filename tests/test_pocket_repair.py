import json
import warnings
from pathlib import Path

import numpy as np
import pytest

from snooker_ai.environment import SelfPlayEnv
from snooker_ai.model import PhysicsConfig, Shot, State, TableConfig
from snooker_ai.physics import PooltoolSimulator, import_pooltool
from snooker_ai.rules import adjudicate
from snooker_ai.table_geometry import ball_position_allowed

FIXTURE = Path(__file__).parent / "fixtures/pink_middle_pocket_444.json"


@pytest.mark.integration
def test_exact_update_444_stroke_preserves_coordinates_and_prepares_next_decision():
    data = json.loads(FIXTURE.read_text())
    table, physics = TableConfig(**data["table"]), PhysicsConfig(**data["actual_physics"])
    before, shot = State.from_dict(data["before"]), Shot(**data["executed_shot"])
    result = PooltoolSimulator(table, physics).simulate(
        before, shot, execution=True, trajectories=True
    )
    assert result.final_positions["pink"] == pytest.approx(data["expected_pink"], abs=1e-9)
    assert result.final_positions["pink"][0] > table.width
    assert "pink" not in result.potted
    after = adjudicate(before, shot, result, table, physics).state
    after.validate(table, physics)
    env = SelfPlayEnv(
        seed=1039,
        table=table,
        physics=physics,
        max_candidates=8,
        search_iterations=0,
        domain_randomization=False,
    )
    env.state = after
    obs = env.prepare()
    assert obs["candidate_mask"].any()
    assert env.state.by_id["pink"].x == result.final_positions["pink"][0]


@pytest.mark.parametrize("side", [-1, 1])
def test_supported_middle_mouth_outside_nominal_rectangle(side):
    table, radius = TableConfig(), PhysicsConfig().radius
    x = -0.00007456262 if side == -1 else table.width + 0.00007456262
    assert ball_position_allowed((x, 1.74758523314), table, radius)
    assert not ball_position_allowed((x, 1.0), table, radius)  # Solid rail.
    assert not ball_position_allowed((x, table.length / 2), table, radius)  # Captured.
    assert not ball_position_allowed(
        (-0.2 if side == -1 else table.width + 0.2, table.length / 2), table, radius
    )


@pytest.mark.parametrize("velocity", [0.0, 0.1])
def test_zero_or_degenerate_contact_root_is_finite_without_runtime_warning(velocity):
    pt = import_pooltool()
    from snooker_ai.collision_compat import StableFrictionalInelastic

    r = PhysicsConfig().radius
    a = pt.Ball.create("a", xy=(0.5, 0.5), R=r)
    b = pt.Ball.create("b", xy=(0.5 + 2 * r + pt.constants.MIN_DIST, 0.5), R=r)
    a.state.s = b.state.s = pt.constants.rolling
    a.state.rvw[1, 0] = 0.1
    b.state.rvw[1, 0] = velocity
    initial_mid = (a.xyz + b.xyz) / 2
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        StableFrictionalInelastic().make_kiss(a, b)
    assert np.isfinite(a.state.rvw).all() and np.isfinite(b.state.rvw).all()
    assert np.linalg.norm(b.xyz - a.xyz) == pytest.approx(2 * r + pt.constants.MIN_DIST, abs=1e-10)
    assert (a.xyz + b.xyz) / 2 == pytest.approx(initial_mid, abs=5 * pt.constants.MIN_DIST)


def test_visible_pockets_leave_capture_front_exposed_and_no_detached_cushion_islands():
    from snooker_ai.game_table_mesh import _inside, pocket_surfaces
    from snooker_ai.table_geometry import render_geometry

    table = TableConfig()
    geometry = render_geometry(table)
    surfaces = pocket_surfaces(table, geometry)
    assert len(surfaces["cushions"]) == len(surfaces["pockets"]) == len(surfaces["leather"]) == 6
    for rail in surfaces["cushions"]:
        triangles = np.asarray(rail["triangles"])
        assert len(triangles) > 20
        for hole in surfaces["pockets"]:
            assert not _inside(triangles.mean(1), hole["outline"]).any()
        # All top triangles share a connected surface, rather than isolated
        # facing stubs protruding through the black pocket void.
        groups = [{tuple(np.round(p, 8)) for p in tri} for tri in triangles]
        connected = groups.pop()
        while groups:
            neighbors = [g for g in groups if len(g & connected) >= 2]
            if not neighbors:
                break
            for g in neighbors:
                connected |= g
                groups.remove(g)
        assert not groups


def test_old_monitor_record_gets_new_surfaces_without_rewriting_record(tmp_path):
    from dataclasses import asdict

    from snooker_ai.monitor import RunReader
    from snooker_ai.table_geometry import render_geometry

    table = TableConfig()
    path = tmp_path / "shots/rank_0/actor_0/000000001.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"table": asdict(table), "geometry": render_geometry(table)}))
    original = path.read_bytes()
    record = RunReader(tmp_path).shot("rank_0/actor_0", 1)
    assert record["geometry"]["surfaces"]["version"] == 2
    assert len(record["geometry"]["surfaces"]["pockets"]) == 6
    assert path.read_bytes() == original
