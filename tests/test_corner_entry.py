"""Corner entry must survive the jaws and the planner must prefer a clean line."""
import json
import time
from dataclasses import asdict, replace
from types import SimpleNamespace
from uuid import uuid4

import pytest

from snooker_ai.game_server import GameController
from snooker_ai.game_shot_quality import annotate_plan
from snooker_ai.geometry import direct_aim_point
from snooker_ai.model import Ball, PhysicsConfig, SearchConfig, Shot, State, TableConfig
from snooker_ai.physics import PooltoolSimulator
from snooker_ai.planner import Planner
from snooker_ai.planning_budget import PlanningBudget
from snooker_ai.progressive_planner import candidate_preview
from snooker_ai.quality_screen import screen_candidate_quality
from snooker_ai.route_quality import route_diagnostics
from snooker_ai.shot_feedback import refine_attacks

TABLE = TableConfig()
PHYSICS = PhysicsConfig()


def black_only(cue, black):
    return State((Ball("cue", "white", *cue), Ball("black", "black", *black)),
                 phase="clearance", clearance_on="black")


@pytest.mark.integration
def test_false_positive_on_end_cushion_before_corner():
    state = black_only((.819821976879958, 3.2655571187188492), (.9817113580431158, 3.4677890972244976))
    shot = Shot(60.475439313471995, 1.6050133305810261, elevation_deg=1,
                target_id="black", pocket_id="rt", intent="attack")
    old = PooltoolSimulator(replace(TABLE, corner_pocket_radius=.1016), PHYSICS).simulate(state, shot)
    assert route_diagnostics(old, "black")["same_side_cushion_before_corner_pot"]
    new = PooltoolSimulator(TABLE, PHYSICS).simulate(state, shot)
    assert "black" not in new.potted
    assert any(e.get("cushion_corner") == "rt" for e in new.events)


@pytest.mark.parametrize("pocket,phi", [("lb", 225), ("lt", 135), ("rb", 315), ("rt", 45)])
def test_four_corners_have_clean_diagonal_pots(pocket, phi):
    def xy(d):
        return (d if pocket[0] == "l" else TABLE.width-d,
                d if pocket[1] == "b" else TABLE.length-d)

    state = black_only(xy(.65), xy(.38))
    assert direct_aim_point(xy(.38), pocket, TABLE, PHYSICS.radius) == pytest.approx(TABLE.pockets[pocket])
    shot = Shot(phi, 1, elevation_deg=1, target_id="black", pocket_id=pocket, intent="attack")
    route = route_diagnostics(PooltoolSimulator(TABLE, PHYSICS).simulate(state, shot), "black")
    assert route["target_pocket_id"] == pocket
    assert not route["target_cushion_before_pot"]


@pytest.mark.integration
def test_observed_throw_corrected_in_search_and_fast_preview(monkeypatch):
    from snooker_ai import generate_annotation_frame as generator

    state = black_only((.1867729808912244, 2.7734235031485395), (1.2591759208155402, 3.3391333384301234))
    shot = Shot(27.933661906368734, 1.4794989188375085, top=.35, elevation_deg=.5,
                target_id="black", pocket_id="rt", intent="attack")
    planner = Planner(search=replace(SearchConfig.quick(), shot_feedback_budget=1),
                      budget=PlanningBudget(time.monotonic()+60))
    parent = planner.evaluate(state, shot)
    assert not parent.transition.points
    refined, info = refine_attacks(planner, state, [parent])
    assert info["feedback_simulations"] == 1
    early, _ = candidate_preview(planner, state, shot, refine_corner=True)
    monkeypatch.setattr(generator, "seed_shots", lambda *args: iter([shot]))
    frame = generator.FramePlanner(search=planner.search)
    slate = frame.candidates(state)
    assert len(slate) == 1
    for candidate in (refined[0], early, slate[0]):
        assert candidate.transition.points == 7 and not candidate.transition.foul_points
        assert candidate.shot.pocket_id == "rt"
        assert not candidate.tactics["nominal_route"]["target_cushion_before_pot"]
        assert replace(candidate.shot, phi_deg=shot.phi_deg) == shot


def test_jaw_turn_and_earlier_hard_contact_cannot_hide_in_last_graze():
    jaw = dict(type="ball_circular_cushion", ids=["black", "jaw"], time=.2, cushion_corner="rt",
               velocity_before_mps=[1, 0], velocity_after_mps=[.7, -.7])
    pot = dict(type="ball_pocket", ids=["black", "rt"], time=.4)
    plan = {"shot": {"target_id": "black", "intent": "attack"},
            "nominal": {"points": 7, "events": [jaw, pot]},
            "robustness": {"samples": 12, "legal_scoring_rate": 1, "foul_or_failure_rate": 0}}
    annotate_plan(plan, None, TABLE, PHYSICS, None)
    assert "corner_jaw_large_deflection" in plan["automatic_rejection_reasons"]
    hard = dict(type="ball_linear_cushion", ids=["black", "top"], time=.1,
                cushion_side="top", velocity_before_mps=[1, .7])
    soft = dict(hard, time=.3, velocity_before_mps=[.1, .002])
    route = route_diagnostics(SimpleNamespace(events=[hard, soft, pot]), "black")
    assert not route["same_side_slow_graze"]
    assert route["same_side_incidence_deg"] > 30


def test_clean_pot_supersedes_jaw_only_for_same_corner():
    def candidate(pocket, jaw, value):
        route = {"target_pocket_id": pocket, "target_jaw_before_pot": jaw}
        return SimpleNamespace(shot=Shot(30, 1, target_id="black", pocket_id=pocket),
                               tactics={"nominal_route": route, "potted_routes": {"black": route}},
                               transition=SimpleNamespace(points=7, foul_points=0), value=value)
    jaw, clean, other = candidate("rt", True, 5), candidate("rt", False, 4), candidate("lt", True, 3)
    result = screen_candidate_quality(SimpleNamespace(last_candidate_diagnostics={}),
                                      SimpleNamespace(pending_choices=[]), [jaw, clean, other])
    assert result == [clean, other]
    assert jaw.tactics["quality_screen"]["reasons"] == ["direct_corner_entry_available"]


def test_legacy_annotation_preserves_its_table_only_in_review(tmp_path):
    controller = GameController(mode="layout_lab", layout="attack", annotations_path=tmp_path/"saved",
                                settings_path=tmp_path/"settings.json")
    try:
        state = controller.session.state.to_dict()
        shot = asdict(Shot(0, .8, target_id="red1"))
        row = dict(schema_version=1, source="manual_simulated_stroke", id=uuid4().hex, created_at="2026-12-01",
                   state=state, next_state=state, table=asdict(replace(TABLE, corner_pocket_radius=.1016)),
                   physics=asdict(PHYSICS), uncertainty=asdict(controller.uncertainty),
                   shot=shot, executed_shot=shot, rating=80, seed=42, noise_enabled=False,
                   points=0, foul_points=0, foul_reasons=[], outcome=dict(final_positions={}, events=[]))
        status = controller.annotation_import(json.dumps(row))
        assert status["legacy_annotation_table"] and controller.session.table.corner_pocket_radius == .1016
        assert json.loads(controller.annotation_export())["table"] == row["table"]
        with pytest.raises(ValueError):
            controller.annotation_import(json.dumps({**row, "table": {**row["table"], "width": 2}}))
        controller.command("new", {"mode": "human_ai"})
        assert controller.session.table == controller.table == TABLE
    finally:
        controller.close()
