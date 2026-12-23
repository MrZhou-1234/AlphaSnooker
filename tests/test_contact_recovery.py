import threading
import time
from dataclasses import asdict, replace
from types import SimpleNamespace as NS

import pytest

from snooker_ai import escape_control, progressive_planner
from snooker_ai.game_planning import PlanningSettings
from snooker_ai.game_server import GameController
from snooker_ai.model import Ball, PhysicsConfig, SearchConfig, Shot, State, TableConfig, UncertaintyConfig
from snooker_ai.planner import Planner
from snooker_ai.planning_budget import PlanningBudget, PlanningStopped, budget_scope, consume_physics_call
from snooker_ai.scenarios import example_states


def trapped():
    return State(tuple(Ball(k,"white" if k=="cue" else "red" if k=="red13" else k,x,y)
                       for k,x,y in [
                           ("yellow",1.181,.737),("pink",1.686522495953681,1.2480925538296852),
                           ("red13",1.356913563510885,3.5051407936481724),
                           ("cue",.288316334246051,.045694928733988005),("green",.597,.737),
                           ("blue",.889,1.7845),("brown",.7573158826718417,1.5765386230717406),
                           ("black",1.1574779041251324,3.373805339307993)]),
                 player=1, scores=(81,6), stroke=31)


@pytest.mark.integration
def test_correction_uses_path_to_nearest_point_before_extra_bounces():
    planner = Planner(search=SearchConfig(escape_refine_budget=24))
    state = trapped()
    parent = planner.evaluate(state,Shot(61.75716160143014,2,elevation_deg=9,
                                         target_id="red13",intent="escape"))
    assert parent.transition.foul_points
    assert parent.tactics["shot_feedback"]["cue_path_m"] > 7
    assert 3.5 < escape_control._approach_length(state,parent) < 4.5
    proposed, stats = escape_control.recover_missed_contacts(planner,state,[parent])
    assert 0 < stats["contact_recovery_attempts"] <= 24
    assert len(proposed) == stats["contact_recovery_legal"] > 0
    for c in proposed:
        assert not c.transition.foul_points and c.outcome.first_contacts == ("red13",)
        assert c.shot.cue_position is None and c.shot.technique == "contact_recovery"
        assert (c.shot.intent == "multi_escape") == (c.tactics["contact_recovery"]["actual_rails"] > 2)


def test_no_extra_search_when_already_legal_or_disabled():
    state = trapped()
    for limit, foul in [(0,4),(24,0)]:
        planner = NS(search=SearchConfig(escape_refine_budget=limit))
        rows, stats = escape_control.recover_missed_contacts(
            planner,state,[NS(transition=NS(foul_points=foul))])
        assert not rows and stats["contact_recovery_attempts"] == 0


def test_underhit_first_adjusts_speed_and_enforces_shared_cap(monkeypatch):
    state = trapped()
    trials = []
    def evaluate(before, shot, goal):
        assert before is state
        consume_physics_call()
        trials.append(shot)
        return NS(transition=NS(foul_points=4))
    planner = NS(search=SearchConfig(escape_refine_budget=1), physics=PhysicsConfig(),
                 table=TableConfig(),evaluate=evaluate)
    monkeypatch.setattr(escape_control,"_approach_length",lambda *args:2.)
    monkeypatch.setattr(escape_control,"make_executable",lambda s,shot,t,p:shot)
    parent = NS(shot=Shot(80,1.1,target_id="red13",intent="escape"),transition=NS(foul_points=4),
                tactics={"shot_feedback":{"kind":"cue_underhit","closest_cue_target_gap_m":.07,
                                           "cue_path_m":2.2,"shortfall_m":.07,"signed_miss_m":.001}})
    rows, stats = escape_control.recover_missed_contacts(planner,state,[parent])
    assert not rows and stats["contact_recovery_attempts"] == 1
    assert trials[0].phi_deg==80 and trials[0].cue_speed_mps>1.1
    planner.search = replace(planner.search,escape_refine_budget=10)
    with budget_scope(PlanningBudget(float("inf"),max_physics_calls=1)):
        with pytest.raises(PlanningStopped,match="physics_call_budget"):
            escape_control.recover_missed_contacts(planner,state,[parent])


@pytest.mark.parametrize("cap,stages,reason",[(1,{},"physics_call_budget"),
                                           (0,{"initial":1},"physics_stage_budget:initial")])
def test_first_preview_respects_configured_caps(monkeypatch, cap, stages, reason):
    def preview(planner, state, shot, *, refine_corner=False):
        assert refine_corner
        consume_physics_call()
        return NS(shot=shot),{"shot":asdict(shot),"nominal":{"foul_points":0},
                              "automatic_rejection_reasons":[],
                              "executable_recommendation":True,"thinking":{"stage":"initial"}}
    monkeypatch.setattr(progressive_planner,"Planner",lambda *a,**kw:NS())
    monkeypatch.setattr(progressive_planner,"seed_shots",
                        lambda *a:iter([Shot(80,1,target_id="red1"),Shot(90,1,target_id="red1")]))
    monkeypatch.setattr(progressive_planner,"candidate_preview",preview)
    monkeypatch.setattr(progressive_planner,"annotate_plan",lambda *a:None)
    payload = dict(state=example_states()["attack"].to_dict(),table=asdict(TableConfig()),
                   physics=asdict(PhysicsConfig()),uncertainty=asdict(UncertaintyConfig()),
                   search=asdict(SearchConfig(physics_call_budget=cap,physics_stage_limits=stages)),
                   settings=PlanningSettings().to_dict(),seed=42,started=time.monotonic(),deadline=None)
    messages = []
    result = progressive_planner.progressive_plan(payload,messages.append,threading.Event())
    assert result["reason"]==reason
    assert sum(m["kind"]=="option" for m in messages)==1
    report = result["planning_telemetry"]
    assert report["first_legal_stage"]=="initial" and report["exhausted_stage"]=="initial"
    assert report["total_calls"]-report["blocked_calls"]==1


def test_worker_reports_call_limit_and_retains_options(tmp_path):
    worker = GameController(layout="attack",settings_path=tmp_path/"settings.json")
    try:
        worker.planning_job="demo"
        worker.planning_revision=worker.session.revision
        worker.planning.update(started=time.monotonic(),running=True)
        worker.recommendations=[{"keep":True}]
        worker.planner_worker.poll=lambda:[dict(kind="done",id="demo",reason="physics_call_budget",
                                                planning_telemetry={"blocked_calls":1})]
        worker.collect()
        assert not worker.planning["running"] and worker.planning["telemetry"]["blocked_calls"]==1
        assert "仿真次数" in worker.planning["message"] and worker.recommendations==[{"keep":True}]
    finally:
        worker.close()
