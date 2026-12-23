import math
from dataclasses import asdict, replace
from threading import Event
from time import monotonic
from uuid import uuid4

import pytest

from snooker_ai.annotations import save_annotation
from snooker_ai.cueing import make_executable
from snooker_ai.game_jobs import execute_job
from snooker_ai.game_planning import PlanningSettings
from snooker_ai.model import Ball, PhysicsConfig, SearchConfig, Shot, State, TableConfig, UncertaintyConfig
from snooker_ai.planner import Planner
from snooker_ai.progressive_planner import progressive_plan


@pytest.mark.integration
def test_manual_demonstration_trains_and_adds_new_physically_verified_stroke(tmp_path):
    torch = pytest.importorskip("torch")
    from snooker_ai.shot_proposals import load_shot_proposer
    from snooker_ai.train_proposals import demonstrations, main

    torch.set_num_threads(1)
    table, physics, uncertainty = TableConfig(), PhysicsConfig(), UncertaintyConfig()
    middle = table.length / 2
    state = State((Ball("cue", "white", .95, middle), Ball("red1", "red", 1.49, middle),
                   Ball("black", "black", .8, 2.8)))
    requested = Shot(0, 1.1, top=-.2, target_id="red1", intent="attack")
    demonstration = make_executable(state, requested, table, physics)
    assert demonstration is not None
    actual = execute_job(state.to_dict(), asdict(demonstration), asdict(table), asdict(physics),
                         asdict(uncertainty), 42, False, classify_stroke=False)
    assert actual["points"] > 0 and not actual["foul_points"]
    identity = uuid4().hex
    row = save_annotation(tmp_path / "data", {
        "annotation_id": identity, "annotation_time": "2026-12-06T00:00:00Z",
        "before": state.to_dict(), "ideal": {"shot": asdict(demonstration), "execution": {}},
        "actual": actual,
    }, attempt_id=identity, rating=95, manual_results={"attack": "success"})
    assert demonstrations([{**row, "manual_results": {"attack": "failure"}}], 75)[2] == 0
    assert demonstrations([{**row, "rating": 50}], 75)[2] == 0

    artifact = tmp_path / "proposals.pt"
    main(["--dataset", str(tmp_path / "data"), "--out", str(artifact), "--epochs", "180"])
    proposer = load_shot_proposer(artifact)
    proposals = proposer.propose(state, table, physics, 8)
    assert 1 <= len(proposals) <= 8
    closest = min(proposals, key=lambda shot: abs((shot.phi_deg + 180) % 360 - 180))
    assert abs((closest.phi_deg + 180) % 360 - 180) < 1.0
    assert any(shot != demonstration and shot.top < -.1 for shot in proposals)
    assert not proposer.propose(replace(state, cue_in_hand=True), table, physics, 8)
    for proposal in proposals:
        proposal.validate(physics)
        assert proposal.target_id in state.legal_ids
        assert math.isfinite(proposal.phi_deg)

    baseline_search = replace(SearchConfig.quick(), cem_iterations=0, skill_budget=0,
                              shot_feedback_budget=0, escape_refine_budget=0)
    baseline = Planner(table, physics, uncertainty, baseline_search)
    existing = {candidate.shot for candidate in baseline.candidates(state)}
    planner = Planner(table, physics, uncertainty,
                      replace(baseline_search, shot_proposal_checkpoint=str(artifact)))
    candidates = planner.candidates(state)
    admitted = [candidate for candidate in candidates if candidate.tactics.get("proposal_source") == "learned"]
    assert admitted and all(not c.transition.foul_points and c.transition.points for c in admitted)
    assert any(candidate.shot not in existing for candidate in admitted)
    details = planner.last_candidate_diagnostics["learned_proposals"]
    assert 1 <= details["admitted"] <= details["simulated"] <= details["generated"] <= 8
    assert not set(proposals) <= existing
    assert baseline.learned_candidates(state, existing) == ([], {})

    found, stop = [], Event()

    def publish(message):
        if message["kind"] == "option" and "模型提议" in message["plan"]["thinking"]["label"]:
            found.append(message["plan"])
            stop.set()

    start = monotonic()
    progressive_plan({
        "state": state.to_dict(), "table": asdict(table), "physics": asdict(physics),
        "uncertainty": asdict(uncertainty), "search": asdict(planner.search),
        "settings": PlanningSettings(profile="fast").to_dict(), "seed": 42,
        "started": start, "deadline": start + 30, "device": "cpu",
    }, publish, stop)
    assert found and found[0]["robustness"]["samples"] >= 2
    assert found[0]["nominal"]["points"] and not found[0]["nominal"]["foul_points"]
