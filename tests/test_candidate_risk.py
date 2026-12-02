from snooker_ai.candidate_risk import summarize_attempts
from types import SimpleNamespace

import pytest

from snooker_ai import candidate_risk
from snooker_ai.model import SearchConfig
from snooker_ai.planning_budget import PlanningStopped
from snooker_ai.tactical_planning import search_options


def test_summary_rates():
    rows = [
        {"legal": True, "score": True, "foul": False, "error": False},
        {"legal": True, "score": False, "foul": False, "error": False},
        {"legal": False, "score": False, "foul": True, "error": False},
        {"legal": False, "score": False, "foul": False, "error": True},
    ]
    r = summarize_attempts(rows)
    assert r["samples"] == 4
    assert r["legal_any"] == 0.5
    assert r["score"] == 0.25
    assert r["foul"] == 0.25
    assert r["simulation_error"] == 0.25


def test_empty_summary():
    r = summarize_attempts([])
    assert r["samples"] == 0
    assert r["legal_any"] == 0.0


def make_candidate(name, value=1, intent="escape"):
    return SimpleNamespace(shot=SimpleNamespace(name=name, intent=intent, target_id="red1",
                           pocket_id=None, decision=None), value=value, tactics={})


def test_simulation_failure_is_not_a_low_risk_fallback(monkeypatch):
    broken, usable = make_candidate("broken", 9), make_candidate("usable", 2)
    stats = {
        "broken": summarize_attempts([{"error": True}] * 4),
        "usable": summarize_attempts([{"legal": True}] * 3 + [{"foul": True}]),
    }
    monkeypatch.setattr(candidate_risk, "assess_candidate", lambda state, shot, *a, **k: stats[shot.name])
    selected, _ = candidate_risk.screen_escape_candidates([broken, usable], None, None, None, None)
    assert selected == [usable]
    assert usable.tactics["execution_screen"]["decision"] == "fallback_unverified"


def test_failed_escape_is_removed_when_a_different_legal_route_remains(monkeypatch):
    broken, direct = make_candidate("broken"), make_candidate("direct", intent="attack")
    monkeypatch.setattr(candidate_risk, "assess_candidate", lambda *a, **k: summarize_attempts([{"error": True}] * 4))
    selected, _ = candidate_risk.screen_escape_candidates([broken, direct], None, None, None, None)
    assert selected == [direct]


def test_all_success_screen_is_an_observation_not_probability_guarantee():
    risk = summarize_attempts([{"legal": True}] * 4)
    assert risk["legal_any"] == 1
    assert risk["legal_any_wilson95"][0] < .9


def test_screen_disabled_for_zero_noise_or_zero_budget(monkeypatch):
    monkeypatch.setattr(candidate_risk, "assess_candidate", lambda *a, **k: pytest.fail("unexpected simulation"))
    candidates = [make_candidate("one")]
    for options in ({"noise": False}, {"samples": 0}, {"top_k": 0}):
        result, diagnostic = candidate_risk.screen_escape_candidates(candidates, None, None, None, None, **options)
        assert result is candidates and diagnostic == []


def test_budget_expiry_propagates_instead_of_becoming_physics_error(monkeypatch):
    def stop():
        raise PlanningStopped("deadline")
    monkeypatch.setattr(candidate_risk, "check_planning_budget", stop)
    with pytest.raises(PlanningStopped):
        candidate_risk.assess_candidate(None, None, None, None, None)


def test_screen_samples_world_and_actuator_uncertainty(monkeypatch):
    from snooker_ai import planner, pockets
    actual_table, actual_physics, observed = object(), object(), object()
    counts = {"table": 0, "physics": 0, "state": 0, "execution": 0}

    def perturb(kind, value):
        def call(*args):
            counts[kind] += 1
            return value
        return call

    monkeypatch.setattr(pockets, "perturb_table", perturb("table", actual_table))
    monkeypatch.setattr(planner, "perturb_physics", perturb("physics", actual_physics))
    monkeypatch.setattr(planner, "perturb_state", perturb("state", observed))
    def execution(shot, state, table, physics, *args):
        counts["execution"] += 1
        assert state is observed and table is actual_table and physics is actual_physics
        return shot, {}
    monkeypatch.setattr(planner, "sample_execution_shot", execution)
    monkeypatch.setattr(candidate_risk, "PooltoolSimulator", lambda table, physics: SimpleNamespace(simulate=lambda *a, **k: object()))
    monkeypatch.setattr(candidate_risk, "adjudicate", lambda *a: SimpleNamespace(points=0, foul_points=0))
    result = candidate_risk.assess_candidate(None, object(), object(), object(), object(), samples=4)
    assert counts == dict.fromkeys(counts, 4)
    assert result["legal_any"] == 1


def test_experimental_flags_survive_shared_search_config_forwarding():
    requested = SearchConfig(cushion_rest_seeds=True, escape_risk_screen=True)
    actual = SearchConfig(**search_options(requested))
    assert actual.cushion_rest_seeds and actual.escape_risk_screen
    assert actual.tree_simulations == 0
