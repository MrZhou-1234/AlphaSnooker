import json
from argparse import Namespace
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from snooker_ai.best_model import promotion_decision
from snooker_ai.evaluate import paired_evidence


def pair_results(positive, negative, tied):
    results = []
    for seed, outcomes in enumerate(
        [("win", "win")] * positive + [("loss", "loss")] * negative
        + [("win", "loss")] * tied
    ):
        for seat, outcome in enumerate(outcomes):
            results.append(dict(paired_seed=seed, a_seat=seat, complete=True, a_outcome=outcome))
    return results


def test_three_decisive_pairs_among_twenty_do_not_prove_promotion():
    evidence = paired_evidence(pair_results(3, 0, 17), 123)
    assert evidence["paired_a_win_rate"] == .575
    assert evidence["paired_sign_pvalue"] == .125
    result = promotion_decision(
        dict(frames=40, incomplete_excluded_from_win_rate=0, **evidence),
        min_win_rate=.55, min_paired_lower=.5, min_completed_pairs=10,
        max_incomplete_fraction=.1,
    )
    assert not result["promoted"]
    assert "insufficient_decisive_pair_evidence" in result["reasons"]


def test_clear_paired_advantage_passes_but_incomplete_pairs_are_excluded():
    results = pair_results(12, 2, 6)
    evidence = paired_evidence(results, 123)
    assert evidence["paired_sign_pvalue"] < .05
    assert evidence["paired_a_win_rate_lower95"] > .5
    results[0]["complete"] = False
    assert paired_evidence(results, 123)["paired_completed_pairs"] == 19
    results[1]["paired_seed"] = -1
    with pytest.raises(ValueError, match="Broken"):
        paired_evidence(results, 123)


def test_pair_search_rng_follows_seat_and_identical_policies_repeat(tmp_path, monkeypatch):
    import snooker_ai.evaluate as evaluation
    from snooker_ai.model import Shot

    seen_rules = []
    class RandomPlanner:
        def __init__(self, table, physics, uncertainty, search):
            self.rng = np.random.default_rng(search.seed)
            self.last_candidate_diagnostics = {}
        def policy_candidates(self, state, limit, *, risk_top_k, risk_samples, noise):
            seen_rules.append(state.ruleset)
            assert limit == 8
            assert (risk_top_k, risk_samples, noise) == (4, 3, False)
            return [SimpleNamespace(shot=Shot(float(self.rng.uniform(0, 360)), .5),
                                    tactics={}, transition=SimpleNamespace(points=0))]
    class Simulator:
        def __init__(self, *_):
            pass
        def simulate(self, state, shot, **_):
            return None
    def transition(state, shot, *_, **_kwargs):
        # Two strokes, one per seat. Search randomness determines the scores.
        scores = list(state.scores)
        scores[state.player] += int(shot.phi_deg)
        state = replace(state, scores=tuple(scores), player=1-state.player,
                        stroke=state.stroke+1, phase="finished" if state.stroke == 1 else "red")
        return SimpleNamespace(state=state, points=0, foul_points=0, reasons=[])
    monkeypatch.setattr(evaluation, "Planner", RandomPlanner)
    monkeypatch.setattr(evaluation, "PooltoolSimulator", Simulator)
    monkeypatch.setattr(evaluation, "adjudicate", transition)
    monkeypatch.setattr(evaluation, "sample_execution_shot", lambda chosen, *_: (chosen, {}))
    args = Namespace(frames=2, max_strokes=4, candidates=8, search_iterations=0,
                     config=None, policy_a="heuristic", policy_b="heuristic", device="cpu",
                     out=str(tmp_path), seed=123, stage="one_red", noise=False, ruleset="shootout")
    args.record_states = True
    report = evaluation.run(args)
    first, second = report["results"]
    assert first["scores"] == second["scores"]
    assert report["paired_a_win_rate"] == .5
    assert report["paired_sign_pvalue"] == 1
    logs = [json.loads((tmp_path / f"frame_{i:04d}.json").read_text()) for i in (0, 1)]
    assert logs[0]["strokes"] == logs[1]["strokes"]
    assert logs[0]["strokes"][0]["state_before"]["stroke"] == 0
    assert logs[0]["initial_state"] == logs[0]["strokes"][0]["state_before"]
    assert logs[0]["strokes"][0]["nominal"]["shot"] == logs[0]["strokes"][0]["shot"]
    assert set(seen_rules) == {"shootout"}
