"""Dependency-light tests. Full physics integration requires project/pooltool environment."""
import ast
import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "src" / "snooker_ai"
spec = importlib.util.spec_from_file_location("route_quality_unit", ROOT / "route_quality.py")
route = importlib.util.module_from_spec(spec)
spec.loader.exec_module(route)


def ev(t, ids, time):
    return {"type": t, "ids": ids, "time": time}


def test_route_flags_circular_jaw_before_pot():
    outcome = SimpleNamespace(events=[
        ev("ball_ball", ["cue", "red1"], 0.1),
        ev("ball_circular_cushion", ["red1", "jaw"], 0.8),
        ev("ball_pocket", ["red1", "lb"], 0.9),
    ])
    result = route.route_diagnostics(outcome, "red1")
    assert result["target_jaw_before_pot"]
    assert result["target_cushion_before_pot"]
    assert result["target_pocket_id"] == "lb"
    assert result["target_cushion_count"] == 1


def test_route_flags_cue_first_rail():
    outcome = SimpleNamespace(events=[
        ev("ball_linear_cushion", ["cue", "rail"], 0.02),
        ev("ball_ball", ["cue", "red1"], 0.4),
        ev("ball_pocket", ["red1", "rc"], 0.9),
    ])
    result = route.route_diagnostics(outcome, "red1")
    assert result["cue_cushion_before_first_ball"]
    assert not result["target_cushion_before_pot"]


def test_pocket_rejection_not_confused_for_pot():
    outcome = SimpleNamespace(events=[
        ev("pocket_rejection", ["red1", "rc"], 0.9),
    ])
    result = route.route_diagnostics(outcome, "red1")
    assert not result["target_potted"]


def load_policy_method(unsafe_defense=False, adaptive=True):
    tree = ast.parse((ROOT / "planner.py").read_text(encoding="utf8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Planner")
    func = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "policy_candidates")

    def sim_ctor(*args):
        class Simulator:
            def simulate(self, state, shot, execution):
                return shot
        return Simulator()

    namespace = {
        "__name__": "snooker_ai.planner",
        "__package__": "snooker_ai",
        "np": np,
        "math": math,
        "shortlist_candidates": lambda cs, limit: cs[:limit],
        "perturb_table": lambda t, u, rng: t,
        "perturb_physics": lambda p, u, rng: p,
        "perturb_state": lambda s, t, p, u, rng: s,
        "sample_execution_shot": lambda shot, *args, **kwargs: (shot, {}),
        "PooltoolSimulator": sim_ctor,
        "adjudicate": lambda state, shot, *args: SimpleNamespace(
            points=1 if shot.cue_speed_mps >= 1.0 else 0,
            foul_points=4 if unsafe_defense and shot.cue_speed_mps < .15 else 0,
        ),
        "value_of_transition": lambda state, tr, *args: tr.points - tr.foul_points,
        "ExecutionBlocked": type("ExecutionBlocked", (Exception,), {}),
        "SimulationFailure": type("SimulationFailure", (Exception,), {}),
        # This suite isolates the established comparative screen. The shared
        # pre-screen and diversity reservation have separate real-planner tests.
        "screen_candidate_quality": lambda planner, state, pool, **kwargs: pool,
        "reserve_spin_candidates": lambda pool, selected: selected,
        "reserve_defense_candidates": lambda pool, selected: selected,
        "reserve_breakoff_candidates": lambda pool, selected: selected,
        "transition_position_bonus": lambda *args: 0,
        "endpoint_tactics": lambda *args: {"tactical_bonus": 0},
    }
    exec(ast.unparse(func), namespace)
    method = namespace["policy_candidates"]
    # Isolate this established comparative screen from the independently
    # integration-tested hand-placement/feedback preference layer.
    namespace["real_method"] = method
    exec("def isolated_method(planner, *args, **kwargs):\n"
         "    planner.apply_preferences = lambda state, choices, **options: choices\n"
         "    return real_method(planner, *args, **kwargs)\n", namespace)
    real_method = method
    method = namespace["isolated_method"]
    method.__kwdefaults__=dict(real_method.__kwdefaults__)
    method.__kwdefaults__["adaptive"] = adaptive
    real_method.__kwdefaults__["adaptive"] = adaptive
    return method


def candidate(name, speed, route_flags=None):
    return SimpleNamespace(
        name=name,
        shot=SimpleNamespace(target_id="red1", pocket_id="lb", cue_speed_mps=speed,
                             decision=None),
        transition=SimpleNamespace(points=1, foul_points=0),
        tactics={"nominal_route": route_flags or {}},
    )


def test_failed_jaw_pruned_after_testing_clean_direct_reference():
    screened = load_policy_method()
    jaw = candidate("jaw", 0.2, {"target_jaw_before_pot": True,
                                  "target_cushion_before_pot": True})
    direct = candidate("direct", 1.1)
    self = SimpleNamespace(
        candidates=lambda state: [jaw, direct],
        last_candidate_diagnostics={}, table=object(), physics=object(),
        uncertainty=object(), rng=np.random.default_rng(12),
    )
    result = screened(self, SimpleNamespace(pending_choices=False), 10,
                      risk_top_k=2, risk_samples=3)
    assert result == [direct]
    assert self.last_candidate_diagnostics["policy_nominal_jaw_rejected"] == 0
    assert self.last_candidate_diagnostics["policy_nominal_jaw_competitors"] == 1
    assert self.last_candidate_diagnostics["policy_risk_rejected"] == 1


def test_zero_success_fragile_attack_removed_when_clean_alternative_exists():
    screened = load_policy_method()
    bad = candidate("bad", 0.2, {"target_cushion_before_pot": True})
    good = candidate("good", 1.1)
    self = SimpleNamespace(
        candidates=lambda state: [bad, good],
        last_candidate_diagnostics={}, table=object(), physics=object(),
        uncertainty=object(), rng=np.random.default_rng(12),
    )
    result = screened(self, SimpleNamespace(pending_choices=False), 10,
                      risk_top_k=2, risk_samples=3)
    assert result == [good]
    assert self.last_candidate_diagnostics["policy_risk_rejected"] == 1


def test_noise_off_does_not_randomly_prune():
    screened = load_policy_method()
    bad = candidate("bad", 0.2, {"target_cushion_before_pot": True})
    good = candidate("good", 1.1)
    self = SimpleNamespace(candidates=lambda state: [bad, good], last_candidate_diagnostics={})
    result = screened(self, SimpleNamespace(pending_choices=False), 10,
                      risk_top_k=2, risk_samples=3, noise=False)
    assert result == [bad, good]


def test_referee_choices_are_never_screened():
    screened = load_policy_method()
    one = candidate("referee", 0.2)
    self = SimpleNamespace(candidates=lambda state: [one])
    result = screened(self, SimpleNamespace(pending_choices=True), 10,
                      risk_top_k=2, risk_samples=3)
    assert result == [one]


def test_nominal_attack_miss_is_not_presented_as_a_pot():
    screened = load_policy_method()
    missed = candidate("missed", 0.1)
    missed.transition.points = 0
    missed.tactics["nominal_attack_miss"] = True
    missed.shot.intent = "attack"
    safety = candidate("safety", 0.1)
    safety.transition.points = 0
    safety.shot.intent = "safety"
    self = SimpleNamespace(
        candidates=lambda state: [missed, safety],
        last_candidate_diagnostics={},
    )
    result = screened(self, SimpleNamespace(pending_choices=False), 10,
                      risk_top_k=2, risk_samples=3, noise=False)
    assert result == [safety]
    assert self.last_candidate_diagnostics["policy_nominal_attack_miss_rejected"] == 1


def test_nominal_attack_miss_remains_if_no_alternative():
    screened = load_policy_method()
    missed = candidate("missed", 0.1)
    missed.transition.points = 0
    missed.tactics["nominal_attack_miss"] = True
    missed.shot.intent = "attack"
    self = SimpleNamespace(
        candidates=lambda state: [missed], last_candidate_diagnostics={},
    )
    result = screened(self, SimpleNamespace(pending_choices=False), 10,
                      risk_top_k=2, risk_samples=3, noise=False)
    assert result == [missed]


def test_sensitive_bank_is_tested_even_after_other_high_ranked_banks():
    screened = load_policy_method()
    # A direct pot should get a measured reference even though it ranks last.
    bank1 = candidate("bank1", 0.2, {"target_cushion_before_pot": True})
    bank2 = candidate("bank2", 0.2, {"target_cushion_before_pot": True})
    jaw = candidate("jaw", 0.2, {"target_jaw_before_pot": True,
                                   "target_cushion_before_pot": True})
    jaw.shot.pocket_id = "rc"  # Not the same direct pocket: avoid static exclusion.
    direct = candidate("direct", 1.1)
    self = SimpleNamespace(
        candidates=lambda state: [bank1, bank2, jaw, direct],
        last_candidate_diagnostics={}, table=object(), physics=object(),
        uncertainty=object(), rng=np.random.default_rng(1),
    )
    screened(self, SimpleNamespace(pending_choices=False), 10,
             risk_top_k=2, risk_samples=2)
    assert direct.tactics["policy_risk_screen"]["screened"]
    assert jaw.tactics["policy_risk_screen"]["samples"] == 4
    assert self.last_candidate_diagnostics["policy_risk_simulations"] == 6
    assert self.last_candidate_diagnostics["policy_risk_untested_complex_attacks"] == 2
    assert bank1.tactics["policy_risk_screen"]["decision"] == "retained_unverified"


def test_poor_jaw_can_be_rejected_in_favour_of_legal_defense():
    screened = load_policy_method()
    jaw = candidate("jaw", 0.2, {"target_jaw_before_pot": True,
                                   "target_cushion_before_pot": True})
    safety = candidate("safety", 0.1)
    safety.transition.points = 0
    safety.shot.intent = "safety"
    self = SimpleNamespace(
        candidates=lambda state: [jaw, safety],
        last_candidate_diagnostics={}, table=object(), physics=object(),
        uncertainty=object(), rng=np.random.default_rng(1),
    )
    found = screened(self, SimpleNamespace(pending_choices=False), 10,
                     risk_top_k=2, risk_samples=2)
    assert found == [safety]
    assert jaw.tactics["policy_risk_screen"]["samples"] == 4
    assert jaw.tactics["policy_risk_screen"]["decision"] == "rejected"
    assert self.last_candidate_diagnostics["policy_risk_rejected"] == 1


def test_only_possible_bank_is_retained_even_if_screen_zero():
    screened = load_policy_method()
    bank = candidate("bank", 0.2, {"target_cushion_before_pot": True})
    self = SimpleNamespace(
        candidates=lambda state: [bank], last_candidate_diagnostics={},
        table=object(), physics=object(), uncertainty=object(),
        rng=np.random.default_rng(1),
    )
    found = screened(self, SimpleNamespace(pending_choices=False), 10,
                     risk_top_k=2, risk_samples=2)
    assert found == [bank]
    assert bank.tactics["policy_risk_screen"]["decision"] == "retained"
    assert self.last_candidate_diagnostics["policy_risk_rejected"] == 0


def test_high_value_bank_is_not_removed_for_lower_value_direct_pot():
    screened = load_policy_method()
    bank = candidate("six", 0.2, {"target_cushion_before_pot": True})
    bank.transition.points = 6
    bank.value = 20.0
    direct = candidate("one", 1.1)
    direct.transition.points = 1
    direct.value = 2.0
    self = SimpleNamespace(
        candidates=lambda state: [bank, direct], last_candidate_diagnostics={},
        table=object(), physics=object(), uncertainty=object(),
        rng=np.random.default_rng(1),
    )
    found = screened(self, SimpleNamespace(pending_choices=False), 10,
                     risk_top_k=2, risk_samples=2)
    assert bank in found and direct in found
    assert self.last_candidate_diagnostics["policy_risk_rejected"] == 0


def test_comparative_screen_is_reproducible_given_same_seed():
    screened = load_policy_method()
    results = []
    for _ in range(2):
        bank = candidate("bank", 0.2, {"target_cushion_before_pot": True})
        direct = candidate("direct", 1.1)
        self = SimpleNamespace(
            candidates=lambda state: [bank, direct], last_candidate_diagnostics={},
            table=object(), physics=object(), uncertainty=object(),
            rng=np.random.default_rng(23),
        )
        found = screened(self, SimpleNamespace(pending_choices=False), 10,
                         risk_top_k=2, risk_samples=2)
        results.append((tuple(c.name for c in found),
                        self.last_candidate_diagnostics.copy()))
    assert results[0] == results[1]


def test_successful_screen_has_explicit_retention_reason():
    screened = load_policy_method()
    direct = candidate("direct", 1.1)
    self = SimpleNamespace(candidates=lambda state: [direct], last_candidate_diagnostics={},
                           table=object(), physics=object(), uncertainty=object(),
                           rng=np.random.default_rng(5))
    screened(self, SimpleNamespace(pending_choices=False), 10, risk_top_k=2, risk_samples=2)
    record = direct.tactics["policy_risk_screen"]
    assert record["decision"] == "retained"
    assert record["decision_reason"] == "observed_success"


def test_nominally_legal_but_noisy_fouling_defense_is_not_safer_replacement():
    screened = load_policy_method(unsafe_defense=True)
    jaw = candidate("jaw", .2, {"target_jaw_before_pot": True,
                                 "target_cushion_before_pot": True})
    defense = candidate("safety", .1)
    defense.transition.points = 0
    defense.shot.intent = "safety"
    self = SimpleNamespace(candidates=lambda state: [jaw, defense], last_candidate_diagnostics={},
                           table=object(), physics=object(), uncertainty=object(),
                           rng=np.random.default_rng(5))
    result = screened(self, SimpleNamespace(pending_choices=False), 10, risk_top_k=2, risk_samples=2)
    assert jaw in result
    assert defense.tactics["policy_risk_screen"]["foul_samples"] == 2
    assert self.last_candidate_diagnostics["policy_risk_tested"] == 2
    assert self.last_candidate_diagnostics["policy_risk_simulations"] == 6


def test_no_slot_for_defense_does_not_remove_only_jaw_attack():
    screened = load_policy_method()
    jaw = candidate("jaw", .2, {"target_jaw_before_pot": True,
                                 "target_cushion_before_pot": True})
    defense = candidate("safety", .1)
    defense.transition.points = 0
    defense.shot.intent = "safety"
    self = SimpleNamespace(candidates=lambda state: [jaw, defense], last_candidate_diagnostics={},
                           table=object(), physics=object(), uncertainty=object(),
                           rng=np.random.default_rng(5))
    assert jaw in screened(self, SimpleNamespace(pending_choices=False), 10,
                            risk_top_k=1, risk_samples=2)


def test_unscreened_direct_pot_is_explicit_unknown_not_zero_success():
    screened = load_policy_method()
    one, two = candidate("one", 1.1), candidate("two", .2)
    two.shot.pocket_id = "rc"
    self = SimpleNamespace(candidates=lambda state: [one, two], last_candidate_diagnostics={},
                           table=object(), physics=object(), uncertainty=object(),
                           rng=np.random.default_rng(5))
    result = screened(self, SimpleNamespace(pending_choices=False), 10, risk_top_k=1, risk_samples=2)
    assert two in result
    screen = two.tactics["policy_risk_screen"]
    assert screen["successes"] is None and screen["samples"] == 0
    assert screen["decision"] == "retained_unverified"


def test_successful_jaw_not_deleted_for_merely_nominal_clean_alternative():
    screened = load_policy_method()
    jaw = candidate("jaw", 1.1, {"target_jaw_before_pot": True,
                                  "target_cushion_before_pot": True})
    direct = candidate("direct", 1.1)
    self = SimpleNamespace(candidates=lambda state: [jaw, direct], last_candidate_diagnostics={},
                           table=object(), physics=object(), uncertainty=object(),
                           rng=np.random.default_rng(5))
    result = screened(self, SimpleNamespace(pending_choices=False), 10,
                      risk_top_k=2, risk_samples=2)
    assert jaw in result and direct in result
    assert jaw.tactics["policy_risk_screen"]["decision_reason"] == "observed_success"


def test_noise_off_does_not_delete_jaw_on_contact_label_alone():
    screened = load_policy_method()
    jaw = candidate("jaw", .2, {"target_jaw_before_pot": True,
                                 "target_cushion_before_pot": True})
    direct = candidate("direct", 1.1)
    self = SimpleNamespace(candidates=lambda state: [jaw, direct], last_candidate_diagnostics={})
    assert screened(self, SimpleNamespace(pending_choices=False), 10,
                    risk_top_k=2, risk_samples=2, noise=False) == [jaw, direct]


def test_adaptive_comparison_can_reject_fragile_nonzero_success_attack():
    screened = load_policy_method()
    jaw = candidate("jaw", .2, {"target_jaw_before_pot": True,
                                 "target_cushion_before_pot": True})
    direct = candidate("direct", 1.1)
    counts = {id(jaw.shot): 0, id(direct.shot): 0}
    def actual(state, shot, *_):
        counts[id(shot)] += 1
        score = shot is direct.shot or counts[id(shot)] <= 2
        return SimpleNamespace(points=int(score), foul_points=0)
    screened.__globals__["adjudicate"] = actual
    self = SimpleNamespace(candidates=lambda state: [jaw, direct], last_candidate_diagnostics={},
                           table=object(), physics=object(), uncertainty=object(),
                           rng=np.random.default_rng(5))
    result = screened(self, SimpleNamespace(pending_choices=False), 10,
                      risk_top_k=2, risk_samples=2)
    assert result == [direct]
    record = jaw.tactics["policy_risk_screen"]
    assert record["successes"] == 2 and record["samples"] == 24
    assert record["decision_reason"] == "paired_clean_dominance"
    assert self.last_candidate_diagnostics["policy_risk_simulations"] <= 96


def test_default_mode_preserves_v3_nominal_jaw_screen():
    screened = load_policy_method(adaptive=False)
    jaw = candidate("jaw", 1.1, {"target_jaw_before_pot": True,
                                  "target_cushion_before_pot": True})
    direct = candidate("direct", 1.1)
    self = SimpleNamespace(candidates=lambda state: [jaw, direct], last_candidate_diagnostics={})
    assert screened(self, SimpleNamespace(pending_choices=False), 10,
                    risk_top_k=2, risk_samples=2, noise=False) == [direct]
    assert self.last_candidate_diagnostics["policy_nominal_jaw_rejected"] == 1


def test_default_mode_keeps_v3_defense_choice_without_adaptive_budget():
    screened = load_policy_method(adaptive=False, unsafe_defense=True)
    jaw = candidate("jaw", .2, {"target_jaw_before_pot": True,
                                 "target_cushion_before_pot": True})
    defense = candidate("safety", .1)
    defense.transition.points = 0
    defense.shot.intent = "safety"
    self = SimpleNamespace(candidates=lambda state: [jaw, defense], last_candidate_diagnostics={},
                           table=object(), physics=object(), uncertainty=object(),
                           rng=np.random.default_rng(5))
    assert screened(self, SimpleNamespace(pending_choices=False), 10,
                    risk_top_k=2, risk_samples=2) == [defense]
    assert "policy_risk_screen" not in defense.tactics
