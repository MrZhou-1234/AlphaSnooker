import copy
from dataclasses import asdict, replace
from types import SimpleNamespace as NS
import numpy as np
import pytest
from snooker_ai import (
    runtime_calibration as rc,
    difficulty_calibration as dc,
    physics_probe as probe,
)
from snooker_ai.model import (
    Ball,
    State,
    Shot,
    TableConfig,
    PhysicsConfig,
    UncertaintyConfig,
    SearchConfig,
)
from snooker_ai.shot_difficulty import estimate_shot_difficulty

T, P, U = TableConfig(), PhysicsConfig(), UncertaintyConfig()


def fixture():
    s = State((Ball("cue", "white", 0.8, 1), Ball("red1", "red", 1, 1.5)))
    shot = Shot(70, 1, target_id="red1", pocket_id="rc", intent="attack")
    d = dc.make_domain(T, P, U)
    f = estimate_shot_difficulty(s, shot, T, P)
    r = dc.nominal_row("case", "action", "legal_pot", f, shot, d)
    r["runtime_context"] = rc.context(
        s, shot, T, P, {"points": 1, "foul_points": 0, "first_contacts": ["red1"]}
    )
    r["physics_probe"] = {
        "schema": probe.PROBE_SCHEMA,
        "samples": 16,
        "contact": 16,
        "score": 12,
        "errors": 0,
        "seed": probe.PROBE_SEED,
    }
    return s, shot, r


def test_circular_jaw_is_not_hidden_by_legacy_all_cushion_bank_flag():
    _, _, row = fixture()
    row["route"] = {
        "target_cushion_count": 1,
        "target_cushion_before_pot": True,
        "target_jaw_before_pot": True,
    }
    assert rc.regime(row) == "jaw"
    row["route"]["target_rail_before_pot"] = True
    assert rc.regime(row) == "bank"


def test_feature_probe_stream_and_cache_are_independent_from_execution_labels(monkeypatch):
    from snooker_ai import difficulty_data

    s, shot, _ = fixture()
    calls = []
    probe._counts.cache_clear()

    def trial(state, shot, t, p, u, seed, group, index):
        calls.append((seed, index))
        return {
            "simulation_error": False,
            "first_contacts": ["red1"] if index % 2 == 0 else [],
            "points": int(index % 4 == 0),
            "foul_points": 0 if index % 2 == 0 else 4,
        }

    monkeypatch.setattr(difficulty_data, "_trial", trial)
    first = probe.observe(s, shot, T, P, U)
    second = probe.observe(s, shot, T, P, U)
    assert first["contact"] == 8 and first["score"] == 4 and probe.validate(first)
    assert calls == [(probe.PROBE_SEED, i) for i in range(16)]
    assert first["simulations_performed"] == 16 and second["simulations_performed"] == 0
    probe._counts.cache_clear()


def test_calibration_predictors_ignore_target_labels_and_evaluation_tags():
    _, _, row = fixture()
    before = rc.vector(row)
    row["execution"] = {"simulation_error": True}
    row["setup_tags"] = ["full", "jaw-sensitive"]
    np.testing.assert_array_equal(before, rc.vector(row))
    row["physics_probe"]["score"] = 0
    assert not np.array_equal(before, rc.vector(row))


def test_contact_stroke_is_a_valid_any_legal_score_query_without_a_named_pocket():
    from snooker_ai.calibration_collection import choose_nominees

    c = NS(shot=Shot(80, 1, target_id="red1", intent="escape"), value=1)
    assert choose_nominees([c], [c]) == [c]
    _, _, row = fixture()
    row["shot"] = asdict(c.shot)
    row["execution"] = {
        "simulation_error": False,
        "first_contacts": ["red1"],
        "points": 1,
        "foul_points": 0,
    }
    assert dc._label(row) == 1


def test_missing_or_invalid_physics_probe_cannot_claim_runtime_support(monkeypatch):
    _, _, row = fixture()
    monkeypatch.setattr(rc, "raw", lambda m, x: 0.0)
    model = {
        "ranges": [[-100, 100]] * len(rc.FEATURE_NAMES),
        "regimes": ["open"],
        "platt_scale": 1,
        "platt_bias": 0,
        "probe_protocol": probe.PROBE_SCHEMA,
        "control_limits": {"max_cue_speed": 5, "max_tip_offset": 0.65, "max_elevation_deg": 20},
    }
    assert rc.infer(model, row) == (0.5, True)
    invalid = copy.deepcopy(row)
    invalid.pop("physics_probe")
    assert rc.infer(model, invalid)[1] is False
    invalid = copy.deepcopy(row)
    invalid["shot"]["cue_speed_mps"] = 5.1
    assert rc.infer(model, invalid)[1] is False


def test_hand_priority_does_not_keep_weaker_variants_of_the_same_target_and_pocket():
    from snooker_ai.placement import prefer_in_hand_attacks

    s, _, _ = fixture()
    s = replace(s, cue_in_hand=True)

    def candidate(speed, score):
        return NS(
            shot=Shot(80, speed, target_id="red1", pocket_id="rc", cue_position=(0.8, 0.5)),
            transition=NS(points=1, foul_points=0),
            value=1,
            tactics={
                "pocket_difficulty": {"direct_route_available": True, "success_prior": 0.9},
                "execution_screen": {
                    "samples": 128,
                    "foul": 0,
                    "simulation_error": 0,
                    "legal_score": score,
                },
            },
        )

    weak, strong = candidate(1, 0.55), candidate(1.2, 0.95)
    assert prefer_in_hand_attacks([weak, strong], s, T, P) == [strong]


def test_hand_confirmation_uses_an_independent_stream_and_excludes_observed_fouls(monkeypatch):
    from snooker_ai import placement, candidate_risk

    s, _, _ = fixture()
    s = replace(s, cue_in_hand=True)
    calls = []

    def candidate(phi):
        return NS(
            shot=Shot(phi, 1, target_id="red1", pocket_id="rc", cue_position=(0.8, 0.5)),
            transition=NS(points=1, foul_points=0),
            value=1,
            tactics={"pocket_difficulty": {"direct_route_available": True, "success_prior": 0.9}},
        )

    risky, safe = candidate(80), candidate(82)

    def assess(state, action, *args, samples, seed, **kwargs):
        calls.append((samples, seed))
        foul = 0.04 if samples == 128 and action.phi_deg == 80 else 0
        return {
            "samples": samples,
            "foul": foul,
            "simulation_error": 0,
            "legal_score": 1 - foul,
            "legal_any": 1 - foul,
        }

    monkeypatch.setattr(candidate_risk, "assess_candidate", assess)
    planner = NS(
        search=replace(SearchConfig(), in_hand_assess_samples=32),
        table=T,
        physics=P,
        uncertainty=U,
        last_candidate_diagnostics={},
    )
    assert placement.ensure_hand_evidence(planner, s, [risky, safe]) == [safe]
    assert {seed for n, seed in calls if n == 32}.isdisjoint(
        {seed for n, seed in calls if n == 128}
    )


def test_strict_hand_gate_preserves_absolute_98_percent_and_score_requirement():
    from snooker_ai.calibration_release import strict_hand_gate

    good = {
        "cases": 40,
        "legal_rate": 0.99,
        "score_rate": 0.8,
        "worst_case_foul_rate": 0.1,
        "simulation_error_rate": 0,
    }
    assert strict_hand_gate(good)["passed"]
    assert not strict_hand_gate({**good, "legal_rate": 0.9799})["passed"]
    assert not strict_hand_gate({**good, "score_rate": 0.69})["passed"]
    assert not strict_hand_gate({**good, "cases": 12})["passed"]


def test_two_cohort_release_rejects_shared_geometry_or_different_model(tmp_path):
    import hashlib, json
    from snooker_ai.calibration_release import combine
    from snooker_ai.selection_identity import candidate_source_identity

    model = tmp_path / "model.json"
    model.write_text(json.dumps({"development_groups": ["dev"]}))
    identity = hashlib.sha256(model.read_bytes()).hexdigest()
    roots = [tmp_path / "a", tmp_path / "b"]
    report = {
        "ready": True,
        "reasons": [],
        "model_sha256": identity,
        "candidate_source_identity": candidate_source_identity(),
        "geometry_groups": ["same-blind-case"],
    }
    for root in roots:
        root.mkdir()
        (root / "report.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="geometry overlaps"):
        combine(roots, model, tmp_path / "overlap")
    report["model_sha256"] = "changed"
    (roots[1] / "report.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="different frozen model"):
        combine(roots, model, tmp_path / "swapped")


def test_unused_optional_backend_does_not_change_active_pooltool_domain():
    domain = dc.make_domain(T, P, U)
    changed = copy.deepcopy(domain)
    changed["dependency_versions"]["mujoco"] = "extra-unused-installation"
    assert rc.physical_signature(domain) == rc.physical_signature(changed)
    changed["dependency_versions"]["pooltool-billiards"] = "different-active-version"
    assert rc.physical_signature(domain) != rc.physical_signature(changed)


def test_active_backend_and_active_numerical_library_changes_still_invalidate_domain():
    domain = dc.make_domain(T, P, U)
    for field in ("numpy", "scipy"):
        changed = copy.deepcopy(domain)
        changed["dependency_versions"][field] = "different"
        assert rc.physical_signature(domain) != rc.physical_signature(changed)
    changed = copy.deepcopy(domain)
    changed["physics"]["backend"] = "mujoco"
    assert rc.physical_signature(domain) != rc.physical_signature(changed)


def test_mujoco_domain_keeps_pooltool_geometry_dependency_bound():
    domain = dc.make_domain(T, replace(P, backend="mujoco"), U)
    changed = copy.deepcopy(domain)
    changed["dependency_versions"]["pooltool-billiards"] = "different-geometry-version"
    assert rc.physical_signature(domain) != rc.physical_signature(changed)
