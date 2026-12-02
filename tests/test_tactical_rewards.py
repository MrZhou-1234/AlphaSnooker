import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from snooker_ai import tactical_reward as reward
from snooker_ai.model import (
    Ball,
    Outcome,
    PhysicsConfig,
    Shot,
    State,
    TableConfig,
    UncertaintyConfig,
)
from snooker_ai.model_breaks import BreakLedger, ModelBreaks
from snooker_ai.rules import Transition
from snooker_ai.tactical_acceptance import PROTOCOL, actual_route, aggregate

T, P, U = TableConfig(), PhysicsConfig(), UncertaintyConfig()


def state():
    return State((Ball("cue", "white", 0.7, 1.0), Ball("red1", "red", 0.8, 1.6)))


@pytest.fixture
def simple_reward(monkeypatch):
    monkeypatch.setattr(
        reward, "table_opportunity", lambda *a: dict(opportunity=0.5, pending=False)
    )
    monkeypatch.setattr(reward, "difficulty_context", lambda *a: dict(difficulty=0.2))


def test_easy_miss_costs_more_than_hard(simple_reward, monkeypatch):
    s = state()
    tr = Transition(replace(s, player=1), 0, 0, (), False)
    shot = Shot(90, 1.0, target_id="red1", pocket_id="rt", intent="attack")
    terms = []
    for d in (0.05, 0.8):
        monkeypatch.setattr(reward, "difficulty_context", lambda *a, d=d: dict(difficulty=d))
        terms.append(reward.compute_reward(s, tr, shot, T, P, U, 0.995)[1]["components"]["miss"])
    assert terms[0] < terms[1] < 0


def test_safety_is_not_an_attack_miss(simple_reward):
    s = state()
    tr = Transition(replace(s, player=1), 0, 0, (), False)
    detail = reward.compute_reward(
        s, tr, Shot(90, 0.5, target_id="red1", intent="safety"), T, P, U, 0.995
    )[1]
    assert detail["components"]["miss"] == 0


def test_only_positive_physical_reply_evidence_receives_concession_penalty(simple_reward):
    s = state()
    tr = Transition(replace(s, player=1), 0, 0, (), False)
    shot = Shot(90, .5, target_id="red1", intent="safety")
    unresolved = reward.compute_reward(
        s, tr, shot, T, P, U, .995, safety_detail={"physical_reply": {"scoring": None}}
    )[1]
    scored = reward.compute_reward(
        s, tr, shot, T, P, U, .995, safety_detail={"physical_reply": {"scoring": True}}
    )[1]
    assert unresolved["components"]["verified_concession"] == 0
    assert scored["components"]["verified_concession"] < 0


def test_realized_reply_reward_is_for_the_scoring_seat(simple_reward):
    s = state()
    scoring = Transition(replace(s, scores=(1, 0)), 1, 0, (), True)
    foul = Transition(replace(s, player=1), 1, 4, ("wrong_ball_potted",), False)
    shot = Shot(90, .5, target_id="red1")
    for tr, expected in ((scoring, True), (foul, False)):
        detail = reward.compute_reward(s, tr, shot, T, P, U, .995, reply_to_defense=True)[1]
        assert (detail["components"]["realized_reply_concession"] > 0) == expected


def test_legacy_profile_is_an_exact_reward_control():
    from snooker_ai.breakoff import opening_shaping
    from snooker_ai.strategy import frame_potential

    s = state()
    after = replace(s, player=1, scores=(3, 0))
    tr = Transition(after, 0, 0, (), False)
    total, _ = reward.compute_reward(
        s, tr, Shot(90, 0.5), T, P, U, 0.995, reward.RewardConfig(profile="legacy")
    )
    expected = (
        0.995 * frame_potential(after, 0)
        - frame_potential(s, 0)
        + opening_shaping(s, after, T, P, U, 0.995)
    )
    assert total == pytest.approx(expected)


def test_foul_never_earns_pot_bonus(simple_reward):
    s = state()
    tr = Transition(replace(s, player=1), 1, 7, ("wrong_ball_potted",), False)
    total, detail = reward.compute_reward(
        s, tr, Shot(90, 1.0, target_id="red1", pocket_id="rt"), T, P, U, 0.995
    )
    assert total < 0 and detail["components"]["pot"] == 0


def test_potted_red_positive_even_with_bad_position(simple_reward, monkeypatch):
    s = state()
    monkeypatch.setattr(
        reward,
        "table_opportunity",
        lambda st, *a: dict(opportunity=1.0 if st is s else 0.0, pending=False),
    )
    after = replace(s, scores=(1, 0), break_points=1)
    tr = Transition(after, 1, 0, (), True)
    total, detail = reward.compute_reward(
        s, tr, Shot(90, 1.0, target_id="red1", pocket_id="rt"), T, P, U, 0.995
    )
    assert total > 0
    assert detail["components"]["continuation"] <= 0.01
    assert total == pytest.approx(sum(detail["components"].values()))


def test_terminal_loss_not_overridden_by_pot_floor(simple_reward):
    s = state()
    tr = Transition(replace(s, phase="finished", scores=(1, 20), winner=1), 1, 0, (), False)
    assert (
        reward.compute_reward(
            s, tr, Shot(90, 1.0, target_id="red1", pocket_id="rt"), T, P, U, 0.995
        )[0]
        < 0
    )


def test_two_way_requires_observed_miss_branch(simple_reward):
    s = state()
    tr = Transition(replace(s, scores=(1, 0)), 1, 0, (), True)
    shot = Shot(90, 0.6, target_id="red1", pocket_id="rt")
    for n in (0, 2):
        detail = reward.compute_reward(
            s,
            tr,
            shot,
            T,
            P,
            U,
            0.995,
            branches=dict(two_way_supported=True, legal_misses=n, miss_opponent_attack_prior=0.1),
        )[1]
        assert (detail["components"]["two_way"] > 0) == (n > 0)


def test_safety_potential_signed_cycle_telescopes(monkeypatch):
    a, b = state(), replace(state(), player=1, stroke=1)
    monkeypatch.setattr(
        reward,
        "table_opportunity",
        lambda s, *args: dict(opportunity=0.8 if s.player == 0 else 0.1, pending=False),
    )
    shot = Shot(90, 0.4, target_id="red1", intent="safety")
    r1 = reward.compute_reward(a, Transition(b, 0, 0, (), False), shot, T, P, U, 1.0)[1][
        "components"
    ]["position_potential"]
    r2 = reward.compute_reward(b, Transition(a, 0, 0, (), False), shot, T, P, U, 1.0)[1][
        "components"
    ]["position_potential"]
    assert r1 - r2 == pytest.approx(0)  # second acting seat's reward changes sign


def test_potential_also_telescopes_through_referee_choices(monkeypatch):
    a = state()
    b = replace(a, player=1, pending_choices=("accept",))
    c = replace(a, player=1, stroke=2)
    monkeypatch.setattr(
        reward,
        "table_opportunity",
        lambda s, *args: dict(
            opportunity=0.8 if s.player == 0 else 0.1, pending=bool(s.pending_choices)
        ),
    )
    physical = Shot(90, 0.4, target_id="red1", intent="safety")
    decision = Shot(0, 0, decision="accept")
    terms = []
    for before, after, shot in ((a, b, physical), (b, c, decision), (c, a, physical)):
        terms.append(
            reward.compute_reward(before, Transition(after, 0, 0, (), False), shot, T, P, U, 1.0)[
                1
            ]["components"]["position_potential"]
        )
    assert terms[0] - terms[1] - terms[2] == pytest.approx(0)


def test_nearest_visible_excludes_hidden_near_ball(monkeypatch):
    from snooker_ai import geometry, snookers, tactics

    s = State(
        (
            Ball("cue", "white", 0.8, 0.5),
            Ball("red1", "red", 0.8, 0.8),
            Ball("red2", "red", 0.8, 2.0),
        )
    )
    monkeypatch.setattr(geometry, "path_clear", lambda st, a, b, ignored, r: "red2" in ignored)
    monkeypatch.setattr(tactics, "pocket_difficulties", lambda *a: ())
    monkeypatch.setattr(snookers, "snooker_assessment", lambda *a: SimpleNamespace(snookered=False))
    reward.table_opportunity.cache_clear()
    result = reward.table_opportunity(s, T, P, U)
    assert result["visible_count"] == 1
    assert result["nearest_visible_distance_m"] == pytest.approx(1.5)
    reward.table_opportunity.cache_clear()


def test_blocked_nearest_pocket_is_not_exposure(monkeypatch):
    from snooker_ai import tactics

    s = state()
    rows = [
        dict(
            target_id="red1",
            direct_route_available=False,
            success_prior=1.0,
            object_distance_m=0.01,
        ),
        dict(
            target_id="red1", direct_route_available=True, success_prior=0.2, object_distance_m=1.5
        ),
    ]
    monkeypatch.setattr(tactics, "pocket_difficulties", lambda *a: rows)
    reward.table_opportunity.cache_clear()
    assert reward.table_opportunity(s, T, P, U)["feasible_pocket_exposure"] < 0.03
    reward.table_opportunity.cache_clear()


def test_free_stance_not_mistaken_for_back_obstruction():
    shot = Shot(90, 0.6, elevation_deg=1, target_id="red1", pocket_id="rt")
    f = reward.difficulty_context(state(), shot, None, T, P)["features"]
    assert f["back_clearance_m"] > 0.1 and f["restricted"] < 0.01


def observe(
    tracker,
    points,
    *,
    seat=0,
    learner=True,
    end=False,
    episode=1,
    sha="abc",
    terminal=False,
    truncated=False,
):
    tracker.observe_info(
        dict(
            is_stroke=True,
            episode=episode,
            player_before=seat,
            learning_action=learner,
            opponent_sha256=sha,
            break_points=points,
            visit_ended=end,
        ),
        terminal,
        truncated,
        update=10,
    )


def test_model_identity_does_not_mix_opponent_and_zero_visits(tmp_path):
    m = ModelBreaks()
    observe(m, 8)
    observe(m, 0, end=True)
    observe(m, 40, seat=1, learner=False)
    observe(m, 0, seat=1, learner=False, end=True)
    observe(m, 0, end=True)
    ledger = BreakLedger(tmp_path, 10)
    r = ledger.record([m])["model_breaks"]
    assert r["learner"]["mean_break"] == 8
    assert r["learner"]["mean_all_visits"] == 4
    assert r["opponent:abc"]["mean_break"] == 40


def test_break_crosses_update_and_cumulative_resumes(tmp_path):
    m = ModelBreaks()
    ledger = BreakLedger(tmp_path, 10)
    observe(m, 40)
    assert ledger.record([m])["model_breaks"]["learner"]["breaks"] == 0
    observe(m, 50)
    observe(m, 0, end=True)
    first = ledger.record([m])
    (tmp_path / "metrics.jsonl").write_text(json.dumps(dict(update=12, **first)) + "\n")
    resumed = BreakLedger(tmp_path, 12)
    m = ModelBreaks()
    observe(m, 8, terminal=True)
    second = resumed.record([m])["model_breaks_cumulative"]["learner"]
    assert second["max_break"] == 50
    assert second["breaks"] == 2 and second["mean_break"] == 29


def test_reset_never_completes_active_break():
    m = ModelBreaks()
    observe(m, 50)
    observe(m, 8, episode=2, terminal=True)
    r = m.drain()["learner"]
    assert r["aborted_breaks"] == 1 and r["breaks"] == 1 and r["max_break"] == 8


def test_event_bank_does_not_include_jaw_only():
    events = [
        dict(type="ball_ball", time=0.1, ids=["cue", "red1"]),
        dict(type="ball_circular_cushion", time=0.3, ids=["red1", "jaw"]),
        dict(type="ball_pocket", time=0.4, ids=["red1", "rb"]),
    ]
    assert actual_route(Outcome({}, events=events), "red1")["family"] == "jaw"
    events.insert(1, dict(type="ball_linear_cushion", time=0.2, ids=["red1", "left"]))
    assert actual_route(Outcome({}, events=events), "red1")["family"] == "bank"


def record(key, rows, group="direct:easy:free"):
    return dict(
        case_id=key,
        validation=dict(
            samples=len(rows),
            executions=rows,
            stratum=dict(
                protocol=PROTOCOL,
                selected_attack=True,
                groups=[group],
                planned_route=dict(family="direct"),
                difficulty_band="easy",
                stance="free",
                distance_band="short",
                cut_band="small",
                nominated_pocket="rb",
            ),
        ),
    )


def test_acceptance_counts_misses_and_errors_in_denominator():
    rows = [
        dict(
            sample=i,
            scored_legally=i == 0,
            simulation_error="failure" if i == 1 else None,
            actual_route=dict(family="direct" if i == 0 else "no-contact"),
        )
        for i in range(4)
    ]
    result = aggregate([record("a", rows), record("b", rows)], min_cases=2, min_samples=4)
    r = result["groups"]["direct:easy:free"]
    assert r["success_rate"] == 0.25 and r["status"] == "failed"
    assert not result["training_ready"] and result["simulation_errors"] == 2


def test_missing_strata_never_pass_and_cases_not_rollouts():
    rows = [dict(sample=i, scored_legally=True) for i in range(100)]
    result = aggregate([record("a", rows)], min_cases=30, min_samples=32)
    assert result["groups"]["direct:easy:free"]["status"] == "insufficient"
    assert result["groups"]["bank:corner"]["status"] == "insufficient"
    assert not result["training_ready"]


def test_perfect_small_sample_has_nonzero_uncertainty():
    rows = [dict(sample=i, scored_legally=True) for i in range(4)]
    r = aggregate([record("a", rows), record("b", rows)], min_cases=2, min_samples=4)
    assert r["groups"]["direct:easy:free"]["success_interval95"][0] < 0.9


def test_long_break_progress_prefers_one_sustained_visit(simple_reward):
    shot = Shot(90, 1.0, target_id="red1", pocket_id="rt", intent="attack")
    s = state()
    values = []
    for previous in (0, 80):
        s = replace(s, break_points=previous)
        tr = Transition(replace(s, break_points=previous + 7), 7, 0, (), True)
        values.append(
            reward.compute_reward(s, tr, shot, T, P, U, 0.995)[1]["components"]["break_progress"]
        )
    assert values[1] > values[0] > 0


def test_duplicate_cases_are_not_independent():
    r = record("a", [dict(sample=0, scored_legally=True)])
    with pytest.raises(ValueError, match="unique"):
        aggregate([r, r], min_cases=2, min_samples=1)


def test_cushion_attack_family_obeys_real_cue_clearance():
    from snooker_ai.cueing import assess_cueing
    from snooker_ai.cushion_shots import cushion_attack_shots

    s = State((Ball("cue", "white", P.radius + 0.002, 1.2), Ball("red1", "red", 0.8, 2.0)))
    shots = cushion_attack_shots(s, T, P)
    assert shots and all(shot.intent == "attack" for shot in shots)
    assert all(assess_cueing(s, shot, T, P).feasible for shot in shots)
    assert all(shot.elevation_deg <= P.max_elevation_deg for shot in shots)


def test_rare_attack_encouragement_requires_poor_known_defenses(monkeypatch):
    from snooker_ai import tactical_policy

    s = state()
    after = replace(s, player=1)
    shot = Shot(90, 1.0, target_id="red1", pocket_id="rt", intent="attack")
    hard = SimpleNamespace(
        shot=shot,
        outcome=Outcome({}),
        transition=Transition(s, 1, 0, (), True),
        value=1.0,
        tactics={},
    )
    defense = SimpleNamespace(
        shot=replace(shot, pocket_id=None, intent="safety"),
        outcome=Outcome({}),
        transition=Transition(after, 0, 0, (), False),
        value=1.0,
        tactics={"defense": {"opponent_attack_prior": 0.9}},
    )
    monkeypatch.setattr(tactical_policy, "simple_attack", lambda *a: False)
    monkeypatch.setattr(
        tactical_policy,
        "difficulty_context",
        lambda *a: dict(
            difficulty=0.8,
            features=dict(stance="back_obstruction", cut_angle_deg=60, cue_distance_m=2.0),
        ),
    )
    planner = SimpleNamespace(table=T, physics=P)
    tactical_policy.apply_difficulty_preferences(planner, s, [hard])
    assert not hard.tactics["difficulty_preference"]["conditional_hard_attack_exploration"]
    tactical_policy.apply_difficulty_preferences(planner, s, [hard, defense])
    assert hard.tactics["difficulty_preference"]["conditional_hard_attack_exploration"]


def test_model_ledger_ignores_future_rows_when_resuming_older_checkpoint(tmp_path):
    (tmp_path / "metrics.jsonl").write_text(
        json.dumps(dict(update=999, model_breaks_cumulative={"learner": {"max_break": 147}}))
    )
    assert BreakLedger(tmp_path, 10).cumulative == {}


@pytest.mark.parametrize(
    "kwargs", [dict(profile="invalid"), dict(miss_weight=-1), dict(pot_bonus=float("nan"))]
)
def test_reward_config_rejects_bad_coefficients(kwargs):
    with pytest.raises(ValueError):
        reward.RewardConfig(**kwargs)
