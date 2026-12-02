import math
from dataclasses import replace
from types import SimpleNamespace

import pytest

from snooker_ai import match_metrics as m
from snooker_ai.model import (
    Ball,
    Outcome,
    PhysicsConfig,
    Shot,
    State,
    TableConfig,
    UncertaintyConfig,
)


def state(player=0):
    return State((Ball("cue", "white", .4, .4), Ball("red1", "red", .4, 2.2288)), player=player)


def measure(shot, *, after=None, points=0, foul=0, executed=None, potted=(), reply_simulator=None):
    before = state()
    return m.stroke_metrics(before, shot, executed or shot, Outcome({}, potted=potted),
        SimpleNamespace(state=after or state(1), points=points, foul_points=foul),
        TableConfig(), PhysicsConfig(), UncertaintyConfig(), reply_simulator=reply_simulator)


@pytest.mark.parametrize("grade,snookered,foul,expected", [
    ("high_quality", False, 0, (1, 1, 0)), ("high_quality", True, 0, (1, 1, 1)),
    ("containing", False, 0, (1, 0, 0)), ("attack_left", False, 0, (1, 0, 0)),
    ("high_quality", True, 4, (0, 0, 0)), ("attack_left", True, 0, (1, 0, 1)),
])
def test_safety_uses_actual_reply_and_common_denominator(monkeypatch, grade, snookered, foul, expected):
    actual = state(1)
    seen = []
    def reply(s, *args, **kwargs):
        seen.append(s)
        return dict(defense_grade=grade, opponent_snookered=snookered)
    monkeypatch.setattr(m, "assess_reply", reply)
    d = measure(Shot(90, 1, target_id="red1", intent="safety"), after=actual, foul=foul)
    c = d["counts"]
    assert c["defensive_strokes"] == 1
    assert (c["safety_legal"], c["safety_successes"], c["snooker_successes"]) == expected
    assert seen == ([] if foul else [actual])


@pytest.mark.parametrize("intent", ["safety", "escape", "multi_escape", "contain", "snooker", "deny_snooker"])
def test_all_defensive_intents_include_failed_attempts(intent):
    c = measure(Shot(90, 1, target_id="red1", intent=intent), foul=4)["counts"]
    assert c["defensive_strokes"] == 1 and c["safety_legal"] == c["safety_successes"] == 0


def test_no_opponent_when_defender_keeps_turn():
    c = measure(Shot(90, 1, target_id="red1", intent="safety"), after=state(0), points=1, potted=("red1",))["counts"]
    assert c["safety_legal"] == 1 and c["safety_successes"] == c["snooker_successes"] == 0


def test_unresolved_reply_is_not_reported_as_success():
    c = measure(Shot(90, 1, target_id="red1", intent="safety"), after=replace(state(1), cue_in_hand=True))["counts"]
    assert c["safety_unassessed"] == 1 and c["safety_successes"] == 0


@pytest.mark.parametrize("distance,is_long", [(1.8287, False), (1.8288, True), (1.8289, True)])
@pytest.mark.parametrize("scored,foul", [(False, 0), (True, 0), (True, 4)])
def test_long_pot_boundary_and_foul_miss_denominators(distance, is_long, scored, foul):
    shot = Shot(90, 1, target_id="red1", pocket_id="rt", intent="attack", cue_position=(.4, 2.2288-distance))
    c = measure(shot, points=int(scored), foul=foul, potted=("red1",) if scored else ())["counts"]
    assert c["attack_strokes"] == 1
    assert c["attack_pots"] == int(scored and not foul)
    assert c["long_pot_attempts"] == int(is_long)
    assert c["long_pot_successes"] == int(is_long and scored and not foul)


def test_in_hand_distance_uses_executed_placement():
    nominal = Shot(90, 1, target_id="red1", pocket_id="rt", intent="attack", cue_position=(.4, 1.7))
    actual = replace(nominal, cue_position=(.4, .4))
    assert measure(nominal, executed=actual)["counts"]["long_pot_attempts"] == 1


def test_combination_pot_need_not_pot_first_target():
    shot = Shot(90, 1, target_id="red1", pocket_id="rt", intent="plant")
    assert measure(shot, points=1, potted=("red2",))["counts"]["attack_pots"] == 1


def test_referee_decisions_and_worker_recoveries_are_excluded():
    shot = Shot(90, 1, target_id="red1", decision="accept")
    detail = measure(shot)
    assert not any(detail["counts"].values())
    tracker = m.TrainingShotMetrics()
    tracker.observe({"shot_metrics": {"counts": {"attack_strokes": 5}}, "worker_recovered": True})
    assert tracker.report()["attack_strokes"] == 0


def test_empty_rates_are_null_and_roles_stay_separate():
    tracker = m.TrainingShotMetrics()
    assert tracker.report()["safety_success_rate"] is None
    tracker.observe({"shot_metrics": {"counts": {"defensive_strokes": 1, "safety_successes": 1}}})
    tracker.observe({"shot_metrics": {"counts": {"defensive_strokes": 9}}, "learning_action": False})
    assert tracker.report()["safety_success_rate"] == 1
    assert tracker.report()["shot_statistics_by_role"]["opponent"]["safety_success_rate"] == 0


def test_realized_reply_is_counted_for_the_preceding_defender():
    tracker = m.TrainingShotMetrics()
    tracker.observe({"learning_action": False,
                     "realized_safety_reply": {"defender_learning": True, "scored": True}})
    tracker.observe({"learning_action": False,
                     "realized_safety_reply": {"defender_learning": True, "scored": False}})
    assert tracker.report()["safety_reply_concession_rate"] == .5


def test_parallel_aggregation_weights_counts_and_rejects_missing_legacy():
    a = m.report_counts({"defensive_strokes": 1, "safety_successes": 1})
    b = m.report_counts({"defensive_strokes": 9})
    merged = m.aggregate_reports([a, b])
    assert merged["safety_success_rate"] == .1
    assert m.aggregate_reports([a, None]) is None
    paired = m.pair_fields([merged, b])
    assert paired["a_b_safety_success_rates"] == [.1, 0]
    assert m.pair_fields([None, None])["shot_metrics_available"] is False


def test_blocked_and_hard_routes_are_not_easy(monkeypatch):
    base = dict(direct_route_available=True, cue_distance_m=.6, object_distance_m=.6,
                cut_cos=1., cueing_multiplier=1.)
    for updates in (dict(direct_route_available=False), dict(cut_cos=.5),
                    dict(cue_distance_m=1.5), dict(cueing_multiplier=2.)):
        monkeypatch.setattr("snooker_ai.tactics.pocket_difficulties", lambda *a, u=updates: [{**base, **u}])
        assert not m.has_easy_direct_pot(state(), TableConfig(), PhysicsConfig(), UncertaintyConfig())
    monkeypatch.setattr("snooker_ai.tactics.pocket_difficulties", lambda *a: [base])
    assert m.has_easy_direct_pot(state(), TableConfig(), PhysicsConfig(), UncertaintyConfig())


def test_real_geometry_distinguishes_open_pot_and_snooker():
    easy = State((Ball("cue", "white", .5, 2.3), Ball("red1", "red", .9, 2.9)), player=1)
    hidden = State((Ball("cue", "white", .9, .7), Ball("red1", "red", .9, 2.5),
                    Ball("black", "black", .9, 1.0)), player=1)
    t, p, u = TableConfig(), PhysicsConfig(), UncertaintyConfig()
    assert m.has_easy_direct_pot(easy, t, p, u)
    assert not m.has_easy_direct_pot(hidden, t, p, u)
    shot = Shot(90, 1, target_id="red1", intent="safety")
    assert measure(shot, after=easy)["counts"]["safety_successes"] == 0
    result = measure(shot, after=hidden)
    assert result["counts"]["safety_successes"] == result["counts"]["snooker_successes"] == 1


def test_long_open_pot_outside_old_easy_gate_is_a_verified_concession():
    from snooker_ai.physics import PooltoolSimulator

    after = State((Ball("cue", "white", 1.57, 2.4), Ball("red1", "red", .37, .55)), player=1)
    t, p, u = TableConfig(), PhysicsConfig(), UncertaintyConfig()
    assert not m.has_easy_direct_pot(after, t, p, u)
    shot = Shot(90, 1, target_id="red1", intent="safety")
    data = measure(shot, after=after, reply_simulator=PooltoolSimulator(t, p))
    assert data["physical_reply"]["scoring"] and data["physical_reply"]["attempts"] <= 2
    assert data["defense_grade"] == "attack_left" and data["counts"]["safety_successes"] == 0


@pytest.mark.parametrize("cue,pocket,cut,restriction,available,expected", [
    (.85, .55, 34, 1, True, True),
    (.85, .55, 39, 1, True, False),
    (.18, 2., 24, 1, True, True),
    (.24, 2., 24, 1, True, False),
    (2., .08, 57, 1, True, True),
    (2., .47, 57, 1, True, False),
    (2., .47, 35, 1, True, True),
    (2., .51, 30, 1, True, False),
    (2., .08, 45, 1.9, True, False),
    (2., .08, 45, 1, False, False),
])
def test_easy_reply_accounts_for_close_contact_and_near_pocket_cone(
    monkeypatch, cue, pocket, cut, restriction, available, expected,
):
    row = dict(target_id="red1", pocket_id="rt", cue_center_distance_m=cue,
               cue_distance_m=cue-.05, object_distance_m=pocket,
               cut_cos=math.cos(math.radians(cut)), direct_route_available=available,
               cueing_multiplier=.8, cueing_restriction=restriction)
    monkeypatch.setattr("snooker_ai.tactics.pocket_difficulties", lambda *a: [row])
    assert m.has_easy_direct_pot(state(1), TableConfig(), PhysicsConfig(), UncertaintyConfig()) is expected


def test_tags_keep_base_intent_and_use_actual_results():
    attack = Shot(90, 1, target_id="red1", intent="attack")
    assert measure(attack)["labels"] == [
        {"kind": "attack", "success": False}, {"kind": "long pot", "success": False},
    ]
    short = replace(attack, cue_position=(.4, 1.0))
    assert measure(short, points=1, potted=("red1",))["labels"] == [{"kind": "attack", "success": True}]
    missed_snooker = replace(attack, intent="snooker")
    assert measure(missed_snooker, foul=4)["labels"] == [
        {"kind": "safety", "success": False}, {"kind": "snooker", "success": False},
    ]
    hidden = State((Ball("cue", "white", .9, .7), Ball("red1", "red", .9, 2.5),
                    Ball("brown", "brown", .9, 1.0)), player=1)
    safety = replace(attack, intent="safety")
    assert measure(safety, after=hidden)["labels"] == [
        {"kind": "safety", "success": True}, {"kind": "snooker", "success": True},
    ]
    assert measure(safety, after=replace(state(1), cue_in_hand=True))["labels"] == [
        {"kind": "safety", "success": None},
    ]


def test_safety_gate_keeps_attack_and_handles_no_safe_alternative():
    from snooker_ai.safety import prefer_no_leak

    def candidate(intent, easy, foul=0):
        return SimpleNamespace(shot=Shot(90, 1, intent=intent),
                               transition=SimpleNamespace(points=0, foul_points=foul),
                               tactics={"defense": {"opponent_easy_direct_pot": easy}})

    leaky, safe, attack = candidate("safety", True), candidate("snooker", False), candidate("attack", True)
    assert prefer_no_leak([leaky, safe, attack]) == [safe, attack]
    assert prefer_no_leak([leaky, attack]) == [leaky, attack]
    assert prefer_no_leak([leaky, candidate("safety", False, foul=4)])[0] is leaky
