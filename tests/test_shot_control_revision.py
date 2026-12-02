import json
import math
from collections import Counter
from dataclasses import asdict, replace
from types import SimpleNamespace as NS

import numpy as np

from snooker_ai.cueing import assess_cueing, execution_noise_multiplier, make_executable
from snooker_ai.escape_control import (
    assess_retry_sequence,
    escape_quality,
    matching_attempts,
    prefer_escapes,
    retry_seeds,
)
from snooker_ai.geometry import path_clear
from snooker_ai.model import (
    Ball,
    COLOURS,
    EscapeAttempt,
    Outcome,
    PhysicsConfig,
    SearchConfig,
    Shot,
    State,
    TableConfig,
    UncertaintyConfig,
)
from snooker_ai.placement import placement_options, prefer_in_hand_attacks
from snooker_ai.rules import adjudicate, free_position, in_hand_positions, resolve_decision
from snooker_ai.shot_feedback import attack_corrections, diagnose_shot, position_key

T, P = TableConfig(), PhysicsConfig()


def state():
    return State((Ball("cue", "white", 0.5, T.length / 2), Ball("red1", "red", 1.0, T.length / 2)))


def hit_outcome(final=(1.3, T.length / 2), velocity=(0.5, 0, 0)):
    y = T.length / 2
    return Outcome(
        {"cue": (0.94, y), "red1": final},
        first_contacts=("red1",),
        duration=1,
        events=[
            {
                "type": "ball_ball",
                "time": 0.2,
                "ids": ["cue", "red1"],
                "balls": {
                    "cue": {"position_m": [0.9475, y, 0], "velocity_before_mps": [1, 0, 0]},
                    "red1": {"position_m": [1, y, 0], "velocity_after_mps": list(velocity)},
                },
            }
        ],
    )


def test_free_stance_actuator_noise_is_lower_and_world_noise_is_unchanged():
    s = state()
    shot = make_executable(s, Shot(0, 1, target_id="red1"), T, P)
    free = assess_cueing(s, shot, T, P)
    rail_state = replace(s, balls=(replace(s.cue, x=P.radius + 0.001), s.balls[1]))
    rail = assess_cueing(rail_state, shot, T, P)
    back = replace(s, balls=(*s.balls, Ball("blue", "blue", 0.4, T.length / 2)))
    restricted = assess_cueing(back, shot, T, P)
    u = UncertaintyConfig()
    assert free.stance == "free" and free.comfort > 0.9
    assert execution_noise_multiplier(free, u) < 0.7
    assert execution_noise_multiplier(rail, u) > execution_noise_multiplier(free, u)
    assert execution_noise_multiplier(restricted, u) > execution_noise_multiplier(free, u)
    assert execution_noise_multiplier(free, replace(u, difficulty_noise_gain=0)) == 1
    # Changing actuator posture does not shrink vision/table/cloth uncertainties.
    legacy = replace(u, free_stance_noise_scale=1)
    for name in (
        "position_std_m",
        "friction_relative_std",
        "restitution_std",
        "pocket_geometry_relative_std",
    ):
        assert getattr(u, name) == getattr(legacy, name)


def test_hand_placements_avoid_colour_corridors_and_include_adaptive_points():
    s = State(
        tuple(
            [Ball(c, c, *T.spots[c]) for c in COLOURS]
            + [Ball("cue", "white", 0.75, 0.45), Ball("red1", "red", 1.15, 2.50)]
        ),
        cue_in_hand=True,
    )
    s.validate(T, P)
    options = placement_options(s, T, P, 8)
    old = list(in_hand_positions(s.balls, T, P))
    attacks = [row for row in options if row.get("direct_corridors_clear")]
    assert attacks
    assert any(
        all(np.linalg.norm(np.asarray(row["cue_position"]) - xy) > 0.001 for xy in old)
        for row in attacks
    )
    for row in attacks:
        xy = row["cue_position"]
        assert T.in_d(xy) and free_position(xy, [b for b in s.balls if b.id != "cue"], T, P.radius)
        target = s.by_id[row["target_id"]]
        pocket = np.asarray(T.pockets[row["pocket_id"]])
        direction = (pocket - target.xy) / np.linalg.norm(pocket - target.xy)
        ghost = target.xy - 2 * P.radius * direction
        assert path_clear(s, np.asarray(xy), ghost, {"cue", target.id}, P.radius)
        assert path_clear(s, target.xy, pocket, {"cue", target.id}, P.radius)
        shot = Shot(
            math.degrees(math.atan2(*(ghost - np.asarray(xy))[::-1])),
            0.8,
            elevation_deg=row["elevation_deg"],
            cue_position=xy,
            target_id=target.id,
        )
        assert assess_cueing(s, shot, T, P).feasible


def test_hand_priority_uses_easiest_observed_safe_red_without_forcing_foul_candidate():
    s = replace(state(), cue_in_hand=True, balls=(*state().balls, Ball("red2", "red", 1.4, 2.5)))

    def candidate(identity, prior, foul):
        return NS(
            shot=Shot(0, 1, target_id=identity, pocket_id="rc", cue_position=(0.7, 0.5)),
            transition=NS(points=1, foul_points=0),
            value=1,
            tactics={
                "pocket_difficulty": {"direct_route_available": True, "success_prior": prior},
                "execution_screen": {
                    "samples": 32,
                    "foul": foul,
                    "simulation_error": 0,
                    "legal_score": 1 - foul,
                },
            },
        )

    easy = candidate("red1", 0.95, 0)
    hard = candidate("red2", 0.5, 0)
    unsafe = candidate("red2", 0.99, 0.4)
    assert prefer_in_hand_attacks([hard, unsafe, easy], s, T, P) == [easy]


def test_shortfall_and_aim_error_produce_different_corrections():
    s = state()
    shot = Shot(0, 0.2, target_id="red1", pocket_id="rc", intent="attack")
    short = hit_outcome()
    fs = diagnose_shot(s, shot, short, T, P)
    assert fs["kind"] == "object_underhit"
    p = NS(shot=shot, outcome=short, tactics={"shot_feedback": fs})
    first = next(attack_corrections(s, p, T, P))
    assert first.cue_speed_mps > shot.cue_speed_mps and first.phi_deg == shot.phi_deg
    wrong = hit_outcome((1.84, 2.05), (0.5, 0.18, 0))
    fa = diagnose_shot(s, shot, wrong, T, P)
    assert fa["kind"] == "object_aim_error"
    p = NS(shot=shot, outcome=wrong, tactics={"shot_feedback": fa})
    correction = next(attack_corrections(s, p, T, P))
    assert correction.phi_deg != shot.phi_deg and correction.cue_speed_mps == shot.cue_speed_mps


def test_short_cue_before_contact_is_not_reported_as_angle_failure():
    s = state()
    shot = Shot(0, 0.1, target_id="red1", pocket_id="rc", intent="attack")
    out = Outcome({"cue": (0.65, T.length / 2), "red1": tuple(s.by_id["red1"].xy)}, duration=1)
    f = diagnose_shot(s, shot, out, T, P)
    assert f["kind"] == "cue_underhit" and f["shortfall_m"] > 0.2


def test_jaw_rejection_is_not_blindly_classified_as_underhit():
    s = state()
    shot = Shot(0, 1, target_id="red1", pocket_id="rc", intent="attack")
    out = hit_outcome((1.6, 1.7))
    out.events.append(
        {
            "type": "ball_linear_cushion",
            "time": 0.6,
            "ids": ["red1", "r"],
            "position_m": [1.75, T.length / 2],
        }
    )
    assert diagnose_shot(s, shot, out, T, P)["kind"] == "pocket_jaw_or_lip"
    json.dumps(diagnose_shot(s, shot, out, T, P), allow_nan=False)


def test_restore_preserves_observed_feedback_and_penalty_but_not_hidden_actuator_error():
    s = state()
    nominal = Shot(8, 1, target_id="red1", intent="escape", technique="1_rail_escape")
    actual = replace(nominal, phi_deg=8.08, top=0.01)
    out = Outcome({"cue": (1.6, 2.1), "red1": tuple(s.by_id["red1"].xy)}, duration=2)
    tr = adjudicate(s, actual, out, T, P, intended_shot=nominal)
    assert "replace" in tr.state.pending_choices
    restored = resolve_decision(tr.state, "replace", T, P)
    assert restored.cue == s.cue and restored.scores[1] >= 4
    assert len(restored.escape_history) == 1 and matching_attempts(restored)
    assert restored.escape_history[0].controls[0] == nominal.phi_deg
    assert restored.escape_history[0].controls[3] == nominal.top
    assert State.from_dict(json.loads(json.dumps(restored.to_dict()))) == restored
    assert hash(restored)
    assert not resolve_decision(tr.state, "accept", T, P).escape_history
    assert not resolve_decision(tr.state, "play_again", T, P).escape_history


def test_retry_controls_use_signed_reflection_feedback_and_keep_original_placement():
    s = state()
    record = EscapeAttempt(
        position_key(s), "red1", (80, 1, 0, 0, 1), 1, 0.03, 0.1, "cue_aim_error", path_length_m=2
    )
    s = replace(s, escape_history=(record,))
    proposals = list(retry_seeds(s, T, P))
    assert proposals[0].phi_deg < 80 and proposals[0].cue_speed_mps > 1
    assert any(p.side < 0 for p in proposals) and any(p.side > 0 for p in proposals)
    assert any(p.top < 0 for p in proposals) and any(p.top > 0 for p in proposals)
    assert all(p.cue_position is None for p in proposals)
    assert not matching_attempts(replace(s, balls=(replace(s.cue, x=0.55), s.balls[1])))


def test_three_rails_are_reserved_for_short_routes_with_bad_reliability_or_exposure():
    def c(rails, legal, leak, quality):
        return NS(
            tactics={
                "escape_control": {
                    "rails": rails,
                    "legal_any": legal,
                    "mean_reply_attack_prior": leak,
                    "simulation_error": 0,
                    "quality": quality,
                }
            }
        )

    short = c(1, 0.90, 0.1, 2)
    long = c(3, 0.99, 0, 10)
    assert prefer_escapes([short, long], state()) == [short]
    short.tactics["escape_control"]["mean_reply_attack_prior"] = 0.8
    assert prefer_escapes([short, long], state()) == [long]


def test_escape_quality_penalizes_easy_opponent_reply_and_miss_penalties():
    search = SearchConfig()
    safe = {
        "legal_any": 0.85,
        "mean_reply_attack_prior": 0.05,
        "miss_reply_attack_prior": 0.1,
        "mean_foul_points": 0.6,
        "simulation_error": 0,
    }
    risky = {
        **safe,
        "legal_any": 0.95,
        "mean_reply_attack_prior": 0.85,
        "miss_reply_attack_prior": 0.95,
    }
    assert escape_quality(safe, 2, search, state()) > escape_quality(risky, 1, search, state())
    assert escape_quality(safe, 2, search, replace(state(), miss_warned=True)) < escape_quality(
        safe, 2, search, state()
    )


def test_escape_neighbourhood_search_tests_speed_and_spin_with_independent_confirmation(
    monkeypatch,
):
    from snooker_ai import escape_control as control

    shot = Shot(80, 1, target_id="red1", intent="escape", technique="2_rail_escape")

    def candidate(action):
        return NS(
            shot=action,
            outcome=NS(first_contacts=(), events=[]),
            transition=NS(foul_points=0),
            tactics={},
            value=1,
        )

    parent = candidate(shot)
    calls = []

    def assess(s, action, t, p, u, *, samples, seed, noise=True):
        calls.append((action, samples, seed))
        return {
            "legal_any": 1.0 if abs(action.cue_speed_mps - 1.07) < 1e-8 else 0.5,
            "mean_reply_attack_prior": 0.1,
            "miss_reply_attack_prior": 0.1,
            "mean_foul_points": 0,
            "simulation_error": 0,
        }

    monkeypatch.setattr(control, "make_executable", lambda s, a, t, p: a)
    monkeypatch.setattr(control, "assess_escape", assess)
    planner = NS(
        search=replace(SearchConfig(), escape_polish_budget=6, escape_polish_samples=4),
        table=T,
        physics=P,
        uncertainty=UncertaintyConfig(),
        evaluate=lambda s, a: candidate(a),
    )
    base = assess(state(), shot, T, P, planner.uncertainty, samples=8, seed=1)
    best, profile, counts = control.polish_escape_candidate(planner, state(), parent, base, seed=10)
    assert best.shot.cue_speed_mps == 1.07 and profile["polished"]
    assert any(action.top != 0 for action, _, _ in calls)
    assert {seed for _, n, seed in calls if n == 4} == {10}
    assert {seed for _, n, seed in calls if n == 32} == {100013}
    assert counts["nominal"] <= 6 and counts["execution"] == planner.quality_simulations_total


def test_escape_evidence_is_refreshed_after_other_screens_remove_old_representatives(monkeypatch):
    from snooker_ai import escape_control as control

    monkeypatch.setattr(control, "needs_escape", lambda *args: True)
    monkeypatch.setattr(
        control,
        "polish_escape_candidate",
        lambda p, s, c, r, **kwargs: (c, r, {"nominal": 0, "execution": 0}),
    )

    def assess(*args, **kwargs):
        return {
            "legal_any": 0.95,
            "mean_reply_attack_prior": 0.1,
            "miss_reply_attack_prior": 0.1,
            "mean_foul_points": 0,
            "simulation_error": 0,
        }

    monkeypatch.setattr(control, "assess_escape", assess)
    c = NS(
        shot=Shot(80, 1, target_id="red1", intent="escape", technique="2_rail_escape"),
        outcome=NS(first_contacts=(), events=[]),
        transition=NS(foul_points=0),
        tactics={},
        value=1,
    )
    planner = NS(
        search=SearchConfig(),
        table=T,
        physics=P,
        uncertainty=UncertaintyConfig(),
        rng=np.random.default_rng(1),
        last_candidate_diagnostics={},
    )
    choices = control.ensure_escape_evidence(planner, state(), [c])
    assert control.prefer_escapes(choices, state()) == [c]
    assert c.tactics["escape_control"]["rails"] == 2
    assert planner.quality_simulations_total == planner.search.escape_assess_samples


def test_safe_short_escape_survives_neural_slate_truncation():
    from snooker_ai.escape_control import reserve_verified_short_escapes

    def c(rails, legal, exposure, quality):
        return NS(
            transition=NS(foul_points=0),
            tactics={
                "escape_control": {
                    "rails": rails,
                    "legal_any": legal,
                    "mean_reply_attack_prior": exposure,
                    "simulation_error": 0,
                    "quality": quality,
                }
            },
        )

    short = c(1, 0.99, 0.1, 2)
    long = c(4, 1, 0.05, 3)
    selected = reserve_verified_short_escapes([long, short], [long])
    assert selected == [short] and len(selected) == 1
    short.tactics["escape_control"]["mean_reply_attack_prior"] = 0.8
    assert reserve_verified_short_escapes([long, short], [long]) == [long]


def test_progressive_refinement_gets_its_own_path_instead_of_using_stale_preview(monkeypatch):
    from snooker_ai import progressive_planner as progressive

    shot = Shot(83, 1.07, target_id="red1", intent="escape")
    c = NS(shot=shot, tactics={"escape_control": {"quality": 2}})
    calls = []

    def preview(planner, s, action):
        calls.append(action)
        return NS(shot=action), {
            "shot": {},
            "tactical_decision": {"selected": {}},
            "nominal": {"events": ["new trajectory"]},
        }

    monkeypatch.setattr(progressive, "candidate_preview", preview)
    previews = {}
    result = progressive.preview_for_candidate(None, state(), c, previews)
    assert result["shot"]["cue_speed_mps"] == 1.07 and result["nominal"]["events"] == [
        "new trajectory"
    ]
    assert result["tactical_decision"]["selected"] == c.tactics
    assert progressive.preview_for_candidate(None, state(), c, previews) is result
    assert calls == [shot]


def test_game_escape_nominal_probe_error_keeps_actual_foul_result(monkeypatch):
    from snooker_ai import game_jobs
    from snooker_ai.physics import SimulationFailure

    s = state()
    calls = []

    class Simulator:
        def __init__(self, *args):
            pass

        def simulate(self, before, shot, **kwargs):
            calls.append(kwargs.get("execution", False))
            if not kwargs.get("execution"):
                raise SimulationFailure("synthetic nominal probe error")
            return Outcome({b.id: tuple(b.xy) for b in before.balls}, duration=1)

    monkeypatch.setattr(game_jobs, "PooltoolSimulator", Simulator)
    monkeypatch.setattr(game_jobs, "sample_execution_shot", lambda shot, *args: (shot, {}))
    result = game_jobs.execute_job(
        s.to_dict(),
        asdict(Shot(80, 1, target_id="red1", intent="escape")),
        asdict(T),
        asdict(P),
        asdict(UncertaintyConfig()),
        1,
        False,
    )
    assert calls == [True, False] and result["foul_points"] >= 4


def test_cumulative_retry_measurement_reuses_world_and_reacts_to_observation(monkeypatch):
    from snooker_ai import escape_control as control, planner, pockets

    s = state()
    created = []
    actual_calls = Counter()

    def world(physics, *args):
        value = replace(physics, rolling_friction=0.01 + len(created) * 0.001)
        created.append(value)
        return value

    monkeypatch.setattr(planner, "perturb_physics", world)
    monkeypatch.setattr(planner, "perturb_state", lambda original, *a: original)
    monkeypatch.setattr(pockets, "perturb_table", lambda table, *a: table)
    monkeypatch.setattr(planner, "sample_execution_shot", lambda shot, *a, **kw: (shot, {}))

    class Simulator:
        def __init__(self, table, physics):
            self.physics = physics

        def simulate(self, before, shot, **kw):
            if kw.get("execution"):
                actual_calls[id(self.physics)] += 1
                if actual_calls[id(self.physics)] == 1:
                    return Outcome(
                        {"cue": (1.6, 2.2), "red1": tuple(s.by_id["red1"].xy)}, duration=2
                    )
            return hit_outcome()

    monkeypatch.setattr(control, "PooltoolSimulator", Simulator)
    report = assess_retry_sequence(
        s, Shot(0, 1, target_id="red1", intent="escape"), T, P, UncertaintyConfig(), samples=4
    )
    assert len(created) == 4 and sorted(actual_calls.values()) == [2] * 4
    assert report["cumulative_legal_rates"] == [0, 1, 1]
    assert report["attempt_counts"] == [4, 4, 0]
    assert report["simulation_errors"] == 0
