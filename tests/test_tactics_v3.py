from snooker_ai.model import (
    Outcome,
    PhysicsConfig,
    SearchConfig,
    Shot,
    TableConfig,
    UncertaintyConfig,
)
from snooker_ai.rules import adjudicate
from snooker_ai.scenarios import example_states
from snooker_ai.tactics import attack_is_dominated, pocket_difficulties


def test_each_ball_pocket_has_individual_difficulty():
    state = example_states()["attack"]
    rows = pocket_difficulties(state, TableConfig(), PhysicsConfig(), UncertaintyConfig())
    assert len(rows) == 6 * len(state.legal_ids)
    assert len({r["success_prior"] for r in rows}) > 1
    assert all(0 <= r["difficulty"] <= 1 for r in rows)
    assert attack_is_dominated(1, 0.1, 0.05, 0.5, 0.0, 5.0, 1.0)
    assert not attack_is_dominated(7, 0.9, 0.7, 0.0, 0.0, 8.0, 1.0)


def test_foul_choice_compares_current_restore_and_free_ball():
    from snooker_ai.planner import Planner

    before = example_states()["attack"]
    tr = adjudicate(
        before,
        Shot(0, 0.5, target_id="red1"),
        Outcome(
            {b.id: (b.x, b.y) for b in before.balls},
            referee_facts={"miss": True, "free_ball": True},
        ),
    )
    planner = Planner(
        search=SearchConfig(max_candidates=8, cem_iterations=0, response_candidates=4)
    )
    plan = planner.plan(tr.state)
    rows = plan["decision_assessments"]
    assert {r["decision"] for r in rows} == {"accept", "play_again", "replace"}
    assert next(r for r in rows if r["decision"] == "accept")["free_ball"]
    assert not next(r for r in rows if r["decision"] == "replace")["free_ball"]
    assert all(
        "best_attack_value" in r and "best_defense_value" in r and r["tested_probes"] > 0
        for r in rows
    )
