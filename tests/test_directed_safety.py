from dataclasses import replace

from snooker_ai.model import (
    Ball,
    PhysicsConfig,
    SearchConfig,
    State,
    TableConfig,
    UncertaintyConfig,
)
from snooker_ai.planner import Planner
from snooker_ai.safety import augment_safeties


def test_physically_verified_return_to_baulk_is_available():
    table, physics = TableConfig(), PhysicsConfig()
    state = State((Ball("cue", "white", 0.65, 0.5), Ball("red1", "red", 0.88, 2.7)))
    search = replace(SearchConfig.quick(), directed_safety=True, response_depth=0, cem_iterations=0)
    planner = Planner(table, physics, UncertaintyConfig(), search)
    candidates, diagnostic = augment_safeties(planner, state)
    assert diagnostic["directed_safety_evaluated"] <= 32
    returns = [
        c
        for c in candidates
        if not c.transition.foul_points
        and not c.transition.points
        and c.transition.state.cue.y < table.baulk_y
    ]
    assert returns
    assert any(c.tactics["defense"]["opponent_nearest_on_distance_m"] > 1.5 for c in returns)
    for candidate in returns:
        assert candidate.outcome.first_contacts == ("red1",)
        assert tuple(candidate.outcome.final_positions["cue"]) == tuple(
            candidate.transition.state.cue.xy
        )
        assert not candidate.transition.foul_points


def test_defense_search_defaults_on_and_can_be_explicitly_disabled():
    from snooker_ai.environment import SelfPlayEnv
    from snooker_ai.train import parser

    assert parser().parse_args([]).directed_safety
    assert parser().parse_args(["--directed-safety"]).directed_safety
    assert not parser().parse_args(["--no-directed-safety"]).directed_safety
    assert SelfPlayEnv().planner.search.directed_safety
    assert not SelfPlayEnv(directed_safety=False).planner.search.directed_safety
    assert SelfPlayEnv(directed_safety=True).planner.search.directed_safety


def test_recovery_search_keeps_original_proposals_with_directed_mode():
    table, physics = TableConfig(), PhysicsConfig()
    state = State(
        (
            Ball("cue", "white", 1.3, 2.7),
            Ball("red1", "red", 0.8, 1.9),
            Ball("blue", "blue", 0.889, 1.7845),
        )
    )
    search = replace(
        SearchConfig.quick(), continuation_top_k=1, continuation_candidates=1, response_depth=0,
        directed_safety=False,
    )
    original = Planner(table, physics, UncertaintyConfig(), search).candidates(state)
    directed = Planner(
        table, physics, UncertaintyConfig(), replace(search, directed_safety=True)
    ).candidates(state)
    assert {c.shot for c in original} <= {c.shot for c in directed}
