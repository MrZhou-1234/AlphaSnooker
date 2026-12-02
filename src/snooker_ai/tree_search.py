"""Budgeted stochastic PUCT with physical chance outcomes and correct turn ownership."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .strategy import frame_potential


@dataclass
class Node:
    state: object
    visits: int = 0
    total: float = 0.0
    edges: list = field(default_factory=list)


@dataclass
class Edge:
    candidate: object
    prior: float
    visits: int = 0
    total: float = 0.0
    outcomes: list = field(default_factory=list)


def search(planner, state, candidates, simulations, depth=4, chance_samples=3):
    from .physics import PooltoolSimulator, SimulationFailure
    from .planner import perturb_physics, perturb_state, sample_execution_shot
    from .rules import adjudicate

    root = Node(state)
    rng = np.random.default_rng(planner.search.seed + 3571)
    me = state.player
    nodes = 1
    failures = 0

    def expand(node, actions=None):
        if actions is None:
            from .quality_screen import screen_candidate_quality

            actions = screen_candidate_quality(planner, node.state, planner.candidates(node.state))
        actions = actions[: min(len(actions), 12)]
        if planner.policy:
            actions = planner.policy.rank(node.state, actions, planner.table, planner.physics)
        values = np.array([c.value for c in actions], dtype=float)
        if len(values) == 0:
            return
        weights = np.exp(np.clip((values - values.max()) / 6, -30, 0))
        if planner.policy:
            weights = 0.5 * weights / weights.sum() + 0.5 / ((np.arange(len(actions)) + 1) ** 0.7)
        weights /= weights.sum()
        node.edges = [Edge(c, float(w)) for c, w in zip(actions, weights)]

    def leaf(node):
        if node.state.phase == "finished":
            return frame_potential(node.state, me)
        if planner.policy:
            sign = 1 if node.state.player == me else -1
            return float(
                np.tanh(sign * planner.policy.value(node.state, planner.table, planner.physics))
            )
        return float(np.clip(frame_potential(node.state, me), -1, 1))

    expand(root, candidates)
    for _ in range(simulations):
        if getattr(planner, "budget", None) is not None:
            planner.budget.check()
        node = root
        path = []
        nodepath = [root]
        for _ply in range(depth):
            if node.state.phase == "finished":
                break
            if not node.edges:
                try:
                    expand(node)
                except (SimulationFailure, ValueError):
                    break
                if not node.edges:
                    break
            side = 1 if node.state.player == me else -1
            edge = max(
                node.edges,
                key=lambda e: (
                    side * (e.total / e.visits if e.visits else 0)
                    + 1.4 * e.prior * math.sqrt(node.visits + 1) / (1 + e.visits)
                ),
            )
            path.append(edge)
            if len(edge.outcomes) < chance_samples:
                try:
                    candidate = edge.candidate
                    if candidate.shot.decision:
                        after = candidate.transition.state
                    else:
                        sampled = perturb_state(
                            node.state, planner.table, planner.physics, planner.uncertainty, rng
                        )
                        physics = perturb_physics(planner.physics, planner.uncertainty, rng)
                        shot, _ = sample_execution_shot(
                            candidate.shot,
                            sampled,
                            planner.table,
                            physics,
                            planner.uncertainty,
                            rng,
                        )
                        outcome = PooltoolSimulator(planner.table, physics).simulate(
                            sampled, shot, execution=True
                        )
                        outcome.referee_facts[
                            "legal_attempt_exists"
                        ] = not candidate.transition.foul_points
                        after = adjudicate(sampled, shot, outcome, planner.table, physics).state
                    if after.referee_required == "respotted_black_player_selection":
                        from dataclasses import replace

                        after = replace(after, referee_required=None, player=int(rng.integers(2)))
                    child = Node(after)
                    edge.outcomes.append(child)
                    nodes += 1
                    node = child
                    nodepath.append(node)
                    break
                except (SimulationFailure, ValueError):
                    failures += 1
                    node = None
                    break
            node = edge.outcomes[int(rng.integers(len(edge.outcomes)))]
            nodepath.append(node)
        value = -float(side) if node is None else leaf(node)
        for visited in nodepath:
            visited.visits += 1
            visited.total += value
        for visited in path:
            visited.visits += 1
            visited.total += value
    results = {
        id(e.candidate): {
            "visits": e.visits,
            "value": e.total / e.visits if e.visits else 0.0,
            "chance_outcomes": len(e.outcomes),
        }
        for e in root.edges
    }
    return results, {
        "simulations": simulations,
        "nodes": nodes,
        "chance_failures": failures,
        "depth_limit": depth,
    }
