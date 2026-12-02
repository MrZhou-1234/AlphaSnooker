"""Bounded, physically checked opening safeties and zero-sum reward shaping.

Angles, speeds and D placements are proposals, never prescribed endpoints.
Baulk alone is insufficient: a hanging red or an easy reply reduces the value.
"""

from __future__ import annotations

import math
from dataclasses import replace
from functools import lru_cache

import numpy as np

from .model import Shot
from .planning_budget import check_planning_budget


@lru_cache(maxsize=1024)
def _defense(state, table, physics, uncertainty):
    from .safety import defensive_metrics

    return {**defensive_metrics(state, table, physics, uncertainty),
            "cue_baulk_depth_m": table.baulk_y - state.cue.y}


def is_breakoff(state, table, physics):
    if (state.stroke != 0 or state.phase != "red" or state.pending_choices
            or state.free_ball or len(state.reds) < 6):
        return False
    xy = np.array([b.xy for b in state.reds])
    centre = xy.mean(axis=0)
    # Tolerate calibrated/observed rack variations, but exclude scattered
    # practice positions which also start at stroke zero.
    return bool(abs(centre[0] - table.width / 2) < 4 * physics.radius
                and abs(centre[1] - table.spots["pink"][1]) < 12 * physics.radius
                and np.max(np.linalg.norm(xy - centre, axis=1)) < 9 * physics.radius)


def breakoff_quality(metrics, table):
    if metrics.get("opponent_easy_direct_pot"):
        return 0.0
    prior = metrics.get("opponent_attack_prior", 1.0)
    separation = min(1.0, metrics.get("opponent_nearest_on_distance_m", 0) / (0.6 * table.length))
    difficulty = max(0.0, 1 - prior) ** 2
    # The general defensive value also recognises a snooker and a rail finish.
    defense = min(1.0, metrics.get("defensive_separation_value", 0) / 3.5)
    baulk = float(metrics.get("cue_in_baulk", False))
    depth = min(1.0, max(0, metrics.get("cue_baulk_depth_m", table.baulk_y))
                / (0.6 * table.baulk_y)) * baulk
    return float(np.clip(difficulty * (0.30 * separation + 0.15 * defense
                                      + 0.55 * depth * separation), 0, 1))


def breakoff_result(before, transition, table, physics, uncertainty):
    if not is_breakoff(before, table, physics):
        return None
    after = transition.state
    legal_defense = (not transition.foul_points and not transition.points
                     and after.player != before.player and after.phase != "finished")
    metrics = _defense(after, table, physics, uncertainty) if legal_defense else {}
    return {**metrics, "legal_defense": bool(legal_defense),
            "legal_baulk_return": bool(legal_defense and metrics.get("cue_in_baulk")),
            "foul": bool(transition.foul_points),
            "quality": breakoff_quality(metrics, table) if legal_defense else 0.0,
            "scope": "opening safety heuristic, not a calibrated win or pot probability"}


def breakoff_seeds(state, table, physics):
    if not is_breakoff(state, table, physics):
        return
    from .geometry import angle, path_clear
    from .rules import free_position
    from .shot_seeds import squirt_correction

    r = physics.radius
    streams = []
    # Both sides of the D are important: the ordinary safety search considers
    # only its first two placements, which do not cover both opening sides.
    for offset in (0.75, 0.55):
        for sign in (-1, 1):
            xy = (table.width / 2 + sign * offset * table.d_radius,
                  table.baulk_y - 0.41 * table.d_radius) if state.cue_in_hand else None
            if xy and (not table.in_d(xy) or not free_position(
                    xy, [b for b in state.balls if b.id != "cue"], table, r)):
                continue
            if not state.cue_in_hand and offset != 0.75:
                continue
            cue = np.asarray(xy) if xy else state.cue.xy
            target = max(state.reds, key=lambda b: sign * b.x)
            delta = target.xy - cue
            distance = float(np.linalg.norm(delta))
            if distance <= 2 * r:
                continue
            half = math.degrees(math.asin(min(0.999, 2 * r / distance)))
            stream = []
            transfer = 2 * physics.cue_mass / (physics.cue_mass + physics.mass)
            scale = math.sqrt(physics.rolling_friction / 0.01 * table.length / 3.569)
            scale *= (2 * 0.478 / (0.478 + 0.142)) / transfer
            # Moderate thin clips, then side-spin and energy alternatives.
            for fraction, speed, top, side in (
                (.75, 1.90, .20, 0), (.90, 1.60, .20, 0),
                (.55, 1.90, .20, -sign * .25), (.75, 2.20, .20, 0),
                (.75, 1.75, .20, 0), (.55, 2.20, .20, sign * .25),
                (.90, 1.45, .20, 0), (.75, 1.90, 0, -sign * .20),
            ):
                phi = angle(delta) - sign * fraction * half
                direction = np.array((math.cos(math.radians(phi)), math.sin(math.radians(phi))))
                along = float(delta @ direction)
                contact = cue + direction * (along - math.sqrt(max(
                    0, (2 * r) ** 2 - distance ** 2 + along ** 2)))
                if not path_clear(state, cue, contact, {"cue", target.id}, r):
                    continue
                stream.append(Shot((phi - squirt_correction(physics, side)) % 360,
                                   min(physics.max_cue_speed, speed * scale),
                                   side=side, top=top, target_id=target.id,
                                   cue_position=xy, intent="safety"))
            streams.append(stream)
    seen = set()
    for index in range(max((len(s) for s in streams), default=0)):
        for stream in streams:
            if index < len(stream) and stream[index] not in seen:
                seen.add(stream[index])
                yield stream[index]


def augment_breakoff(planner, state, goal=None, budget=40):
    """At most 24 nominal + 4 refinement + 12 noisy simulations by default."""
    if not is_breakoff(state, planner.table, planner.physics) or budget < 16:
        return [], {}
    from .cueing import make_executable
    from .physics import PooltoolSimulator, SimulationFailure
    from .planner import perturb_physics, perturb_state, sample_execution_shot
    from .pockets import perturb_table
    from .rules import adjudicate

    nominal, noisy, failed = 0, 0, 0
    candidates = []
    seen = set()

    def check():
        check_planning_budget()
        if planner.budget is not None:
            planner.budget.check()

    def probe(shot):
        nonlocal nominal
        check()
        shot = make_executable(state, shot, planner.table, planner.physics)
        if shot is None or shot in seen:
            return
        seen.add(shot)
        nominal += 1
        candidate = planner.evaluate(state, shot, goal)
        if candidate is not None:
            candidates.append(candidate)

    for shot in breakoff_seeds(state, planner.table, planner.physics):
        if nominal >= budget - 16:
            break
        probe(shot)
    parents = [c for c in sorted(candidates, key=lambda c: c.value, reverse=True)
               if c.tactics.get("breakoff", {}).get("legal_defense")][:2]
    for parent in parents:
        for factor in (.96, 1.04):
            probe(replace(parent.shot, cue_speed_mps=min(
                planner.physics.max_cue_speed, parent.shot.cue_speed_mps * factor)))
    # Common random trials check actual geometry, cloth and execution errors.
    # Keep untested alternatives; a four-trial screen is not a success guarantee.
    finalists, families = [], set()
    for candidate in sorted(candidates, key=lambda c: c.value, reverse=True):
        if not candidate.tactics.get("breakoff", {}).get("legal_baulk_return"):
            continue
        shot = candidate.shot
        family = (round(shot.cue_speed_mps, 1), round(abs(shot.side), 1),
                  round(abs(shot.top), 1))
        if family in families:
            continue
        families.add(family)
        finalists.append(candidate)
        if len(finalists) == 3:
            break
    for candidate in finalists:
        legal = baulk = 0
        qualities = []
        for trial in range(4):
            check()
            noisy += 1
            rng = np.random.default_rng((planner.search.seed + 7321 + trial * 104729) % 2**32)
            try:
                table = perturb_table(planner.table, planner.uncertainty, rng)
                physics = perturb_physics(planner.physics, planner.uncertainty, rng)
                before = perturb_state(state, table, physics, planner.uncertainty, rng)
                shot, _ = sample_execution_shot(candidate.shot, before, table, physics,
                                               planner.uncertainty, rng)
                outcome = PooltoolSimulator(table, physics).simulate(before, shot, execution=True)
                transition = adjudicate(before, shot, outcome, table, physics)
                result = breakoff_result(before, transition, table, physics, planner.uncertainty)
                legal += bool(result["legal_defense"])
                baulk += bool(result["legal_baulk_return"])
                qualities.append(result["quality"])
            except (ValueError, SimulationFailure):
                failed += 1
                qualities.append(0.0)
        risk = {"samples": 4, "legal_samples": legal, "baulk_returns": baulk,
                "mean_quality": float(np.mean(qualities)),
                "scope": "small-sample physical screen, not calibrated probability"}
        candidate.tactics["breakoff"]["execution_screen"] = risk
        candidate.value += 2 * (risk["mean_quality"] - candidate.tactics["breakoff"]["quality"])
        candidate.value -= 8 * (1 - legal / 4)
    return candidates, {"breakoff_nominal_simulations": nominal,
                        "breakoff_risk_simulations": noisy,
                        "breakoff_failed_trials": failed,
                        "breakoff_legal_baulk_candidates": sum(
                            c.tactics.get("breakoff", {}).get("legal_baulk_return", False)
                            for c in candidates)}


def reserve_breakoff_candidates(pool, selected):
    """Expose up to two good returns to a learned policy without forcing one."""
    if len(selected) < 2:
        return selected
    returns = [c for c in pool if c.tactics.get("breakoff", {}).get("legal_baulk_return")
               and c.tactics["breakoff"]["quality"] >= 0.5
               and c.tactics["breakoff"].get("execution_screen", {}).get("legal_samples", 4) >= 3]
    returns.sort(key=lambda c: c.value, reverse=True)
    chosen, reserved = list(selected), []
    for candidate in returns:
        if reserved and np.linalg.norm(candidate.transition.state.cue.xy
                                       - reserved[0].transition.state.cue.xy) < .25:
            continue
        reserved.append(candidate)
        if len(reserved) == min(2, len(selected) - 1):
            break
    for candidate in reserved:
        if any(c is candidate for c in chosen):
            continue
        indices = [i for i in range(1, len(chosen))
                   if all(chosen[i] is not r for r in reserved)]
        if indices:
            chosen[min(indices, key=lambda i: chosen[i].value)] = candidate
    return sorted(chosen, key=lambda c: c.value, reverse=True)


@lru_cache(maxsize=1024)
def opening_potential(state, table, physics, uncertainty):
    """Side-to-move potential, using only information the network observes."""
    if (state.phase != "red" or len(state.reds) < 6
            or state.pending_choices or state.referee_required
            or state.cue_in_hand or any(state.scores)):
        return 0.0
    metrics = _defense(state, table, physics, uncertainty)
    # A reply made difficult for the side to move is good for the other side.
    # Stroke is deliberately absent: it is not encoded in the current network.
    # Zero at the first score/penalty or terminal; no repeatable baulk bonus.
    return -0.12 * breakoff_quality(metrics, table)


def opening_shaping(before, after, table, physics, uncertainty, gamma):
    current = opening_potential(before, table, physics, uncertainty)
    following = opening_potential(after, table, physics, uncertainty)
    sign = 1 if after.player == before.player else -1
    return gamma * sign * following - current


class BreakoffStats:
    """Per-update counters. No opening in an update means a null rate."""
    def __init__(self):
        self.counts = np.zeros(5, dtype=float)

    def observe(self, info):
        result = info.get("breakoff")
        if result is not None:
            self.counts += (1, result["legal_baulk_return"], result["foul"],
                            result.get("opponent_attack_prior", 0), result["legal_defense"])

    @staticmethod
    def report(counts):
        attempts, returns, fouls, prior, defenses = map(float, counts)
        return {"breakoff_attempts": int(attempts), "breakoff_legal_baulk_returns": int(returns),
                "breakoff_fouls": int(fouls),
                "breakoff_return_rate": returns / attempts if attempts else None,
                "breakoff_mean_opponent_attack_prior": prior / defenses if defenses else None}
