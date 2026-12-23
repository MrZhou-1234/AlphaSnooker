"""Bounded shared route gate, applied before model selection in every mode."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

import numpy as np

from .cueing import ExecutionBlocked, make_executable
from .geometry import generate_candidates
from .physics import PooltoolSimulator, SimulationFailure
from .pockets import perturb_table
from .rules import adjudicate
from .shot_quality import (
    CORNER_SAMPLES,
    CORNER_TEST_LIMIT,
    PLANNING_VERSION,
    corner_entry,
    corner_rejection_reasons,
    corner_routes,
    potted_routes,
)

RECOVERY_REVISION = 2
RECOVERY_PRIMARY_LIMIT = 64
RECOVERY_TOTAL_LIMIT = 96


def _recovery_statistics():
    return {"quality_recovery_simulations": 0, "quality_recovery_failed_simulations": 0,
            "quality_recovery_corner_rejected": 0, "quality_recovery_legal": 0,
            "quality_recovery_fouled_attempts": 0, "quality_recovery_revision": RECOVERY_REVISION,
            "quality_recovery_exhausted": False, "quality_foul_fallback": False}


def _balanced_recovery(shots):
    """Do not exhaust a small simulation budget on one contiguous seed family."""
    families = defaultdict(list)
    for shot in shots:
        families[shot.intent].append(shot)
    preferred = ("escape", "multi_escape", "safety", "snooker", "contain", "deny_snooker",
                 "attack", "bank", "multi_bank", "plant", "develop")
    order = [name for name in preferred if name in families]
    order.extend(name for name in families if name not in order)
    for index in range(max((len(shots) for shots in families.values()), default=0)):
        for name in order:
            if index < len(families[name]):
                yield families[name][index]


def _contact_attempts(state, candidates, physics):
    """Last-resort physical attempts; no success/foul is fabricated here."""
    # A hanging ball may admit no route inside the conservative pot envelope.
    # First try reduced-energy contacts in already executable cue directions.
    for factor in (.35, .55, .75):
        for candidate in candidates[:4]:
            yield replace(candidate.shot,
                cue_speed_mps=min(physics.max_cue_speed, max(.1, candidate.shot.cue_speed_mps*factor)),
                pocket_id=None, intent="escape")
    from .model import Shot

    # Some contacts may foul. They remain actual adjudicated outcomes, used
    # only when the bounded search has found no acceptable legal action.
    for offset in (0, 15, -15, 45, -45, 90, -90, 180):
        for speed in (.35, .65):
            base = candidates[0].shot.phi_deg if candidates else 0
            yield Shot((base+offset) % 360, min(speed, physics.max_cue_speed),
                       top=min(.2, physics.max_tip_offset),
                       target_id=state.legal_ids[0], intent="escape",
                       cue_position=candidates[0].shot.cue_position if candidates else None)


def _recover(planner, state, candidates):
    """Bounded physics search, retaining honest rule-foul fallback attempts."""
    seen = {c.shot for c in candidates}
    legal, fouled = [], []
    stats = _recovery_statistics()

    def probe(shot):
        if planner.budget is not None:
            planner.budget.check()
        if shot in seen:
            return
        seen.add(shot)
        shot = make_executable(state, shot, planner.table, planner.physics)
        if shot is None:
            return
        stats["quality_recovery_simulations"] += 1
        candidate = planner.evaluate(state, shot)
        if candidate is None:
            stats["quality_recovery_failed_simulations"] += 1
            return
        if candidate.transition.points and candidate_corner_routes(candidate):
            stats["quality_recovery_corner_rejected"] += 1
            return
        if candidate.transition.foul_points:
            fouled.append(candidate)
            stats["quality_recovery_fouled_attempts"] += 1
        else:
            legal.append(candidate)
            stats["quality_recovery_legal"] += 1

    try:
        expanded = generate_candidates(state, planner.table, planner.physics, 128)
    except ValueError:
        expanded = []
    for shot in _balanced_recovery(expanded):
        if stats["quality_recovery_simulations"] >= RECOVERY_PRIMARY_LIMIT:
            break
        probe(shot)
        if len(legal) >= 4 or (legal and stats["quality_recovery_simulations"] >= 24):
            break
    if not legal:
        for shot in _contact_attempts(state, candidates, planner.physics):
            if stats["quality_recovery_simulations"] >= RECOVERY_TOTAL_LIMIT:
                break
            probe(shot)
            if len(legal) >= 2:
                break
    for candidate in legal:
        candidate.tactics["quality_recovery"] = {"source": "bounded_physical_recovery",
            "legal": True, "not_proof_other_routes_are_impossible": True}
    stats["quality_recovery_exhausted"] = not bool(legal)
    if legal:
        return legal, stats
    if fouled:
        # Never reintroduce a rejected corner pot or convert a numerical error
        # into a fake rule foul. Every fallback was simulated and adjudicated.
        best = min(fouled, key=lambda c: (c.transition.foul_points, -c.value))
        best.tactics["quality_recovery"] = {
            "source": "bounded_search_exhausted_physical_attempt", "legal": False,
            "foul_points": best.transition.foul_points,
            "not_proof_other_routes_are_impossible": True}
        stats["quality_foul_fallback"] = True
        return [best], stats
    return [], stats


def candidate_corner_routes(candidate):
    tactical = candidate.tactics
    if "potted_routes" not in tactical:
        tactical["potted_routes"] = potted_routes(candidate.outcome)
    return corner_routes(tactical.get("nominal_route", {}), tactical["potted_routes"])


def _corner_trials(planner, state, candidate, seed):
    from .planner import perturb_physics, perturb_state, sample_execution_shot

    successes = fouls = failures = 0
    for index in range(CORNER_SAMPLES):
        if planner.budget is not None:
            planner.budget.check()
        rng = np.random.default_rng((seed + index*104729) % 2**32)
        try:
            table = perturb_table(planner.table, planner.uncertainty, rng)
            physics = perturb_physics(planner.physics, planner.uncertainty, rng)
            before = perturb_state(state, table, physics, planner.uncertainty, rng)
            shot, _ = sample_execution_shot(
                candidate.shot, before, table, physics, planner.uncertainty, rng)
            outcome = PooltoolSimulator(table, physics).simulate(before, shot, execution=True)
            transition = adjudicate(before, shot, outcome, table, physics)
            successes += bool(transition.points and not transition.foul_points)
            fouls += bool(transition.foul_points)
        except (ValueError, SimulationFailure, ExecutionBlocked):
            failures += 1
    return {"samples": CORNER_SAMPLES, "legal_scoring_rate": successes/CORNER_SAMPLES,
            "foul_or_failure_rate": (fouls+failures)/CORNER_SAMPLES,
            "simulation_failures": failures}


def screen_candidate_quality(planner, state, candidates, *, noise=True, recover=True):
    """Keep ordinary banks; specially verify slow adjacent-rail corner entries.

    At most two such routes receive 12 noisy checks each. Other suspect routes
    are excluded as unverified, never silently restored to fill the action mask.
    """
    if state.pending_choices:
        planner.last_candidate_diagnostics["planning_version"] = PLANNING_VERSION
        return candidates
    accepted, rejected = [], []
    checked = simulations = 0
    seed = None
    for candidate in candidates:
        routes = candidate_corner_routes(candidate) if candidate.transition.points else []
        if not routes:
            accepted.append(candidate)
            continue
        risk = {"samples": 0, "legal_scoring_rate": None, "foul_or_failure_rate": None}
        if (noise and checked < CORNER_TEST_LIMIT
                and all(row.get("same_side_slow_graze") for row in routes)):
            if seed is None:
                seed = int(planner.rng.integers(0, 2**32-1))
            risk = _corner_trials(planner, state, candidate, seed)
            checked += 1
            simulations += risk["samples"]
        reasons = corner_rejection_reasons(routes, risk["samples"],
            risk["legal_scoring_rate"], risk["foul_or_failure_rate"])
        candidate.tactics["quality_screen"] = {**risk, "reasons": reasons,
            "eligible": not reasons, "planning_version": PLANNING_VERSION}
        if reasons:
            rejected.append({"target_id": candidate.shot.target_id,
                             "pocket_id": candidate.shot.pocket_id, "reasons": reasons})
        else:
            accepted.append(candidate)

    # Compare only accepted, legal pots of the same ball into the same corner.
    # A rejected direct attempt must never displace the only usable shot.
    entries = {id(c): corner_entry(c.shot.target_id, c.tactics.get("nominal_route", {}))
               for c in accepted if c.transition.points and not c.transition.foul_points}
    clean = {entry[0] for entry in entries.values() if entry and not entry[1]}
    if clean:
        keep = []
        for candidate in accepted:
            entry = entries.get(id(candidate))
            if entry and entry[1] and entry[0] in clean:
                reasons = ["direct_corner_entry_available"]
                candidate.tactics.setdefault("quality_screen", {}).update(eligible=False, reasons=reasons)
                rejected.append({"target_id": entry[0][0], "pocket_id": entry[0][1], "reasons": reasons})
            else:
                keep.append(candidate)
        accepted = keep

    # A failed attack remains only as a last-resort legal contact when there is
    # no intentional legal alternative. Its intent and miss flag stay explicit.
    intentional = [c for c in accepted if not c.transition.foul_points
                   and not c.tactics.get("nominal_attack_miss")]
    misses = 0
    if intentional:
        misses = sum(bool(c.tactics.get("nominal_attack_miss")) for c in accepted)
        accepted = [c for c in accepted if not c.tactics.get("nominal_attack_miss")]

    recovery = _recovery_statistics()
    if recover and (not accepted or (rejected and not any(not c.transition.foul_points for c in accepted))):
        extra, recovery = _recover(planner, state, candidates)
        legal_extra = [c for c in extra if not c.transition.foul_points]
        accepted = legal_extra or extra or accepted
    diagnostics = {"planning_version": PLANNING_VERSION,
        "quality_corner_tested": checked, "quality_corner_simulations": simulations,
        "quality_corner_rejected": len(rejected), "quality_corner_reasons": rejected,
        "quality_nominal_legal_candidates": sum(not c.transition.foul_points for c in candidates),
        "quality_nominal_misses_rejected": misses, **recovery,
        "foul_fallback": bool(accepted) and not any(not c.transition.foul_points for c in accepted)}
    planner.last_candidate_diagnostics.update(diagnostics)
    planner.quality_simulations_total = getattr(planner, "quality_simulations_total", 0)+simulations
    if not accepted and recover:
        raise SimulationFailure("No physically executable recovery attempt could be simulated; "
                                "inspect state and simulator diagnostics")
    return sorted(accepted, key=lambda c: c.value, reverse=True)
