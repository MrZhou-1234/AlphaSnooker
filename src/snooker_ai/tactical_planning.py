"""Bounded skill refinement and two-branch risk evaluation shared by all callers."""

from __future__ import annotations

from dataclasses import asdict, replace

import numpy as np

from .cueing import make_executable
from .geometry import generate_candidates, segment_distance
from .physics import PooltoolSimulator, SimulationFailure, apply_placement
from .planning_budget import check_planning_budget
from .position_play import cue_path, zone_profile
from .rules import adjudicate, in_hand_positions
from .stroke_control import fine_seeds, solve_contact_spin
from .tactical_routes import (
    bank_seeds,
    combination_seeds,
    controlled_seeds,
    curved_seeds,
    endgame_seeds,
    escape_seeds,
    multi_return_seeds,
)

TACTICAL_FIELDS = (
    "skill_budget",
    "tactical_trials",
    "tactical_top_k",
    "continuation_depth",
    "continuation_width",
    "reply_probe_budget",
    "safety_review_budget",
    "continuation_top_k",
    "continuation_candidates",
    "cushion_rest_seeds",
    "escape_risk_screen",
    "escape_risk_samples",
    "escape_risk_top_k",
    "difficulty_calibration_path",
    "in_hand_candidates","in_hand_assess_top_k","in_hand_assess_samples","shot_feedback_budget","escape_refine_budget","escape_assess_top_k",
    "escape_assess_samples","escape_exposure_weight","escape_reference_one","escape_reference_two","escape_reference_multi",
    "escape_polish_budget", "escape_polish_samples",
    "in_hand_confirm_top_k", "in_hand_confirm_samples",
)


def search_options(search):
    """Forward the common tactical budgets without enabling PUCT in trainers."""
    return {name: getattr(search, name) for name in TACTICAL_FIELDS}


def skill_streams(state, table, physics, parents=()):
    controls = list(controlled_seeds(state, table, physics, limit=64))
    streams = [
        iter(combination_seeds(state, table, physics)),
        *[
            iter([s for s in controls if s.technique == kind])
            for kind in ("develop_cannon", "two_way", "cross_double", "roll_up", "cannon_safety")
        ],
        iter(escape_seeds(state, table, physics)),
        iter(curved_seeds(state, table, physics)),
        iter(bank_seeds(state, table, physics)),
        iter(multi_return_seeds(state, table, physics)),
        iter(endgame_seeds(state, table, physics)),
    ]
    for parent in parents[:2]:
        streams.append(iter(fine_seeds(parent.shot, state, physics)))
    while streams:
        for stream in list(streams):
            check_planning_budget()
            try:
                yield next(stream)
            except StopIteration:
                streams.remove(stream)


def objective_error(state, candidate, physics):
    shot = candidate.shot
    error = (
        3.0 + candidate.transition.foul_points / 7.0 if candidate.transition.foul_points else 0.0
    )
    if shot.pocket_id and not candidate.transition.points:
        error += 3.0
    if shot.technique in ("swerve", "masse"):
        points = [state.cue.xy, *cue_path(candidate.outcome)]
        target = state.by_id[shot.target_id].xy
        distances = [segment_distance(target, a, b) for a, b in zip(points, points[1:])]
        error += max(0.0, min(distances, default=3.0) - 2 * physics.radius) / max(
            0.02, physics.radius
        )
    elif len(shot.contact_sequence) > 1 and shot.intent != "plant":
        expected = shot.contact_sequence[1]
        if candidate.tactics.get("contact_sequence", {}).get("verified"):
            return error
        path = cue_path(candidate.outcome)
        target = state.by_id[expected].xy
        distances = [segment_distance(target, a, b) for a, b in zip(path, path[1:])]
        error += 1.0 + min(distances, default=3.0) / max(0.1, 2 * physics.radius)
    elif shot.object_goal is not None:
        final = candidate.outcome.final_positions.get(shot.target_id)
        error += np.linalg.norm(np.asarray(final) - shot.object_goal) if final is not None else 5.0
    elif shot.technique == "roll_up":
        gap = candidate.tactics.get("roll_up_gap_m")
        error += abs(gap - 0.005) * 10 if gap is not None else 5.0
    return float(error)


def augment_skills(planner, state, existing, goal=None):
    budget = planner.search.skill_budget
    if budget <= 0 or state.pending_choices:
        return [], {"skill_simulations": 0}
    # Opening already has a dedicated, checked return-to-baulk solver.
    from .breakoff import is_breakoff

    if is_breakoff(state, planner.table, planner.physics):
        return [], {"skill_simulations": 0, "skill_opening_uses_breakoff_solver": True}
    parents = sorted(
        (c for c in existing if c.transition.points and not c.transition.foul_points),
        key=lambda c: c.value,
        reverse=True,
    )[:2]
    from .placement import candidate_placements
    placements = (
        candidate_placements(state,planner.table,planner.physics)[:3]
        if state.cue_in_hand
        else [None]
    )
    streams = []
    for xy in placements:
        placed = (
            apply_placement(
                state, replace(existing[0].shot, cue_position=xy), planner.table, planner.physics
            )
            if xy
            else state
        )
        streams.append((xy, iter(skill_streams(placed, planner.table, planner.physics, parents))))
    seen = {c.shot for c in existing}
    candidates = []
    simulations = attempts = 0
    refine_budget = min(8, budget // 3)
    seed_budget = budget - refine_budget
    while streams and simulations < seed_budget and attempts < budget * 6:
        for xy, stream in list(streams):
            check_planning_budget()
            if planner.budget is not None:
                planner.budget.check()
            try:
                shot = replace(next(stream), cue_position=xy)
            except StopIteration:
                streams.remove((xy, stream))
                continue
            attempts += 1
            if shot in seen:
                continue
            seen.add(shot)
            shot = make_executable(state, shot, planner.table, planner.physics)
            if shot is None:
                continue
            simulations += 1
            candidate = planner.evaluate(state, shot, goal)
            if candidate is not None:
                candidates.append(candidate)
            if simulations >= seed_budget:
                break
    # A real inverse solver for contact spin, plus targeted endpoint refinement.
    if parents and simulations < budget:
        extra, count = solve_contact_spin(planner, state, parents[0], min(4, budget - simulations))
        candidates.extend(extra)
        simulations += count
    targeted = [
        c
        for c in candidates
        if c.shot.technique
        in ("develop_cannon", "cannon_safety", "cross_double", "roll_up", "swerve", "masse")
    ]
    if targeted:
        cannons = [
            c
            for c in targeted
            if c.shot.technique in ("develop_cannon", "cannon_safety")
            and not c.transition.foul_points
        ]
        curves = [c for c in targeted if c.shot.technique in ("swerve", "masse")]
        parent = min(
            cannons or curves or targeted, key=lambda c: objective_error(state, c, planner.physics)
        )
        adjustments = (
            ((0, -2.0), (0, 2.0), (4, 5.0), (2, -0.08), (2, 0.08), (1, -0.15))
            if parent.shot.technique in ("swerve", "masse")
            else ((0, -0.15), (0, 0.15), (1, -0.15), (1, 0.15), (3, -0.12), (3, 0.12))
        )
        for dim, delta in adjustments:
            if simulations >= budget:
                break
            vector = np.append(parent.shot.vector(), parent.shot.elevation_deg)
            vector[dim] += delta
            shot = make_executable(
                state,
                parent.shot.with_vector(vector, planner.physics),
                planner.table,
                planner.physics,
            )
            if shot is None:
                continue
            simulations += 1
            candidate = planner.evaluate(state, shot, goal)
            if candidate is not None:
                candidates.append(candidate)
                if objective_error(state, candidate, planner.physics) < objective_error(
                    state, parent, planner.physics
                ):
                    parent = candidate
    families = {}
    for candidate in candidates:
        kind = candidate.shot.technique or candidate.shot.intent
        family = families.setdefault(
            kind, {"simulated": 0, "legal": 0, "scoring": 0, "contact_goal_met": 0}
        )
        family["simulated"] += 1
        family["legal"] += int(not candidate.transition.foul_points)
        family["scoring"] += int(
            bool(candidate.transition.points and not candidate.transition.foul_points)
        )
        family["contact_goal_met"] += int(
            candidate.tactics.get("contact_sequence", {}).get("verified") is True
        )
    return candidates, {"skill_simulations": simulations, "skill_families": families}


def assess_branches(planner, state, candidate, samples, seed, skill=None):
    """Joint pot/position and miss/safety assessment with every failure counted."""
    from .planner import perturb_physics, perturb_state, sample_execution_shot
    from .pockets import perturb_table
    from .safety import defensive_metrics
    from .shot_quality import continuation_profile

    if samples < 1:
        raise ValueError("At least one execution sample is required")
    rng = np.random.default_rng(seed)
    scored = missed = fouls = failed = 0
    next_comfort = []
    zone_hits = 0
    defense = []
    miss_attacks = []
    goals = 0
    skill_successes = 0
    for _ in range(samples):
        check_planning_budget()
        if planner.budget is not None:
            planner.budget.check()
        try:
            table = perturb_table(planner.table, planner.uncertainty, rng)
            physics = perturb_physics(planner.physics, planner.uncertainty, rng)
            before = perturb_state(state, table, physics, planner.uncertainty, rng)
            shot, _ = sample_execution_shot(
                candidate.shot, before, table, physics, planner.uncertainty, rng
            )
            if skill in ("swerve", "masse"):
                outcome = PooltoolSimulator(table, physics).simulate(
                    before, shot, execution=True, trajectories=True
                )
            else:
                outcome = PooltoolSimulator(table, physics).simulate(before, shot, execution=True)
            transition = adjudicate(before, shot, outcome, table, physics)
            if transition.foul_points:
                fouls += 1
            elif transition.points:
                scored += 1
                next_comfort.append(
                    continuation_profile(transition.state, table, physics, planner.uncertainty)[
                        "comfort_score"
                    ]
                )
                zone_hits += int(zone_profile(transition.state, outcome, table, physics)["inside"])
            else:
                missed += 1
                reply = defensive_metrics(transition.state, table, physics, planner.uncertainty)
                defense.append(reply.get("defensive_separation_value", 0.0))
                miss_attacks.append(reply.get("opponent_attack_prior", 1.0))
            from .position_play import contact_sequence

            goals += int(
                contact_sequence(outcome, shot)["verified"] is True and not transition.foul_points
            )
            if skill:
                from .skill_metrics import skill_result

                skill_successes += int(
                    skill_result(
                        skill,
                        before,
                        shot,
                        outcome,
                        transition,
                        table,
                        physics,
                        planner.uncertainty,
                    )["success"]
                    is True
                )
        except (ValueError, SimulationFailure):
            failed += 1
    result = {
        "samples": samples,
        "scoring": scored,
        "legal_misses": missed,
        "fouls": fouls,
        "failures": failed,
        "score_rate": scored / samples,
        "foul_or_failure_rate": (fouls + failed) / samples,
        "position_zone_hit_rate": zone_hits / samples,
        "contact_goal_rate": goals / samples,
        "next_comfort_on_pot": float(np.mean(next_comfort)) if next_comfort else None,
        "miss_opponent_attack_prior": float(np.mean(miss_attacks)) if miss_attacks else None,
        "miss_defense_value": float(np.mean(defense)) if defense else None,
        "both_branches_observed": bool(scored and missed),
        "scope": "small-sample physical estimate; absent branches are unknown",
    }
    # Do not invent a successful two-way shot just because all trials potted.
    result["two_way_supported"] = bool(
        scored and missed and not fouls and not failed and max(miss_attacks) <= 0.4
    )
    if skill:
        result["skill_success_rate"] = skill_successes / samples if skill != "two_way" else None
        result["skill_joint_supported"] = (
            result["two_way_supported"] if skill == "two_way" else None
        )
    return result


def probe_reply(planner, state, budget=6):
    """Physical escape/attack probes for this layout, not a personal weakness model."""
    if state.phase == "finished" or state.pending_choices or state.referee_required:
        return {"available": False, "reason": "terminal_or_referee_choice"}
    from .tactics import best_attack_prior

    shots = list(escape_seeds(state, planner.table, planner.physics, limit=max(6, budget)))
    shots += list(curved_seeds(state, planner.table, planner.physics, limit=4))
    # Interleave attacks/banks with escapes: legal contact alone is not safe.
    try:
        attacks = generate_candidates(state, planner.table, planner.physics, max(4, budget))
    except ValueError:
        attacks = []
    sequence = []
    for i in range(max(len(shots), len(attacks))):
        if i < len(attacks):
            sequence.append(attacks[i])
        if i < len(shots):
            sequence.append(shots[i])
    tried = legal = scoring = errors = snooker_returns = 0
    best_return = 0.0
    best = None
    nominal_budget = max(1, budget - 2)
    for shot in sequence:
        if tried >= nominal_budget:
            break
        check_planning_budget()
        if planner.budget is not None:
            planner.budget.check()
        shot = make_executable(state, shot, planner.table, planner.physics)
        if shot is None:
            continue
        tried += 1
        try:
            outcome = planner.simulator.simulate(state, shot)
            transition = adjudicate(state, shot, outcome, planner.table, planner.physics)
            if not transition.foul_points:
                legal += 1
                scoring += int(bool(transition.points))
                from .snookers import snooker_assessment

                snooker_returns += int(
                    not transition.kept_turn
                    and transition.state.phase != "finished"
                    and snooker_assessment(
                        transition.state, planner.table, planner.physics
                    ).snookered
                )
                concession = (
                    best_attack_prior(
                        transition.state, planner.table, planner.physics, planner.uncertainty
                    )
                    if not transition.kept_turn
                    else 0.0
                )
                quality = 1.0 + min(1.0, transition.points / 7.0) - concession
                if best is None or quality > best_return:
                    best_return = quality
                    best = shot
        except (ValueError, SimulationFailure):
            errors += 1
    noise_result = None
    if best is not None and budget > tried:
        from .planner import Candidate

        noise_result = assess_branches(
            planner,
            state,
            Candidate(best, None, None, 0),
            budget - tried,
            int(planner.rng.integers(0, 2**32 - 1)),
        )
    return {
        "available": True,
        "attempts": tried + (noise_result["samples"] if noise_result else 0),
        "nominal_attempts": tried,
        "legal_contacts_found": legal,
        "scoring_replies_found": scoring,
        "simulation_errors": errors,
        "best_reply": asdict(best) if best else None,
        "best_reply_quality": best_return,
        "exhausted": legal == 0,
        "snooker_returns_found": snooker_returns,
        "escape_trials": noise_result["samples"] if noise_result else 0,
        "escape_legal_rate": 1 - noise_result["foul_or_failure_rate"] if noise_result else None,
        "scope": "bounded constructive probes; exhaustion does not prove a forced foul",
    }


def refine_tactics(planner, state, candidates):
    """Inspect bounded finalists; retain measured uncertainty in the feature set."""
    ordered = sorted(candidates, key=lambda c: c.value, reverse=True)
    samples = planner.search.tactical_trials
    attack = [
        c
        for c in ordered
        if not c.transition.foul_points and (c.transition.points or c.shot.technique == "two_way")
    ]
    tested = attack[: planner.search.tactical_top_k]
    two_way = next((c for c in attack if c.shot.technique == "two_way"), None)
    if two_way is not None and tested and all(two_way is not c for c in tested):
        tested[-1] = two_way
    branch_count = 0
    for candidate in tested:
        if not samples:
            break
        result = assess_branches(
            planner, state, candidate, samples, int(planner.rng.integers(0, 2**32 - 1))
        )
        candidate.tactics["branches"] = result
        branch_count += samples
        bonus = 0.8 * result["position_zone_hit_rate"] - 3.0 * result["foul_or_failure_rate"]
        if result["miss_opponent_attack_prior"] is not None:
            bonus -= (result["legal_misses"] / samples) * 2.0 * result["miss_opponent_attack_prior"]
        if result["two_way_supported"]:
            bonus += 0.5
            candidate.tactics["nominal_attack_miss"] = False
        candidate.value += bonus
    replies = 0
    defenders = [c for c in ordered if not c.transition.foul_points and not c.transition.kept_turn]
    from .safety import assess_reply, confirmed_scoring_reply

    for candidate in defenders[: planner.search.tactical_top_k]:
        budget = planner.search.reply_probe_budget
        if budget <= 0:
            break
        state_after = candidate.transition.state
        geometry = candidate.tactics.get("defense")
        physics_check = (assess_reply(state_after, planner.table, planner.physics, planner.uncertainty,
                                     simulator=planner.simulator, max_trials=min(2, budget))
                         if geometry else {})
        attempts = physics_check.get("physical_reply", {}).get("attempts", 0)
        replies += attempts
        result = probe_reply(planner, state_after, budget - attempts) if budget > attempts else {}
        candidate.tactics["reply_probe"] = result
        replies += result.get("attempts", 0)
        if geometry:
            measured = physics_check or geometry
            if result.get("scoring_replies_found") and not measured.get("opponent_attack_available"):
                measured = confirmed_scoring_reply(measured, {"source": "tactical_reply_probe"})
            candidate.tactics["defense"] = measured
            candidate.value += measured["defensive_separation_value"] - geometry["defensive_separation_value"]
        if result.get("scoring_replies_found"):
            candidate.value -= 1.5
        if result.get("legal_contacts_found"):
            candidate.value -= 0.35 * result["best_reply_quality"]
        from .strategy import score_context

        if result.get("snooker_returns_found") and score_context(state).opponent_needs_penalties:
            candidate.value -= 1.5
        # No positive bonus for failing to find a reply in a tiny budget.
    return {"tactical_branch_simulations": branch_count, "tactical_reply_simulations": replies}


def continuation_lines(planner, root, depth=2, width=2, per_node=4):
    """Finite own-visit beam (red-colour-red / clearance); does not enable PUCT."""
    player = root.transition.state.player
    beam = [(root.transition.state, 0.0, [], 1.0)]
    lines = []
    simulations = 0
    for ply in range(depth):
        next_beam = []
        for state, value, path, reliability in beam:
            if (
                state.phase == "finished"
                or state.referee_required
                or state.pending_choices
                or state.player != player
            ):
                lines.append((value, path, reliability, state))
                continue
            try:
                shots = generate_candidates(state, planner.table, planner.physics, per_node)
            except ValueError:
                shots = []
            options = []
            for shot in shots:
                simulations += 1
                candidate = planner.evaluate(state, shot)
                if (
                    candidate is not None
                    and not candidate.transition.foul_points
                    and candidate.transition.points
                ):
                    options.append(candidate)
            from .quality_screen import screen_candidate_quality

            # Do not run a foul-recovery search in a continuation beam: stopping
            # the visit here is the relevant result.
            if options:
                saved_diagnostics = planner.last_candidate_diagnostics.copy()
                # Reject unverified fragile corners rather than spending an
                # unbounded extra recovery budget inside each beam leaf.
                options = screen_candidate_quality(
                    planner, state, options, noise=False, recover=False
                )
                planner.last_candidate_diagnostics = saved_diagnostics
                options = [
                    c
                    for c in options
                    if c.transition.points
                    and not c.transition.foul_points
                    and (c.transition.kept_turn or c.transition.state.phase == "finished")
                ]
            for candidate in sorted(options, key=lambda c: c.value, reverse=True)[:width]:
                quality = candidate.tactics.get("attack_success_prior")
                quality = 0.5 if quality is None else quality
                comfort = candidate.tactics.get("position", {}).get("comfort_score", 0.0)
                score = value + (0.65**ply) * (candidate.transition.points / 7.0 + comfort)
                record = {
                    "shot": asdict(candidate.shot),
                    "points": candidate.transition.points,
                    "next_phase": candidate.transition.state.phase,
                    "clearance_on": candidate.transition.state.clearance_on,
                    "cue_destination": list(candidate.transition.state.cue.xy),
                    "position_zone": candidate.tactics.get("position_zone"),
                }
                next_beam.append(
                    (candidate.transition.state, score, path + [record], reliability * quality)
                )
            if not options:
                lines.append((value, path, reliability, state))
        beam = sorted(next_beam, key=lambda row: row[1] * row[3], reverse=True)[:width]
        if not beam:
            break
    lines.extend((value, path, reliability, state) for state, value, path, reliability in beam)
    if not lines:
        return None, simulations
    value, path, reliability, _ = max(lines, key=lambda row: row[0] * row[2])
    return {
        "strokes": path,
        "depth_reached": len(path),
        "prior_product": reliability,
        "sequence_value": value * reliability,
        "branch_width": width,
        "scope": "bounded same-visit physical sequence; priors are not calibrated",
    }, simulations


def reserve_tactical_candidates(pool, selected):
    """Retain useful verified alternatives, without forcing a technique."""
    selected = list(selected)
    if len(selected) < 6:
        return selected

    def family(c):
        if c.tactics.get("branches", {}).get("two_way_supported"):
            return "two_way"
        if c.tactics.get("contact_sequence", {}).get("verified"):
            return "contact_goal"
        if c.tactics.get("position_zone", {}).get("inside"):
            return "zone"
        return None

    best = max((c.value for c in selected), default=0.0)
    for name in ("two_way", "contact_goal", "zone"):
        if any(family(c) == name for c in selected):
            continue
        candidate = next(
            (
                c
                for c in pool
                if family(c) == name and not c.transition.foul_points and c.value >= best - 4
            ),
            None,
        )
        indices = [
            i
            for i, c in enumerate(selected)
            if i > 0
            and family(c) is None
            and sum(bool(s.transition.points) == bool(c.transition.points) for s in selected) > 1
        ]
        if candidate is not None and indices:
            selected[min(indices, key=lambda i: selected[i].value)] = candidate
    return sorted(selected, key=lambda c: c.value, reverse=True)
