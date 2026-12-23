"""Publish real, executable previews before spending the remaining search budget."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, replace
from itertools import count, islice

import numpy as np

from .attack_priority import simple_attack, verified_simple_row
from .breakoff import breakoff_result, breakoff_seeds
from .cueing import assess_cueing, make_executable
from .game_jobs import _loaded_policy, _PolicyUsage
from .game_planning import PlanningSettings
from .game_shot_quality import annotate_plan, continuation_profile, position_bonus
from .game_shot_seeds import kick_seeds, spin_variations
from .geometry import angle, path_clear, pot_options
from .model import PhysicsConfig, SearchConfig, Shot, State, TableConfig, UncertaintyConfig
from .physics import PooltoolSimulator, SimulationFailure, apply_placement
from .planner import (
    Candidate,
    Planner,
    perturb_physics,
    perturb_state,
    sample_execution_shot,
    value_of_transition,
)
from .planning_budget import PlanningBudget, PlanningStopped, budget_scope
from .pockets import perturb_table
from .route_quality import route_diagnostics
from .safety import directed_safety_seeds
from .rules import adjudicate
from .shot_seeds import attack_speed_seed
from .shot_quality import corner_routes
from .tactics import best_attack_prior, candidate_difficulty


def shot_key(shot):
    """Stable option identity; physically distinct cue placements stay distinct."""
    data = shot if isinstance(shot, dict) else asdict(shot)
    phi = data["phi_deg"] % 360
    xy = data.get("cue_position")
    return (phi, data["cue_speed_mps"], data["side"],
            data["top"], data["elevation_deg"], data.get("target_id"),
            data.get("pocket_id"), data.get("decision"),
            tuple(xy) if xy is not None else None)


def seed_shots(state, table, physics, phased, budget, recovery=False):
    """Cheap direct-pot seeds first, then visible thin contacts and kick escapes."""
    # These are still simulated and cue-checked by the caller; no idealized
    # endpoint is used as a substitute for a physical preview.
    from .escape_control import retry_seeds
    yield from retry_seeds(state,table,physics)
    for shot in breakoff_seeds(state, table, physics):
        budget.check()
        yield shot
    placements = [None]
    if state.cue_in_hand:
        from .placement import candidate_placements
        placements = candidate_placements(state,table,physics,6)
    for xy in placements:
        budget.check()
        placed = replace(state, balls=tuple(replace(b, x=xy[0], y=xy[1]) if b.id == "cue" else b
                                           for b in state.balls), cue_in_hand=False) if xy else state
        options = pot_options(placed, table, physics)
        if phased:
            options = sorted(options, key=lambda o: (
                not (0.12 <= o[5] <= 1.2 and o[6] <= 1.2 and o[4] >= math.cos(math.radians(35))),
                o[5] + o[6], -o[0]))
        attacks = []
        for _, target, pocket, ghost, cut, dc, do in options[:8]:
            base = attack_speed_seed(physics, dc, do, cut)
            centre = Shot(angle(ghost - placed.cue.xy), min(base*1.3, 2.6),
                          target_id=target, pocket_id=pocket, intent="attack", cue_position=xy)
            variants = list(spin_variations(centre, physics))
            from .stroke_control import tip_seed
            stun=replace(centre,cue_speed_mps=min(base,2.6),top=tip_seed(dc,min(base,2.6),physics,0.))
            attacks.extend(([stun] if state.cue_in_hand else [])+[centre, *variants[::3], replace(centre, cue_speed_mps=min(base, 2.6)),
                            replace(centre, cue_speed_mps=min(base*1.6, 2.6)), *variants[1::3], *variants[2::3]])
        contacts = []
        for target in sorted(placed.legal_ids, key=lambda i: np.linalg.norm(placed.by_id[i].xy-placed.cue.xy)):
            delta = placed.by_id[target].xy - placed.cue.xy
            distance = float(np.linalg.norm(delta))
            half = math.degrees(math.asin(min(.999, 2*physics.radius/max(distance, 1e-8))))
            base = min(2.2, max(.7, .5+.6*math.sqrt(distance)))
            for fraction in (.94, -.94, .65, -.65, 0):
                phi = angle(delta)+fraction*half
                direction = np.array((math.cos(math.radians(phi)), math.sin(math.radians(phi))))
                along = float(delta@direction)
                offset2 = max(0.0, float(delta@delta)-along*along)
                contact = placed.cue.xy + direction*(along-math.sqrt(max(0, (2*physics.radius)**2-offset2)))
                if not path_clear(placed, placed.cue.xy, contact, {"cue", target}, physics.radius):
                    continue
                for speed in (base, min(2.6, base*1.35)):
                    contacts.append(Shot(phi, speed, target_id=target,
                                         intent="safety", cue_position=xy))
        if recovery:
            yield from contacts[:6]
            yield from kick_seeds(placed, table, physics, budget, xy)
        # Test a defense before spending the whole first budget on attack variants.
        if phased:
            yield from attacks[:5]
            yield from contacts[:4]
            yield from attacks[5:12]
            yield from contacts[:18]
            yield from attacks[12:]
            yield from contacts[18:]
        else:
            for index in range(max(len(attacks), len(contacts))):
                if index < len(attacks):
                    yield attacks[index]
                if index < len(contacts):
                    yield contacts[index]
        yield from kick_seeds(placed, table, physics, budget, xy)
        from .tactical_planning import skill_streams
        for shot in skill_streams(placed, table, physics):
            budget.check()
            yield replace(shot, cue_position=xy)


def candidate_preview(planner, state, shot, *, refine_corner=False):
    planner.budget.check()
    shot = make_executable(state, shot, planner.table, planner.physics)
    if shot is None:
        return None, None
    outcome = planner.simulator.simulate(state, shot, trajectories=True)
    if refine_corner and shot.intent == "attack":
        from .shot_feedback import direct_corner_correction, verified_direct_pot

        corrected = direct_corner_correction(state, shot, outcome, planner.table, planner.physics)
        if corrected is not None:
            # Reuse the normal executable/physics/rules checks. Recursion stops
            # after one attempt, and never changes an already published shot.
            try:
                candidate, plan = candidate_preview(planner, state, corrected)
            except (SimulationFailure, ValueError):
                candidate = None
            if verified_direct_pot(candidate, shot.pocket_id):
                return candidate, plan
    transition = adjudicate(state, shot, outcome, planner.table, planner.physics)
    if transition.foul_points:
        return None, None
    if (not transition.points and shot.intent in ("attack", "bank", "multi_bank", "plant")
            and shot.technique != "two_way"):
        # A legal underhit is not a successful attack or a deliberate safety.
        return None, None
    route = route_diagnostics(outcome, shot.target_id)
    if transition.points and route.get("target_potted"):
        shot = replace(shot, pocket_id=route["target_pocket_id"] or shot.pocket_id,
                       intent=shot.intent if shot.intent in ("plant", "multi_bank") else
                       "bank" if route["target_cushion_before_pot"] else "attack")
    tactics = candidate_difficulty(state, shot, transition, planner.table, planner.physics, planner.uncertainty)
    tactics["nominal_route"] = route
    from .shot_feedback import diagnose_shot
    tactics["shot_feedback"]=diagnose_shot(state,shot,outcome,planner.table,planner.physics)
    from .position_play import endpoint_tactics
    tactics.update(endpoint_tactics(state, shot, transition, outcome, planner.table, planner.physics))
    value = value_of_transition(state, transition, planner.table, planner.physics,
                                uncertainty=planner.uncertainty)
    value += tactics["tactical_bonus"]
    from .safety import DEFENSIVE_STROKES, defensive_metrics

    if shot.intent in DEFENSIVE_STROKES and transition.state.player != state.player:
        tactics["defense"] = defensive_metrics(
            transition.state, planner.table, planner.physics, planner.uncertainty)
        value += tactics["defense"].get("defensive_separation_value", 0)
    opening = breakoff_result(state, transition, planner.table, planner.physics, planner.uncertainty)
    if opening is not None:
        tactics["breakoff"] = opening
    tactics["learned_value_bonus"] = 0.0
    if planner.policy and transition.state.phase != "finished":
        sign = 1 if transition.state.player == state.player else -1
        tactics["learned_value_bonus"] = planner.search.learned_value_weight * sign * float(np.clip(
            planner.policy.value(transition.state, planner.table, planner.physics), -2, 2))
        value += tactics["learned_value_bonus"]
    candidate = Candidate(shot, outcome, transition, value, tactics=tactics)
    if not transition.points and shot.technique == "two_way":
        from .tactical_planning import assess_branches
        branches = assess_branches(planner, state, candidate, max(4, planner.search.tactical_trials),
                                   int(planner.rng.integers(0, 2**32-1)))
        if not branches["two_way_supported"]:
            return None, None
        tactics["branches"] = branches
    plan = {
        "schema_version": 1, "source": "progressive_physical_search",
        "shot": asdict(shot), "input_state": apply_placement(state, shot, planner.table, planner.physics).to_dict(),
        "executable_recommendation": True,
        "nominal": {
            "trajectories": outcome.trajectories, "trajectories_3d": outcome.trajectories_3d,
            "events": outcome.events, "potted": outcome.potted, "points": transition.points,
            "foul_points": transition.foul_points, "foul_reasons": transition.reasons,
            "duration_seconds": outcome.duration, "cue_destination_m": outcome.final_positions.get("cue"),
            "next_state": transition.state.to_dict(),
        },
        "execution": {"cueing": assess_cueing(apply_placement(state, shot, planner.table, planner.physics),
                                               shot, planner.table, planner.physics).to_dict()},
        "tactical_decision": {"selected": tactics, "reason": "已通过名义物理检查，正在比较走位与执行风险"},
        "robustness": {"robust_score": value, "legal_scoring_rate": None, "samples": 0},
        "thinking": {"stage": "initial", "label": "初筛方案", "simple_verified": False},
    }
    annotate_plan(plan, state, planner.table, planner.physics, planner.uncertainty)
    return candidate, plan


def preview_for_candidate(planner,state,candidate,previews):
    """A refined candidate needs its own nominal path before verification."""
    if id(candidate) not in previews:
        rendered,plan=candidate_preview(planner,state,candidate.shot)
        if rendered is None or plan is None:return None
        plan['shot']=asdict(candidate.shot)
        plan['tactical_decision']['selected']=candidate.tactics
        previews[id(candidate)]=plan
    return previews[id(candidate)]


def verify_option(planner, state, candidate, original, seed):
    from .position_play import endpoint_tactics
    from .safety import DEFENSIVE_STROKES, assess_reply, defensive_metrics
    if planner.search.escape_risk_screen:
        planner.shared_execution_screen(state, [candidate])
    values, pots, fouls, errors, next_priors, next_comfort = [], 0, 0, 0, [], []
    miss_attacks, miss_defense, zone_hits = [], [], 0
    fragile = corner_routes(candidate.tactics.get("nominal_route", {}),
                            candidate.tactics.get("potted_routes", {}))
    samples = max(12 if fragile else 2, planner.search.robust_samples)
    for index in range(samples):
        planner.budget.check()
        rng = np.random.default_rng(seed + index*104729)
        try:
            table = perturb_table(planner.table, planner.uncertainty, rng)
            physics = perturb_physics(planner.physics, planner.uncertainty, rng)
            before = perturb_state(state, table, physics, planner.uncertainty, rng)
            executed, _ = sample_execution_shot(candidate.shot, before, table, physics, planner.uncertainty, rng)
            outcome = PooltoolSimulator(table, physics).simulate(before, executed, execution=True)
            transition = adjudicate(before, executed, outcome, table, physics)
            scoring = bool(transition.points and not transition.foul_points)
            pots += scoring
            fouls += bool(transition.foul_points)
            if scoring:
                next_priors.append(best_attack_prior(transition.state, table, physics, planner.uncertainty))
                profile = continuation_profile(transition.state, table, physics, planner.uncertainty)
                next_comfort.append(profile["comfort_score"])
            endpoint = endpoint_tactics(before, executed, transition, outcome, table, physics)
            zone_hits += int(scoring and endpoint.get("position_zone", {}).get("inside", False))
            if not scoring:
                from .rules import resolve_decision
                reply=transition.state
                if 'accept' in reply.pending_choices:
                    reply=resolve_decision(reply,'accept',table,physics)
                defense = defensive_metrics(reply, table, physics, planner.uncertainty)
                miss_attacks.append(defense.get("opponent_attack_prior", 1.))
                miss_defense.append(defense.get("defensive_separation_value", 0.))
            values.append(value_of_transition(before, transition, table, physics,
                                             directed_safety=(planner.search.directed_safety
                                                              or candidate.shot.intent in DEFENSIVE_STROKES),
                                             uncertainty=planner.uncertainty)
                          + (position_bonus(profile) if scoring else 0)
                          + endpoint["tactical_bonus"])
        except (ValueError, SimulationFailure):
            errors += 1
            fouls += 1
            values.append(-20.0)
            miss_attacks.append(1.)
    plan = dict(original)
    mean, std = float(np.mean(values)), float(np.std(values))
    tail = float(np.mean(sorted(values)[:max(1, math.ceil(samples*.2))]))
    plan["robustness"] = {
        "robust_score": (1-planner.search.lower_tail_weight)*mean + planner.search.lower_tail_weight*tail
                        - planner.search.risk_aversion*std + candidate.tactics.get("learned_value_bonus", 0),
        "legal_scoring_rate": pots/samples, "foul_or_failure_rate": fouls/samples,
        "samples": samples, "simulation_failures": errors,
    }
    prior = candidate.tactics.get("attack_success_prior")
    effective = min(pots/samples, math.sqrt(max(0, prior)*pots/samples)) if prior is not None else pots/samples
    selected = {**candidate.tactics, "effective_scoring_estimate": effective,
                "mean_next_pot_prior_given_score": float(np.mean(next_priors)) if next_priors else None,
                "mean_next_comfort_given_score": float(np.mean(next_comfort)) if next_comfort else None}
    nominal = candidate.transition
    if (candidate.shot.intent in DEFENSIVE_STROKES and not nominal.foul_points
            and not nominal.points and nominal.state.player != state.player):
        previous = selected.get("defense", {})
        verified = assess_reply(nominal.state, planner.table, planner.physics, planner.uncertainty,
                                simulator=planner.simulator, max_trials=3)
        if verified:
            selected["defense"] = {**previous, **verified}
            plan["robustness"]["robust_score"] += (
                verified.get("defensive_separation_value", 0)
                - previous.get("defensive_separation_value", 0)
            )
    selected["branches"] = {
        "samples": samples, "scoring": pots, "legal_misses": samples-pots-fouls,
        "fouls": fouls-errors, "failures": errors, "score_rate": pots/samples,
        "foul_or_failure_rate": fouls/samples, "position_zone_hit_rate": zone_hits/samples,
        "miss_opponent_attack_prior": float(np.mean(miss_attacks)) if miss_attacks else None,
        "miss_defense_value": float(np.mean(miss_defense)) if miss_defense else None,
        "both_branches_observed": bool(pots and miss_attacks),
        "two_way_supported": bool(pots and miss_attacks and not fouls and max(miss_attacks)<=.4),
        "scope": "small-sample physical estimate; absent branches are unknown",
    }
    if candidate.shot.intent in ('escape','multi_escape'):
        from .escape_control import assess_escape,escape_quality,planned_rails
        control=candidate.tactics.get('escape_control')
        if not control:
            control=assess_escape(state,candidate.shot,planner.table,planner.physics,planner.uncertainty,
                samples=planner.search.escape_assess_samples,seed=seed+77149)
            rails=planned_rails(candidate.shot,candidate.outcome)
            control.update(rails=rails,quality=escape_quality(control,rails,planner.search,state),reference_is_hard_gate=False)
        selected['escape_control']=control
        plan['robustness']['robust_score']+=control['quality']
    row = {**plan["robustness"], "candidate": candidate, "tactics": selected}
    simple = planner.search.simple_attack_priority and verified_simple_row(row, state, planner.physics)
    label = "模型提议 · 物理复核" if candidate.tactics.get("proposal_source") == "learned" else "风险已复核"
    plan["thinking"] = {"stage": "verified", "label": label, "simple_verified": bool(simple)}
    plan["tactical_decision"] = {**original["tactical_decision"], "selected": selected,
        "reason": "存在可靠简单进攻，优先进攻并比较下一杆走位" if simple else "已比较执行扰动下的得分与犯规风险"}
    annotate_plan(plan, state, planner.table, planner.physics, planner.uncertainty)
    return plan


def progressive_plan(payload, publish, cancelled):
    # Include geometric/cueing loops in the interactive deadline as well as
    # physics calls. Training and ordinary offline planning have no active scope.
    deadline = payload["deadline"]
    # The first previews and their execution checks can exhaust a small budget
    # before the first call to Planner.plan. Charge them to the same allowance.
    config = payload["search"]
    budget = PlanningBudget(
        float("inf") if deadline is None else deadline - .12, cancelled,
        max_physics_calls=config.get("physics_call_budget", 0),
        stage_limits=config.get("physics_stage_limits"),
    )
    with budget_scope(budget):
        result = _progressive_plan(payload, publish, cancelled, budget)
    return {**result, "planning_telemetry": budget.snapshot()}


def _progressive_plan(payload, publish, cancelled, budget):
    started = payload["started"]
    settings = PlanningSettings(**payload["settings"])
    unlimited = payload["deadline"] is None
    # Leave time for the final small event before the independent hard watchdog.
    state = State.from_dict(payload["state"])
    table, physics = TableConfig(**payload["table"]), PhysicsConfig(**payload["physics"])
    uncertainty = UncertaintyConfig(**payload["uncertainty"])
    search = settings.search_config(SearchConfig(**payload["search"]))
    search = replace(search, seed=payload["seed"])
    policy, identity = None, None
    first_seconds, published, examined, failures = None, 0, 0, 0

    def progress(phase, text):
        publish({"kind": "progress", "phase": phase, "message": text,
                 "examined": examined, "failures": failures})

    def emit(plan):
        nonlocal first_seconds, published
        budget.check()
        annotate_plan(plan, state, table, physics, uncertainty)
        if any("corner" in reason for reason in plan["automatic_rejection_reasons"]):
            return
        if first_seconds is None:
            first_seconds = time.monotonic()-started
        if (plan.get("executable_recommendation") and not plan.get("nominal", {}).get("foul_points")
                and not plan.get("shot", {}).get("decision")):
            budget.mark_first_legal(plan.get("thinking", {}).get("stage", budget.current_stage))
        plan = {**plan, "planning_telemetry": budget.snapshot()}
        plan = policy.attach(plan, identity) if policy else plan
        publish({"kind": "option", "plan": plan, "elapsed": time.monotonic()-started})
        published += 1

    try:
        budget.check()
        if payload.get("checkpoint"):
            progress("model", "正在核对已载入模型")
            loaded, identity = _loaded_policy(payload["checkpoint"], payload["device"], payload.get("checkpoint_sha256"))
            import torch

            torch.set_num_threads(1)
            policy = _PolicyUsage(loaded)
        planner = Planner(table, physics, uncertainty, search, policy, budget=budget)
        if state.pending_choices:
            plan = planner.plan(state)
            plan["thinking"] = {"stage": "search", "label": "裁判选择", "simple_verified": False}
            emit(plan)
            return {"reason": "completed", "first_seconds": first_seconds}
        progress("initial", "先寻找可出杆的简单进攻或合法防守")
        use_proposer = bool(search.shot_proposal_checkpoint and search.shot_proposal_budget
                             and not state.cue_in_hand and state.legal_ids)
        candidates, previews, seen = [], {}, set()
        for shot in seed_shots(state, table, physics, settings.phased, budget, payload.get("recovery", False)):
            budget.check()
            if shot_key(shot) in seen:
                continue
            seen.add(shot_key(shot))
            examined += 1
            try:
                with budget.stage("initial"):
                    candidate, plan = candidate_preview(planner, state, shot, refine_corner=True)
            except (SimulationFailure, ValueError):
                failures += 1
                continue
            if plan is not None:
                if any(reason in ("corner_jaw_large_deflection",
                                  "same_side_corner_contact_outside_conservative_envelope")
                       for reason in plan["automatic_rejection_reasons"]):
                    continue
                candidates.append(candidate)
                previews[id(candidate)] = plan
                emit(plan)
                if len(candidates) >= (2 if use_proposer else 6):
                    break
                if time.monotonic()-started >= settings.first_seconds:
                    break
            if examined % 5 == 0:
                progress("initial", "继续检查可执行路线；尚未找到时不会随意出杆")
            if not candidates and time.monotonic()-started >= settings.first_seconds:
                break
        if use_proposer:
            from .quality_screen import screen_candidate_quality

            generated, _ = planner.learned_candidates(state, (candidate.shot for candidate in candidates))
            if generated:
                verified_nominal = screen_candidate_quality(planner, state, generated, recover=False)
                candidates.extend(sorted(verified_nominal, key=lambda candidate: candidate.value, reverse=True)[:2])
        if candidates:
            progress("verify", "已有可出杆方案，继续复核风险并补充备选")
            candidates=planner.apply_preferences(state,candidates)
            if policy:
                candidates = policy.rank(state, candidates, table, physics)
            verified_simple = False
            for index, candidate in enumerate(candidates):
                original=preview_for_candidate(planner,state,candidate,previews)
                if original is None:continue
                with budget.stage("early_verification"):
                    plan = verify_option(planner, state, candidate, original, payload["seed"]+104729)
                emit(plan)
                verified_simple |= plan.get("thinking", {}).get("simple_verified", False)
            if search.directed_safety and not verified_simple and not state.cue_in_hand:
                for shot in islice(directed_safety_seeds(state, table, physics), 4):
                    budget.check()
                    if shot_key(shot) in seen:
                        continue
                    seen.add(shot_key(shot))
                    examined += 1
                    try:
                        defense, option = candidate_preview(planner, state, shot)
                        if defense is not None and defense.tactics.get("defense", {}).get(
                            "opponent_easy_direct_pot"
                        ) is False:
                            emit(option)
                            emit(verify_option(planner, state, defense, option, payload["seed"]+104729))
                            break
                    except (SimulationFailure, ValueError):
                        failures += 1
            # Keep spin/position refinement ahead of the much larger CEM and
            # opponent search, which may exhaust a short interactive deadline.
            attacks = [c for c in candidates if c.transition.points and not any(
                c.tactics.get("nominal_route", {}).get(k) for k in (
                    "same_side_cushion_before_corner_pot", "target_jaw_before_pot"))]
            for parent in attacks[:2]:
                for shot in spin_variations(parent.shot, physics):
                    budget.check()
                    if shot_key(shot) in seen:
                        continue
                    seen.add(shot_key(shot))
                    try:
                        variant, option = candidate_preview(planner, state, shot)
                        if variant is not None:
                            emit(option)
                            emit(verify_option(planner, state, variant, option, payload["seed"]+104729))
                    except (SimulationFailure, ValueError):
                        failures += 1
        passes = count() if unlimited else range({"fast": 1, "standard": 2, "deep": 3}[settings.profile])
        for iteration in passes:
            budget.check()
            message = (f"已进入第 {iteration + 1} 轮分析，可停止并选择已有方案" if unlimited
                       else "继续搜索走位、防守与其他进袋路线；可随时选择已有方案出杆")
            progress("search", message)
            iteration_search = replace(search, seed=search.seed + iteration * 3571)
            if unlimited:
                growth = min(iteration, 4)
                iteration_search = replace(iteration_search, max_candidates=search.max_candidates + 8 * growth,
                                           robust_samples=search.robust_samples + 2 * growth,
                                           cem_iterations=search.cem_iterations + min(growth, 2))
            planner = Planner(table, physics, uncertainty, iteration_search, policy, budget=budget)
            discovered = 0

            def discovered_candidate(before, candidate):
                nonlocal discovered
                if discovered >= 3 or before != state or candidate.transition.foul_points:
                    return
                if shot_key(candidate.shot) in seen:
                    return
                seen.add(shot_key(candidate.shot))
                try:
                    _, option = candidate_preview(planner, state, candidate.shot)
                except (SimulationFailure, ValueError):
                    return
                if option is not None:
                    emit(option)
                    discovered += 1

            planner.on_candidate = discovered_candidate
            try:
                plan = planner.plan(state)
            except SimulationFailure:
                if not unlimited:
                    raise
                failures += 1
                # No route in this pass. Change the seed on the next pass.
                cancelled.wait(.1)
                seen.clear()
                continue
            if plan.get("executable_recommendation") and not plan["nominal"]["foul_points"]:
                learned = plan.get("tactical_decision", {}).get("selected", {}).get("proposal_source") == "learned"
                plan["thinking"] = {"stage": "search", "label": "模型提议 · 物理复核" if learned else "综合搜索", "simple_verified":
                    bool(plan.get("tactical_decision", {}).get("simple_attack_priority", {}).get("applied"))}
                emit(plan)
                for alternative in plan.get("alternatives", [])[:3]:
                    budget.check()
                    if alternative.get("foul_or_failure_rate", 1) > .5:
                        continue
                    try:
                        candidate, option = candidate_preview(planner, state, Shot(**alternative["shot"]))
                    except (SimulationFailure, ValueError):
                        continue
                    if option is not None:
                        option["robustness"] = {**alternative, "samples": iteration_search.robust_samples}
                        learned = alternative.get("proposal_source") == "learned"
                        if learned:
                            option["tactical_decision"]["selected"]["proposal_source"] = "learned"
                        option["thinking"] = {"stage": "search", "label": "模型提议 · 物理复核" if learned else "综合搜索", "simple_verified":
                            bool(simple_attack(candidate, state, physics) and alternative.get("legal_scoring_rate", 0) >= .85
                                 and alternative.get("foul_or_failure_rate", 1) <= .05)}
                        emit(option)
            if unlimited:
                # The controller deduplicates retained options. Bound per-pass memory
                # while still allowing an existing route to gain more evidence.
                seen.clear()
        return {"reason": "completed", "first_seconds": first_seconds, "examined": examined}
    except PlanningStopped as error:
        return {"reason": str(error), "first_seconds": first_seconds, "examined": examined}
