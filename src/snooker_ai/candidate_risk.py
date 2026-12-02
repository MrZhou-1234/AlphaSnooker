"""Bounded, explicitly uncertain execution checks for cushion/escape routes."""
from __future__ import annotations

import numpy as np

from .cueing import ExecutionBlocked
from .physics import PooltoolSimulator, SimulationFailure
from .planning_budget import check_planning_budget
from .rules import adjudicate


def summarize_attempts(rows):
    n = len(rows)
    if not n:
        return {"samples": 0, "legal_any": 0.0, "legal_score": 0.0,
                "foul": 1.0, "score": 0.0, "simulation_error": 1.0,
                "failure_rate": 1.0, "legal_any_wilson95": None}
    from .planner import wilson
    legal_count = sum(bool(r.get("legal")) for r in rows)
    score = sum(bool(r.get("score")) for r in rows) / n
    foul = sum(bool(r.get("foul")) for r in rows) / n
    error = sum(bool(r.get("error")) for r in rows) / n
    return {"samples": n, "legal_any": legal_count / n, "legal_score": score,
            "foul": foul, "score": score, "simulation_error": error,
            "failure_rate": 1.0 - legal_count / n,
            "legal_any_wilson95": wilson(legal_count, n),
            "scope": "small-sample screen; not a calibrated reliability guarantee"}


def assess_candidate(state, shot, table, physics, uncertainty, *, samples=4,
                     seed=911, noise=True):
    from .planner import perturb_physics, perturb_state, sample_execution_shot
    from .pockets import perturb_table
    if samples < 1:
        raise ValueError("At least one execution sample is required")
    rows = []
    for index in range(int(samples)):
        check_planning_budget()
        # Separate world and actuator streams: rejection cannot move the world.
        world_rng = np.random.default_rng(np.random.SeedSequence([int(seed), index, 24121, 0]))
        execution_rng = np.random.default_rng(np.random.SeedSequence([int(seed), index, 24121, 1]))
        try:
            actual_table = perturb_table(table, uncertainty, world_rng) if noise else table
            actual_physics = perturb_physics(physics, uncertainty, world_rng) if noise else physics
            observed = perturb_state(state, actual_table, actual_physics, uncertainty, world_rng) if noise else state
            executed, _ = sample_execution_shot(
                shot, observed, actual_table, actual_physics, uncertainty, execution_rng, noise
            )
            outcome = PooltoolSimulator(actual_table, actual_physics).simulate(observed, executed, execution=True)
            transition = adjudicate(observed, executed, outcome, actual_table, actual_physics)
            rows.append({"legal": not bool(transition.foul_points),
                         "score": bool(transition.points) and not bool(transition.foul_points),
                         "foul": bool(transition.foul_points), "error": False})
        except (ValueError, SimulationFailure, ExecutionBlocked):
            # Errors are distinct from rule fouls, but both count as failures.
            rows.append({"legal": False, "score": False, "foul": False, "error": True})
    return summarize_attempts(rows)


def screen_escape_candidates(candidates, state, table, physics, uncertainty, *,
                             samples=4, min_legal=0.90, max_foul=0.10, top_k=6,
                             seed=911, noise=True, all_actions=False):
    """Remove observed failures; fall back only if no other candidate remains.

    Untested candidates are unknown. Four successful trials are observations,
    not proof that the true legality probability exceeds ninety percent.
    """
    if not candidates or not noise or samples <= 0 or top_k <= 0:
        return candidates, []
    if not 0 <= min_legal <= 1 or not 0 <= max_foul <= 1:
        raise ValueError("Execution-screen thresholds must be probabilities")
    def control_key(candidate):
        shot=candidate.shot
        if not all(hasattr(shot,key) for key in ("phi_deg","cue_speed_mps","side","top","elevation_deg")):
            return id(candidate)
        position=getattr(shot,"cue_position",None)
        return (shot.target_id,shot.pocket_id,shot.intent,
                tuple(round(float(getattr(shot,key)),5) for key in ("phi_deg","cue_speed_mps","side","top","elevation_deg")),
                tuple(round(float(x),6) for x in position) if position is not None else None,
                shot.technique if shot.technique in ("swerve","masse") else "ordinary",
                tuple(getattr(shot,"contact_sequence",())))

    ordered = sorted(candidates, key=lambda c: c.value, reverse=True)

    def high_risk(candidate):
        if getattr(candidate.shot, "decision", None):
            return False
        route = candidate.tactics.get("nominal_route", {}) or {}
        intent = getattr(candidate.shot, "intent", "")
        if route.get("cue_cushion_before_first_ball") or intent in ("escape", "multi_escape"):
            return True
        if route.get("target_jaw_before_pot") or (intent in ("bank", "multi_bank") and route.get("target_cushion_before_pot")):
            return True
        difficulty = candidate.tactics.get("difficulty") or {}
        features = difficulty.get("features") or {}
        clearance = float(features.get("cueing_clearance_m", 1.0) or 1.0)
        if clearance < 0.006 and (
            float(features.get("cue_cushion", 0.0) or 0.0) >= 0.60
            or float(features.get("restricted", 0.0) or 0.0) >= 0.90
            or difficulty.get("band") in ("hard", "explore", "escape")
        ):
            return True
        return False

    # The complete final slate must be shielded before PPO/DQN encode it.
    # Keep legacy selective behavior for explicit callers; shared Planner opts in.
    eligible = [c for c in ordered if high_risk(c)]
    if all_actions:
        eligible.extend(c for c in ordered if not high_risk(c) and not getattr(c.shot, "decision", None))
    probes = eligible[:int(top_k)]
    diagnostics, rejected = [], set()
    contact_survivors=[]
    for candidate in probes:
        check_planning_budget()
        risk = assess_candidate(state, candidate.shot, table, physics, uncertainty,
                                samples=samples, seed=seed, noise=noise)
        observed_pass = risk["legal_any"] >= min_legal and risk["foul"] <= max_foul
        passed = observed_pass
        if all_actions:
            from .planner import wilson
            # With eight trials, one foul is not evidence that true foul risk
            # exceeds 10%. Reject only if the case-level interval establishes
            # excess risk; keep inconclusive actions available to the policy.
            legal_upper=wilson(round(risk["legal_any"]*samples),samples)[1]
            foul_lower=wilson(round(risk["foul"]*samples),samples)[0]
            route=candidate.tactics.get("nominal_route", {})
            nominal_scoring=bool(getattr(getattr(candidate,"transition",None),"points",0))
            contact_sensitive=(not nominal_scoring or route.get("cue_cushion_before_first_ball")
                               or route.get("target_rail_before_pot"))
            passed=observed_pass if not nominal_scoring else (legal_upper >= min_legal and foul_lower <= max_foul)
            risk["decision_basis"]=("observed_contact_screen" if contact_sensitive
                                    else "interval_attack_screen_not_a_reliability_guarantee")
            risk["observed_threshold_met"]=observed_pass
            risk["legal_upper95"]=legal_upper
            risk["foul_lower95"]=foul_lower
            if nominal_scoring and (not passed or risk["foul"] > 0 or risk["simulation_error"] > 0):
                initial=dict(risk)
                expanded=min(32,max(16,4*int(samples)))
                risk=assess_candidate(state,candidate.shot,table,physics,uncertainty,
                                      samples=expanded,seed=seed,noise=noise)
                legal_upper=wilson(round(risk["legal_any"]*expanded),expanded)[1]
                foul_lower=wilson(round(risk["foul"]*expanded),expanded)[0]
                passed=legal_upper>=min_legal and foul_lower<=max_foul
                risk.update(initial_screen=initial,simulations_performed=int(samples)+expanded,
                            observed_threshold_met=risk["legal_any"]>=min_legal and risk["foul"]<=max_foul,
                            legal_upper95=legal_upper,foul_lower95=foul_lower,
                            decision_basis="rechecked_attack_interval_not_calibrated")
            if passed and contact_sensitive:
                contact_survivors.append(candidate)
        risk["decision"] = "retained_observed" if passed else "rejected_observed"
        candidate.tactics["execution_screen"] = risk
        diagnostics.append({"intent": candidate.shot.intent,
                            "target_id": candidate.shot.target_id,
                            "pocket_id": candidate.shot.pocket_id,
                            "value": float(candidate.value), "risk": risk})
        if not passed:
            rejected.add(id(candidate))
            candidate.value -= 2.0 * risk["failure_rate"]
    if all_actions and contact_survivors:
        # The actor can exploit lucky 8/8 results across a large slate. Confirm
        # a bounded, diverse contact shortlist before constructing its action
        # mask; unconfirmed contacts remain unknown, never called illegal.
        ordered_contacts=sorted(contact_survivors,key=lambda c:c.value,reverse=True)
        confirmed=[]
        for scoring in (True,False):
            best=next((c for c in ordered_contacts if bool(getattr(getattr(c,"transition",None),"points",0))==scoring),None)
            if best is not None:confirmed.append(best)
        confirmed.extend(c for c in ordered_contacts if all(c is not x for x in confirmed))
        unique=[];seen=set()
        for candidate in confirmed:
            key=control_key(candidate)
            if key not in seen:
                seen.add(key);unique.append(candidate)
            else:
                candidate.tactics["execution_screen"]["decision"]="duplicate_control_budget_excluded"
                rejected.add(id(candidate))
        confirmed=unique
        confirmation_samples=min(32,max(16,4*int(samples)))
        for index,candidate in enumerate(confirmed):
            risk=candidate.tactics["execution_screen"]
            initial=dict(risk)
            if index>=4:
                risk["decision"]="unconfirmed_budget_excluded"
                rejected.add(id(candidate))
                continue
            verified=assess_candidate(state,candidate.shot,table,physics,uncertainty,
                samples=confirmation_samples,seed=(int(seed)+94427)%(2**32),noise=noise)
            risk.clear();risk.update(verified)
            passed=(risk["samples"]>=confirmation_samples and risk["legal_any"]>=min_legal and risk["foul"]<=max_foul)
            risk.update(initial_screen=initial,simulations_performed=int(samples)+confirmation_samples,
                        decision_basis="prepolicy_contact_confirmation",decision="retained_observed" if passed else "rejected_observed")
            if not passed:rejected.add(id(candidate))
    if all_actions and getattr(state,"phase",None) is not None:
        from .strategy import score_context
        if not score_context(state).needs_penalties:
            simple=[]
            for candidate in ordered:
                if id(candidate) in rejected or not bool(getattr(getattr(candidate,"transition",None),"points",0)):
                    continue
                route=candidate.tactics.get("nominal_route",{})
                f=(candidate.tactics.get("difficulty",{}) or {}).get("features",{})
                if (not route.get("target_potted") or route.get("target_rail_before_pot")
                        or route.get("cue_cushion_before_first_ball") or candidate.shot.intent in ("plant","multi_bank")):
                    continue
                distance=f.get("cue_distance_m");object_distance=f.get("object_distance_m");cut=f.get("cut_angle_deg")
                if (distance is None or object_distance is None or cut is None
                        or not .12<=distance<=1.2 or object_distance>1.2 or distance+object_distance>1.9 or cut>35
                        or candidate.shot.elevation_deg>6 or np.hypot(candidate.shot.side,candidate.shot.top)>.45):
                    continue
                after=candidate.transition.state
                following=candidate.tactics.get("next_pot_success_prior")
                if following is None:
                    following=max((o.get("pot_success_prior",0) for o in candidate.tactics.get("position",{}).get("options",[])),default=0.)
                if after.phase!="finished" and after.legal_ids and following<.2:
                    continue
                risk=candidate.tactics["execution_screen"]
                if risk.get("legal_score",0)>=.75 and risk.get("foul",1)<=.125:
                    simple.append(candidate)
            unique=[];seen=set()
            for candidate in simple:
                key=control_key(candidate)
                if key not in seen:
                    seen.add(key);unique.append(candidate)
            for candidate in unique[:2]:
                risk=candidate.tactics["execution_screen"];initial=dict(risk)
                verification=min(32,max(16,4*int(samples)))
                result=assess_candidate(state,candidate.shot,table,physics,uncertainty,samples=verification,
                    seed=(int(seed)+133337)%(2**32),noise=noise)
                risk.clear();risk.update(result);risk.update(initial_screen=initial,decision="retained_observed",
                    simulations_performed=initial.get("simulations_performed",int(samples))+verification,
                    decision_basis="independent_simple_attack_confirmation")
                from .planner import wilson
                if (wilson(round(result["legal_any"]*verification),verification)[1]<min_legal
                        or wilson(round(result["foul"]*verification),verification)[0]>max_foul):
                    risk["decision"]="rejected_observed"
                    rejected.add(id(candidate))
                candidate.tactics["verified_simple_attack"]={"passed":result["legal_score"]>=.875 and result["foul"]==0 and result["simulation_error"]==0,
                    "samples":verification,"legal_score":result["legal_score"],"scope":"observed physical confirmation; not calibrated probability"}
                for equivalent in candidates:
                    if equivalent is candidate or control_key(equivalent)!=control_key(candidate):
                        continue
                    equivalent.tactics["execution_screen"]=dict(risk)
                    equivalent.tactics["verified_simple_attack"]=dict(candidate.tactics["verified_simple_attack"])
                    if id(candidate) in rejected:
                        rejected.add(id(equivalent))
    remaining = [c for c in candidates if id(c) not in rejected]
    if all_actions:
        distinct=[];seen=set()
        for candidate in remaining:
            key=control_key(candidate)
            if key not in seen:
                seen.add(key);distinct.append(candidate)
        remaining=distinct
    if remaining:
        return remaining, diagnostics
    if probes:
        # 100% simulation errors must never beat 75% legal execution.
        best = min(probes, key=lambda c: (
            c.tactics["execution_screen"]["failure_rate"],
            c.tactics["execution_screen"]["simulation_error"], -c.value))
        best.tactics["execution_screen"]["decision"] = "fallback_unverified"
        return [best], diagnostics
    return candidates, diagnostics
