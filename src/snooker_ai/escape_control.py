"""Feedback-guided kick escapes with explicit foul and post-miss exposure cost.

Reliability references are tuning objectives, not pass/fail claims. Retrying
the original layout is conditional on a legal referee replacement decision.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import replace

import numpy as np

from .cueing import ExecutionBlocked, make_executable
from .model import Shot
from .physics import PooltoolSimulator, SimulationFailure
from .planning_budget import check_planning_budget
from .rules import adjudicate, resolve_decision
from .shot_feedback import cue_rails, diagnose_shot, position_key
from .shot_seeds import squirt_correction

VERSION = "feedback_escape_v1"


def matching_attempts(state):
    key = position_key(state)
    return [
        r for r in state.escape_history if r.position_key == key and r.target_id in state.legal_ids
    ]


def needs_escape(state, table, physics):
    if (
        state.pending_choices
        or state.referee_required
        or state.phase == "finished"
        or state.cue_in_hand
    ):
        return False
    if matching_attempts(state):
        return True
    from .snookers import snooker_assessment

    return not snooker_assessment(state, table, physics).full_ball_available


def planned_rails(shot, outcome=None):
    if outcome is not None and outcome.first_contacts:
        return cue_rails(outcome)
    found = re.search(r"(\d+)_rail_escape", shot.technique)
    return int(found[1]) if found else cue_rails(outcome) if outcome is not None else 1


def retry_seeds(state, table, physics, attempt=None):
    """React to observations only, keeping the cue at the restored position."""
    history = [attempt] if attempt is not None else matching_attempts(state)[-2:]
    for record in reversed(history):
        phi, speed, side, top, elevation = record.controls
        length = max(0.25, record.path_length_m)
        delta = math.degrees(math.atan2(record.signed_miss_m, length)) * (
            -1 if record.rails % 2 else 1
        )
        delta = float(np.clip(delta, -2.0, 2.0))
        if attempt is None and record is history[-1] and len(history) > 1:
            previous = history[-2]
            dphi = (phi - previous.controls[0] + 180) % 360 - 180
            df = record.signed_miss_m - previous.signed_miss_m
            comparable = (
                record.rails == previous.rails
                and record.target_id == previous.target_id
                and max(abs(side - previous.controls[2]), abs(top - previous.controls[3])) < 0.05
                and abs(speed / previous.controls[1] - 1) < 0.1
            )
            if comparable and abs(dphi) > 0.01 and abs(df) > 0.0005:
                delta = float(np.clip(-record.signed_miss_m * dphi / df, -2.0, 2.0))
        speed_factor = float(np.clip(math.sqrt(1 + record.shortfall_m / length), 1.0, 1.35))
        base = Shot(
            phi,
            speed,
            side,
            top,
            elevation,
            record.target_id,
            intent="multi_escape" if record.rails > 2 else "escape",
            cue_position=record.cue_position,
            technique=f"{record.rails}_rail_escape_feedback",
        )
        # Parent plus two finite angular scales lets the nominal simulator
        # disambiguate reflection signs and imperfect observed trajectories.
        for gain in (1.0, 0.5, 1.5, -0.5):
            yield replace(
                base,
                phi_deg=(phi + gain * delta) % 360,
                cue_speed_mps=min(physics.max_cue_speed, speed * speed_factor),
            )
        for side_delta, top_delta, factor in (
            (-0.08, 0, 1),
            (0.08, 0, 1),
            (0, -0.12, 1),
            (0, 0.12, 1),
            (0, 0, 0.9),
            (0, 0, 1.1),
        ):
            new_side = float(np.clip(side + side_delta, -0.55, 0.55))
            new_top = float(np.clip(top + top_delta, -0.55, 0.55))
            scale = min(1.0, physics.max_tip_offset / max(math.hypot(new_side, new_top), 1e-9))
            new_side *= scale
            new_top *= scale
            yield replace(
                base,
                phi_deg=(
                    phi
                    + delta
                    + squirt_correction(physics, side)
                    - squirt_correction(physics, new_side)
                )
                % 360,
                side=new_side,
                top=new_top,
                cue_speed_mps=min(physics.max_cue_speed, speed * speed_factor * factor),
            )


def residual(candidate):
    f = candidate.tactics.get("shot_feedback", {})
    if not candidate.transition.foul_points:
        return -0.05
    if f.get("kind") == "cue_pocket_risk":
        return 5.0
    if f.get("kind") == "wrong_first_contact":
        return 2.0
    return (f.get("closest_cue_target_gap_m") or 0.0) + f.get("shortfall_m", 0.0)


def safe_margin_seeds(parent, physics):
    """Wide conservative branches; outcomes/penalties are never fabricated."""
    shot = parent.shot
    for factor, angle, top in (
        (0.65, 0, 0),
        (1.35, 0, 0),
        (0.85, -0.75, -0.12),
        (1.15, 0.75, 0.12),
    ):
        yield replace(
            shot,
            cue_speed_mps=min(physics.max_cue_speed, max(0.1, shot.cue_speed_mps * factor)),
            phi_deg=(shot.phi_deg + angle) % 360,
            top=float(np.clip(shot.top + top, -0.5, 0.5)),
            technique=shot.technique + "_safe_margin",
        )


def _post_turn_prior(after, table, physics, uncertainty):
    if after.phase == "finished":
        return 0.0
    if after.pending_choices:
        if "accept" in after.pending_choices:
            after = resolve_decision(after, "accept", table, physics)
        else:
            return 1.0
    if after.referee_required:
        return 1.0
    from .tactics import best_attack_prior

    return best_attack_prior(after, table, physics, uncertainty)


def assess_escape(state, shot, table, physics, uncertainty, *, samples, seed, noise=True):
    """Sample legal contact AND the actual successor after foul/clean misses."""
    from .planner import perturb_physics, perturb_state, sample_execution_shot, wilson
    from .pockets import perturb_table

    legal = scoring = fouls = errors = leaks = 0
    miss_prior = []
    all_reply = []
    penalties = []
    rail_counts = Counter()
    failures = Counter()
    for index in range(samples):
        check_planning_budget()
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), index, 76811]))
        try:
            actual_table = perturb_table(table, uncertainty, rng) if noise else table
            actual_physics = perturb_physics(physics, uncertainty, rng) if noise else physics
            before = (
                perturb_state(state, actual_table, actual_physics, uncertainty, rng)
                if noise
                else state
            )
            executed, _ = sample_execution_shot(
                shot, before, actual_table, actual_physics, uncertainty, rng, noise
            )
            outcome = PooltoolSimulator(actual_table, actual_physics).simulate(
                before, executed, execution=True
            )
            tr = adjudicate(before, executed, outcome, actual_table, actual_physics)
            good = not tr.foul_points
            legal += good
            scoring += bool(tr.points and good)
            fouls += bool(tr.foul_points)
            penalties.append(tr.foul_points)
            rail_counts[str(cue_rails(outcome))] += 1
            prior = (
                _post_turn_prior(tr.state, actual_table, actual_physics, uncertainty)
                if tr.state.player != before.player or tr.foul_points
                else 0.0
            )
            all_reply.append(prior)
            if not good:
                miss_prior.append(prior)
                leaks += prior >= 0.55
                failures.update(tr.reasons)
        except (ValueError, SimulationFailure, ExecutionBlocked) as error:
            errors += 1
            failures[type(error).__name__] += 1
            # Unknown numerical outcomes must not be scored as a safe miss.
            all_reply.append(1.0)
            miss_prior.append(1.0)
            leaks += 1
    n = max(1, samples)
    return {
        "version": VERSION,
        "samples": samples,
        "legal_any": legal / n,
        "legal_score": scoring / n,
        "foul": fouls / n,
        "simulation_error": errors / n,
        "failure_rate": 1 - legal / n,
        "legal_any_wilson95": wilson(legal, n),
        "mean_reply_attack_prior": float(np.mean(all_reply)),
        "miss_reply_attack_prior": float(np.mean(miss_prior)) if miss_prior else None,
        "miss_easy_opportunity_rate": leaks / max(1, len(miss_prior)),
        "miss_count": len(miss_prior),
        "mean_foul_points": float(np.mean(penalties)) if penalties else 0.0,
        "observed_rail_counts": dict(rail_counts),
        "failure_kinds": dict(failures),
        "scope": "configured physics/noise; exposure is analytic reply opportunity, not guaranteed opponent pot probability",
    }


def escape_quality(profile, rails, search, state):
    reference = (
        search.escape_reference_one
        if rails <= 1
        else search.escape_reference_two
        if rails == 2
        else search.escape_reference_multi
    )
    # No hard probability mask: references guide effort and ranking only.
    exposure = profile["mean_reply_attack_prior"]
    if profile["miss_reply_attack_prior"] is not None:
        exposure = max(exposure, 0.7 * profile["miss_reply_attack_prior"])
    value = 4 * profile["legal_any"] - search.escape_exposure_weight * exposure
    value -= 0.18 * profile["mean_foul_points"] + 2 * profile["simulation_error"]
    value += 0.5 * (profile["legal_any"] - reference[0]) - 0.08 * max(0, rails - 1)
    if state.miss_warned:
        value -= 8 * (1 - profile["legal_any"])
    return float(value)


def refine_escapes(planner, state, existing, goal=None):
    budget = getattr(planner.search, "escape_refine_budget", 0)
    if not budget or not needs_escape(state, planner.table, planner.physics):
        return [], {"escape_control_enabled": False, "escape_nominal_simulations": 0}
    from .tactical_routes import escape_seeds

    seen = {c.shot for c in existing}
    extra = []
    simulations = 0

    def probe(shot):
        nonlocal simulations
        check_planning_budget()
        if shot in seen:
            return None
        seen.add(shot)
        shot = make_executable(state, shot, planner.table, planner.physics)
        if shot is None:
            return None
        simulations += 1
        c = planner.evaluate(state, shot, goal)
        if c is not None:
            extra.append(c)
        return c

    seeds = list(retry_seeds(state, planner.table, planner.physics))
    seeds += list(escape_seeds(state, planner.table, planner.physics, limit=max(12, budget)))
    # Allocate at least half the budget to route coverage/history before local
    # correction, without allowing a seed family to consume the whole budget.
    for shot in seeds:
        if simulations >= min(budget, max(1, budget // 2)):
            break
        probe(shot)
    pool = [c for c in [*existing, *extra] if c.shot.intent in ("escape", "multi_escape")]
    families = {}
    for c in pool:
        rails = planned_rails(c.shot, c.outcome)
        key = (min(rails, 3), c.shot.target_id)
        if key not in families or residual(c) < residual(families[key]):
            families[key] = c
    parents = sorted(
        families.values(), key=lambda c: (planned_rails(c.shot, c.outcome), residual(c))
    )
    if len(matching_attempts(state)) < 2:
        for parent in parents[:2]:
            # Spend at most four nominal simulations in total on wide branches
            # when the ordinary route fails or leaves a dangerous reply.
            threat = _post_turn_prior(
                parent.transition.state, planner.table, planner.physics, planner.uncertainty
            )
            if parent.transition.foul_points or threat > 0.4:
                for shot in safe_margin_seeds(parent, planner.physics):
                    if simulations >= min(budget, max(1, budget // 2) + 4):
                        break
                    c = probe(shot)
                    if c is not None:
                        c.tactics["safe_miss_margin"] = {
                            "observed_attempts": len(matching_attempts(state)),
                            "scope": "wide physical branch, subject to referee/foul and post-miss exposure evaluation",
                        }
    streams = []
    for parent in parents[:4]:
        f = parent.tactics.get("shot_feedback", {})
        from .model import EscapeAttempt

        record = EscapeAttempt(
            position_key(state),
            parent.shot.target_id,
            (
                parent.shot.phi_deg,
                parent.shot.cue_speed_mps,
                parent.shot.side,
                parent.shot.top,
                parent.shot.elevation_deg,
            ),
            planned_rails(parent.shot, parent.outcome),
            f.get("signed_miss_m", 0),
            f.get("shortfall_m", 0),
            f.get("kind", "unknown"),
            False,
            parent.shot.cue_position,
            f.get("cue_path_m", 0),
        )
        streams.append(iter(retry_seeds(state, planner.table, planner.physics, record)))
    while streams and simulations < budget:
        for stream in list(streams):
            try:
                shot = next(stream)
            except StopIteration:
                streams.remove(stream)
                continue
            probe(shot)
            if simulations >= budget:
                break
    pool = [c for c in [*existing, *extra] if c.shot.intent in ("escape", "multi_escape")]
    # Keep one representative per rail family and a second distinct short path.
    ordered = sorted(pool, key=lambda c: (bool(c.transition.foul_points), residual(c), -c.value))
    representatives = []
    counts = set()
    for c in ordered:
        n = min(planned_rails(c.shot, c.outcome), 3)
        if n == 0 and c.transition.foul_points:
            continue
        if n not in counts:
            representatives.append(c)
            counts.add(n)
    representatives.extend(c for c in ordered if all(c is not old for old in representatives))
    count = 0
    for candidate in representatives[: planner.search.escape_assess_top_k]:
        rails = planned_rails(candidate.shot, candidate.outcome)
        seed = int(planner.rng.integers(0, 2**32 - 1))
        samples = planner.search.escape_assess_samples
        profile = assess_escape(
            state,
            candidate.shot,
            planner.table,
            planner.physics,
            planner.uncertainty,
            samples=samples,
            seed=seed,
        )
        count += samples
        if samples < 32 and (
            profile["foul"] > 0
            or profile["simulation_error"] > 0
            or profile["mean_reply_attack_prior"] > 0.4
        ):
            expanded = min(32, 2 * samples)
            profile = assess_escape(
                state,
                candidate.shot,
                planner.table,
                planner.physics,
                planner.uncertainty,
                samples=expanded,
                seed=seed,
            )
            count += expanded
        quality = escape_quality(profile, rails, planner.search, state)
        profile.update(
            rails=rails,
            quality=quality,
            reference_rates=list(
                planner.search.escape_reference_one
                if rails <= 1
                else planner.search.escape_reference_two
                if rails == 2
                else planner.search.escape_reference_multi
            ),
            reference_is_hard_gate=False,
            feedback_attempts=len(matching_attempts(state)),
        )
        candidate.tactics["escape_control"] = profile
        candidate.value += quality
    planner.quality_simulations_total = getattr(planner, "quality_simulations_total", 0) + count
    return extra, {
        "escape_control_enabled": True,
        "escape_nominal_simulations": simulations,
        "escape_execution_simulations": count,
        "escape_feedback_attempts": len(matching_attempts(state)),
    }


def _approach_length(state, parent):
    """Distance to closest approach, excluding motion after the miss."""
    from .shot_feedback import ball_path

    points = ball_path(state, parent.shot, parent.outcome, "cue", stop_at_first=True)
    target = state.by_id[parent.shot.target_id].xy
    distance = math.inf
    approach = travelled = 0.
    for start, end in zip(points, points[1:]):
        axis = end - start
        length = float(np.linalg.norm(axis))
        if length <= 1e-9:
            continue
        fraction = float(np.clip((target - start) @ axis / length**2, 0, 1))
        gap = float(np.linalg.norm(target - start - fraction * axis))
        if gap < distance:
            distance = gap
            approach = travelled + fraction * length
        travelled += length
    return max(.25, approach)


def recover_missed_contacts(planner, state, evaluated, goal=None):
    """Probe close misses discovered *after* the ordinary escape search.

    Distances are estimates along a piecewise linear cue path. A rebound
    after the nearest point can reverse the sign, so test both directions.
    Only real, adjudicated legal contacts can enter the original slate.
    """
    stats = {"contact_recovery_attempts": 0, "contact_recovery_legal": 0}
    limit = min(24, planner.search.escape_refine_budget)
    if (limit <= 0 or not evaluated or state.pending_choices or state.referee_required
            or state.cue_in_hand or state.phase == "finished"
            or any(not c.transition.foul_points for c in evaluated)):
        return [], stats
    viable = []
    for c in evaluated:
        f = getattr(c, "tactics", {}).get("shot_feedback", {})
        gap = f.get("closest_cue_target_gap_m")
        if (f.get("kind") not in {"cue_aim_error", "cue_underhit"} or gap is None
                or not 0 <= gap <= 6 * planner.physics.radius or f.get("cue_path_m", 0) <= 0
                or c.shot.target_id not in state.legal_ids or c.shot.decision
                or c.shot.cue_position is not None or c.shot.technique in ("swerve", "masse")):
            continue
        viable.append((gap, c, f))
    parents = []
    for gap, c, f in sorted(viable, key=lambda row: row[0]):
        if any(c.shot.target_id == previous.shot.target_id and
               abs((c.shot.phi_deg - previous.shot.phi_deg + 180) % 360 - 180) < .3
               for _, previous, _, _ in parents):
            continue
        parents.append((gap, c, f, _approach_length(state, c)))
        if len(parents) == 3:
            break
    if not parents:
        return [], stats

    def key(s):
        return (s.target_id, s.phi_deg % 360, s.cue_speed_mps, s.side, s.top, s.elevation_deg)

    seen = {key(c.shot) for c in evaluated}
    legal = []
    for gain in (1., -1., 1.6, -1.6, .55, -.55, 2.3, -2.3):
        for gap, c, f, length in parents:
            if stats["contact_recovery_attempts"] >= limit:
                return legal, stats
            check_planning_budget()
            rails = f.get("cue_rails", 0)
            underhit = f["kind"] == "cue_underhit"
            delta = math.degrees(math.atan2(f["signed_miss_m"], length))
            correction = (-1 if rails % 2 else 1) * gain * delta
            boost = 1.
            if underhit:
                boost = math.sqrt(1 + (f.get("shortfall_m", 0.) + planner.physics.radius) / length)
                if abs(gain) == 1.:
                    correction = 0.
                    boost *= 1.04 if gain > 0 else 1.12
            cap = (planner.physics.max_elevated_cue_speed if c.shot.elevation_deg > 5
                   else planner.physics.max_cue_speed)
            proposed = Shot((c.shot.phi_deg + max(-4., min(4., correction))) % 360,
                            min(cap, c.shot.cue_speed_mps * min(1.35, boost)),
                            side=c.shot.side, top=c.shot.top, elevation_deg=c.shot.elevation_deg,
                            target_id=c.shot.target_id, intent="escape",
                            technique="contact_recovery")
            shot = make_executable(state, proposed, planner.table, planner.physics)
            if shot is None or key(shot) in seen:
                continue
            seen.add(key(shot))
            stats["contact_recovery_attempts"] += 1
            result = planner.evaluate(state, shot, goal)
            if result is None or result.transition.foul_points:
                continue
            actual_rails = cue_rails(result.outcome)
            if actual_rails > 2 and result.shot.intent == "escape":
                result.shot = replace(result.shot, intent="multi_escape")
            result.tactics["contact_recovery"] = {
                "parent_gap_m": gap, "failure": f["kind"], "parent_phi_deg": c.shot.phi_deg,
                "parent_speed_mps": c.shot.cue_speed_mps, "actual_rails": actual_rails,
            }
            legal.append(result)
            stats["contact_recovery_legal"] += 1
    return legal, stats


def polish_escape_candidate(planner, state, parent, profile, *, seed, noise=True):
    """Search a bounded control neighbourhood using common random worlds.

    This uses only the nominal configured uncertainty. Hidden actual-world
    coefficients and held-out validation outcomes never select the controls.
    """
    search = planner.search
    budget = search.escape_polish_budget
    rails = planned_rails(parent.shot, parent.outcome)
    if (
        not noise
        or not budget
        or profile.get("polished")
        or (profile["legal_any"] >= 0.90 and profile["mean_reply_attack_prior"] < 0.4)
    ):
        return parent, profile, {"nominal": 0, "execution": 0}
    if parent.shot.intent not in ("escape", "multi_escape"):
        return parent, profile, {"nominal": 0, "execution": 0}
    shot = parent.shot
    # Useful coarse moves precede fine angles, so even a small budget explores
    # top/bottom and speed; the feedback stage separately varies side spin.
    proposals = [
        replace(shot, top=float(np.clip(shot.top + d, -0.55, 0.55))) for d in (-0.12, 0.12)
    ]
    proposals += [
        replace(shot, cue_speed_mps=min(planner.physics.max_cue_speed, shot.cue_speed_mps * f))
        for f in (0.93, 1.07)
    ]
    proposals += [
        replace(shot, phi_deg=(shot.phi_deg + d) % 360)
        for d in (-0.12, 0.12, -0.06, 0.06, -0.24, 0.24)
    ]
    proposals += [
        replace(shot, cue_speed_mps=min(planner.physics.max_cue_speed, shot.cue_speed_mps * f))
        for f in (0.85, 1.15)
    ]
    pool = [parent]
    seen = {shot}
    nominal = execution = 0
    for proposed in proposals[:budget]:
        check_planning_budget()
        proposed = make_executable(state, proposed, planner.table, planner.physics)
        if proposed is None or proposed in seen:
            continue
        seen.add(proposed)
        nominal += 1
        c = planner.evaluate(state, proposed)
        if c is None:
            continue
        if min(3, planned_rails(c.shot, c.outcome)) != min(3, rails):
            continue
        if c.transition.foul_points and not parent.transition.foul_points:
            continue
        pool.append(c)

    def assess(candidate, n, stream):
        nonlocal execution
        r = assess_escape(
            state,
            candidate.shot,
            planner.table,
            planner.physics,
            planner.uncertainty,
            samples=n,
            seed=stream,
            noise=noise,
        )
        execution += n
        return escape_quality(r, rails, search, state), candidate, r

    screen = [assess(c, search.escape_polish_samples, seed) for c in pool]
    # Independent confirmation stream reduces selection on a lucky coarse draw.
    finalists = sorted(screen, key=lambda row: row[0], reverse=True)[:3]
    confirmed = [
        assess(c, max(32, search.escape_polish_samples), seed + 100003) for _, c, _ in finalists
    ]
    _, best, result = max(confirmed, key=lambda row: row[0])
    result.update(
        polished=True,
        polish_candidates=len(pool),
        polish_scope="bounded uncertainty search; confirmation is selection evidence, not final validation",
    )
    planner.quality_simulations_total = getattr(planner, "quality_simulations_total", 0) + execution
    return best, result, {"nominal": nominal, "execution": execution}


def ensure_escape_evidence(planner, state, choices, *, noise=True):
    """Refresh evidence after slate screening; all clients use this pre-network."""
    if not noise or not needs_escape(state, planner.table, planner.physics):
        return choices
    pool = [c for c in choices if c.shot.intent in ("escape", "multi_escape")]
    if not pool or planner.search.escape_assess_top_k <= 0:
        return choices
    ordered = sorted(pool, key=lambda c: (bool(c.transition.foul_points), -c.value))
    representatives = []
    families = set()
    for c in ordered:
        family = min(3, planned_rails(c.shot, c.outcome))
        if family and family not in families:
            representatives.append(c)
            families.add(family)
    representatives.extend(c for c in ordered if all(c is not old for old in representatives))
    result = list(choices)
    calls = nominal = polish_calls = 0
    for c in representatives[: planner.search.escape_assess_top_k]:
        seed = int(planner.rng.integers(0, 2**32 - 100005))
        profile = c.tactics.get("escape_control")
        if profile is None:
            profile = assess_escape(
                state,
                c.shot,
                planner.table,
                planner.physics,
                planner.uncertainty,
                samples=planner.search.escape_assess_samples,
                seed=seed,
            )
            calls += planner.search.escape_assess_samples
        best, profile, counts = polish_escape_candidate(
            planner, state, c, profile, seed=seed + 1, noise=noise
        )
        nominal += counts["nominal"]
        polish_calls += counts["execution"]
        rails = planned_rails(best.shot, best.outcome)
        profile.update(
            rails=rails,
            quality=escape_quality(profile, rails, planner.search, state),
            reference_is_hard_gate=False,
            feedback_attempts=len(matching_attempts(state)),
        )
        best.tactics["escape_control"] = profile
        if all(best is not old for old in result):
            result.append(best)
    planner.quality_simulations_total = getattr(planner, "quality_simulations_total", 0) + calls
    planner.last_candidate_diagnostics["escape_slate_additional_execution_simulations"] = calls
    planner.last_candidate_diagnostics["escape_polish_nominal_simulations"] = nominal
    planner.last_candidate_diagnostics["escape_polish_execution_simulations"] = polish_calls
    return result


def reserve_verified_short_escapes(pool, choices):
    """Do not lose a safe short kick when the neural slate is truncated."""
    if not choices:
        return choices
    short = [
        c
        for c in pool
        if c.tactics.get("escape_control", {}).get("rails", 99) <= 2
        and c.tactics["escape_control"]["legal_any"] >= 0.5
        and c.tactics["escape_control"]["mean_reply_attack_prior"] < 0.4
        and c.tactics["escape_control"]["simulation_error"] == 0
        and not c.transition.foul_points
    ]
    if not short:
        return choices
    best = max(short, key=lambda c: c.tactics["escape_control"]["quality"])
    if any(best is c for c in choices):
        return choices
    return [best, *choices[: len(choices) - 1]]


def prefer_escapes(choices, state):
    tested = [c for c in choices if c.tactics.get("escape_control")]
    if not tested:
        return choices
    short = [c for c in tested if c.tactics["escape_control"]["rails"] <= 2]
    adequate = [
        c
        for c in short
        if c.tactics["escape_control"]["legal_any"] >= 0.5
        and c.tactics["escape_control"]["mean_reply_attack_prior"] < 0.4
        and c.tactics["escape_control"]["simulation_error"] == 0
    ]
    allowed = (
        [c for c in tested if c.tactics["escape_control"]["rails"] <= 2] if adequate else tested
    )
    if not allowed:
        return choices
    # Prefer safe-miss routes while accounting for legal contact and penalties.
    best = max(allowed, key=lambda c: c.tactics["escape_control"]["quality"])
    best.tactics["escape_control"]["long_routes_excluded_by_adequate_short"] = bool(adequate)
    return [best]


def assess_retry_sequence(
    state, shot, table, physics, uncertainty, *, samples=32, max_attempts=3, seed=81173
):
    """Conditional original-position retries, with correlated world per trial.

    This measures counterfactual chances IF a referee replacement is available;
    it does not teleport the actual game or assume the opponent must replace.
    No 1-(1-p)^n extrapolation or hidden-physics parameter fitting is used.
    """
    if samples < 1 or not 1 <= max_attempts <= 3:
        raise ValueError("Invalid multi-attempt validation budget")
    from .planner import perturb_physics, perturb_state, sample_execution_shot
    from .pockets import perturb_table
    from .model import EscapeAttempt

    cumulative = np.zeros(max_attempts, int)
    miss_exposures = []
    errors = 0
    attempt_counts = np.zeros(max_attempts, int)
    for index in range(samples):
        rng = np.random.default_rng(np.random.SeedSequence([seed, index, 91741]))
        actual_table = perturb_table(table, uncertainty, rng)
        actual_physics = perturb_physics(physics, uncertainty, rng)
        restored = perturb_state(state, actual_table, actual_physics, uncertainty, rng)
        current = shot
        for attempt in range(max_attempts):
            check_planning_budget()
            attempt_counts[attempt] += 1
            try:
                executed, _ = sample_execution_shot(
                    current, restored, actual_table, actual_physics, uncertainty, rng
                )
                outcome = PooltoolSimulator(actual_table, actual_physics).simulate(
                    restored, executed, execution=True, trajectories=True
                )
                tr = adjudicate(restored, executed, outcome, actual_table, actual_physics)
                if not tr.foul_points:
                    cumulative[attempt:] += 1
                    break
                miss_exposures.append(
                    _post_turn_prior(tr.state, actual_table, actual_physics, uncertainty)
                )
                feedback = diagnose_shot(restored, executed, outcome, table, physics)
                record = EscapeAttempt(
                    position_key(state),
                    shot.target_id,
                    (
                        current.phi_deg,
                        current.cue_speed_mps,
                        current.side,
                        current.top,
                        current.elevation_deg,
                    ),
                    planned_rails(shot),
                    feedback.get("signed_miss_m", 0),
                    feedback.get("shortfall_m", 0),
                    feedback["kind"],
                    False,
                    shot.cue_position,
                    feedback.get("cue_path_m", 0),
                )
                # Only the observed residual is fed back. Selection of the next
                # correction uses the NOMINAL simulator, never randomized truth.
                proposals = list(retry_seeds(state, table, physics, record))[:12]
                if attempt + 1 >= max_attempts:
                    break
                best = None
                for proposed in proposals:
                    proposed = make_executable(state, proposed, table, physics)
                    if proposed is None:
                        continue
                    prediction = PooltoolSimulator(table, physics).simulate(
                        state, proposed, trajectories=True
                    )
                    predicted_tr = adjudicate(state, proposed, prediction, table, physics)
                    f = diagnose_shot(state, proposed, prediction, table, physics)
                    cost = (
                        bool(predicted_tr.foul_points)
                        + float(f.get("closest_cue_target_gap_m") or 0)
                        + f.get("shortfall_m", 0)
                        + 0.3 * _post_turn_prior(predicted_tr.state, table, physics, uncertainty)
                    )
                    if best is None or cost < best[0]:
                        best = (cost, proposed)
                if best is not None:
                    current = best[1]
            except (ValueError, SimulationFailure, ExecutionBlocked):
                errors += 1
                break
    return {
        "samples": samples,
        "cumulative_legal_rates": (cumulative / samples).tolist(),
        "attempt_counts": attempt_counts.tolist(),
        "simulation_errors": errors,
        "miss_reply_attack_prior_mean": float(np.mean(miss_exposures)) if miss_exposures else None,
        "miss_easy_opportunity_rate": float(np.mean(np.asarray(miss_exposures) >= 0.55))
        if miss_exposures
        else None,
        "observed_misses": len(miss_exposures),
        "scope": "conditional referee restoration; shared world within sequence; observed residual feedback; no guaranteed rates",
    }
