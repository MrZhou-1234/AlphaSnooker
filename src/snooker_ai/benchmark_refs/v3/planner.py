from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field, replace

import numpy as np

from .cueing import ExecutionBlocked, assess_cueing, make_executable
from .geometry import generate_candidates, leaf_value, position_metrics, visibility
from .model import Outcome, PhysicsConfig, SearchConfig, Shot, State, TableConfig, UncertaintyConfig
from .physics import PooltoolSimulator, SimulationFailure, apply_placement
from .pockets import perturb_table
from .rules import adjudicate
from .table_geometry import ball_position_allowed
from .route_quality import route_diagnostics


@dataclass
class Candidate:
    shot: object
    outcome: object
    transition: object
    value: float
    continuation_value: float | None = None
    tactics: dict = field(default_factory=dict)


def shortlist_candidates(candidates, limit):
    legal = [c for c in candidates if not c.transition.foul_points]
    candidates = legal or candidates
    chosen = candidates[:limit]
    if len(chosen) > 1:
        for scoring in (True, False):
            if not any(
                bool(c.transition.points) == scoring and not c.transition.foul_points
                for c in chosen
            ):
                representative = next(
                    (
                        c
                        for c in candidates
                        if bool(c.transition.points) == scoring and not c.transition.foul_points
                    ),
                    None,
                )
                if representative:
                    # Keep the sole representative of the other tactical class.
                    replacement = next(
                        (
                            j
                            for j in reversed(range(len(chosen)))
                            if sum(
                                bool(c.transition.points) == bool(chosen[j].transition.points)
                                for c in chosen
                            )
                            > 1
                        ),
                        len(chosen) - 1,
                    )
                    chosen[replacement] = representative
    return chosen


def value_of_transition(before, transition, table, physics, goal=None):
    from .strategy import frame_potential, score_context, strategic_adjustment

    after = transition.state
    me = before.player
    delta = (after.scores[me] - before.scores[me]) - (after.scores[1 - me] - before.scores[1 - me])
    if after.phase == "finished":
        return 60 * frame_potential(after, me)
    sign = 1 if after.player == me else -1
    value = delta + 0.65 * sign * leaf_value(after, table, physics)
    value += 12 * (frame_potential(after, me) - frame_potential(before, me))
    value += strategic_adjustment(before, transition, table, physics)
    if score_context(before).opponent_needs_penalties:
        value -= 0.65 * max(0, delta)
    if transition.foul_points:
        value -= 3.0
    if goal is not None and transition.kept_turn:
        value -= 4.0 * np.linalg.norm(after.cue.xy - np.asarray(goal))
    return float(value)


def perturb_state(state, table, physics, uncertainty, rng):
    state.validate(table, physics)
    balls = list(state.balls)
    r = physics.radius
    # Gibbs-style conditional rejection preserves non-overlap in tightly packed
    # racks. Whole-rack independent rejection becomes vanishingly unlikely.
    for _ in range(2):
        for i in rng.permutation(len(balls)):
            nominal = state.balls[i]
            for _ in range(48):
                xy = nominal.xy + rng.normal(0, uncertainty.position_std_m, 2)
                if not ball_position_allowed(xy, table, r):
                    continue
                if all(
                    np.linalg.norm(xy - b.xy) >= 2 * r + 1e-7 for j, b in enumerate(balls) if j != i
                ):
                    balls[i] = replace(nominal, x=float(xy[0]), y=float(xy[1]))
                    break
    return replace(state, balls=tuple(balls))


def perturb_physics(physics, uncertainty, rng):
    f = uncertainty.friction_relative_std
    e = uncertainty.restitution_std
    return replace(
        physics,
        sliding_friction=float(physics.sliding_friction * np.exp(rng.normal(0, f))),
        rolling_friction=float(physics.rolling_friction * np.exp(rng.normal(0, f))),
        cushion_restitution=float(np.clip(physics.cushion_restitution + rng.normal(0, e), 0.1, 1)),
        ball_restitution=float(np.clip(physics.ball_restitution + rng.normal(0, e), 0.1, 1)),
    )


def perturb_shot(shot, physics, uncertainty, rng, state=None, table=None):
    multiplier = 1.0
    if state is not None and table is not None:
        difficulty = assess_cueing(state, shot, table, physics).noise_multiplier
        multiplier += uncertainty.difficulty_noise_gain * (difficulty - 1)
    v = shot.vector()
    if uncertainty.execution_covariance or any(uncertainty.execution_bias):
        covariance = (
            np.asarray(uncertainty.execution_covariance)
            if uncertainty.execution_covariance
            else np.diag(
                np.square(
                    (
                        uncertainty.aim_std_deg,
                        uncertainty.speed_relative_std,
                        uncertainty.tip_std,
                        uncertainty.tip_std,
                        uncertainty.elevation_std_deg,
                    )
                )
            )
        )
        error = rng.multivariate_normal(
            np.asarray(uncertainty.execution_bias), covariance * multiplier**2
        )
        executed = shot.with_vector(
            [
                v[0] + error[0],
                v[1] * (1 + error[1]),
                v[2] + error[2],
                v[3] + error[3],
                shot.elevation_deg + error[4],
            ],
            physics,
        )
        if executed.elevation_deg > 5:
            executed = replace(
                executed, cue_speed_mps=min(executed.cue_speed_mps, physics.max_elevated_cue_speed)
            )
        return executed
    v += rng.normal(size=4) * np.array(
        (
            uncertainty.aim_std_deg * multiplier,
            shot.cue_speed_mps * uncertainty.speed_relative_std * math.sqrt(multiplier),
            uncertainty.tip_std * multiplier,
            uncertainty.tip_std * multiplier,
        )
    )
    executed = shot.with_vector(v, physics)
    if shot.elevation_deg:
        executed = replace(
            executed,
            elevation_deg=float(
                np.clip(
                    shot.elevation_deg + rng.normal(0, uncertainty.elevation_std_deg * multiplier),
                    0,
                    physics.max_elevation_deg,
                )
            ),
        )
    if executed.elevation_deg > 5:
        executed = replace(
            executed, cue_speed_mps=min(executed.cue_speed_mps, physics.max_elevated_cue_speed)
        )
    return executed


def sample_execution_shot(shot, state, table, physics, uncertainty, rng, noise=True):
    """Condition actuator noise on solid cue support; retain cue/ball mishits.

    The rail/cloth is a mechanical constraint, not an extra rule violation.
    After bounded rejection, raise only the cue elevation to clear support.
    Every adjustment is returned explicitly for the stroke log and replay.
    """
    if shot.decision:
        return shot, {"support_resamples": 0, "support_adjusted": False, "decision": shot.decision}
    attempts = 16 if noise else 1
    for rejected in range(attempts):
        executed = perturb_shot(shot, physics, uncertainty, rng, state, table) if noise else shot
        assessment = assess_cueing(state, executed, table, physics)
        if assessment.support_clearance_m >= -1e-9:
            return executed, {"support_resamples": rejected, "support_adjusted": False}
    # Model the cue being supported above the rail. Direction, tip offset and
    # target are retained. Elevated speed remains in the documented model range.
    if noise:
        for elevation in np.arange(
            executed.elevation_deg + 0.25, physics.max_elevation_deg + 1e-9, 0.25
        ):
            adjusted = replace(executed, elevation_deg=float(elevation))
            if elevation > 5:
                adjusted = replace(
                    adjusted,
                    cue_speed_mps=min(adjusted.cue_speed_mps, physics.max_elevated_cue_speed),
                )
            if assess_cueing(state, adjusted, table, physics).support_clearance_m >= -1e-9:
                return adjusted, {
                    "support_resamples": attempts,
                    "support_adjusted": True,
                    "raw_shot": asdict(executed),
                }
    raise ExecutionBlocked(
        f"No supported execution inside cueing limits: {assessment.support_obstacle}"
    )


def wilson(successes, n):
    z = 1.96
    p = successes / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [max(0.0, center - half), min(1.0, center + half)]


class Planner:
    def __init__(
        self,
        table=TableConfig(),
        physics=PhysicsConfig(),
        uncertainty=UncertaintyConfig(),
        search=SearchConfig(),
        policy=None,
    ):
        self.table, self.physics, self.uncertainty, self.search = (
            table,
            physics,
            uncertainty,
            search,
        )
        self.simulator = PooltoolSimulator(table, physics)
        self.rng = np.random.default_rng(search.seed)
        self.failures = 0
        self.policy = policy
        self.last_candidate_diagnostics = {}

    def evaluate(self, state, shot, goal=None):
        try:
            if shot.decision:
                outcome = Outcome(
                    {b.id: (b.x, b.y) for b in state.balls},
                    trajectories={b.id: [[0, b.x, b.y]] for b in state.balls},
                )
            else:
                outcome = self.simulator.simulate(state, shot)
            transition = adjudicate(state, shot, outcome, self.table, self.physics)
            route = route_diagnostics(outcome, shot.target_id) if not shot.decision else {}
            if transition.points and route.get("target_potted"):
                # Preserve the actual pocket recorded by physics, not merely the
                # geometric aim pocket. Include circular jaw collisions in route.
                has_cushion = route["target_cushion_before_pot"]
                intent = shot.intent if shot.intent in ("plant", "multi_bank") else (
                    "bank" if has_cushion else "attack"
                )
                shot = replace(
                    shot, pocket_id=route["target_pocket_id"] or shot.pocket_id,
                    intent=intent,
                )
            value = value_of_transition(state, transition, self.table, self.physics, goal)
            from .tactics import candidate_difficulty

            tactical = candidate_difficulty(
                state, shot, transition, self.table, self.physics, self.uncertainty
            )
            tactical["nominal_route"] = route
            tactical["nominal_attack_miss"] = bool(
                not transition.points and not transition.foul_points
                and shot.intent in ("attack", "bank", "multi_bank", "plant")
            )
            prior = tactical.get("attack_success_prior")
            if transition.points and prior is not None:
                value -= 6 * (1 - prior)
                value += 2 * prior * tactical["next_pot_success_prior"]
            return Candidate(shot, outcome, transition, value, tactics=tactical)
        except (SimulationFailure, ValueError):
            self.failures += 1
            return None

    def candidates(self, state, goal=None):
        if state.pending_choices:
            choices = [
                self.evaluate(
                    state,
                    Shot(0, 0.1, target_id=state.legal_ids[0], intent="decision", decision=d),
                    goal,
                )
                for d in state.pending_choices
            ]
            # Compare actual physical options available after accepting, asking
            # for play from the current position, or restoring the old position.
            for candidate in choices:
                if candidate is None:
                    continue
                after = candidate.transition.state
                if after.phase == "finished":
                    continue
                try:
                    actions = generate_candidates(
                        after,
                        self.table,
                        self.physics,
                        max(12, self.search.response_candidates * 2),
                    )
                    options = [c for a in actions if (c := self.evaluate(after, a)) is not None]
                except (ValueError, SimulationFailure):
                    options = []
                legal = [c for c in options if not c.transition.foul_points]
                pool = legal or options
                probes = shortlist_candidates(sorted(pool, key=lambda c: c.value, reverse=True), 2)
                estimates = []
                for option in probes:
                    rng = np.random.default_rng(self.search.seed + 5150)
                    values = []
                    fouls = 0
                    for _ in range(2):
                        try:
                            executed, _ = sample_execution_shot(
                                option.shot, after, self.table, self.physics, self.uncertainty, rng
                            )
                            actual = self.simulator.simulate(after, executed, execution=True)
                            transition = adjudicate(
                                after, executed, actual, self.table, self.physics
                            )
                            values.append(
                                value_of_transition(after, transition, self.table, self.physics)
                            )
                            fouls += bool(transition.foul_points)
                        except (ValueError, SimulationFailure):
                            values.append(-12.0)
                            fouls += 1
                    estimates.append(
                        {
                            "intent": option.shot.intent,
                            "scoring": bool(option.transition.points),
                            "mean_value": float(np.mean(values)),
                            "foul_or_failure_rate": fouls / 2,
                        }
                    )
                attack = max((c.value for c in pool if c.transition.points), default=None)
                safety = max(
                    (
                        c.value
                        for c in pool
                        if not c.transition.points and not c.transition.foul_points
                    ),
                    default=None,
                )
                opportunity = max(
                    (r["mean_value"] for r in estimates),
                    default=max((c.value for c in pool), default=0.0),
                )
                if not legal:
                    opportunity = max(-3.0, opportunity)
                sign = 1 if after.player == state.player else -1
                candidate.value += 0.85 * sign * opportunity
                candidate.tactics = {
                    "decision": candidate.shot.decision,
                    "next_player": after.player,
                    "free_ball": after.free_ball,
                    "legal_probes": len(legal),
                    "tested_probes": len(options),
                    "best_attack_value": attack,
                    "best_defense_value": safety,
                    "noisy_reply_probes": estimates,
                    "next_player_best_value": opportunity,
                    "value_for_chooser": candidate.value,
                    "source": "bounded physical reply search; failure to find a legal escape does not prove one is impossible",
                }
            self.last_candidate_diagnostics = {
                "choice_assessments": [c.tactics for c in choices if c is not None],
                "evaluated": len(choices),
                "legal": len(choices),
                "foul_fallback": False,
                "referee_decision": True,
            }
            return sorted(
                [c for c in choices if c is not None], key=lambda c: c.value, reverse=True
            )
        actions = generate_candidates(state, self.table, self.physics, self.search.max_candidates)
        evaluated = [v for a in actions if (v := self.evaluate(state, a, goal)) is not None]
        if not evaluated:
            raise SimulationFailure(
                "All candidates failed; inspect state / referee / physical parameters"
            )
        for iteration in range(self.search.cem_iterations):
            ordered = sorted(evaluated, key=lambda e: e.value, reverse=True)
            elite = ordered[: self.search.elites]
            # Preserve the best representative of every tactical family.
            for intent in (
                "attack",
                "safety",
                "escape",
                "bank",
                "plant",
                "develop",
                "contain",
                "deny_snooker",
                "snooker",
                "multi_escape",
                "multi_bank",
            ):
                best = next((e for e in ordered if e.shot.intent == intent), None)
                if best and all(best is not e for e in elite):
                    elite.append(best)
            new = []
            for _ in range(self.search.population):
                parent = elite[int(self.rng.integers(len(elite)))].shot
                family = [
                    np.append(e.shot.vector(), e.shot.elevation_deg)
                    for e in elite
                    if (e.shot.target_id, e.shot.pocket_id, e.shot.cue_position, e.shot.intent)
                    == (parent.target_id, parent.pocket_id, parent.cue_position, parent.intent)
                ]
                v = np.array(family)
                v[:, 0] = parent.phi_deg + (v[:, 0] - parent.phi_deg + 180) % 360 - 180
                floor = np.array((0.14, 0.12, 0.09, 0.12, 0.35)) * (0.7**iteration)
                std = np.maximum(v.std(axis=0), floor)
                proposal = parent.with_vector(self.rng.normal(v.mean(axis=0), std), self.physics)
                proposal = make_executable(state, proposal, self.table, self.physics)
                if proposal is None:
                    continue
                candidate = self.evaluate(state, proposal, goal)
                if candidate:
                    new.append(candidate)
            evaluated.extend(new)
        recovery_search = False
        if not any(not c.transition.foul_points for c in evaluated):
            recovery_search = True
            # A small proposal set failing is not evidence that a foul is forced.
            seen = {c.shot for c in evaluated}
            recovery = generate_candidates(
                state, self.table, self.physics, min(512, max(128, 4 * self.search.max_candidates))
            )
            for action in recovery:
                if action in seen:
                    continue
                seen.add(action)
                candidate = self.evaluate(state, action, goal)
                if candidate:
                    evaluated.append(candidate)
        legal = [c for c in evaluated if not c.transition.foul_points]
        self.last_candidate_diagnostics = {
            "evaluated": len(evaluated),
            "legal": len(legal),
            "filtered_nominal_fouls": len(evaluated) - len(legal) if legal else 0,
            "recovery_search": recovery_search,
            "foul_fallback": not bool(legal),
        }
        ordered = sorted(legal or evaluated, key=lambda e: e.value, reverse=True)
        # Simulate the next stroke and its resulting position, including respots.
        checked = 0
        for candidate in ordered:
            after = candidate.transition.state
            if (
                not candidate.transition.kept_turn
                or after.phase == "finished"
                or after.referee_required
            ):
                continue
            try:
                actions = generate_candidates(
                    after, self.table, self.physics, self.search.continuation_candidates
                )
            except ValueError:
                # No continuation inside our cueing model's operating range
                # is not proof that the physical game has no legal stroke.
                actions = []
            replies = [r for a in actions if (r := self.evaluate(after, a)) is not None]
            legal = [r for r in replies if not r.transition.foul_points and r.transition.points]
            if legal:
                candidate.continuation_value = max(r.value for r in legal)
                candidate.value += 0.45 * (
                    candidate.continuation_value - leaf_value(after, self.table, self.physics)
                )
            checked += 1
            if checked >= self.search.continuation_top_k:
                break
        return sorted(ordered, key=lambda e: e.value, reverse=True)

    def policy_candidates(self, state, limit, *, risk_top_k=4, risk_samples=3, noise=True):
        """Bounded, comparative robustness screen for *pre-policy* action sets.

        Keep simple attacks and tactically necessary banks available.  Preferentially
        test explicitly jaw-sensitive attacks alongside a clean reference.  Do not
        infer a calibrated pot probability from two stochastic rollouts.
        """
        choices = shortlist_candidates(self.candidates(state), limit)
        if state.pending_choices or risk_top_k <= 0 or risk_samples <= 0:
            return choices

        safe_intents = {
            "safety", "snooker", "contain", "deny_snooker", "escape", "multi_escape"
        }
        has_alternative = any(
            c.transition.points or (
                not c.transition.foul_points
                and getattr(c.shot, "intent", None) in safe_intents
            ) for c in choices
        )
        missed_attacks = 0
        if has_alternative:
            without_misses = [
                c for c in choices if not c.tactics.get("nominal_attack_miss", False)
            ]
            if without_misses:
                missed_attacks = len(choices) - len(without_misses)
                choices = without_misses

        def flags(c):
            return c.tactics.get("nominal_route", {})

        def clean_pot(c):
            r = flags(c)
            return (c.transition.points and not c.transition.foul_points
                    and not r.get("target_cushion_before_pot")
                    and not r.get("cue_cushion_before_first_ball"))

        # Preserve a clean, nominally successful alternative to a jaw-dependent
        # pot of the SAME object ball into the SAME pocket.  Other banks may be
        # deliberate tactical choices; never blanket-ban cushion contacts.
        clean_targets = {
            (c.shot.target_id, c.shot.pocket_id) for c in choices if clean_pot(c)
        }
        nominal_filtered = [
            c for c in choices
            if not (c.transition.points
                    and flags(c).get("target_jaw_before_pot")
                    and (c.shot.target_id, c.shot.pocket_id) in clean_targets)
        ]
        static_removed = len(choices) - len(nominal_filtered) if nominal_filtered else 0
        if nominal_filtered:
            choices = nominal_filtered

        diagnostics = {
            "policy_risk_top_k": risk_top_k,
            "policy_risk_samples": risk_samples,
            "policy_nominal_jaw_rejected": static_removed,
            "policy_nominal_attack_miss_rejected": missed_attacks,
            "policy_risk_tested": 0,
            "policy_risk_simulations": 0,
            "policy_risk_rejected": 0,
            "policy_risk_untested_complex_attacks": 0,
            "policy_risk_removed_reasons": [],
        }
        if not noise:
            self.last_candidate_diagnostics.update(diagnostics)
            return choices

        attacks = [
            c for c in choices
            if c.transition.points and not c.transition.foul_points and not c.shot.decision
        ]
        if not attacks:
            self.last_candidate_diagnostics.update(diagnostics)
            return choices

        def cushion_pot(c):
            return bool(flags(c).get("target_cushion_before_pot"))

        def jaw_pot(c):
            return bool(flags(c).get("target_jaw_before_pot"))

        # Reserve screening capacity for a clean reference and for the riskiest
        # contact sequence.  With k=2, simply taking the first two nominal scores
        # often screens two banks while the safer pot is never measured.
        tested = []
        for predicate in (
            clean_pot,
            jaw_pot,
            lambda c: cushion_pot(c) and not jaw_pot(c),
            lambda c: bool(flags(c).get("cue_cushion_before_first_ball")),
        ):
            for c in attacks:
                if predicate(c) and all(c is not t for t in tested):
                    tested.append(c)
                    break
            if len(tested) >= risk_top_k:
                break
        for c in attacks:
            if len(tested) >= risk_top_k:
                break
            if all(c is not t for t in tested):
                tested.append(c)

        # Common seeds for candidates within a decision make the comparison less
        # sensitive to which candidate happened to be evaluated first.
        base_seed = int(self.rng.integers(0, 2**32 - 1))
        clean_reference_exists = any(clean_pot(c) for c in choices)
        risk_counts = {}
        for c in tested:
            r = flags(c)
            extra = 0
            if jaw_pot(c):
                extra = 2  # Narrow jaw-assisted pots deserve extra scrutiny.
            elif cushion_pot(c) and clean_reference_exists:
                extra = 2  # Compare this bank with the clean reference.
            sample_count = risk_samples + extra
            successes = 0
            errors = 0
            for sample in range(sample_count):
                rng = np.random.default_rng((base_seed + sample * 104729) % (2**32))
                try:
                    sampled_table = perturb_table(self.table, self.uncertainty, rng)
                    sampled_physics = perturb_physics(self.physics, self.uncertainty, rng)
                    sampled_state = perturb_state(
                        state, sampled_table, sampled_physics, self.uncertainty, rng
                    )
                    executed, _ = sample_execution_shot(
                        c.shot, sampled_state, sampled_table, sampled_physics,
                        self.uncertainty, rng, noise=True,
                    )
                    outcome = PooltoolSimulator(sampled_table, sampled_physics).simulate(
                        sampled_state, executed, execution=True
                    )
                    result = adjudicate(
                        sampled_state, executed, outcome, sampled_table, sampled_physics
                    )
                    successes += bool(result.points and not result.foul_points)
                except (SimulationFailure, ValueError, ExecutionBlocked):
                    errors += 1
            c.tactics["policy_risk_screen"] = {
                "successes": successes,
                "samples": sample_count,
                "failed_simulations": errors,
                "screened": True,
                "reason": "jaw_sensitive" if jaw_pot(c) else
                          "bank" if cushion_pot(c) else "nominal_attack",
                "scope": "paired small-sample screen, not calibrated success rate",
            }
            risk_counts[id(c)] = (successes, sample_count)
            diagnostics["policy_risk_simulations"] += sample_count

        # Compare fragile attacks to *tested* cleaner alternatives; avoid
        # penalizing a necessary bank using an unmeasured safety assumption.
        clean_references = [
            c for c in tested if clean_pot(c) and id(c) in risk_counts
        ]
        reliable_clean = [
            c for c in clean_references
            if risk_counts[id(c)][0] >= max(1, (risk_counts[id(c)][1] + 1) // 2)
        ]
        defenses = [
            c for c in choices
            if not c.transition.points and not c.transition.foul_points
            and getattr(c.shot, "intent", None) in safe_intents
        ]
        rejected = set()
        removed_reasons = []
        for c in tested:
            successes, n = risk_counts[id(c)]
            if successes:
                continue
            r = flags(c)
            fragile = bool(r.get("target_cushion_before_pot")
                           or r.get("cue_cushion_before_first_ball"))
            clean_better = any(
                ref is not c
                and (ref.transition.points >= c.transition.points
                     or (ref.shot.target_id, ref.shot.pocket_id)
                     == (c.shot.target_id, c.shot.pocket_id))
                and getattr(ref, "value", 0) >= getattr(c, "value", 0) - 2.0
                for ref in reliable_clean
            )
            # With very few samples, remove ONLY a structurally fragile attack
            # with a demonstrated cleaner replacement.  A 0/2 ordinary attack
            # alone is not evidence that it can never score.
            if fragile and clean_better:
                rejected.add(id(c))
                reason = "fragile_zero_success_with_clean_alternative"
            elif jaw_pot(c) and successes == 0 and n >= 4 and defenses:
                rejected.add(id(c))
                reason = "jaw_zero_success_with_legal_defense"
            else:
                reason = None
            screen = c.tactics["policy_risk_screen"]
            screen["decision"] = "rejected" if reason else "retained"
            screen["decision_reason"] = reason or (
                "observed_success" if successes else "no_verified_safer_replacement"
            )
            if reason:
                removed_reasons.append({
                    "reason": reason,
                    "target_id": c.shot.target_id,
                    "pocket_id": c.shot.pocket_id,
                    "intent": getattr(c.shot, "intent", None),
                    "successes": successes,
                    "samples": n,
                })

        filtered = [c for c in choices if id(c) not in rejected]
        if filtered:
            choices = filtered
        else:
            rejected.clear()
            removed_reasons.clear()
        for c in choices:
            if (c.transition.points and id(c) not in risk_counts
                    and (cushion_pot(c)
                         or flags(c).get("cue_cushion_before_first_ball"))):
                c.tactics["policy_risk_screen"] = {
                    "screened": False,
                    "successes": None,
                    "samples": 0,
                    "failed_simulations": 0,
                    "reason": "complex_attack_outside_test_budget",
                    "decision": "retained_unverified",
                }
        diagnostics.update({
            "policy_risk_tested": len(tested),
            "policy_risk_rejected": len(rejected),
            "policy_risk_removed_reasons": removed_reasons,
            "policy_risk_untested_complex_attacks": sum(
                bool(c.transition.points
                     and (cushion_pot(c) or flags(c).get("cue_cushion_before_first_ball"))
                     and id(c) not in risk_counts)
                for c in choices
            ),
        })
        self.last_candidate_diagnostics.update(diagnostics)
        return choices

    def response_value(self, state, depth):
        if depth <= 0 or state.phase == "finished":
            return leaf_value(state, self.table, self.physics) if state.phase != "finished" else 0.0
        if state.pending_choices:
            decisions = self.candidates(state)
            return (decisions[0].value, decisions[0]) if decisions else (0.0, None)
        try:
            actions = generate_candidates(
                state, self.table, self.physics, self.search.response_candidates
            )
        except ValueError:
            return max(0.0, leaf_value(state, self.table, self.physics)), None
        results = [v for a in actions if (v := self.evaluate(state, a)) is not None]
        if not results:
            # Unknown response is not evidence of a perfect snooker.
            return max(0.0, leaf_value(state, self.table, self.physics)), None
        if all(c.transition.foul_points for c in results):
            # Failure to find an escape in a small reply budget does not prove
            # the opponent is forced to foul.
            return max(0.0, leaf_value(state, self.table, self.physics)), None
        if not any(c.transition.points and not c.transition.foul_points for c in results):
            # A tiny reply budget may simply miss the available pot. Retain
            # the geometric estimate rather than declaring a good position bad.
            estimate = leaf_value(state, self.table, self.physics)
            if estimate > max(c.value for c in results):
                return estimate, None
        best = max(results, key=lambda e: e.value)
        val = best.value
        if depth > 1 and best.transition.state.phase != "finished":
            child = self.response_value(best.transition.state, depth - 1)
            child_val = child[0] if isinstance(child, tuple) else child
            sign = 1 if best.transition.state.player == state.player else -1
            val += 0.5 * sign * child_val
        return val, best

    def plan(self, state: State, goal=None, tactic="auto"):
        state.validate(self.table, self.physics)
        if state.phase == "finished":
            raise ValueError("Frame is finished")
        if goal is not None and not ball_position_allowed(goal, self.table, self.physics.radius):
            raise ValueError("Desired cue destination is outside playable table")
        start, calls_start = time.perf_counter(), self.simulator.calls
        failures_start = self.failures
        candidates = self.candidates(state, goal)
        if state.pending_choices:
            if self.policy:
                for candidate in candidates:
                    after = candidate.transition.state
                    if after.phase != "finished":
                        candidate.value += (
                            3
                            * (1 if after.player == state.player else -1)
                            * float(
                                np.clip(self.policy.value(after, self.table, self.physics), -1, 1)
                            )
                        )
                candidates.sort(key=lambda c: c.value, reverse=True)
            selected = candidates[0]
            return {
                "schema_version": 2,
                "table": asdict(self.table),
                "physics": asdict(self.physics),
                "uncertainty": asdict(self.uncertainty),
                "search": asdict(self.search),
                "robustness": {"decision_value": selected.value},
                "alternatives": [],
                "searched_reply": None,
                "shot": asdict(selected.shot),
                "input_state": state.to_dict(),
                "executable_recommendation": True,
                "source": "physical_referee_choice_comparison",
                "decision_assessments": self.last_candidate_diagnostics.get(
                    "choice_assessments", []
                ),
                "tactical_decision": {
                    "selected": selected.tactics,
                    "reason": "比较接手现位、让对手现位重打与复位重打后的进攻和防守机会",
                },
                "nominal": {
                    "trajectories": {b.id: [[0.0, b.x, b.y]] for b in state.balls},
                    "events": [],
                    "potted": [],
                    "points": 0,
                    "foul_points": 0,
                    "foul_reasons": [],
                    "duration_seconds": 0.0,
                    "cue_destination_m": state.cue.xy.tolist(),
                    "next_state": selected.transition.state.to_dict(),
                },
                "budget": {
                    "nominal_simulations": self.simulator.calls - calls_start,
                    "elapsed_seconds": time.perf_counter() - start,
                },
            }
        if tactic not in ("auto", "attack", "safety"):
            raise ValueError("Tactic must be auto, attack or safety")
        legal_candidates = [c for c in candidates if not c.transition.foul_points]
        if legal_candidates:
            candidates = legal_candidates
        if tactic == "attack":
            candidates = [c for c in candidates if c.transition.points]
        elif tactic == "safety":
            candidates = [c for c in candidates if not c.transition.points]
        if not candidates:
            raise SimulationFailure(f"No {tactic} candidate found within the search budget")
        tree_values = {}
        self.last_tree_diagnostics = {}
        if self.search.tree_simulations:
            from .tree_search import search as tree_search

            tree_values, self.last_tree_diagnostics = tree_search(
                self, state, candidates, self.search.tree_simulations, self.search.tree_depth
            )
            candidates.sort(key=lambda c: tree_values.get(id(c), {}).get("visits", 0), reverse=True)
        if self.policy and not tree_values:
            # A trained actor only changes shortlist ordering. Final selection still
            # checks physical outcomes, execution noise and the opponent response.
            candidates = self.policy.rank(state, candidates, self.table, self.physics)
        finalist_budget = min(len(candidates), max(self.search.robust_top_k, 3)) \
            if self.policy is not None else self.search.robust_top_k
        shortlist = candidates[:finalist_budget]
        # A nominally attractive attack can lose to a safer alternative once
        # execution errors are included. Reserve one finalist for each type.
        if tactic == "auto" and len(shortlist) > 1:
            shortlist = shortlist_candidates(candidates, finalist_budget)
        ranked = []
        for c in shortlist:
            values, landings, pots, fouls, errors = [], [], 0, 0, 0
            next_ease = []
            joint_easy = 0
            opponent_attacks = []
            opponent = None
            response_adjustment = 0.0
            after = c.transition.state
            if (
                self.search.response_depth
                and after.phase != "finished"
                and not after.referee_required
            ):
                response = self.response_value(after, self.search.response_depth)
                response_val, reply = response if isinstance(response, tuple) else (response, None)
                sign = 1 if after.player == state.player else -1
                response_adjustment = (
                    0.45 * sign * (response_val - leaf_value(after, self.table, self.physics))
                )
                if reply:
                    opponent = {
                        "player": after.player,
                        "same_player_continuation": after.player == state.player,
                        "shot": asdict(reply.shot),
                        "points": reply.transition.points,
                        "foul_points": reply.transition.foul_points,
                        "value": response_val,
                    }
            # Common random numbers make comparisons less noisy and reproducible.
            rng = np.random.default_rng(self.search.seed + 104729)
            for _ in range(self.search.robust_samples):
                try:
                    s = perturb_state(state, self.table, self.physics, self.uncertainty, rng)
                    p = perturb_physics(self.physics, self.uncertainty, rng)
                    sampled_table = perturb_table(self.table, self.uncertainty, rng)
                    a, _ = sample_execution_shot(c.shot, s, sampled_table, p, self.uncertainty, rng)
                    simulator = PooltoolSimulator(sampled_table, p)
                    result = simulator.simulate(s, a, execution=True)
                    tr = adjudicate(s, a, result, self.table, p)
                    from .tactics import best_attack_prior

                    if tr.points and not tr.foul_points:
                        ease = best_attack_prior(tr.state, self.table, p, self.uncertainty)
                        next_ease.append(ease)
                        joint_easy += ease >= 0.55
                    elif tr.state.player != state.player and tr.state.phase != "finished":
                        opponent_attacks.append(
                            best_attack_prior(tr.state, self.table, p, self.uncertainty)
                        )
                    calibrated = (
                        self.policy.win_probability(tr.state, self.table, p, state.player)
                        if self.policy and getattr(self.policy, "value_calibration", None)
                        else None
                    )
                    applicable_reply = (
                        tr.state.player == after.player
                        and tr.state.phase == after.phase
                        and not tr.foul_points
                    )
                    values.append(
                        100 * (2 * calibrated - 1)
                        if calibrated is not None
                        else value_of_transition(s, tr, self.table, p, goal)
                        + (response_adjustment if applicable_reply else 0.0)
                    )
                    pots += bool(tr.points)
                    fouls += bool(tr.foul_points)
                    if "cue" in result.final_positions:
                        landings.append(result.final_positions["cue"])
                except (ValueError, SimulationFailure):
                    # Count failures as bad outcomes rather than silently dropping them.
                    errors += 1
                    fouls += 1
                    values.append(
                        -100.0
                        if self.policy and getattr(self.policy, "value_calibration", None)
                        else -20.0
                    )
            values = np.array(values)
            n = len(values)
            tail = float(np.sort(values)[: max(1, math.ceil(n * 0.2))].mean())
            mean, std = float(values.mean()), float(values.std())
            w = self.search.lower_tail_weight
            from .strategy import score_context

            robust_score = (
                (1 - w) * mean
                + w * tail
                - self.search.risk_aversion * score_context(state).risk_scale * std
            )
            prior = c.tactics.get("attack_success_prior")
            effective_pot_rate = (
                min(pots / n, math.sqrt(max(0, prior) * pots / n))
                if prior is not None and c.transition.points
                else pots / n
            )
            if c.transition.points and not getattr(self.policy, "value_calibration", None):
                robust_score -= 10 * max(0, pots / n - effective_pot_rate)
                if c.transition.state.phase != "finished":
                    robust_score -= (
                        2 * effective_pot_rate * (1 - float(np.mean(next_ease)) if next_ease else 1)
                    )
            if (
                self.policy
                and c.transition.state.phase != "finished"
                and not getattr(self.policy, "value_calibration", None)
            ):
                successor = c.transition.state
                sign = 1 if successor.player == state.player else -1
                robust_score += (
                    self.search.learned_value_weight
                    * sign
                    * float(np.clip(self.policy.value(successor, self.table, self.physics), -2, 2))
                )
            if id(c) in tree_values:
                robust_score += 8 * tree_values[id(c)]["value"]
            ci = None
            if landings:
                xy = np.array(landings)
                ci = {
                    "mean_m": xy.mean(axis=0).tolist(),
                    "coordinate_5_95_percentiles_m": np.quantile(xy, [0.05, 0.95], axis=0).tolist(),
                    "samples_without_scratch": len(landings),
                }
            ranked.append(
                {
                    "candidate": c,
                    "tactics": {
                        **c.tactics,
                        "effective_scoring_estimate": effective_pot_rate,
                        "pot_and_easy_next_rate": joint_easy / n,
                        "easy_next_threshold": 0.55,
                        "mean_next_pot_prior_given_score": float(np.mean(next_ease))
                        if next_ease
                        else None,
                        "mean_opponent_attack_prior_on_failure": float(np.mean(opponent_attacks))
                        if opponent_attacks
                        else None,
                    },
                    "robust_score": robust_score,
                    "expected_value": mean,
                    "std": std,
                    "lower_20_percent_mean": tail,
                    "legal_scoring_rate": pots / n,
                    "legal_scoring_wilson95": wilson(pots, n),
                    "foul_or_failure_rate": fouls / n,
                    "foul_or_failure_wilson95": wilson(fouls, n),
                    "samples": n,
                    "simulation_failures": errors,
                    "cue_destination_distribution": ci,
                    "reply": opponent,
                }
            )
        ranked.sort(key=lambda r: r["robust_score"], reverse=True)
        from .tactics import attack_is_dominated

        defenses = [
            r
            for r in ranked
            if not r["candidate"].transition.points and not r["candidate"].transition.foul_points
        ]
        rejected = []
        rejected_ids = set()
        if defenses and tactic == "auto":
            defense = defenses[0]
            for row in ranked:
                candidate = row["candidate"]
                if candidate.transition.points and attack_is_dominated(
                    candidate.transition.points,
                    row["tactics"]["effective_scoring_estimate"],
                    row["tactics"]["pot_and_easy_next_rate"],
                    row["foul_or_failure_rate"],
                    defense["foul_or_failure_rate"],
                    row["robust_score"],
                    defense["robust_score"],
                    candidate.transition.state.phase == "finished",
                ):
                    rejected_ids.add(id(candidate))
                    rejected.append(
                        {
                            "shot": asdict(candidate.shot),
                            "tactics": row["tactics"],
                            "reason": "defense offers a better risk-adjusted result or attack has very low scoring yield",
                        }
                    )
            ranked = [r for r in ranked if id(r["candidate"]) not in rejected_ids] or ranked
        best = ranked[0]
        c = best["candidate"]
        outcome = self.simulator.simulate(state, c.shot, trajectories=True)
        placed = apply_placement(state, c.shot, self.table, self.physics)
        p = self.physics
        cue_speed = np.linalg.norm(outcome.initial_cue_velocity)
        theta = math.radians(c.shot.elevation_deg)
        depth = math.sqrt(1 - c.shot.side**2 - c.shot.top**2)
        from .tactics import pocket_difficulties

        output = {
            "tactical_decision": {
                "selected": best["tactics"],
                "rejected_attacks": rejected,
                "per_ball_per_pocket": list(
                    pocket_difficulties(placed, self.table, p, self.uncertainty)
                ),
                "reason": "选择综合进球、下一杆走位和失手风险较优的进攻"
                if c.transition.points
                else "选择限制对手机会的防守或解球",
                "probability_scope": "model estimates under configured noise, not measured human success rates",
            },
            "calibrated_frame_win_probability": self.policy.win_probability(
                c.transition.state, self.table, p, state.player
            )
            if self.policy and getattr(self.policy, "value_calibration", None)
            else None,
            "schema_version": 1,
            "engine": "pooltool-billiards==0.6.0",
            "seed": self.search.seed,
            "requested_tactic": tactic,
            "executable_recommendation": not c.transition.foul_points
            and best["simulation_failures"] < best["samples"],
            "status": "untrained_research_baseline"
            if self.policy is None
            else "trained_candidate_policy_with_physics_search",
            "shot": asdict(c.shot),
            "target_colour": state.by_id[c.shot.target_id].colour,
            "execution": {
                "cueing": assess_cueing(placed, c.shot, self.table, p).to_dict(),
                "cue_elevation_deg": c.shot.elevation_deg,
                "cue_speed_mps": c.shot.cue_speed_mps,
                "predicted_initial_ball_speed_mps": float(cue_speed),
                "predicted_initial_angular_velocity_rad_s": outcome.initial_cue_omega,
                "normalized_pooltool_a_b": [c.shot.side, c.shot.top],
                "effective_contact_offset_mm": [
                    c.shot.side * p.radius * 1000,
                    (depth * math.sin(theta) + c.shot.top * math.cos(theta)) * p.radius * 1000,
                ],
                "ball_impulse_magnitude_Ns": float(p.mass * cue_speed),
                "cue_kinetic_energy_J": 0.5 * p.cue_mass * c.shot.cue_speed_mps**2,
            },
            "nominal": {
                "cue_destination_m": outcome.final_positions.get("cue"),
                "potted": outcome.potted,
                "first_contacts": outcome.first_contacts,
                "points": c.transition.points,
                "foul_points": c.transition.foul_points,
                "foul_reasons": c.transition.reasons,
                "next_state": c.transition.state.to_dict(),
                "next_actor_target_visibility_heuristic": visibility(c.transition.state, p),
                "trajectories": outcome.trajectories,
                "trajectories_3d": outcome.trajectories_3d,
                "events": outcome.events,
                "pocket_interactions": outcome.pocket_interactions,
                "next_position": position_metrics(c.transition.state, self.table, p),
                "continuation_value": c.continuation_value,
                "duration_seconds": outcome.duration,
            },
            "robustness": {k: v for k, v in best.items() if k not in ("candidate", "reply")},
            "searched_reply": best["reply"],
            "alternatives": [
                {
                    "shot": asdict(r["candidate"].shot),
                    "robust_score": r["robust_score"],
                    "legal_scoring_rate": r["legal_scoring_rate"],
                    "foul_or_failure_rate": r["foul_or_failure_rate"],
                }
                for r in ranked[1:]
            ],
            "budget": {
                "tree_search": self.last_tree_diagnostics,
                "nominal_simulations": self.simulator.calls - calls_start,
                "uncertainty_simulations": len(ranked) * self.search.robust_samples,
                "nominal_failures": self.failures - failures_start,
                "elapsed_seconds": time.perf_counter() - start,
            },
            "input_state": placed.to_dict(),
            "table": asdict(self.table),
            "physics": asdict(p),
            "uncertainty": asdict(self.uncertainty),
            "search": asdict(self.search),
            "limitations": [
                "Probabilities are simulation estimates under configured noise, not real-table guarantees.",
                "Reply correction is searched at the nominal successor, not a full stochastic game tree.",
                "Swept tapered-cue geometry is checked; human posture, bridge and rest reach are not modelled.",
                "Shallow elevated strokes use pooltool's planar approximation, not full airborne-ball physics.",
                "Pocket shelf/lip response is a reduced, uncalibrated model; liner/mesh rattles are not simulated.",
                "Camera and actuator interfaces require real equipment validation; no professional-strength claim.",
                "Free-ball and MISS decisions use geometry plus explicit referee facts; human effort/intent is not observable.",
            ],
        }
        return output
