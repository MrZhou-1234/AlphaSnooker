from __future__ import annotations

import math
import json
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from itertools import chain
from pathlib import Path

import numpy as np

from .breakoff import augment_breakoff, breakoff_result, reserve_breakoff_candidates
from .cueing import ExecutionBlocked, assess_cueing, make_executable
from .geometry import generate_candidates, leaf_value, position_metrics, visibility
from .model import Outcome, PhysicsConfig, SearchConfig, Shot, State, TableConfig, UncertaintyConfig
from .physics import PooltoolSimulator, SimulationFailure, apply_placement
from .pockets import perturb_table
from .position_play import endpoint_tactics
from .quality_screen import screen_candidate_quality
from .route_quality import route_diagnostics
from .rules import adjudicate
from .shot_quality import (
    reserve_defense_candidates,
    reserve_spin_candidates,
    transition_position_bonus,
)
from .table_geometry import ball_position_allowed


@lru_cache(maxsize=8)
def _calibration_artifact(path, modified_ns, size):
    """Artifacts are immutable; stat changes invalidate the diagnostic cache."""
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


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


def value_of_transition(before, transition, table, physics, goal=None, directed_safety=False, uncertainty=None):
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
    if directed_safety and after.player != me and not transition.foul_points:
        from .safety import defensive_metrics

        value += defensive_metrics(after, table, physics, uncertainty or UncertaintyConfig()).get("defensive_separation_value", 0)
    if goal is not None and transition.kept_turn:
        value -= 4.0 * np.linalg.norm(after.cue.xy - np.asarray(goal))
    opening = breakoff_result(before, transition, table, physics, uncertainty or UncertaintyConfig())
    if opening is not None:
        value += 2 * opening["quality"]
    return float(value)


def perturb_state(state, table, physics, uncertainty, rng):
    state.validate(table, physics)
    if uncertainty.position_std_m == 0:
        return state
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
    if uncertainty.fixed_world:
        return physics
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
        from .cueing import execution_noise_multiplier
        multiplier = execution_noise_multiplier(assess_cueing(state, shot, table, physics), uncertainty)
    if uncertainty.execution_model == "physical_units_v1":
        from .execution_units import perturb_controls
        return perturb_controls(shot, physics, uncertainty, rng, multiplier)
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
        scales = np.array((multiplier, math.sqrt(multiplier), multiplier, multiplier, multiplier))
        error = rng.multivariate_normal(np.asarray(uncertainty.execution_bias),
                                        covariance * np.outer(scales, scales))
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
    from .cueing import execution_noise_multiplier
    planned_cueing=assess_cueing(state,shot,table,physics)
    noise_profile={'intended_stance':planned_cueing.stance,
                   'actuator_noise_scale':execution_noise_multiplier(planned_cueing,uncertainty) if noise else 0.}
    attempts = 16 if noise else 1
    for rejected in range(attempts):
        executed = perturb_shot(shot, physics, uncertainty, rng, state, table) if noise else shot
        assessment = assess_cueing(state, executed, table, physics)
        if assessment.support_clearance_m >= -1e-9:
            record = {"support_resamples": rejected, "support_adjusted": False,**noise_profile}
            if uncertainty.execution_model == "physical_units_v1" and physics.backend == "pooltool":
                from .execution_units import error_record
                record.update(error_record(shot,executed,physics,uncertainty))
            return executed, record
    # Model the cue being supported above the rail. Direction, tip offset and
    # target are retained. Elevated speed remains in the documented model range.
    if noise and uncertainty.execution_model == "legacy":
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
                    **noise_profile,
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
        *,
        budget=None,
    ):
        self.budget = budget
        self.table, self.physics, self.uncertainty, self.search = (
            table,
            physics,
            uncertainty,
            search,
        )
        self.simulator = PooltoolSimulator(table, physics)
        self.rng = np.random.default_rng(search.seed)
        self.failures = 0
        self.quality_simulations_total = 0
        self.policy = policy
        self.last_candidate_diagnostics = {}
        self.on_candidate = None
        self._difficulty_domains = {}

    def _stage(self, name):
        """Attribute planner work when an interactive budget is active."""
        return self.budget.stage(name) if self.budget is not None else nullcontext()

    def calibrated_difficulty(self, state, shot, route, result, nominal=None):
        path = getattr(self.search, "difficulty_calibration_path", None)
        if not path:
            return result
        from .difficulty_calibration import calibrate_result, make_domain
        try:
            resolved = Path(path).resolve()
            info = resolved.stat()
            artifact = _calibration_artifact(str(resolved), info.st_mtime_ns, info.st_size)
            if state.ruleset not in self._difficulty_domains:
                self._difficulty_domains[state.ruleset] = make_domain(
                    self.table, self.physics, self.uncertainty, state.ruleset
                )
            domain = self._difficulty_domains[state.ruleset]
            if str(artifact.get("schema_version",'')).startswith("runtime_context_calibration_"):
                from .runtime_calibration import context, probability,artifact_compatible
                from .difficulty_calibration import nominal_row
                row = nominal_row("__inference__", "candidate", result.objective, result, shot, domain, route=route) if result.objective in ("legal_pot", "legal_contact") else None
                if row is not None:
                    row["runtime_context"] = context(state, shot, self.table, self.physics, nominal, route)
                    if artifact_compatible(artifact,domain):
                        from .physics_probe import observe
                        row['physics_probe']=observe(state,shot,self.table,self.physics,self.uncertainty)
                        self.quality_simulations_total=getattr(self,'quality_simulations_total',0)+row['physics_probe'].get('simulations_performed',0)
                estimate = probability(artifact, row, domain) if row is not None else None
                return replace(result, success_probability=estimate, calibrated=estimate is not None,
                    features={**result.features, "calibration_status": "validated_simulator" if estimate is not None else "not_ready_or_out_of_scope",
                              "calibration_scope": artifact.get("scope"), "runtime_regime_uses_setup_tags": False})
            return calibrate_result(result, shot, route, artifact, domain)
        except (OSError, ValueError, TypeError, KeyError) as error:
            # Missing/stale calibration never changes legal actions or ranking.
            return replace(result, features={**result.features,
                "calibration_status": "unavailable", "calibration_error": str(error)})

    def reply_candidates(self, state, limit, *, include_defense=True):
        """Use the common route/position/safety rules for bounded reply probes."""
        actions = generate_candidates(state, self.table, self.physics, limit)
        options = [c for a in actions if (c := self.evaluate(state, a)) is not None]
        if self.search.directed_safety and include_defense:
            from .safety import augment_safeties

            extra, _ = augment_safeties(self, state, budget=12)
            options.extend(extra)
        for candidate in options:
            candidate.value += getattr(candidate, "tactics", {}).get("defense", {}).get("defensive_separation_value", 0)
        from .safety import prefer_no_leak

        return prefer_no_leak(screen_candidate_quality(self, state, options))

    def evaluate(self, state, shot, goal=None, *, announce=True):
        if self.budget is not None:
            self.budget.check()
        try:
            if shot.decision:
                outcome = Outcome(
                    {b.id: (b.x, b.y) for b in state.balls},
                    trajectories={b.id: [[0, b.x, b.y]] for b in state.balls},
                )
            else:
                if shot.technique in ("swerve", "masse"):
                    outcome = self.simulator.simulate(state, shot, trajectories=True)
                else:
                    outcome = self.simulator.simulate(state, shot)
            transition = adjudicate(state, shot, outcome, self.table, self.physics)
            route = route_diagnostics(outcome, shot.target_id) if not shot.decision else {}
            if transition.points and route.get("target_potted"):
                # Preserve the actual pocket recorded by physics, not merely the
                # geometric aim pocket. Include circular jaw collisions in route.
                # Keep the categorical input semantics of existing v3/v4
                # checkpoints. Actual straight-rail vs jaw events are separate
                # diagnostics; changing this label silently changes old logits.
                has_cushion = route["target_cushion_before_pot"]
                intent = shot.intent if shot.intent in ("plant", "multi_bank") else (
                    "bank" if has_cushion else "attack"
                )
                shot = replace(
                    shot, pocket_id=route["target_pocket_id"] or shot.pocket_id,
                    intent=intent,
                )
            # Keep CEM's established parent search intact. New defensive leaf
            # bonuses are applied after proposal refinement, alongside new seeds.
            value = value_of_transition(state, transition, self.table, self.physics, goal,
                                        uncertainty=self.uncertainty)
            from .tactics import candidate_difficulty

            tactical = candidate_difficulty(
                state, shot, transition, self.table, self.physics, self.uncertainty
            )
            tactical["nominal_route"] = route
            from .shot_feedback import diagnose_shot
            tactical["shot_feedback"] = diagnose_shot(state,shot,outcome,self.table,self.physics)
            tactical["observed_route_class"] = ("cue_first" if route.get("cue_cushion_before_first_ball") else "rail_bank" if route.get("target_rail_before_pot") else "jaw_assisted_direct" if route.get("target_jaw_before_pot") else "direct")
            from .shot_difficulty import estimate_shot_difficulty

            difficulty = estimate_shot_difficulty(
                state, shot, self.table, self.physics, route=route, outcome=outcome
            )
            tactical["difficulty"] = self.calibrated_difficulty(state, shot, route, difficulty, {"points": transition.points, "foul_points": transition.foul_points, "first_contacts": list(outcome.first_contacts)}).to_dict()
            opening = breakoff_result(state, transition, self.table, self.physics, self.uncertainty)
            if opening is not None:
                tactical["breakoff"] = opening
            from .shot_quality import continuation_profile, potted_routes, transition_position_bonus

            tactical["potted_routes"] = potted_routes(outcome)
            tactical.update(endpoint_tactics(state, shot, transition, outcome,
                                             self.table, self.physics))
            value += tactical["tactical_bonus"]
            if transition.points and not transition.foul_points and transition.kept_turn:
                tactical["position"] = continuation_profile(
                    transition.state, self.table, self.physics, self.uncertainty)
                # A bounded prior guides candidate ordering; the network still
                # learns the eventual frame outcome with the original reward.
                tactical["position_bonus"] = transition_position_bonus(
                    state, transition, self.table, self.physics, self.uncertainty)
                value += tactical["position_bonus"]
            from .safety import DEFENSIVE_STROKES, defensive_metrics

            if ((self.search.directed_safety or shot.intent in DEFENSIVE_STROKES)
                    and transition.state.player != state.player and not transition.foul_points
                    and not shot.decision):
                tactical["defense"] = defensive_metrics(transition.state, self.table, self.physics, self.uncertainty)
            tactical["nominal_attack_miss"] = bool(
                not transition.points and not transition.foul_points
                and shot.intent in ("attack", "bank", "multi_bank", "plant")
            )
            prior = tactical.get("attack_success_prior")
            if transition.points and prior is not None:
                value -= 6 * (1 - prior)
                value += 2 * prior * tactical["next_pot_success_prior"]
            candidate = Candidate(shot, outcome, transition, value, tactics=tactical)
            if announce and self.on_candidate is not None:
                self.on_candidate(state, candidate)
            return candidate
        except (SimulationFailure, ValueError):
            self.failures += 1
            return None

    def learned_candidates(self, state, existing, goal=None):
        if not self.search.shot_proposal_checkpoint or not self.search.shot_proposal_budget:
            return [], {}
        from .shot_proposals import load_shot_proposer

        def key(shot):
            return (tuple(round(float(value), 6) for value in (*shot.vector(), shot.elevation_deg)),
                    shot.target_id, shot.cue_position)

        seen = {key(shot) for shot in existing}
        accepted = []
        tested = 0
        with self._stage("learned_proposals"):
            proposer = load_shot_proposer(self.search.shot_proposal_checkpoint)
            proposals = proposer.propose(state, self.table, self.physics, self.search.shot_proposal_budget)
            for proposal in proposals:
                shot = make_executable(state, proposal, self.table, self.physics)
                if shot is None or key(shot) in seen:
                    continue
                seen.add(key(shot))
                tested += 1
                # Only publish through the normal route-quality and risk screens.
                candidate = self.evaluate(state, shot, goal, announce=False)
                if candidate is None or candidate.transition.foul_points:
                    continue
                if proposal.intent == "attack" and not candidate.transition.points:
                    continue
                candidate.tactics["proposal_source"] = "learned"
                accepted.append(candidate)
        return accepted, {"learned_proposals": {
            "generated": len(proposals), "simulated": tested, "admitted": len(accepted),
        }}

    def candidates(self, state, goal=None):
        if self.budget is not None:
            self.budget.check()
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
                    options = self.reply_candidates(after, max(12, self.search.response_candidates * 2))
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
                                + transition_position_bonus(after, transition, self.table,
                                                            self.physics, self.uncertainty)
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
        # Opening geometry needs its own proposals even when an old training
        # config disabled the general directed-safety search. Publish these
        # early so a time-bounded game can offer a useful first recommendation.
        with self._stage("nominal"):
            opening, opening_diagnostics = augment_breakoff(self, state, goal)
        placement_options=({'placement_limit':self.search.in_hand_candidates} if state.cue_in_hand else {})
        with self._stage("candidate_generation"):
            actions = generate_candidates(state, self.table, self.physics, self.search.max_candidates,**placement_options)
        if state.escape_history:
            from .escape_control import retry_seeds
            actions = [*retry_seeds(state,self.table,self.physics),*actions]
        from .cushion_shots import cushion_rest_shots, cushion_attack_shots, is_cue_on_cushion

        if getattr(self.search, "cushion_rest_seeds", False) and is_cue_on_cushion(
            state, self.table, self.physics
        ):
            actions.extend(cushion_rest_shots(state, self.table, self.physics))
            actions.extend(cushion_attack_shots(state, self.table, self.physics))
        with self._stage("nominal"):
            evaluated = opening + [v for a in actions if (v := self.evaluate(state, a, goal)) is not None]
        generated, proposal_diagnostics = self.learned_candidates(
            state, chain(actions, (candidate.shot for candidate in evaluated)), goal
        )
        evaluated.extend(generated)
        if not evaluated:
            raise SimulationFailure(
                "All candidates failed; inspect state / referee / physical parameters"
            )
        # Refine at most two scoring routes with four diverse spin families.
        # This supplements, rather than replaces, normal defensive coverage.
        from .shot_quality import corner_routes
        from .shot_seeds import spin_variations

        seen = {c.shot for c in evaluated}
        parents, routes = [], set()
        for candidate in sorted(evaluated, key=lambda c: c.value, reverse=True):
            route_key = (candidate.shot.target_id, candidate.shot.pocket_id,
                         candidate.shot.cue_position)
            if (candidate.transition.points and not candidate.transition.foul_points
                    and route_key not in routes
                    and not corner_routes(candidate.tactics.get("nominal_route", {}),
                                          candidate.tactics.get("potted_routes", {}))):
                parents.append(candidate)
                routes.add(route_key)
            if len(parents) >= 2:
                break
        spin_evaluations = 0
        for parent in parents:
            for shot in spin_variations(parent.shot, self.physics, offsets=(0,)):
                if shot in seen:
                    continue
                seen.add(shot)
                shot = make_executable(state, shot, self.table, self.physics)
                if shot is None:
                    continue
                spin_evaluations += 1
                candidate = self.evaluate(state, shot, goal)
                if candidate is not None:
                    evaluated.append(candidate)
        from .tactical_planning import augment_skills, refine_tactics
        extra, skill_diagnostics = augment_skills(self, state, evaluated, goal)
        evaluated.extend(extra)
        from .shot_feedback import refine_attacks
        from .escape_control import refine_escapes
        extra,feedback_diagnostics=refine_attacks(self,state,evaluated,goal)
        evaluated.extend(extra)
        extra,escape_diagnostics=refine_escapes(self,state,evaluated,goal)
        evaluated.extend(extra)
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
        directed_diagnostics = {}
        if self.search.directed_safety:
            from .safety import augment_safeties

            extra, directed_diagnostics = augment_safeties(
                self, state, goal, budget=max(12, min(24, self.search.max_candidates)))
            evaluated.extend(extra)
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
            if not any(not c.transition.foul_points for c in evaluated):
                from .escape_control import recover_missed_contacts

                with self._stage("contact_recovery"):
                    recovered, stats = recover_missed_contacts(self, state, evaluated, goal)
                evaluated.extend(recovered)
                escape_diagnostics.update(stats)
        legal = [c for c in evaluated if not c.transition.foul_points]
        for candidate in evaluated:
            candidate.value += getattr(candidate, "tactics", {}).get("defense", {}).get("defensive_separation_value", 0)
        self.last_candidate_diagnostics = {
            **feedback_diagnostics,
            **escape_diagnostics,
            **opening_diagnostics,
            **directed_diagnostics,
            **skill_diagnostics,
            **proposal_diagnostics,
            "spin_refinement_simulations": spin_evaluations,
            "evaluated": len(evaluated),
            "legal": len(legal),
            "filtered_nominal_fouls": len(evaluated) - len(legal) if legal else 0,
            "recovery_search": recovery_search,
            "foul_fallback": not bool(legal),
        }
        ordered = sorted(legal or evaluated, key=lambda e: e.value, reverse=True)
        self.last_candidate_diagnostics.update(refine_tactics(self, state, ordered))
        from .tactical_policy import apply_difficulty_preferences
        apply_difficulty_preferences(self, state, ordered)
        ordered.sort(key=lambda e: e.value, reverse=True)
        # Finite own-visit red/colour or clearance sequences, including respots.
        # This is a bounded beam; the optional PUCT path remains untouched.
        from .tactical_planning import continuation_lines
        sequence_simulations = 0
        checked = 0
        for candidate in ordered:
            if checked >= self.search.continuation_top_k:
                break
            after = candidate.transition.state
            if (
                not candidate.transition.kept_turn
                or after.phase == "finished"
                or after.referee_required
            ):
                continue
            line, count = continuation_lines(self, candidate, self.search.continuation_depth,
                                            self.search.continuation_width,
                                            self.search.continuation_candidates)
            sequence_simulations += count
            if line is not None:
                candidate.tactics["continuation_line"] = line
                candidate.continuation_value = leaf_value(after, self.table, self.physics) + line["sequence_value"]
                candidate.value += .8 * line["sequence_value"]
            checked += 1
            if checked >= self.search.continuation_top_k:
                break
        self.last_candidate_diagnostics["continuation_simulations"] = sequence_simulations
        return sorted(ordered, key=lambda e: e.value, reverse=True)

    def apply_preferences(self,state,selected,*,noise=True,pool=None):
        from .escape_control import ensure_escape_evidence,prefer_escapes,reserve_verified_short_escapes
        from .placement import ensure_hand_evidence,prefer_in_hand_attacks
        if pool is not None:
            # A short escape removed by the execution screen must not reappear
            # merely because an earlier, weaker test looked promising.
            if noise and getattr(self.search, "escape_risk_screen", False):
                pool = [c for c in pool if c.tactics.get("execution_screen", {}).get("decision")
                        not in {"rejected_observed", "unconfirmed_budget_excluded",
                                "duplicate_control_budget_excluded"}]
            selected=reserve_verified_short_escapes(pool,selected)
        selected=ensure_hand_evidence(self,state,selected,noise,pool=pool)
        selected=ensure_escape_evidence(self,state,selected,noise=noise)
        selected=prefer_escapes(selected,state)
        return prefer_in_hand_attacks(selected,state,self.table,self.physics,noise=noise)

    def shared_execution_screen(self, state, selected, *, noise=True):
        """One bounded safety layer before neural selection, shared by all callers."""
        if state.pending_choices or not self.search.escape_risk_screen:
            return selected
        from .candidate_risk import screen_escape_candidates
        with self._stage("execution_screen"):
            selected, diagnostics = screen_escape_candidates(
                selected, state, self.table, self.physics, self.uncertainty,
                samples=self.search.escape_risk_samples, min_legal=.90, max_foul=.10,
                top_k=self.search.escape_risk_top_k, noise=noise,
                seed=int(self.rng.integers(0,2**32-1)), all_actions=True)
        self.last_candidate_diagnostics["escape_execution_screen"] = diagnostics
        return selected

    def policy_candidates(self, state, limit, *, risk_top_k=4, risk_samples=3, noise=True,
                          adaptive=False, goal=None):
        """Bounded, comparative robustness screen for *pre-policy* action sets.

        Keep simple attacks and tactically necessary banks available.  Preferentially
        test explicitly jaw-sensitive attacks alongside a clean reference.  Do not
        infer a calibrated pot probability from two stochastic rollouts.
        """
        pool = self.candidates(state) if goal is None else self.candidates(state, goal)
        pool = screen_candidate_quality(self, state, pool, noise=noise)
        from .safety import prefer_no_leak

        pool = prefer_no_leak(pool)
        choices = shortlist_candidates(pool, limit)
        choices = reserve_spin_candidates(pool, choices)
        if getattr(getattr(self, "search", None), "directed_safety", False):
            choices = reserve_defense_candidates(pool, choices)
        choices = reserve_breakoff_candidates(pool, choices)
        from .tactical_planning import reserve_tactical_candidates
        choices = reserve_tactical_candidates(pool, choices)
        from .tactical_policy import reserve_bank_pockets
        choices = reserve_bank_pockets(pool, choices)
        simple_priority = getattr(getattr(self, "search", None), "simple_attack_priority", False)
        if simple_priority and not state.pending_choices:
            from .attack_priority import reserve_simple_attack

            choices = reserve_simple_attack(pool, choices, state, self.physics)

        def finish(selected):
            if (not state.pending_choices and getattr(getattr(self, "search", None), "escape_risk_screen", False)):
                selected = self.shared_execution_screen(state, selected, noise=noise)
            screened = tuple(selected)
            selected=self.apply_preferences(state,selected,noise=noise,pool=pool)
            if simple_priority and not state.pending_choices:
                from .attack_priority import policy_simple_attacks
                preferred = policy_simple_attacks(selected, state, self.physics, noise)
                self.last_candidate_diagnostics["simple_attack_priority"] = {
                    "enabled": True, "applied": preferred is not selected,
                    "before": len(selected), "after": len(preferred),
                    "scope": "geometric ease and observed execution; not calibrated probability",
                }
                selected = preferred
            if getattr(getattr(self, "search", None), "safety_review_budget", 0):
                from .safety_review import review_defense

                with self._stage("safety_review"):
                    selected, review = review_defense(self, state, screened, selected, noise=noise, goal=goal)
                self.last_candidate_diagnostics["safety_review"] = review
            return selected
        if state.pending_choices or risk_top_k <= 0 or risk_samples <= 0:
            return finish(choices)
        experimental_mode = bool(adaptive)

        safe_intents = {
            "safety", "snooker", "contain", "deny_snooker", "escape", "multi_escape"
        }
        has_alternative = any(
            c.transition.points or (
                not c.transition.foul_points
                and getattr(c.shot, "intent", None) in safe_intents
            ) for c in choices
        )
        missed_attacks = self.last_candidate_diagnostics.get("quality_nominal_misses_rejected", 0)
        if has_alternative:
            without_misses = [
                c for c in choices if not c.tactics.get("nominal_attack_miss", False)
            ]
            if without_misses:
                missed_attacks += len(choices) - len(without_misses)
                choices = without_misses

        def flags(c):
            return c.tactics.get("nominal_route", {})

        def clean_pot(c):
            r = flags(c)
            return (c.transition.points and not c.transition.foul_points
                    and not r.get("target_cushion_before_pot")
                    and not r.get("cue_cushion_before_first_ball")
                    and not r.get("target_jaw_before_pot"))

        # Nominal direct availability does not prove that deleting a jaw pot
        # improves the selected action. Keep both until paired execution tests
        # establish a replacement: otherwise the actor may choose a worse bank.
        clean_targets = {
            (c.shot.target_id, c.shot.pocket_id) for c in choices if clean_pot(c)
        }
        nominal_jaw_competitors = sum(bool(
            c.transition.points and flags(c).get("target_jaw_before_pot")
            and (c.shot.target_id, c.shot.pocket_id) in clean_targets
        ) for c in choices)
        static_removed = 0
        if not experimental_mode:
            # Preserve the V3 policy by default. Independent validation found
            # mixed results for the experimental adaptive replacement, so it
            # must be explicitly requested before changing the action slate.
            nominal_filtered = [c for c in choices if not (
                c.transition.points and flags(c).get("target_jaw_before_pot")
                and (c.shot.target_id, c.shot.pocket_id) in clean_targets
            )]
            if nominal_filtered:
                static_removed = len(choices) - len(nominal_filtered)
                choices = nominal_filtered

        diagnostics = {
            "policy_risk_top_k": risk_top_k,
            "policy_risk_samples": risk_samples,
            "policy_nominal_jaw_rejected": static_removed,
            "policy_nominal_jaw_competitors": nominal_jaw_competitors,
            "policy_nominal_attack_miss_rejected": missed_attacks,
            "policy_risk_tested": 0,
            "policy_risk_simulations": 0,
            "policy_risk_rejected": 0,
            "policy_risk_untested_complex_attacks": 0,
            "policy_risk_removed_reasons": [],
        }
        if not noise:
            self.last_candidate_diagnostics.update(diagnostics)
            return finish(choices)

        attacks = [
            c for c in choices
            if c.transition.points and not c.transition.foul_points and not c.shot.decision
        ]
        if not attacks:
            self.last_candidate_diagnostics.update(diagnostics)
            return finish(choices)

        defenses = [
            c for c in choices
            if not c.transition.points and not c.transition.foul_points
            and getattr(c.shot, "intent", None) in safe_intents
        ]

        def cushion_pot(c):
            return bool(flags(c).get("target_cushion_before_pot"))

        def jaw_pot(c):
            return bool(flags(c).get("target_jaw_before_pot"))

        # Reserve screening capacity for a clean reference and for the riskiest
        # contact sequence.  With k=2, simply taking the first two nominal scores
        # often screens two banks while the safer pot is never measured.
        tested = []
        if simple_priority:
            from .attack_priority import simple_attack

            for candidate in attacks:
                if simple_attack(candidate, state, self.physics):
                    tested.append(candidate)
                    break
        for predicate in (
            clean_pot,
            jaw_pot,
            lambda c: cushion_pot(c) and not jaw_pot(c),
            lambda c: bool(flags(c).get("cue_cushion_before_first_ball")),
        ):
            if len(tested) >= risk_top_k:
                break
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

        # A nominally legal safety is not a verified safer replacement. Reserve
        # one EXISTING budget slot to test it when a jaw pot has no clean pot
        # reference. With k=1 there is no measured defense, so keep the attack.
        if (experimental_mode and risk_top_k >= 2 and defenses and any(jaw_pot(c) for c in tested)
                and not any(clean_pot(c) for c in choices)):
            if len(tested) >= risk_top_k:
                tested.pop()
            tested.append(defenses[0])

        # Same-pocket jaw/direct competition can invalidate a static ban, while
        # merely observing one pot cannot establish robustness either. In this
        # specific ambiguous family, compare more alternatives on common trials.
        # Cap the ENTIRE adaptive screen at 4 actions x 24 executions = 96.
        # More trials per alternative avoid letting a lucky 2/4 or 8/12 conceal
        # a substantially more reliable direct shot, without raising the cap.
        adaptive = bool(experimental_mode and nominal_jaw_competitors and 2 <= risk_top_k <= 4
                        and risk_samples < 12)
        if adaptive:
            for candidate in [c for c in attacks if not clean_pot(c)] + attacks:
                if len(tested) >= 4:
                    break
                if all(candidate is not t for t in tested):
                    tested.append(candidate)
        diagnostics["policy_adaptive_screen"] = adaptive
        diagnostics["policy_adaptive_simulation_cap"] = 96 if adaptive else 0

        # Common seeds for candidates within a decision make the comparison less
        # sensitive to which candidate happened to be evaluated first.
        base_seed = int(self.rng.integers(0, 2**32 - 1))
        clean_reference_exists = any(clean_pot(c) for c in choices)
        risk_counts = {}
        risk_values = {}
        legal_counts = {}
        success_sequences = {}
        for c in tested:
            r = flags(c)
            extra = 0
            if jaw_pot(c):
                extra = 2  # Narrow jaw-assisted pots deserve extra scrutiny.
            elif cushion_pot(c) and clean_reference_exists:
                extra = 2  # Compare this bank with the clean reference.
            sample_count = 24 if adaptive else risk_samples + extra
            successes = 0
            errors = 0
            legal_samples = 0
            foul_samples = 0
            values = []
            sequence = []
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
                    sequence.append(bool(result.points and not result.foul_points))
                    legal_samples += not bool(result.foul_points)
                    foul_samples += bool(result.foul_points)
                    values.append(value_of_transition(
                        sampled_state, result, sampled_table, sampled_physics
                    ) + transition_position_bonus(sampled_state, result, sampled_table,
                                                  sampled_physics, self.uncertainty)
                      + endpoint_tactics(sampled_state, executed, result, outcome,
                                         sampled_table, sampled_physics)["tactical_bonus"])
                except (SimulationFailure, ValueError, ExecutionBlocked):
                    errors += 1
                    values.append(-12.0)
                    sequence.append(False)
            c.tactics["policy_risk_screen"] = {
                "successes": successes,
                "samples": sample_count,
                "failed_simulations": errors,
                "screened": True,
                "legal_samples": legal_samples,
                "foul_samples": foul_samples,
                "mean_transition_value": float(np.mean(values)),
                "reason": "jaw_sensitive" if jaw_pot(c) else
                          "bank" if cushion_pot(c) else
                          "legal_defense_reference" if any(c is d for d in defenses) else "nominal_attack",
                "scope": "paired small-sample screen, not calibrated success rate",
            }
            risk_counts[id(c)] = (successes, sample_count)
            risk_values[id(c)] = values
            legal_counts[id(c)] = legal_samples
            success_sequences[id(c)] = sequence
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
        rejected = set()
        removed_reasons = []
        for c in tested:
            successes, n = risk_counts[id(c)]
            screen = c.tactics["policy_risk_screen"]
            screen.update(decision="retained", decision_reason=(
                "observed_success" if successes else "no_verified_safer_replacement"
            ))
            fragile_route = bool(flags(c).get("target_cushion_before_pot")
                                 or flags(c).get("cue_cushion_before_first_ball"))
            dominated = None
            if adaptive and fragile_route:
                for ref in reliable_clean:
                    if ref is c or not (
                        (ref.transition.points >= c.transition.points
                         or (ref.shot.target_id, ref.shot.pocket_id)
                         == (c.shot.target_id, c.shot.pocket_id))
                        and getattr(ref, "value", 0) >= getattr(c, "value", 0) - 2.0
                    ):
                        continue
                    paired = list(zip(success_sequences[id(ref)], success_sequences[id(c)]))
                    wins = sum(a and not b for a, b in paired)
                    losses = sum(b and not a for a, b in paired)
                    discordant = wins + losses
                    pvalue = (sum(math.comb(discordant, j) for j in range(wins, discordant + 1))
                              / 2**discordant) if discordant else 1.0
                    if (pvalue <= .05 and wins > losses
                            and legal_counts[id(ref)] >= legal_counts[id(c)]
                            and np.mean(risk_values[id(ref)]) >= np.mean(risk_values[id(c)])):
                        dominated = {"positive_pairs": wins, "negative_pairs": losses,
                                     "paired_sign_pvalue": pvalue,
                                     "reference_target": ref.shot.target_id,
                                     "reference_pocket": ref.shot.pocket_id}
                        break
            if dominated:
                rejected.add(id(c))
                screen.update(decision="rejected", decision_reason="paired_clean_dominance",
                              comparison=dominated)
                removed_reasons.append({"reason": "paired_clean_dominance",
                                        "target_id": c.shot.target_id,
                                        "pocket_id": c.shot.pocket_id,
                                        "successes": successes, "samples": n,
                                        "comparison": dominated})
                continue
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
            elif jaw_pot(c) and n >= 4 and defenses and (not experimental_mode or any(
                    id(d) in risk_counts
                    and legal_counts[id(d)] == risk_counts[id(d)][1]
                    and float(np.mean(risk_values[id(d)])) >= float(np.mean(
                        risk_values[id(c)][:risk_counts[id(d)][1]]
                    ))
                    for d in defenses
            )):
                rejected.add(id(c))
                reason = ("jaw_zero_success_with_verified_defense" if experimental_mode
                          else "jaw_zero_success_with_legal_defense")
            else:
                reason = None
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
            if c.transition.points and id(c) not in risk_counts:
                c.tactics["policy_risk_screen"] = {
                    "screened": False,
                    "successes": None,
                    "samples": 0,
                    "failed_simulations": 0,
                    "reason": "complex_attack_outside_test_budget" if (
                        cushion_pot(c) or flags(c).get("cue_cushion_before_first_ball")
                    ) else "attack_outside_test_budget",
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
        return finish(choices)

    def response_value(self, state, depth):
        if depth <= 0 or state.phase == "finished":
            return leaf_value(state, self.table, self.physics) if state.phase != "finished" else 0.0
        if state.pending_choices:
            decisions = self.candidates(state)
            return (decisions[0].value, decisions[0]) if decisions else (0.0, None)
        try:
            results = self.reply_candidates(state, self.search.response_candidates)
        except (ValueError, SimulationFailure):
            return max(0.0, leaf_value(state, self.table, self.physics)), None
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

    def plan(self, state: State, goal=None, tactic="auto", *, observe_candidates=None):
        state.validate(self.table, self.physics)
        if state.phase == "finished":
            raise ValueError("Frame is finished")
        if goal is not None and not ball_position_allowed(goal, self.table, self.physics.radius):
            raise ValueError("Desired cue destination is outside playable table")
        start, calls_start = time.perf_counter(), self.simulator.calls
        quality_calls_start = self.quality_simulations_total
        failures_start = self.failures
        if self.budget is not None:
            if self.search.physics_call_budget:
                self.budget.max_physics_calls = int(self.search.physics_call_budget)
            if self.search.physics_stage_limits and not self.budget.stage_limits:
                self.budget.stage_limits = {
                    str(k): int(v) for k, v in self.search.physics_stage_limits.items()
                }
        with self._stage("candidate_search"):
            if self.search.escape_risk_screen:
                limit=min(self.search.max_candidates, self.policy.max_candidates) if self.policy else self.search.max_candidates
                candidates = self.policy_candidates(state, limit, goal=goal)
                if observe_candidates:
                    observe_candidates(candidates)
            else:
                candidates = self.candidates(state, goal)
                if observe_candidates:
                    observe_candidates(candidates)
                candidates = screen_candidate_quality(self, state, candidates)
        if any(not c.transition.foul_points for c in candidates):
            from .planning_budget import mark_first_legal
            mark_first_legal("candidate_search")
        root_candidate_diagnostics = dict(self.last_candidate_diagnostics)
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
                "planning_telemetry": self.budget.snapshot() if self.budget is not None else {},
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
        from .safety import DEFENSIVE_STROKES, prefer_no_leak

        candidates = prefer_no_leak(candidates)
        if tactic=='auto' and not (len(candidates)==1 and candidates[0].tactics.get("reviewed_defense")):
            candidates=self.apply_preferences(state,candidates)
            root_candidate_diagnostics=dict(self.last_candidate_diagnostics)
        priority_pool = candidates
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
            if self.search.directed_safety:
                # Add distinct physically verified long/hidden leaves to the
                # final comparison, rather than reserving only one generic safety.
                defenses = [c for c in candidates if not c.transition.points and not c.transition.foul_points]
                for defense in sorted(defenses, key=lambda c: c.value, reverse=True):
                    if any(c is defense for c in shortlist):
                        continue
                    if any(not c.transition.points and np.linalg.norm(c.transition.state.cue.xy-defense.transition.state.cue.xy) < .35 for c in shortlist):
                        continue
                    shortlist.append(defense)
                    if len(shortlist) >= finalist_budget+2:
                        break
        if self.search.simple_attack_priority and tactic == "auto":
            from .attack_priority import reserve_simple_attack

            shortlist = reserve_simple_attack(priority_pool, shortlist, state, self.physics)
        if tactic != "attack":
            shortlist = reserve_breakoff_candidates(candidates, shortlist)
        ranked = []
        for c in shortlist:
            values, landings, pots, fouls, errors = [], [], 0, 0, 0
            next_ease = []
            joint_easy = 0
            opponent_attacks = []
            opponent = None
            response_adjustment = 0.0
            after = c.transition.state
            defense = c.tactics.get("defense", {})
            if (after.player != state.player and defense.get("physical_reply", {}).get("scoring")
                    and not defense.get("opponent_easy_direct_pot")):
                response_adjustment -= 2.0
            if (
                self.search.response_depth
                and after.phase != "finished"
                and not after.referee_required
            ):
                response = self.response_value(after, self.search.response_depth)
                response_val, reply = response if isinstance(response, tuple) else (response, None)
                sign = 1 if after.player == state.player else -1
                response_adjustment += (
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
            corner_screen = c.tactics.get("quality_screen", {})
            sample_budget = max(self.search.robust_samples, corner_screen.get("samples", 0))
            for _ in range(sample_budget):
                if self.budget is not None:
                    self.budget.check()
                try:
                    sampled_table = perturb_table(self.table, self.uncertainty, rng)
                    p = perturb_physics(self.physics, self.uncertainty, rng)
                    s = perturb_state(state, sampled_table, p, self.uncertainty, rng)
                    a, _ = sample_execution_shot(c.shot, s, sampled_table, p, self.uncertainty, rng)
                    simulator = PooltoolSimulator(sampled_table, p)
                    result = simulator.simulate(s, a, execution=True)
                    tr = adjudicate(s, a, result, sampled_table, p)
                    from .tactics import best_attack_prior

                    if tr.points and not tr.foul_points:
                        ease = best_attack_prior(tr.state, sampled_table, p, self.uncertainty)
                        next_ease.append(ease)
                        joint_easy += ease >= 0.55
                    elif tr.state.player != state.player and tr.state.phase != "finished":
                        opponent_attacks.append(
                            best_attack_prior(tr.state, sampled_table, p, self.uncertainty)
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
                        else value_of_transition(s, tr, sampled_table, p, goal,
                                                 directed_safety=self.search.directed_safety or c.shot.intent in DEFENSIVE_STROKES,
                                                 uncertainty=self.uncertainty)
                        + (response_adjustment if applicable_reply else 0.0)
                        + transition_position_bonus(s, tr, sampled_table, p, self.uncertainty)
                        + endpoint_tactics(s, a, tr, result, sampled_table, p)["tactical_bonus"]
                    )
                    pots += bool(tr.points and not tr.foul_points)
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
        # Count all execution trials, including candidates rejected afterwards.
        uncertainty_simulations = sum(row["samples"] for row in ranked)
        from .shot_quality import corner_rejection_reasons, corner_routes

        quality_rejected = []
        verified_rows = []
        for row in ranked:
            tactical = row["tactics"]
            reasons = corner_rejection_reasons(
                corner_routes(tactical.get("nominal_route", {}), tactical.get("potted_routes", {})),
                row["samples"], row["legal_scoring_rate"], row["foul_or_failure_rate"])
            if reasons:
                quality_rejected.append({"shot": asdict(row["candidate"].shot), "reasons": reasons})
            else:
                verified_rows.append(row)
        if not verified_rows:
            raise SimulationFailure("Finalists failed the shared route-quality execution checks")
        ranked = verified_rows
        ranked.sort(key=lambda r: r["robust_score"], reverse=True)
        from .tactics import attack_is_dominated

        simple_rows = []
        if self.search.simple_attack_priority and tactic == "auto":
            from .attack_priority import verified_simple_row

            simple_rows = [r for r in ranked if verified_simple_row(r, state, self.physics)]
        simple_ids = {id(r["candidate"]) for r in simple_rows}
        priority_diagnostic = {
            "enabled": self.search.simple_attack_priority,
            "applied": bool(simple_rows), "verified_options": len(simple_rows),
            "scope": "conservative direct-pot preference under configured simulation noise",
        }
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
                if candidate.transition.points and id(candidate) not in simple_ids and attack_is_dominated(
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
        if simple_rows:
            ranked = simple_rows + [r for r in ranked if id(r["candidate"]) not in simple_ids]
        best = ranked[0]
        c = best["candidate"]
        if self.budget is not None:
            self.budget.check()
        with self._stage("final_confirm"):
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
                "simple_attack_priority": priority_diagnostic,
                "rejected_attacks": rejected,
                "quality_rejected": quality_rejected,
                "per_ball_per_pocket": list(
                    pocket_difficulties(placed, self.table, p, self.uncertainty)
                ),
                "reason": "存在可靠简单进攻，优先进攻并比较下一杆走位"
                if simple_rows else "选择综合进球、下一杆走位和失手风险较优的进攻"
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
                    "proposal_source": r["candidate"].tactics.get("proposal_source"),
                }
                for r in ranked[1:]
            ],
            "budget": {
                "shared_quality": root_candidate_diagnostics,
                "quality_simulations": self.quality_simulations_total-quality_calls_start,
                "tree_search": self.last_tree_diagnostics,
                "nominal_simulations": self.simulator.calls - calls_start,
                "uncertainty_simulations": uncertainty_simulations,
                "nominal_failures": self.failures - failures_start,
                "elapsed_seconds": time.perf_counter() - start,
            },
            "planning_telemetry": self.budget.snapshot() if self.budget is not None else {},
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
