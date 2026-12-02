from __future__ import annotations

import os
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from .breakoff import breakoff_result
from .features import encode
from .model import PhysicsConfig, SearchConfig, TableConfig, UncertaintyConfig, write_json
from .physics import PooltoolSimulator, SimulationFailure
from .cueing import CueingError, ExecutionBlocked
from .planner import (
    Planner,
    perturb_physics,
    perturb_state,
    sample_execution_shot,
)
from .pockets import perturb_table
from .match_metrics import stroke_metrics
from .recording import ShotRecorder, compact_paths
from .rules import adjudicate, foul_category
from .scenarios import curriculum_state


class PhysicsWorkerError(RuntimeError):
    """An actor failed before the next PPO optimisation batch was available."""


class SelfPlayEnv:
    """One decision per stroke, with rewards from the acting player's perspective.

    Both seats share the current policy. PPO uses a sign change when the turn
    changes; ordinary single-agent GAE would teach cooperative play here.
    """

    def __init__(
        self,
        seed=0,
        stage="three_red",
        max_candidates=32,
        max_strokes=300,
        table=TableConfig(),
        physics=PhysicsConfig(),
        uncertainty=UncertaintyConfig(),
        domain_randomization=True,
        search_iterations=1,
        diagnostics_dir=None,
        record_dir=None,
        record_shots=False,
        trajectory_dt=0.05,
        rank=0,
        actor_id=0,
        gamma=0.995,
        score_scenarios=0.4,
        ruleset="standard",
        league_dir=None,
        opponent_fraction=0.5,
        policy_risk_top_k=4,
        policy_risk_samples=3,
        directed_safety=True,
        simple_attack_priority=True,
        tactical_search=None,
        reward_config=None,
        fixed_start_layout=False,
    ):
        from .tactical_reward import RewardConfig
        self.reward_config = RewardConfig(**(reward_config or {}))
        self.opponent_sha256 = None
        self.fixed_start_layout = fixed_start_layout
        self.rng = np.random.default_rng(seed)
        self.seed, self.stage, self.max_strokes = seed, stage, max_strokes
        self.table, self.physics, self.uncertainty = table, physics, uncertainty
        self.domain_randomization = domain_randomization
        self.policy_risk_top_k = policy_risk_top_k
        self.policy_risk_samples = policy_risk_samples
        self.gamma, self.score_scenarios, self.ruleset = gamma, score_scenarios, ruleset
        from .opponents import HistoricalOpponents, OpponentModel

        self.league = HistoricalOpponents(league_dir, opponent_fraction)
        self.opponent_model = OpponentModel()
        self.opponent, self.opponent_path = None, None
        self.diagnostics_dir = diagnostics_dir
        self.recorder = (
            ShotRecorder(record_dir, rank, actor_id, record_shots) if record_dir else None
        )
        self.record_shots, self.trajectory_dt = record_shots, trajectory_dt
        self.episode = 0
        self.last_before = self.last_nominal_shot = self.last_executed_shot = None
        self.planning_observation = self.planning_rng_state = None
        self.pending_safety_reply = None
        self.max_candidates = max_candidates
        search = SearchConfig(
            seed=seed,
            max_candidates=max_candidates,
            cem_iterations=search_iterations,
            population=max_candidates,
            elites=min(8, max_candidates),
            robust_top_k=1,
            robust_samples=1,
            response_candidates=4,
            response_depth=0,
            directed_safety=directed_safety,
            simple_attack_priority=simple_attack_priority,
            **(tactical_search or {}),
        )
        self.planner = Planner(table, physics, uncertainty, search)
        self.state = None
        self.observed_table = table

    def _clamp_cue_from_cushion(self):
        """Legacy compatibility hook: legal frozen balls must never be moved.

        Rail support is solved by the cueing/search code. Perception noise may
        perturb an observation, but cannot silently rewrite the true table.
        """
        return False

    def prepare(self):
        self.planning_observation = self.planning_rng_state = None
        self.state.validate(self.observed_table, self.physics)
        observed = self.state
        if self.domain_randomization:
            observed = perturb_state(
                self.state, self.observed_table, self.physics, self.uncertainty, self.rng
            )
        # Preserve the exact failed perception/search input, rather than only
        # the unperturbed table after the preceding stroke.
        self.planning_observation = observed
        self.planning_rng_state = self.planner.rng.bit_generator.state
        candidates = self.planner.policy_candidates(
            observed, self.max_candidates,
            risk_top_k=self.policy_risk_top_k,
            risk_samples=self.policy_risk_samples,
            noise=self.domain_randomization,
        )
        # Shuffling prevents a network from exploiting an accidental index prior.
        self.rng.shuffle(candidates)
        self.candidates = candidates
        self.observation = encode(
            observed, candidates, self.observed_table, self.physics, self.max_candidates
        )
        self.observed_state = observed
        self.candidate_diagnostics = dict(self.planner.last_candidate_diagnostics)
        return self.observation

    def reset(self):
        self.episode += 1
        self.pending_safety_reply = None
        if self.fixed_start_layout:
            from .scenarios import fixed_curriculum_start
            self.state = fixed_curriculum_start(self.stage,self.table,self.physics)
        else:
            self.state = curriculum_state(self.rng, self.stage, self.table, self.physics)
        self.state = replace(self.state, player=int(self.rng.integers(2)))
        self.state = replace(
            self.state, ruleset=self.ruleset if self.stage != "six_red_match" else "six_red"
        )
        self.opponent, self.opponent_path = self.league.choose(self.rng)
        import hashlib
        self.opponent_sha256 = (hashlib.sha256(Path(self.opponent_path).read_bytes()).hexdigest()
                               if self.opponent_path else None)
        from .opponents import OpponentModel

        self.opponent_model = OpponentModel()
        self.state = replace(
            self.state, learner_seat=int(self.rng.integers(2)) if self.opponent else None
        )
        if self.stage != "full" and self.rng.random() < self.score_scenarios:
            from .scenarios import randomize_score

            self.state = randomize_score(self.state, self.rng)
        p = (
            perturb_physics(self.physics, self.uncertainty, self.rng)
            if self.domain_randomization
            else self.physics
        )
        actual_table = (
            perturb_table(self.table, self.uncertainty, self.rng)
            if self.domain_randomization
            else self.table
        )
        self.actual_simulator = PooltoolSimulator(actual_table, p)
        # Table dimensions/jaws are observable scene geometry. Use the same
        # geometry for perception and simulation; friction remains uncertain.
        self.observed_table = actual_table
        previous_rng = self.planner.rng
        self.planner = Planner(actual_table, self.physics, self.uncertainty, self.planner.search)
        self.planner.rng = previous_rng
        self.last_before = self.last_nominal_shot = self.last_executed_shot = None
        return self.prepare()

    def step(self, action):
        learning = self.opponent is None or self.state.player == self.state.learner_seat
        if not learning:
            action = self.opponent.act_encoded(self.observation)
        if not 0 <= action < len(self.candidates):
            raise ValueError("Masked or out-of-range action")
        before = self.state
        selected = self.candidates[action]
        shot = selected.shot
        nominal_foul = bool(selected.transition.foul_points)
        candidate_diagnostics = self.candidate_diagnostics
        self.last_before, self.last_nominal_shot = before, shot
        record = None
        if self.recorder:
            from .table_geometry import render_geometry

            nominal = selected.outcome
            if self.record_shots:
                nominal = self.planner.simulator.simulate(
                    self.observed_state, shot, trajectories=True, trajectory_dt=self.trajectory_dt
                )
            record = self.recorder.begin(
                {
                    "stage": self.stage,
                    "episode": self.episode,
                    "player": before.player,
                    "stroke": before.stroke + 1,
                    "state_before": before.to_dict(),
                    "observed_state": self.observed_state.to_dict(),
                    "table": asdict(self.observed_table),
                    "geometry": render_geometry(self.observed_table),
                    "physics": asdict(self.physics),
                    "nominal": {
                        "shot": asdict(shot),
                        "points": selected.transition.points,
                        "foul_points": selected.transition.foul_points,
                        "foul_reasons": selected.transition.reasons,
                        "paths": compact_paths(nominal.trajectories) if self.record_shots else {},
                        "potted": nominal.potted,
                        "duration": nominal.duration,
                    },
                    "candidate_diagnostics": candidate_diagnostics,
                    "selected_nominal_route": selected.tactics.get("nominal_route", {}),
                    "selected_policy_risk_screen": selected.tactics.get("policy_risk_screen"),
                    "selected_quality_screen": selected.tactics.get("quality_screen"),
                    "selected_next_position": selected.tactics.get("position"),
                    "selected_defense": selected.tactics.get("defense"),
                }
            )
        intended_shot=shot
        shot, execution_constraints = sample_execution_shot(
            shot,
            before,
            self.observed_table,
            self.physics,
            self.uncertainty,
            self.rng,
            self.domain_randomization,
        )
        self.last_executed_shot = shot
        outcome = self.actual_simulator.simulate(
            before,
            shot,
            execution=True,
            trajectories=self.record_shots,
            trajectory_dt=self.trajectory_dt,
        )
        if not nominal_foul or candidate_diagnostics.get("quality_nominal_legal_candidates", 0):
            outcome.referee_facts.setdefault("legal_attempt_exists", True)
        # Failure to discover a legal action in a finite search is not proof
        # of impossibility. Otherwise let the ordinary referee geometry decide.
        tr = adjudicate(before, shot, outcome, self.observed_table, self.physics,intended_shot=intended_shot)
        self.state = tr.state
        self.opponent_model.observe(before.player, shot, tr)
        self.state = replace(
            self.state, opponent_profile=self.opponent_model.profile(1 - self.state.player)
        )
        if self.state.referee_required == "respotted_black_player_selection":
            # A fair draw resolves the official choice of next player in simulation.
            self.state = replace(
                self.state, player=int(self.rng.integers(2)), referee_required=None
            )
        terminated = self.state.phase == "finished"
        truncated = self.state.stroke >= self.max_strokes and not terminated
        from .tactical_reward import compute_reward
        from .tactical_acceptance import actual_route, stratum_context
        measured = stroke_metrics(before, intended_shot, shot, outcome,
            replace(tr, state=self.state), self.observed_table, self.actual_simulator.physics,
            self.uncertainty, reply_simulator=self.actual_simulator)
        previous = self.pending_safety_reply
        realized = ({"defender_learning": previous[1], "scored": bool(tr.points and not tr.foul_points)}
                    if previous is not None and previous[0] == before.player and not shot.decision
                    else None)
        self.pending_safety_reply = ((self.state.player, learning)
                                     if measured.get("reply_assessment") == "actual_final_positions"
                                     else None)
        reward, reward_detail = compute_reward(
            before, replace(tr, state=self.state), intended_shot, self.observed_table,
            self.physics, self.uncertainty, self.gamma, self.reward_config,
            nominal_outcome=selected.outcome, branches=selected.tactics.get("branches"),
            safety_detail=measured, reply_to_defense=realized is not None)
        opening_reward = reward_detail["components"]["opening"]
        stratum = (stratum_context(before, intended_shot, selected.outcome, self.observed_table,
                                  self.physics) if not shot.decision else None)
        sign = 1.0 if self.state.player == before.player else -1.0
        info = {
            "shot_metrics": measured,
            "realized_safety_reply": realized,
            "is_stroke": not bool(shot.decision),
            "learning_action": learning,
            "actual_action": int(action),
            "opponent_checkpoint": self.opponent_path,
            "opponent_sha256": self.opponent_sha256,
            "reward_detail": reward_detail,
            "stratum": stratum,
            "actual_route": actual_route(outcome, intended_shot.target_id),
            "turn_sign": sign,
            "points": tr.points,
            "foul_points": tr.foul_points,
            "scores": self.state.scores,
            "stroke": self.state.stroke,
            "break_points": self.state.break_points,
            "visit_ended": not bool(shot.decision) and (
                not tr.kept_turn or self.state.referee_required == "respotted_black_player_selection"
            ),
            "player_before": before.player,
            "player_after": self.state.player,
            "episode": self.episode,
            "foul_reasons": tr.reasons,
            "foul_category": foul_category(tr.reasons),
            "nominal_foul": nominal_foul,
            "foul_fallback": candidate_diagnostics.get("foul_fallback", False),
            "execution_constraints": execution_constraints,
            "nominal_route": selected.tactics.get("nominal_route", {}),
            "policy_risk_screen": selected.tactics.get("policy_risk_screen"),
            "breakoff": breakoff_result(before, tr, self.observed_table,
                                         self.physics, self.uncertainty),
            "opening_shaping_reward": opening_reward,
        }
        if record is not None:
            self.recorder.finish(
                record,
                {
                    "shot": asdict(shot),
                    "points": tr.points,
                    "foul_points": tr.foul_points,
                    "foul_reasons": tr.reasons,
                    "foul_category": foul_category(tr.reasons),
                    "paths": compact_paths(outcome.trajectories) if self.record_shots else {},
                    "potted": outcome.potted,
                    "first_contacts": outcome.first_contacts,
                    "duration": outcome.duration,
                    "events": outcome.events,
                    "execution_constraints": execution_constraints,
                    "physics": asdict(self.actual_simulator.physics),
                    "breakoff": info["breakoff"],
                    "opening_shaping_reward": opening_reward,
                    "shot_metrics": info["shot_metrics"],
                    "reward_detail": reward_detail,
                    "stratum": stratum,
                    "actual_route": info["actual_route"],
                },
                self.state.to_dict(),
            )
        # A true frame terminal has no valid next actions; a time limit retains a
        # final observation for value bootstrapping, before the worker auto-resets.
        obs = None if terminated else self.prepare()
        return obs, float(reward), terminated, truncated, info

    def save_failure(self, traceback_text):
        if not self.diagnostics_dir:
            return None
        path = (
            Path(self.diagnostics_dir) / f"worker_{self.seed}_{os.getpid()}_{time.time_ns()}.json"
        )
        write_json(
            path,
            {
                "schema_version": 1,
                "worker_seed": self.seed,
                "stage": self.stage,
                "state": self.state.to_dict() if self.state is not None else None,
                "before": self.last_before.to_dict() if self.last_before is not None else None,
                "nominal_shot": asdict(self.last_nominal_shot) if self.last_nominal_shot else None,
                "executed_shot": asdict(self.last_executed_shot)
                if self.last_executed_shot
                else None,
                "table": asdict(self.observed_table),
                "nominal_physics": asdict(self.physics),
                "actual_physics": asdict(self.actual_simulator.physics)
                if hasattr(self, "actual_simulator")
                else None,
                "rng_state": self.rng.bit_generator.state,
                "planning_observation": self.planning_observation.to_dict()
                if self.planning_observation is not None else None,
                "planner_rng_state_before_search": self.planning_rng_state,
                "uncertainty": asdict(self.uncertainty),
                "domain_randomization": self.domain_randomization,
                "search": asdict(self.planner.search),
                "candidate_diagnostics": dict(self.planner.last_candidate_diagnostics),
                "traceback": traceback_text,
            },
        )
        return str(path.resolve())


def _worker(connection, kwargs):
    env = None
    recoveries_since_success = 0
    try:
        env = SelfPlayEnv(**kwargs)
        while True:
            command, payload = connection.recv()
            if command == "reset":
                connection.send((True, env.reset()))
            elif command == "step":
                try:
                    final_obs, reward, terminated, truncated, info = env.step(payload)
                    recoveries_since_success = 0
                    next_obs = env.reset() if terminated or truncated else final_obs
                    connection.send((True, (next_obs, final_obs, reward, terminated, truncated, info)))
                except (SimulationFailure, ExecutionBlocked, CueingError) as error:
                    import traceback
                    recoveries_since_success += 1
                    message = traceback.format_exc()
                    try:
                        diagnostic = env.save_failure(message) if env is not None else None
                        if diagnostic:
                            message += f"\nActor diagnostic saved: {diagnostic}\n"
                    except Exception as diagnostic_error:
                        message += f"\nCould not write actor diagnostic: {diagnostic_error}\n"
                    if recoveries_since_success >= 3:
                        connection.send((False, message + "\nThree consecutive physical recoveries; inspect diagnostics."))
                        break
                    # This is a discontinuity, never a win/loss or replay sample.
                    # Learners discard pending experience and record the recovery.
                    try:
                        fresh = env.reset()
                    except BaseException:
                        connection.send((False, message))
                        break
                    info = {
                        "points": 0.0,
                        "foul_points": 0,
                        "is_stroke": False,
                        "turn_sign": 1,
                        "actual_action": int(payload),
                        "learning_action": False,
                        "worker_recovered": True,
                        "worker_error": f"{type(error).__name__}: {error}"[:300],
                        "breakoff": None,
                        "break_points": None,
                        "visit_ended": False,
                    }
                    connection.send((True, (fresh, None, 0.0, False, True, info)))
            elif command == "close":
                break
            else:
                raise ValueError(command)
    except BaseException:
        import traceback
        message = traceback.format_exc()
        try:
            diagnostic = env.save_failure(message) if env is not None else None
            if diagnostic:
                message += f"\nActor diagnostic saved: {diagnostic}\n"
        except Exception as diagnostic_error:
            message += f"\nCould not write actor diagnostic: {diagnostic_error}\n"
        connection.send((False, message))
    finally:
        connection.close()


class ActorPool:
    """Spawned CPU physics processes, usable on Windows and on remote Linux."""

    def __init__(self, count, **kwargs):
        import multiprocessing as mp

        self.connections, self.processes = [], []
        context = mp.get_context("spawn")
        for i in range(count):
            parent, child = context.Pipe()
            options = dict(kwargs, seed=kwargs.get("seed", 0) + i * 997, actor_id=i)
            process = context.Process(target=_worker, args=(child, options), daemon=True)
            process.start()
            child.close()
            self.connections.append(parent)
            self.processes.append(process)

    def receive(self, connection):
        if not connection.poll(1800):
            raise PhysicsWorkerError("Physics worker timed out after 30 minutes")
        try:
            ok, result = connection.recv()
        except (EOFError, OSError) as error:
            raise PhysicsWorkerError(
                "Physics worker exited without a response; inspect Slurm stderr and memory status"
            ) from error
        if not ok:
            raise PhysicsWorkerError(f"Physics worker failed:\n{result}")
        return result

    def reset(self):
        for c in self.connections:
            c.send(("reset", None))
        return [self.receive(c) for c in self.connections]

    def step(self, actions):
        for c, a in zip(self.connections, actions):
            c.send(("step", int(a)))
        return [self.receive(c) for c in self.connections]

    def close(self):
        for c in self.connections:
            try:
                c.send(("close", None))
            except (BrokenPipeError, EOFError, OSError):
                pass
        for p in self.processes:
            p.join(timeout=2)
            if p.is_alive():
                p.terminate()
                p.join(timeout=2)
        for c in self.connections:
            c.close()
