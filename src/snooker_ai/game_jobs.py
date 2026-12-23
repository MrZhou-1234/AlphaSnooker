"""Pure background jobs: the desktop never runs physics or training on the UI thread."""

from __future__ import annotations

import hashlib
import os
import signal
from dataclasses import asdict, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from .cueing import assess_cueing
from .model import PhysicsConfig, SearchConfig, Shot, State, TableConfig, UncertaintyConfig
from .physics import PooltoolSimulator, SimulationFailure
from .planner import Planner, perturb_physics, sample_execution_shot
from .rules import adjudicate


def ignore_worker_interrupt():
    """Leave Ctrl+C to the game process that owns the worker and its queues."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def annotation_paths_job(state_data, shot_data, table_data, physics_data):
    """Fill a compact imported stroke's display paths without changing its label."""
    state = State.from_dict(state_data)
    shot = Shot(**shot_data)
    simulator = PooltoolSimulator(TableConfig(**table_data), PhysicsConfig(**physics_data))
    outcome = simulator.simulate(state, shot, trajectories=True, execution=True)
    return {"trajectories": outcome.trajectories, "trajectories_3d": outcome.trajectories_3d}


@lru_cache(maxsize=4)
def _policy_cached(path, modified_ns, sha256, device):
    from .network import Policy

    return Policy(path, device)


def _loaded_policy(checkpoint, device="cpu", expected_sha256=None):
    path = Path(checkpoint).resolve()
    before = path.stat()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if expected_sha256 and digest != expected_sha256:
        raise ValueError("模型文件已变化，请在对局设置中重新应用模型")
    policy = _policy_cached(str(path), before.st_mtime_ns, digest, device)
    import torch

    data = torch.load(path, map_location="cpu", weights_only=True)
    after = path.stat()
    if (before.st_mtime_ns, before.st_size) != (after.st_mtime_ns, after.st_size):
        raise ValueError("模型文件正在更新，请等待保存完成后重新应用")
    # The digest is part of the cache key: replacing a checkpoint while preserving
    # its timestamp cannot silently reuse weights from a different file.
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("模型文件在载入期间变化，请重新应用")
    return policy, {
        "path": str(path),
        "sha256": digest,
        "update": int(data.get("update", 0)),
        "feature_version": data["feature_version"],
        "device": str(next(policy.model.parameters()).device),
        "parameters": sum(p.numel() for p in policy.model.parameters()),
        "worker_pid": os.getpid(),
        "loaded": True,
        "algorithm": policy.algorithm,
        "selection_mode": (
            "Double Q 候选长期价值排序 + 物理与风险复核"
            if policy.algorithm == "candidate_double_q"
            else "PPO 候选排序 + 物理与风险复核"
        ),
    }


def load_model_job(checkpoint, device="cpu"):
    """Warm the actual inference worker before reporting successful application."""
    try:
        _, identity = _loaded_policy(checkpoint, device)
        return identity
    except ImportError as error:
        raise ValueError("游戏推理环境缺少 PyTorch，请安装训练依赖 .[train]") from error
    except Exception as error:
        raise ValueError(f"模型无法加载，请选择兼容的 Snooker AI 检查点：{error}") from error


class _PolicyUsage:
    def __init__(self, policy):
        self.policy = policy
        self.actor_calls = self.critic_calls = 0
        self.first_shot = None

    def __getattr__(self, name):
        return getattr(self.policy, name)

    def rank(self, state, candidates, table, physics):
        ranked = self.policy.rank(state, candidates, table, physics)
        self.actor_calls += 1
        if ranked:
            self.first_shot = asdict(ranked[0].shot)
        return ranked

    def value(self, *args, **kwargs):
        self.critic_calls += 1
        return self.policy.value(*args, **kwargs)

    def attach(self, result, identity):
        result["policy_identity"] = identity
        result["model_usage"] = {
            "actor_rank_calls": self.actor_calls,
            "critic_calls": self.critic_calls,
            "actor_first_shot": self.first_shot,
            "selected_is_actor_first": result["shot"] == self.first_shot
            if self.first_shot
            else None,
            "selection_mode": identity["selection_mode"],
        }
        return result


def preview_job(
    state_data,
    table_data,
    physics_data,
    uncertainty_data,
    seed,
    manual_shot=None,
    checkpoint=None,
    device="cpu",
    search_data=None,
    auto_adjust=False,
    checkpoint_sha256=None,
):
    state, table, physics = (
        State.from_dict(state_data),
        TableConfig(**table_data),
        PhysicsConfig(**physics_data),
    )
    uncertainty = UncertaintyConfig(**uncertainty_data)
    if manual_shot is None:
        policy, identity = (
            _loaded_policy(checkpoint, device, checkpoint_sha256) if checkpoint else (None, None)
        )
        policy = _PolicyUsage(policy) if policy else None
        planner = Planner(
            table,
            physics,
            uncertainty,
            replace(
                SearchConfig(**search_data)
                if search_data
                else replace(SearchConfig.quick(), simple_attack_priority=True),
                seed=seed,
            ),
            policy,
        )
        if state.pending_choices:
            result = planner.plan(state)
            return policy.attach(result, identity) if policy else result
        result = planner.plan(state)
        if not result["executable_recommendation"]:
            result = Planner(
                table,
                physics,
                uncertainty,
                replace(
                    SearchConfig(),
                    seed=seed,
                    directed_safety=planner.search.directed_safety,
                    simple_attack_priority=planner.search.simple_attack_priority,
                ),
                policy,
            ).plan(state)
        return policy.attach(result, identity) if policy else result
    shot = Shot(**manual_shot)
    original = shot
    if auto_adjust:
        from .game_controls import constrain_manual

        shot = constrain_manual(state, shot, table, physics)
    result = PooltoolSimulator(table, physics).simulate(state, shot, trajectories=True)
    tr = adjudicate(state, shot, result, table, physics)
    return {
        "shot": asdict(shot),
        "input_state": state.to_dict(),
        "nominal": {
            "trajectories": result.trajectories,
            "trajectories_3d": result.trajectories_3d,
            "events": result.events,
            "cue_destination_m": result.final_positions.get("cue"),
            "potted": result.potted,
            "points": tr.points,
            "foul_points": tr.foul_points,
            "foul_reasons": tr.reasons,
            "duration_seconds": result.duration,
        },
        "source": "manual_stroke_nominal_physics_preview",
        "execution": {
            "cueing": assess_cueing(state, shot, table, physics).to_dict(),
            "cue_elevation_deg": shot.elevation_deg,
            "manual_adjustment": asdict(original) != asdict(shot),
            "requested_shot": asdict(original),
        },
    }


def recommendation_job(*args):
    """Render a small, diverse shortlist without changing the training planner."""
    plan = preview_job(*args)
    if plan["shot"].get("decision"):
        return plan
    options = [plan]
    best_value = plan.get("robustness", {}).get("robust_score", 0)
    for alternative in plan.get("alternatives", []):
        shot = alternative["shot"]
        if alternative.get("foul_or_failure_rate", 1) > 0.65:
            continue
        if alternative["robust_score"] < best_value - max(6, abs(best_value) * 0.4):
            continue
        if any(
            shot["target_id"] == p["shot"]["target_id"]
            and shot.get("pocket_id") == p["shot"].get("pocket_id")
            and shot["intent"] == p["shot"]["intent"]
            and abs((shot["phi_deg"] - p["shot"]["phi_deg"] + 180) % 360 - 180) < 3
            and abs(shot["top"] - p["shot"]["top"]) < 0.25
            and abs(shot["side"] - p["shot"]["side"]) < 0.25
            and abs(shot["cue_speed_mps"] - p["shot"]["cue_speed_mps"]) < 0.25
            and shot.get("cue_position") == p["shot"].get("cue_position")
            for p in options
        ):
            continue
        try:
            option = preview_job(*args[:5], manual_shot=shot)
        except (ValueError, RuntimeError):
            continue
        if option["nominal"]["foul_points"]:
            continue
        option["robustness"] = alternative
        option["policy_identity"] = plan.get("policy_identity")
        option["model_usage"] = {
            **plan.get("model_usage", {}),
            "selected_is_actor_first": False,
            "selection_mode": "玩家选择物理复核后的备选路线",
        }
        options.append(option)
        if len(options) == 4:
            break
    output = dict(plan)
    output["recommendations"] = options
    return output


def execute_job(
    state_data,
    shot_data,
    table_data,
    physics_data,
    uncertainty_data,
    seed,
    noise=True,
    actual_config=None,
    *,
    classify_stroke=True,
):
    state, table, physics = (
        State.from_dict(state_data),
        TableConfig(**table_data),
        PhysicsConfig(**physics_data),
    )
    uncertainty = UncertaintyConfig(**uncertainty_data)
    shot = Shot(**shot_data)
    rng = np.random.default_rng(seed)
    executed, execution_constraints = sample_execution_shot(
        shot, state, table, physics, uncertainty, rng, noise
    )
    if noise and actual_config is not None:
        actual_physics = PhysicsConfig(**actual_config["physics"])
        actual_table = TableConfig(**actual_config["table"])
    else:
        actual_physics = perturb_physics(physics, uncertainty, rng) if noise else physics
        actual_table = table  # Scene geometry is observable and stays fixed across strokes.
    simulator = PooltoolSimulator(actual_table, actual_physics)
    outcome = simulator.simulate(
        state, executed, trajectories=True, execution=True
    )
    if shot.intent in ('escape','multi_escape') and (
            not outcome.first_contacts or shot.target_id not in outcome.first_contacts):
        try:
            nominal=PooltoolSimulator(table,physics).simulate(state,shot)
            nominal_result=adjudicate(state,shot,nominal,table,physics)
            if not nominal_result.foul_points:outcome.referee_facts.setdefault('legal_attempt_exists',True)
        except (ValueError,SimulationFailure):
            pass  # Search/simulation failure never proves that no legal route exists.
    transition = adjudicate(state, executed, outcome, table, physics,intended_shot=shot)
    after = transition.state
    draw = None
    if after.referee_required == "respotted_black_player_selection":
        draw = int(np.random.default_rng(seed + 1).integers(2))
        after = replace(after, player=draw, referee_required=None)
    result = {
        "outcome": asdict(outcome),
        "next_state": after.to_dict(),
        "points": transition.points,
        "foul_points": transition.foul_points,
        "foul_reasons": transition.reasons,
        "executed_shot": asdict(executed),
        "execution_constraints": execution_constraints,
        "noise_enabled": noise,
        "seed": seed,
        "respotted_black_draw_player": draw,
        "physics": asdict(actual_physics),
        "table": asdict(actual_table),
        "uncertainty": asdict(uncertainty),
    }
    if classify_stroke:
        from .match_metrics import stroke_metrics

        result["shot_metrics"] = stroke_metrics(
            state, shot, executed, outcome,
            replace(transition, state=after, kept_turn=after.player == state.player),
            actual_table, actual_physics, uncertainty, reply_simulator=simulator,
        )
    return result
