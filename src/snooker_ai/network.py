from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn
from torch.distributions import Categorical

from .features import BALL_DIM, CANDIDATE_DIM, FEATURE_VERSION, GLOBAL_DIM, encode


class CandidateActorCritic(nn.Module):
    algorithm = "ppo"

    def __init__(self, hidden=128, layers=2):
        super().__init__()
        self.architecture = {"hidden": hidden, "layers": layers}
        self.ball_embed = nn.Linear(BALL_DIM, hidden)
        layer = nn.TransformerEncoderLayer(
            hidden, 4, 4 * hidden, dropout=0, batch_first=True, activation="gelu", norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.context = nn.Sequential(nn.Linear(hidden + GLOBAL_DIM, hidden), nn.GELU())
        self.candidate = nn.Sequential(nn.Linear(CANDIDATE_DIM, hidden), nn.GELU())
        self.successor_projection = nn.Linear(hidden, hidden, bias=False)
        nn.init.zeros_(self.successor_projection.weight)
        self.actor = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.critic = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def state_context(self, obs):
        mask = obs["ball_mask"].bool()
        tokens = self.encoder(self.ball_embed(obs["balls"]), src_key_padding_mask=~mask)
        pooled = (tokens * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        context = self.context(torch.cat((pooled, obs["global"]), dim=-1))
        return context

    def value_from_state(self, obs):
        context = self.state_context(obs)
        return self.critic(torch.cat((context, torch.zeros_like(context)), dim=-1)).squeeze(-1)

    def candidate_context(self, obs):
        context = self.state_context(obs)
        candidates = self.candidate(obs["candidates"])
        if "successor_balls" in obs:
            successor = obs["successor_balls"]
            smask = obs["successor_mask"].bool()
            valid = obs["candidate_mask"].bool().reshape(-1)
            flat = successor.reshape(-1, successor.shape[-2], successor.shape[-1])
            flatmask = smask.reshape(-1, smask.shape[-1])
            encoded = torch.zeros(
                (len(flat), context.shape[-1]), device=context.device, dtype=context.dtype
            )
            if valid.any():
                tokens = self.encoder(
                    self.ball_embed(flat[valid]), src_key_padding_mask=~flatmask[valid]
                )
                encoded[valid] = (tokens * flatmask[valid].unsqueeze(-1)).sum(1) / flatmask[
                    valid
                ].sum(1, keepdim=True).clamp_min(1)
            candidates = candidates + self.successor_projection(encoded.reshape(*candidates.shape))
        expanded = context[:, None, :].expand(-1, candidates.shape[1], -1)
        cmask = obs["candidate_mask"].bool()
        if not cmask.any(dim=1).all():
            raise ValueError("Each observation must contain a valid candidate")
        return torch.cat((expanded, candidates), dim=-1), context, cmask

    def forward(self, obs):
        joint, context, cmask = self.candidate_context(obs)
        logits = self.actor(joint).squeeze(-1)
        logits = logits.masked_fill(~cmask, torch.finfo(logits.dtype).min)
        value = self.critic(torch.cat((context, torch.zeros_like(context)), dim=-1)).squeeze(-1)
        return logits, value

    def act(self, obs, deterministic=False):
        logits, value = self(obs)
        distribution = Categorical(logits=logits)
        action = logits.argmax(-1) if deterministic else distribution.sample()
        return action, distribution.log_prob(action), value


class CandidateQNetwork(CandidateActorCritic):
    """Action-conditioned Q values plus a distilled state-only leaf estimate.

    The head scores candidate features, never a fixed action index. Therefore
    candidate permutations and a changing number of legal actions are supported.
    The critic is auxiliary: Double DQN always bootstraps from candidate Q values.
    """

    algorithm = "candidate_double_q"

    def __init__(self, hidden=128, layers=2):
        super().__init__(hidden, layers)
        self.q_head = self.actor
        del self.actor

    def forward(self, obs):
        joint, context, cmask = self.candidate_context(obs)
        q = self.q_head(joint).squeeze(-1)
        q = q.masked_fill(~cmask, torch.finfo(q.dtype).min)
        value = self.critic(torch.cat((context, torch.zeros_like(context)), dim=-1)).squeeze(-1)
        return q, value


def to_torch(obs, device="cpu"):
    return {k: torch.as_tensor(v, device=device) for k, v in obs.items()}


class Policy:
    def __init__(self, checkpoint, device="cpu"):
        self.device = device
        data = torch.load(checkpoint, map_location=device, weights_only=True)
        if data["feature_version"] not in (2, 3, FEATURE_VERSION):
            raise ValueError(
                "Checkpoint feature schema mismatch: supported versions are 2, 3 and 4"
            )
        self.algorithm = data.get("algorithm", "ppo")
        networks = {"ppo": CandidateActorCritic, "candidate_double_q": CandidateQNetwork}
        if self.algorithm not in networks:
            raise ValueError(f"Unsupported checkpoint algorithm: {self.algorithm}")
        self.model = networks[self.algorithm](**data["architecture"]).to(device).eval()
        self.migration = load_compatible_weights(self.model, data)
        self.max_candidates = data["max_candidates"]
        self.value_calibration = None
        if data.get("value_calibration"):
            from .win_probability import ValueCalibration

            self.value_calibration = ValueCalibration(**data["value_calibration"])

    @torch.inference_mode()
    def rank(self, state, candidates, table, physics):
        from .planner import shortlist_candidates

        candidates = shortlist_candidates(candidates, self.max_candidates)
        obs = encode(state, candidates, table, physics, self.max_candidates)
        batch = {k: v[None] for k, v in obs.items()}
        logits, _ = self.model(to_torch(batch, self.device))
        indices = logits[0, : len(candidates)].argsort(descending=True).cpu().tolist()
        return [candidates[i] for i in indices]

    @torch.inference_mode()
    def value(self, state, table, physics):
        obs = encode(state, [], table, physics, 1)
        batch = {k: v[None] for k, v in obs.items()}
        return float(self.model.value_from_state(to_torch(batch, self.device))[0])

    def win_probability(self, state, table, physics, player=None):
        player = state.player if player is None else player
        if state.phase == "finished":
            from .strategy import frame_potential

            return 0.5 * (frame_potential(state, player) + 1)
        if self.value_calibration is None:
            return None
        probability = float(self.value_calibration.probability(self.value(state, table, physics)))
        return probability if player == state.player else 1 - probability

    @torch.inference_mode()
    def act_encoded(self, obs, deterministic=False):
        action, _, _ = self.model.act(
            to_torch({k: v[None] for k, v in obs.items()}, self.device),
            deterministic or self.algorithm == "candidate_double_q",
        )
        return int(action[0])


def load_compatible_weights(model, data):
    if data.get("algorithm", "ppo") != model.algorithm:
        raise ValueError(
            "Checkpoint algorithm mismatch: PPO and candidate Double Q need separate trainers"
        )
    if data.get("feature_version") not in (2, 3, FEATURE_VERSION):
        raise ValueError("Unsupported feature schema; use a version-2, version-3 or version-4 checkpoint")
    target = model.state_dict()
    changed = []
    for key, value in data["model"].items():
        if key not in target:
            raise ValueError(f"Unexpected checkpoint layer: {key}")
        if value.shape == target[key].shape:
            target[key] = value
        elif (
            key in ("context.0.weight", "candidate.0.weight")
            and value.shape[0] == target[key].shape[0]
            and value.shape[1] < target[key].shape[1]
        ):
            target[key].zero_()
            target[key][:, : value.shape[1]] = value
            changed.append(key)
        else:
            raise ValueError(
                f"Architecture mismatch in {key}: {value.shape} != {target[key].shape}"
            )
    model.load_state_dict(target)
    return {
        "source_feature_version": data["feature_version"],
        "target_feature_version": FEATURE_VERSION,
        "expanded_layers": changed,
        "optimizer_reset_required": bool(changed),
    }


def save_checkpoint(path, model, optimizer, update, config, max_candidates, extras=None):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    module = model.module if hasattr(model, "module") else model
    data = {
        "model": module.state_dict(),
        "architecture": module.architecture,
        "algorithm": module.algorithm,
        "optimizer": optimizer.state_dict(),
        "update": update,
        "feature_version": FEATURE_VERSION,
        "max_candidates": max_candidates,
        "config": config if isinstance(config, dict) else asdict(config),
        "torch_rng": torch.get_rng_state(),
    }
    if extras:
        data.update(extras)
    temporary = p.with_suffix(".tmp")
    torch.save(data, temporary)
    temporary.replace(p)


def choose_observations(model, observations, device, deterministic=False):
    from .features import stack_observations

    with torch.inference_mode():
        actions, logp, values = model.act(
            to_torch(stack_observations(observations), device), deterministic
        )
    return actions.cpu().numpy(), logp.cpu().numpy(), values.cpu().numpy()
