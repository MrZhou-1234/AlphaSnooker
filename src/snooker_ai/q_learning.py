"""Candidate Double DQN: signed targets and lossless, resumable experience replay."""

from __future__ import annotations

import io
from collections import deque
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch.nn import functional as F

from .features import stack_observations
from .network import to_torch


def pack_observation(observation):
    """Compress float32 features without rounding ball positions to float16."""
    stream = io.BytesIO()
    np.savez_compressed(stream, **observation)
    return stream.getvalue()


def unpack_observation(payload):
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


@dataclass
class Experience:
    observation: bytes
    action: int
    reward: float
    next_observation: bytes | None
    discount: float
    terminated: bool = False
    truncated: bool = False
    horizon: int = 1


class NStepAccumulator:
    """Accumulate returns in the FIRST acting player's coordinate system.

    Each step's sign changes the coordinates of every subsequent reward and
    bootstrap. A time limit flushes the queue but retains its final observation.
    """

    def __init__(self, n_step=1, gamma=0.995):
        if n_step < 1 or not 0 < gamma <= 1:
            raise ValueError("Invalid n-step or discount")
        self.n_step, self.gamma = n_step, gamma
        self.pending = deque()

    def push(self, observation, action, reward, next_observation, terminated, truncated, sign):
        if sign not in (-1, 1) or not np.isfinite(reward):
            raise ValueError("Expected a finite reward and a turn sign of +1 or -1")
        if not terminated and next_observation is None:
            raise ValueError("A nonterminal transition needs its PRE-RESET next observation")
        self.pending.append(
            (
                observation,
                int(action),
                float(reward),
                next_observation,
                bool(terminated),
                bool(truncated),
                float(sign),
            )
        )
        if terminated or truncated:
            return self.flush()
        if len(self.pending) >= self.n_step:
            result = self._experience()
            self.pending.popleft()
            return [result]
        return []

    def _experience(self):
        reward, discount = 0.0, 1.0
        first = self.pending[0]
        for horizon, step in enumerate(self.pending, 1):
            reward += discount * step[2]
            discount *= self.gamma * step[6] if not step[4] else 0.0
            if step[4] or step[5] or horizon >= self.n_step:
                break
        return Experience(first[0], first[1], reward, step[3], discount, step[4], step[5], horizon)

    def flush(self):
        result = []
        while self.pending:
            result.append(self._experience())
            self.pending.popleft()
        return result

    def discard(self):
        """Drop incomplete returns across an unobserved simulator failure."""
        self.pending.clear()


class ReplayBuffer:
    def __init__(self, capacity=10000, alpha=0.6):
        if capacity < 1:
            raise ValueError("Replay capacity must be positive")
        if not 0 <= alpha <= 1:
            raise ValueError("PER alpha must be in [0,1]")
        self.capacity, self.position, self.items = capacity, 0, []
        self.alpha = float(alpha)
        self.priorities = np.zeros(capacity, dtype=np.float64)
        self.max_priority = 1.0

    def __len__(self):
        return len(self.items)

    def add(self, experience):
        obs = unpack_observation(experience.observation)
        mask = obs["candidate_mask"]
        if not 0 <= experience.action < len(mask) or not mask[experience.action]:
            raise ValueError("Replay action must be valid in its STORED candidate set")
        if not np.isfinite(experience.reward) or not np.isfinite(experience.discount):
            raise ValueError("Non-finite replay target")
        if experience.terminated and experience.discount != 0:
            raise ValueError("True terminals must not bootstrap")
        if experience.discount != 0 and experience.next_observation is None:
            raise ValueError("Missing bootstrap observation")
        index = len(self.items) if len(self.items) < self.capacity else self.position
        if len(self.items) < self.capacity:
            self.items.append(experience)
        else:
            self.items[index] = experience
        self.priorities[index] = self.max_priority
        self.position = (self.position + 1) % self.capacity

    def sample(self, count, rng, device="cpu", beta=0.4):
        if not 0 < count <= len(self):
            raise ValueError("Not enough replay experiences")
        if not np.isfinite(beta) or not 0 <= beta <= 1:
            raise ValueError("PER beta must be in [0,1]")
        count_items = len(self.items)
        priorities = np.maximum(self.priorities[:count_items], 0.0)
        probabilities = priorities ** self.alpha
        total = float(probabilities.sum())
        if not np.isfinite(total) or total <= 0:
            probabilities = np.full(count_items, 1.0 / count_items, dtype=np.float64)
        else:
            probabilities = probabilities / total
        # PER importance weights refer to independent draws with replacement.
        indices = rng.choice(count_items, count, replace=self.alpha > 0, p=probabilities)
        items = [self.items[int(i)] for i in indices]
        observations = [unpack_observation(item.observation) for item in items]
        following = [
            unpack_observation(item.next_observation) if item.next_observation is not None else obs
            for item, obs in zip(items, observations)
        ]
        weights = (count_items * probabilities[indices]) ** (-float(beta))
        weights = weights / max(float(weights.max()), 1e-12)
        return {
            "observations": to_torch(stack_observations(observations), device),
            "next_observations": to_torch(stack_observations(following), device),
            "actions": torch.tensor([item.action for item in items], device=device),
            "rewards": torch.tensor([item.reward for item in items], device=device),
            "discounts": torch.tensor([item.discount for item in items], device=device),
            "weights": torch.tensor(weights, dtype=torch.float32, device=device),
            "indices": [int(i) for i in indices],
        }

    def update_priorities(self, indices, errors):
        values = np.abs(np.asarray(errors, dtype=np.float64)) + 1e-6
        for index, value in zip(indices, values):
            if not 0 <= index < len(self.items):
                continue
            if not np.isfinite(value):
                raise ValueError("Replay priorities must be finite")
            priority = float(value)
            self.priorities[index] = priority
            self.max_priority = max(self.max_priority, priority)

    def state_dict(self):
        # Only standard containers, numbers and bytes: compatible with weights_only=True.
        return {
            "schema_version": 2,
            "priority_encoding": "raw_td_error",
            "capacity": self.capacity,
            "position": self.position,
            "items": [asdict(item) for item in self.items],
            "priorities": self.priorities[: len(self.items)].tolist(),
            "alpha": self.alpha,
        }

    def load_state_dict(self, data):
        if data.get("schema_version") not in (1, 2) or data["capacity"] != self.capacity:
            raise ValueError("Replay schema/capacity changed; use --reset-replay explicitly")
        if len(data["items"]) > self.capacity or not 0 <= data["position"] < self.capacity:
            raise ValueError("Corrupt replay ring")
        items = [Experience(**item) for item in data["items"]]
        if len(items) < self.capacity and data["position"] != len(items):
            raise ValueError("Corrupt replay position")
        self.items, self.position = items, data["position"]
        priorities = data.get("priorities")
        if priorities is None:
            self.priorities = np.ones(self.capacity, dtype=np.float64)
        else:
            if len(priorities) != len(items):
                raise ValueError("Corrupt replay priorities")
            self.priorities = np.zeros(self.capacity, dtype=np.float64)
            self.priorities[: len(items)] = np.asarray(priorities, dtype=np.float64)
            if not np.all(np.isfinite(self.priorities)) or np.any(self.priorities < 0):
                raise ValueError("Corrupt replay priorities")
            # The early EPIC schema stored error**alpha, then applied alpha
            # again when sampling. Convert its representation once on load.
            if data.get("schema_version") == 1:
                old_alpha = float(data.get("alpha", 0.0))
                if old_alpha > 0:
                    self.priorities[:len(items)] **= 1.0 / old_alpha
            if not np.all(np.isfinite(self.priorities)):
                raise ValueError("Overflow converting legacy replay priorities")
        self.max_priority = max(
            1.0, float(np.max(self.priorities[: len(items)])) if items else 1.0
        )


def double_q_targets(rewards, discounts, online_next, target_next, mask):
    """Online chooses; lagged target evaluates; discount already includes turn signs.

    Argmax is always from the next ACTING player's perspective. A negative
    discount negates their value; it must not change their action into argmin.
    """
    live = discounts != 0
    if live.any() and not mask[live].bool().any(-1).all():
        raise ValueError("Bootstrap states need a valid next candidate")
    result = rewards.clone()
    if live.any():
        choices = online_next[live].masked_fill(~mask[live].bool(), -torch.inf).argmax(-1)
        continuation = target_next[live].gather(1, choices[:, None]).squeeze(1)
        result[live] += discounts[live] * continuation
    if not torch.isfinite(result).all():
        raise FloatingPointError("Non-finite Double Q target")
    return result.detach()


def optimize_batch(
    online, target, optimizer, batch, value_weight=0.1, max_grad_norm=1.0, weights=None
):
    online.train()
    q_values, state_value = online(batch["observations"])
    q = q_values.gather(1, batch["actions"][:, None]).squeeze(1)
    with torch.no_grad():
        online.eval()
        next_q, _ = online(batch["next_observations"])
        target_q, _ = target(batch["next_observations"])
        targets = double_q_targets(
            batch["rewards"],
            batch["discounts"],
            next_q,
            target_q,
            batch["next_observations"]["candidate_mask"],
        )
    online.train()
    td_errors = (q - targets).abs()
    if weights is not None:
        td_loss = (F.smooth_l1_loss(q, targets, reduction="none") * weights).mean()
    else:
        td_loss = F.smooth_l1_loss(q, targets)
    # The state-only head supports existing tree-search leaf evaluation. It is
    # not a win probability and is never used in Double Q bootstrap targets.
    value_loss = F.smooth_l1_loss(state_value, q_values.detach().max(-1).values)
    loss = td_loss + value_weight * value_loss
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite Double Q loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(
        online.parameters(), max_grad_norm, error_if_nonfinite=True
    )
    optimizer.step()
    result = {
        "loss": float(loss.detach()),
        "td_loss": float(td_loss.detach()),
        "state_value_loss": float(value_loss.detach()),
        "mean_abs_td_error": float(td_errors.detach().mean()),
        "mean_q": float(q.detach().mean()),
        "mean_target": float(targets.mean()),
        "grad_norm": float(norm),
    }
    if weights is not None:
        result["td_errors"] = td_errors.detach().cpu().tolist()
    return result
