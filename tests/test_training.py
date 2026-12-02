# ruff: noqa: E402
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from snooker_ai.features import encode, stack_observations
from snooker_ai.model import PhysicsConfig, SearchConfig, TableConfig
from snooker_ai.network import CandidateActorCritic, Policy, save_checkpoint, to_torch
from snooker_ai.planner import Planner
from snooker_ai.scenarios import example_states
from snooker_ai.train import signed_gae


def test_signed_gae_opponent_reward_is_our_cost():
    rewards = np.array([[0.0], [1.0]], dtype=np.float32)
    values = np.zeros_like(rewards)
    ends = np.array([[0.0], [1.0]], dtype=np.float32)
    signs = np.array([[-1.0], [1.0]], dtype=np.float32)
    adv, _ = signed_gae(rewards, values, values, ends, values, signs, 1.0, 1.0)
    assert adv[:, 0].tolist() == [-1.0, 1.0]


def test_old_physics_feature_checkpoint_is_explicitly_rejected(tmp_path):
    path = tmp_path / "old_features.pt"
    torch.save({"feature_version": 1}, path)
    with pytest.raises(ValueError, match="supported versions are 2, 3 and 4"):
        Policy(path)


@pytest.mark.training
def test_actor_failure_saves_last_completed_update_before_raising(tmp_path, monkeypatch):
    import snooker_ai.train as training
    from snooker_ai.environment import PhysicsWorkerError, SelfPlayEnv

    class FailingPool:
        def __init__(self, count, **kwargs):
            self.envs = [SelfPlayEnv(**dict(kwargs, seed=kwargs["seed"] + i)) for i in range(count)]
            self.calls = 0

        def reset(self):
            return [env.reset() for env in self.envs]

        def step(self, actions):
            self.calls += 1
            if self.calls == 2:
                raise PhysicsWorkerError("synthetic boundary failure")
            result = []
            for env, action in zip(self.envs, actions):
                final, reward, terminal, truncated, info = env.step(int(action))
                following = env.reset() if terminal or truncated else final
                result.append((following, final, reward, terminal, truncated, info))
            return result

        def close(self):
            pass

    monkeypatch.setattr(training, "ActorPool", FailingPool)
    args = training.parser().parse_args(
        [
            "--device",
            "cpu",
            "--actors",
            "2",
            "--rollout-steps",
            "1",
            "--candidates",
            "6",
            "--search-iterations",
            "0",
            "--epochs",
            "1",
            "--minibatch",
            "2",
            "--hidden",
            "32",
            "--layers",
            "1",
            "--updates",
            "3",
            "--checkpoint-every",
            "10",
            "--out",
            str(tmp_path),
        ]
    )
    with pytest.raises(PhysicsWorkerError, match="synthetic boundary failure"):
        training.run(args)
    checkpoint = torch.load(tmp_path / "emergency.pt", weights_only=True)
    assert checkpoint["update"] == 1 and checkpoint["total_steps"] == 2
    assert checkpoint["save_reason"] == "physics_worker_failure"
    assert checkpoint["optimizer"]["state"]
    assert (tmp_path / "failure.json").exists()
    assert not (tmp_path / "latest.pt").exists()


def test_time_limit_bootstrap_without_leaking_reset_episode():
    r = np.array([[0.0], [100.0]], dtype=np.float32)
    z = np.zeros_like(r)
    nextv = np.array([[2.0], [0.0]], dtype=np.float32)
    truncated = np.array([[1.0], [0.0]], dtype=np.float32)
    adv, _ = signed_gae(r, z, nextv, z, truncated, np.ones_like(r), 1, 1)
    assert adv[0, 0] == 2.0


@pytest.mark.training
def test_masked_network_backward_checkpoint_and_permutation(tmp_path):
    torch.set_num_threads(1)
    s = example_states()["attack"]
    search = SearchConfig(max_candidates=6, cem_iterations=0, population=4, elites=2)
    candidates = Planner(search=search).candidates(s)[:4]
    t, p = TableConfig(), PhysicsConfig()
    obs = encode(s, candidates, t, p, 8)
    batch = to_torch(stack_observations([obs, obs]))
    model = CandidateActorCritic(hidden=32, layers=1)
    logits, value = model(batch)
    assert torch.isfinite(value).all()
    assert torch.all(logits[:, len(candidates) :] < -1e10)
    permutation = torch.randperm(batch["balls"].shape[1])
    permuted = dict(
        batch, balls=batch["balls"][:, permutation], ball_mask=batch["ball_mask"][:, permutation]
    )
    other, _ = model(permuted)
    assert torch.allclose(logits[:, : len(candidates)], other[:, : len(candidates)], atol=1e-5)
    optimizer = torch.optim.Adam(model.parameters())
    action, logp, value = model.act(batch)
    loss = -logp.mean() + value.square().mean()
    loss.backward()
    assert sum(x.grad.abs().sum().item() for x in model.parameters() if x.grad is not None) > 0
    optimizer.step()
    path = tmp_path / "smoke.pt"
    save_checkpoint(path, model, optimizer, 1, {}, 8)
    policy = Policy(path)
    assert len(policy.rank(s, candidates, t, p)) == len(candidates)


@pytest.mark.training
def test_environment_true_terminal_and_time_limit():
    from snooker_ai.environment import SelfPlayEnv

    env = SelfPlayEnv(
        seed=7,
        stage="one_red",
        max_candidates=6,
        search_iterations=0,
        max_strokes=1,
        domain_randomization=False,
    )
    env.reset()
    obs, reward, terminated, truncated, info = env.step(0)
    assert truncated or terminated
    assert info["turn_sign"] in (-1, 1)
    if truncated:
        assert obs is not None


@pytest.mark.training
def test_game_ai_preview_loads_remote_checkpoint(tmp_path):
    from dataclasses import asdict

    from snooker_ai.game_jobs import preview_job
    from snooker_ai.model import UncertaintyConfig

    model = CandidateActorCritic(hidden=32, layers=1)
    optimizer = torch.optim.Adam(model.parameters())
    path = tmp_path / "game_model.pt"
    save_checkpoint(path, model, optimizer, 1, {}, 8)
    result = preview_job(
        example_states()["attack"].to_dict(),
        asdict(TableConfig()),
        asdict(PhysicsConfig()),
        asdict(UncertaintyConfig()),
        42,
        checkpoint=str(path),
    )
    assert result["status"] == "trained_candidate_policy_with_physics_search"
    assert result["nominal"]["trajectories"]["cue"]
