# ruff: noqa: E402
import copy
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from snooker_ai.features import BALL_DIM, CANDIDATE_DIM, GLOBAL_DIM, MAX_BALLS
from snooker_ai.network import (
    CandidateActorCritic,
    CandidateQNetwork,
    Policy,
    save_checkpoint,
    to_torch,
)
from snooker_ai.q_learning import (
    NStepAccumulator,
    ReplayBuffer,
    double_q_targets,
    optimize_batch,
    pack_observation,
    unpack_observation,
)


def observation(marker=0, count=2, capacity=4):
    rng = np.random.default_rng(marker + 100)
    obs = {
        "balls": rng.normal(size=(MAX_BALLS, BALL_DIM)).astype(np.float32),
        "ball_mask": np.arange(MAX_BALLS) < 3,
        "global": np.full(GLOBAL_DIM, marker, np.float32),
        "candidates": rng.normal(size=(capacity, CANDIDATE_DIM)).astype(np.float32),
        "candidate_mask": np.arange(capacity) < count,
        "successor_balls": rng.normal(size=(capacity, MAX_BALLS, BALL_DIM)).astype(np.float32),
        "successor_mask": np.broadcast_to(np.arange(MAX_BALLS) < 3, (capacity, MAX_BALLS)).copy(),
    }
    return obs


def batch(obs):
    return to_torch({key: value[None] for key, value in obs.items()})


def test_double_q_online_selects_target_evaluates_and_masks():
    rewards = torch.tensor([1.0, 2.0])
    discounts = torch.tensor([0.5, -0.5])
    online = torch.tensor([[2.0, 3.0, 100.0], [2.0, 3.0, 100.0]])
    target = torch.tensor([[40.0, 4.0, 90.0], [40.0, 4.0, 90.0]])
    mask = torch.tensor([[True, True, False], [True, True, False]])
    assert double_q_targets(rewards, discounts, online, target, mask).tolist() == [3.0, 0.0]


def test_terminal_never_reads_nan_next_values():
    result = double_q_targets(
        torch.tensor([1.0]),
        torch.tensor([0.0]),
        torch.full((1, 2), float("nan")),
        torch.full((1, 2), float("nan")),
        torch.zeros(1, 2).bool(),
    )
    assert result.item() == 1
    with pytest.raises(ValueError, match="valid next"):
        double_q_targets(
            torch.zeros(1),
            torch.ones(1),
            torch.zeros(1, 2),
            torch.zeros(1, 2),
            torch.zeros(1, 2).bool(),
        )


def test_signed_n_step_rewards_bootstrap_and_truncation():
    acc = NStepAccumulator(3, 0.5)
    assert acc.push(b"s0", 0, 1, b"s1", False, False, -1) == []
    assert acc.push(b"s1", 1, 2, b"s2", False, False, -1) == []
    items = acc.push(b"s2", 0, 4, b"final", False, True, 1)
    assert len(items) == 3
    assert items[0].reward == 1 - 0.5 * 2 + 0.25 * 4
    assert items[0].discount == 0.125
    assert items[0].next_observation == b"final" and items[0].truncated
    assert len(acc.pending) == 0
    assert items[1].reward == 0 and items[1].discount == -0.25


def test_terminal_flushes_without_episode_leakage():
    acc = NStepAccumulator(3, 1)
    acc.push(b"s0", 0, 0, b"s1", False, False, -1)
    items = acc.push(b"s1", 0, 1, None, True, False, 1)
    assert items[0].reward == -1 and items[0].discount == 0
    assert items[1].reward == 1 and items[1].discount == 0
    assert acc.push(b"new", 0, 100, b"next", False, False, 1) == []
    assert acc.flush()[0].reward == 100


def test_replay_lossless_roundtrip_and_ring_resume(tmp_path):
    obs = observation()
    packed = pack_observation(obs)
    restored = unpack_observation(packed)
    assert all(
        np.array_equal(value, restored[key]) and value.dtype == restored[key].dtype
        for key, value in obs.items()
    )
    replay = ReplayBuffer(3)
    for i in range(5):
        replay.add(NStepAccumulator().push(packed, i % 2, i, packed, False, False, 1)[0])
    path = tmp_path / "replay.pt"
    torch.save(replay.state_dict(), path)
    other = ReplayBuffer(3)
    other.load_state_dict(torch.load(path, weights_only=True))
    assert len(other) == 3 and other.position == replay.position
    assert sorted(item.reward for item in other.items) == [2, 3, 4]
    sample = other.sample(3, np.random.default_rng(5))
    assert sample["observations"]["candidates"].shape == (3, 4, CANDIDATE_DIM)
    with pytest.raises(ValueError, match="STORED candidate"):
        other.add(NStepAccumulator().push(packed, 2, 0, packed, False, False, 1)[0])
    with pytest.raises(ValueError, match="capacity"):
        ReplayBuffer(4).load_state_dict(replay.state_dict())


def test_q_backward_masks_permutations_policy_and_target_unchanged(tmp_path):
    torch.set_num_threads(1)
    obs = observation()
    model = CandidateQNetwork(32, 1)
    target = copy.deepcopy(model).eval().requires_grad_(False)
    original = copy.deepcopy(target.state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    q, _ = model(batch(obs))
    assert (q[:, 2:] < -1e10).all()
    permutation = np.array([1, 0, 3, 2])
    permuted = dict(obs)
    for key in ("candidates", "candidate_mask", "successor_balls", "successor_mask"):
        permuted[key] = obs[key][permutation]
    other, _ = model(batch(permuted))
    assert torch.allclose(other, q[:, permutation], atol=1e-5)
    replay = ReplayBuffer(3)
    packed = pack_observation(obs)
    replay.add(NStepAccumulator().push(packed, 0, 1, packed, False, False, -1)[0])
    metrics = optimize_batch(model, target, optimizer, replay.sample(1, np.random.default_rng(2)))
    assert np.isfinite(list(metrics.values())).all() and optimizer.state
    assert all(torch.equal(original[key], value) for key, value in target.state_dict().items())
    path = tmp_path / "q.pt"
    save_checkpoint(path, model, optimizer, 1, {}, 4)
    policy = Policy(path)
    assert policy.algorithm == "candidate_double_q"
    expected = int(model(batch(obs))[0].argmax(-1)[0])
    assert {policy.act_encoded(obs) for _ in range(5)} == {expected}
    assert np.isfinite(model.value_from_state(batch(obs)).detach().numpy()).all()


def fake_pool_type(fail_call=None):
    class FakePool:
        instances = []

        def __init__(self, count, **kwargs):
            self.count, self.kwargs, self.calls = count, kwargs, 0
            self.capacity = kwargs["max_candidates"]
            self.closed = False
            self.instances.append(self)

        def reset(self):
            return [observation(0, capacity=self.capacity) for _ in range(self.count)]

        def step(self, actions):
            from snooker_ai.environment import PhysicsWorkerError

            self.calls += 1
            if self.calls == fail_call:
                raise PhysicsWorkerError("deliberate actor error")
            # Every step truncates: final=7 must be stored instead of reset=99.
            return [
                (
                    observation(99, capacity=self.capacity),
                    observation(7, capacity=self.capacity),
                    0.2,
                    False,
                    True,
                    {
                        "actual_action": 1,
                        "learning_action": False,
                        "points": 1,
                        "foul_points": 0,
                        "turn_sign": -1,
                        "is_stroke": True,
                    },
                )
                for action in actions
            ]

        def close(self):
            self.closed = True

    return FakePool


def q_args(out, *extra):
    from snooker_ai.train_q import parser

    return parser().parse_args(
        [
            "--device",
            "cpu",
            "--actors",
            "1",
            "--rollout-steps",
            "2",
            "--candidates",
            "4",
            "--search-iterations",
            "0",
            "--hidden",
            "32",
            "--layers",
            "1",
            "--replay-capacity",
            "12",
            "--learning-starts",
            "2",
            "--batch-size",
            "2",
            "--gradient-steps",
            "1",
            "--target-update-every",
            "2",
            "--updates",
            "2",
            "--checkpoint-every",
            "1",
            "--best-eval-every",
            "0",
            "--out",
            str(out),
            *extra,
        ]
    )


def test_training_stores_actual_action_and_pre_reset_then_resumes(tmp_path, monkeypatch):
    import snooker_ai.train_q as training

    pools = fake_pool_type()
    monkeypatch.setattr(training, "ActorPool", pools)
    training.run(q_args(tmp_path))
    data = torch.load(tmp_path / "latest.pt", weights_only=True)
    assert data["update"] == 2 and data["total_steps"] == 4 and data["gradient_steps"] == 2
    assert data["algorithm"] == "candidate_double_q" and len(data["replay_state"]["items"]) == 4
    assert all(item["action"] == 1 for item in data["replay_state"]["items"])
    item = data["replay_state"]["items"][0]
    assert unpack_observation(item["next_observation"])["global"][0] == 7
    assert item["discount"] < 0
    assert all(
        torch.equal(value, data["target_model"][key]) for key, value in data["model"].items()
    )
    snapshot = torch.load(tmp_path / "snapshots/update_000002.pt", weights_only=True)
    assert snapshot["replay_state"] is None
    training.run(q_args(tmp_path, "--resume", str(tmp_path / "latest.pt"), "--updates", "3"))
    resumed = torch.load(tmp_path / "latest.pt", weights_only=True)
    assert resumed["total_steps"] == 6 and resumed["gradient_steps"] == 3
    assert len(resumed["replay_state"]["items"]) == 6
    assert pools.instances[-1].closed
    with pytest.raises(ValueError, match="Replay domain"):
        training.run(
            q_args(
                tmp_path,
                "--resume",
                str(tmp_path / "latest.pt"),
                "--updates",
                "4",
                "--gamma",
                "0.9",
            )
        )
    training.run(
        q_args(
            tmp_path,
            "--resume",
            str(tmp_path / "latest.pt"),
            "--updates",
            "4",
            "--gamma",
            "0.9",
            "--reset-replay",
        )
    )
    assert len(torch.load(tmp_path / "latest.pt", weights_only=True)["replay_state"]["items"]) == 2


def test_old_planner_replay_requires_reset_but_preserves_learning_progress(tmp_path, monkeypatch):
    import snooker_ai.train_q as training
    from snooker_ai.shot_quality import PLANNING_VERSION

    monkeypatch.setattr(training, "ActorPool", fake_pool_type())
    training.run(q_args(tmp_path))
    original = torch.load(tmp_path / "latest.pt", weights_only=True)
    original["replay_signature"].pop("planning_version")
    original["config"].pop("planning_version")
    old = tmp_path / "old_planner.pt"
    torch.save(original, old)
    destination = tmp_path / "aligned"
    with pytest.raises(ValueError, match="planning version changed"):
        training.run(q_args(destination, "--resume", str(old), "--updates", "3"))
    training.run(q_args(destination, "--resume", str(old), "--updates", "3", "--reset-replay"))
    resumed = torch.load(destination / "latest.pt", weights_only=True)
    assert resumed["update"] == 3 and resumed["total_steps"] == 6
    assert resumed["gradient_steps"] == original["gradient_steps"]+1
    assert resumed["config"]["planning_version"] == PLANNING_VERSION
    assert resumed["replay_signature"]["planning_version"] == PLANNING_VERSION
    assert len(resumed["replay_state"]["items"]) == 2


def test_cross_algorithm_resume_is_rejected(tmp_path):
    from snooker_ai.network import load_compatible_weights

    for model, other in (
        (CandidateActorCritic(32, 1), CandidateQNetwork(32, 1)),
        (CandidateQNetwork(32, 1), CandidateActorCritic(32, 1)),
    ):
        path = tmp_path / "model.pt"
        save_checkpoint(path, model, torch.optim.Adam(model.parameters()), 1, {}, 4)
        with pytest.raises(ValueError, match="algorithm mismatch"):
            load_compatible_weights(other, torch.load(path, weights_only=True))


def test_failure_saves_resumable_replay_and_closes_pool(tmp_path, monkeypatch):
    import snooker_ai.train_q as training
    from snooker_ai.environment import PhysicsWorkerError

    pools = fake_pool_type(fail_call=3)
    monkeypatch.setattr(training, "ActorPool", pools)
    with pytest.raises(PhysicsWorkerError, match="deliberate"):
        training.run(q_args(tmp_path))
    data = torch.load(tmp_path / "emergency.pt", weights_only=True)
    assert data["update"] == 1 and data["total_steps"] == 2
    assert data["gradient_steps"] == 1 and len(data["replay_state"]["items"]) == 2
    assert pools.instances[-1].closed
    assert json.loads((tmp_path / "failure.json").read_text())["last_completed_update"] == 1


def test_auto_best_gate_forwards_same_planner_settings(tmp_path, monkeypatch):
    import snooker_ai.train_q as training

    calls = []
    monkeypatch.setattr(training, "ActorPool", fake_pool_type())
    monkeypatch.setattr(
        training, "challenge", lambda *a, **kw: calls.append(kw) or {"status": "rejected"}
    )
    training.run(
        q_args(
            tmp_path,
            "--best-eval-every",
            "1",
            "--simple-attack-priority",
            "--policy-risk-top-k",
            "3",
            "--policy-risk-samples",
            "4",
        )
    )
    assert (tmp_path / "best.pt").is_file() and len(calls) == 2
    assert all(
        call["simple_attack_priority"]
        and call["policy_risk_top_k"] == 3
        and call["policy_risk_samples"] == 4
        for call in calls
    )
    assert torch.load(tmp_path / "latest.pt", weights_only=True)["update"] == 2


def test_training_lock_rejects_concurrent_writer(tmp_path):
    from snooker_ai.train_q import training_lock

    with training_lock(tmp_path):
        with pytest.raises(RuntimeError, match="Another learner"):
            with training_lock(tmp_path):
                pass


def test_stop_signal_saves_partial_rollout_and_restores_handler(tmp_path, monkeypatch):
    import signal

    import snooker_ai.train_q as training

    base = fake_pool_type()

    class StoppingPool(base):
        def step(self, actions):
            result = super().step(actions)
            signal.raise_signal(signal.SIGTERM)
            return result

    previous = signal.getsignal(signal.SIGTERM)
    monkeypatch.setattr(training, "ActorPool", StoppingPool)
    training.run(q_args(tmp_path, "--n-step", "3"))
    data = torch.load(tmp_path / "latest.pt", weights_only=True)
    assert data["save_reason"] == "signal" and data["total_steps"] == 1
    assert len(data["replay_state"]["items"]) == 1
    assert signal.getsignal(signal.SIGTERM) == previous


def test_q_checkpoint_game_load_reports_real_algorithm(tmp_path):
    from snooker_ai.game_jobs import load_model_job

    model = CandidateQNetwork(32, 1)
    path = tmp_path / "q_game.pt"
    save_checkpoint(path, model, torch.optim.Adam(model.parameters()), 17, {}, 4)
    identity = load_model_job(str(path))
    assert identity["loaded"] and identity["update"] == 17
    assert identity["algorithm"] == "candidate_double_q"
    assert "Double Q" in identity["selection_mode"]


@pytest.mark.parametrize(
    "specified,expected", [("cuda", "cuda:0"), ("cuda:0", "cuda:0"), ("cuda:2", "cuda:2")]
)
def test_cuda_initialization_always_passes_an_explicit_index(
    tmp_path, monkeypatch, specified, expected
):
    import snooker_ai.train_q as training

    class ReachedDeviceSelection(Exception):
        pass

    calls = []

    def capture_device(device):
        calls.append(device)
        # Stop before GPU allocation; verify the real startup path on a CPU host.
        raise ReachedDeviceSelection

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", capture_device)
    with pytest.raises(ReachedDeviceSelection):
        training.run(q_args(tmp_path, "--device", specified))
    assert calls == [torch.device(expected)]
    assert calls[0].index is not None
