"""Independent checks for PER migration, recovery boundaries and promotion evidence."""
import copy
from collections import deque
from unittest.mock import patch

import numpy as np
import pytest

from snooker_ai import environment
from snooker_ai.evaluate import merge_reports
from snooker_ai.physics import SimulationFailure
from snooker_ai.q_learning import NStepAccumulator, ReplayBuffer, pack_observation
from snooker_ai.train import signed_gae


def replay_pair(alpha=.5):
    replay = ReplayBuffer(2, alpha=alpha)
    packed = pack_observation({"candidate_mask": np.array([True]), "global": np.array([1], np.float32)})
    acc = NStepAccumulator()
    for reward in (1, 2):
        replay.add(acc.push(packed, 0, reward, packed, False, False, 1)[0])
    return replay


class CaptureRNG:
    def choice(self, count_items, count, *, replace, p):
        self.probabilities = p.copy()
        self.replace = replace
        return np.arange(count)


def test_per_stores_raw_errors_and_applies_alpha_once_with_importance_weights():
    replay = replay_pair(alpha=.5)
    replay.update_priorities([0, 1], [1, 9])
    assert np.allclose(replay.priorities, [1+1e-6, 9+1e-6])
    rng = CaptureRNG()
    batch = replay.sample(2, rng, beta=.5)
    expected = np.sqrt([1+1e-6, 9+1e-6])
    expected /= expected.sum()
    assert rng.replace is True
    assert np.allclose(rng.probabilities, expected)
    weights = (2*expected)**(-.5)
    weights /= weights.max()
    assert np.allclose(batch["weights"].numpy(), weights)


def test_legacy_exponentiated_per_is_converted_once_then_roundtrips_as_raw():
    legacy = replay_pair().state_dict()
    legacy.update(schema_version=1, alpha=.6, priorities=[1**.6, 9**.6])
    legacy.pop("priority_encoding", None)
    restored = ReplayBuffer(2, alpha=.5)
    restored.load_state_dict(legacy)
    assert np.allclose(restored.priorities, [1, 9])
    state = restored.state_dict()
    assert state["schema_version"] == 2 and state["priority_encoding"] == "raw_td_error"
    again = ReplayBuffer(2, alpha=.5)
    again.load_state_dict(state)
    assert np.allclose(again.priorities, [1, 9])
    rng = CaptureRNG()
    again.sample(2, rng)
    assert np.allclose(rng.probabilities, [.25, .75])


def test_pre_per_replay_schema_without_priorities_remains_uniform():
    legacy = replay_pair().state_dict()
    legacy["schema_version"] = 1
    for key in ("priorities", "alpha", "priority_encoding"):
        legacy.pop(key)
    restored = ReplayBuffer(2, alpha=.6)
    restored.load_state_dict(legacy)
    rng = CaptureRNG()
    restored.sample(2, rng)
    assert np.allclose(rng.probabilities, [.5, .5])


class FakeConnection:
    def __init__(self, commands):
        self.commands = deque(commands)
        self.messages = []
        self.closed = False

    def recv(self):
        return self.commands.popleft()

    def send(self, message):
        self.messages.append(message)

    def close(self):
        self.closed = True


class FailingEnv:
    def __init__(self, exception):
        self.exception = exception
        self.resets = 0
        self.diagnostics = []

    def step(self, action):
        raise self.exception

    def reset(self):
        self.resets += 1
        return {"fresh": self.resets}

    def save_failure(self, text):
        self.diagnostics.append(text)
        return None


def test_physical_recovery_is_an_excluded_gap_not_a_completed_frame():
    env = FailingEnv(SimulationFailure("simulator event failure"))
    connection = FakeConnection([("step", 0), ("close", None)])
    with patch.object(environment, "SelfPlayEnv", return_value=env):
        environment._worker(connection, {})
    assert connection.closed and len(connection.messages) == 1
    ok, result = connection.messages[0]
    fresh, final, reward, terminal, truncated, info = result
    assert ok and fresh == {"fresh": 1} and final is None
    assert reward == 0 and terminal is False and truncated is True
    assert info["worker_recovered"] and not info["learning_action"]
    assert not info["is_stroke"] and info["break_points"] is None
    assert len(env.diagnostics) == 1


@pytest.mark.parametrize("exception", [AttributeError("bad field"), TypeError("bad signature"), ValueError("invalid action index")])
def test_programming_errors_are_fatal_and_not_silently_reset(exception):
    env = FailingEnv(exception)
    connection = FakeConnection([("step", 0), ("close", None)])
    with patch.object(environment, "SelfPlayEnv", return_value=env):
        environment._worker(connection, {})
    assert env.resets == 0
    assert connection.messages[0][0] is False
    assert type(exception).__name__ in connection.messages[0][1]


def test_three_consecutive_physical_failures_stop_instead_of_resetting_forever():
    env = FailingEnv(SimulationFailure("persistent physical failure"))
    connection = FakeConnection([("step", 0)]*3 + [("close", None)])
    with patch.object(environment, "SelfPlayEnv", return_value=env):
        environment._worker(connection, {})
    assert [message[0] for message in connection.messages] == [True, True, False]
    assert env.resets == 2 and len(env.diagnostics) == 3


def test_recovery_discard_breaks_dqn_n_step_credit_assignment():
    accumulator = NStepAccumulator(3, .9)
    accumulator.push(b"old", 0, 100, b"failed", False, False, 1)
    accumulator.discard()
    accumulator.push(b"new", 0, 1, b"new_next", False, False, 1)
    result = accumulator.flush()
    assert len(result) == 1 and result[0].observation == b"new" and result[0].reward == 1


def test_ppo_gae_cannot_propagate_future_reset_episode_reward_across_gap():
    array = lambda values: np.array(values, np.float32).reshape(-1, 1)
    advantages, _ = signed_gae(
        array([1, 0, 100]), array([0, 0, 0]), array([2, 0, 0]),
        array([0, 0, 1]), array([0, 1, 0]), array([1, 1, 1]),
        .9, 1, valid=np.array([[True], [False], [True]]),
    )
    assert advantages[:, 0].tolist() == pytest.approx([2.8, 0, 100])


def evaluation_report(seed=10):
    results = [{"frame": seat, "paired_seed": seed, "a_seat": seat,
                "complete": True, "a_outcome": "win"} for seat in (0, 1)]
    return {
        "policy_identities": [{"id": "model-a", "sha256": "a"*64}, {"id": "model-b", "sha256": "b"*64}],
        "rating_protocol": {"id": "protocol-full", "definition": {"stage": "full", "noise": True}},
        "policy_a": "a.pt", "policy_b": "b.pt", "planning_version": "fixed-version",
        "frames": 2, "completed": 2, "incomplete_excluded_from_win_rate": 0,
        "a_wins": 2, "a_losses": 0, "a_draws": 0,
        "results": results,
        "config": {"seed": seed, "frames": 2, "stage": "full", "noise": True,
                   "candidates": 8, "search_iterations": 0},
    }


def test_merge_rejects_repeated_seed_pairs_instead_of_double_counting_evidence():
    first = evaluation_report()
    with pytest.raises(ValueError):
        merge_reports([first, copy.deepcopy(first)])


@pytest.mark.parametrize("changed", ["model", "protocol", "counts"])
def test_merge_rejects_different_identity_protocol_or_inconsistent_frame_counts(changed):
    first, second = evaluation_report(10), evaluation_report(20)
    if changed == "model":
        second["policy_identities"][1] = {"id": "different-opponent", "sha256": "c"*64}
    elif changed == "protocol":
        second["rating_protocol"] = {"id": "different-protocol", "definition": {"noise": False}}
    else:
        second["a_wins"] = 100
    with pytest.raises(ValueError):
        merge_reports([first, second])


def test_disjoint_seed_batches_with_same_identities_merge_as_two_independent_pairs():
    merged = merge_reports([evaluation_report(10), evaluation_report(20)])
    assert merged["frames"] == 4 and merged["paired_completed_pairs"] == 2
    assert merged["a_wins"] == 4


def test_same_checkpoint_contents_may_have_different_frozen_paths():
    first, second = evaluation_report(10), evaluation_report(20)
    for report, directory in ((first, "first"), (second, "second")):
        for index, identity in enumerate(report["policy_identities"]):
            identity["checkpoint"] = f"{directory}/model{index}.pt"
            identity["name"] = f"copy in {directory}"
        report["config"]["policy_a"] = f"{directory}/a.pt"
        report["config"]["policy_b"] = f"{directory}/b.pt"
        report["config"]["config"] = f"{directory}/equivalent_config.json"
    merged = merge_reports([first, second])
    assert merged["paired_completed_pairs"] == 2


def test_overlapping_confirmation_configuration_cannot_replace_champion(tmp_path):
    from snooker_ai.best_model import challenge
    champion = tmp_path / "best.pt"
    champion.write_bytes(b"existing champion must remain unchanged")
    result = challenge(
        tmp_path, tmp_path / "candidate.pt", update=190, stage="full", config=None,
        frames=40, max_strokes=300, candidates=32, search_iterations=1, seed=734219,
        device="cpu", min_win_rate=.55, min_paired_lower=.5,
        min_completed_pairs=10, max_incomplete_fraction=.1, keep_candidates=3,
        confirm_frames=40, confirm_seed_offset=0,
    )
    assert result["status"] == "evaluation_error"
    assert "overlap" in result["error"]
    assert champion.read_bytes() == b"existing champion must remain unchanged"
