import hashlib
import os
from dataclasses import asdict, replace

import pytest
import torch

from snooker_ai.game_jobs import _loaded_policy, load_model_job, preview_job
from snooker_ai.game_planning import PlanningSettings
from snooker_ai.game_server import GameController
from snooker_ai.model import PhysicsConfig, SearchConfig, TableConfig, UncertaintyConfig
from snooker_ai.network import CandidateActorCritic, save_checkpoint
from snooker_ai.scenarios import example_states


@pytest.fixture
def model_file(tmp_path):
    model = CandidateActorCritic(hidden=32, layers=1)
    path = tmp_path / "applied.pt"
    save_checkpoint(path, model, torch.optim.Adam(model.parameters()), 584, {}, 8)
    return path


def test_model_apply_loads_actual_worker_and_preview_calls_the_network(model_file):
    game = GameController(layout="attack")
    assert game.status()["directed_safety"]
    game.search = replace(
        SearchConfig.quick(),
        max_candidates=8,
        cem_iterations=0,
        response_depth=0,
        robust_samples=1,
        continuation_top_k=1,
        continuation_candidates=1,
    )
    game.planning_settings = PlanningSettings(profile="fast", first_seconds=3, total_seconds=8)
    try:
        status = game.command("model", {"path": str(model_file)})
        identity = status["model_info"]
        assert identity["loaded"] and identity["update"] == 584
        assert identity["worker_pid"] != os.getpid()
        assert identity["sha256"] == hashlib.sha256(model_file.read_bytes()).hexdigest()
        game.command("preview", {})
        status = game.wait_for_planning(timeout=30)
        plan = status["preview"]
        assert status["error"] is None
        assert plan["policy_identity"] == identity
        assert plan["model_usage"]["actor_rank_calls"] >= 1
        assert plan["model_usage"]["actor_first_shot"]
        assert isinstance(plan["model_usage"]["selected_is_actor_first"], bool)
        assert plan["nominal"]["trajectories"]["cue"]
        changed = game.command("search", {"directed_safety": True})
        assert changed["directed_safety"] and changed["preview"] is None
        assert changed["model_info"] == identity
        assert not game.command("search", {"directed_safety": False})["directed_safety"]
        with pytest.raises(ValueError, match="布尔值"):
            game.command("search", {"directed_safety": "false"})
    finally:
        game.close()


def test_same_path_same_timestamp_reloads_different_weights(model_file):
    policy1, identity1 = _loaded_policy(model_file)
    times = model_file.stat()
    data = torch.load(model_file, weights_only=True)
    data["update"] = 585
    data["model"]["actor.2.bias"] += 0.7
    torch.save(data, model_file)
    os.utime(model_file, ns=(times.st_atime_ns, times.st_mtime_ns))
    policy2, identity2 = _loaded_policy(model_file)
    assert identity1["sha256"] != identity2["sha256"]
    assert identity2["update"] == 585 and policy2 is not policy1
    assert torch.equal(policy2.model.actor[2].bias, data["model"]["actor.2.bias"])
    assert not torch.equal(policy1.model.actor[2].bias, policy2.model.actor[2].bias)
    with pytest.raises(ValueError, match="重新应用"):
        _loaded_policy(model_file, expected_sha256=identity1["sha256"])


def test_manual_preview_does_not_claim_actor_usage(model_file):
    state = example_states()["attack"]
    from snooker_ai.model import Shot

    plan = preview_job(
        state.to_dict(),
        asdict(TableConfig()),
        asdict(PhysicsConfig()),
        asdict(UncertaintyConfig()),
        42,
        asdict(Shot(90, 0.5, target_id="red1")),
        checkpoint=str(model_file),
    )
    assert "model_usage" not in plan and "policy_identity" not in plan


def test_load_job_reports_checkpoint_update(model_file):
    assert load_model_job(model_file)["update"] == 584
