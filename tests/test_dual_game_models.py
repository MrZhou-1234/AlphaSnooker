# ruff: noqa: E402
import hashlib
import shutil
from concurrent.futures import Future
from dataclasses import asdict, replace

import pytest

torch = pytest.importorskip("torch")

from snooker_ai import game_server
from snooker_ai.game_jobs import load_model_job
from snooker_ai.game_planning import PlanningSettings
from snooker_ai.model import SearchConfig, Shot
from snooker_ai.network import CandidateActorCritic, CandidateQNetwork, save_checkpoint


class Worker:
    def __init__(self):
        self.ready, self.process = True, None
        self.messages, self.payloads, self.preloads, self.loaded = [], [], [], []

    def load_model(self, path, device):
        identity = load_model_job(path, device)
        self.loaded.append(path)
        return identity

    def start(self, payload):
        self.payloads.append(payload)
        return f"plan-{len(self.payloads)}"

    def poll(self):
        messages, self.messages = self.messages, []
        return messages

    def preload_model(self, path, device):
        self.preloads.append(path)

    def cancel(self):
        pass

    def ensure_started(self):
        pass

    def close(self):
        pass


class Executor:
    def __init__(self, **kwargs):
        self.calls = []

    def submit(self, function, *args):
        future = Future()
        self.calls.append((function, args, future))
        return future

    def shutdown(self, **kwargs):
        pass


@pytest.fixture
def models(tmp_path):
    torch.set_num_threads(1)
    result = []
    for cls, update in ((CandidateActorCritic, 600), (CandidateQNetwork, 20)):
        model = cls(32, 1)
        path = tmp_path / f"{cls.algorithm}_{update}.pt"
        save_checkpoint(path, model, torch.optim.Adam(model.parameters()), update, {}, 8)
        result.append(path)
    return result


@pytest.fixture
def game(tmp_path, monkeypatch):
    monkeypatch.setattr(game_server, "PlanningWorker", Worker)
    monkeypatch.setattr(game_server, "ProcessPoolExecutor", Executor)
    controller = game_server.GameController(mode="ai_ai", layout="attack",
                                            settings_path=tmp_path / "settings.json")
    try:
        yield controller
    finally:
        controller.close()


def select_both(game, models):
    for player, path in enumerate(models):
        game.command("model", {"player": player, "path": str(path)})


def set_player(game, player):
    game.session.state = replace(game.session.state, player=player)
    game.session.invalidate()


def plan(game, identity=None):
    cue = game.session.state.cue
    result = {"shot": asdict(Shot(90, 1, target_id="red1")),
              "nominal": {"trajectories": {"cue": [[0, cue.x, cue.y], [1, cue.x, cue.y+.1]]},
                          "points": 0, "foul_points": 0}}
    if identity:
        result["policy_identity"] = identity
    return result


def test_two_real_network_types_have_independent_paths_and_active_identity(game, models):
    select_both(game, models)
    status = game.status()
    assert [slot["model_info"]["algorithm"] for slot in status["ai_models"]] == [
        "ppo", "candidate_double_q"]
    assert [slot["model_info"]["update"] for slot in status["ai_models"]] == [600, 20]
    for player, path in enumerate(models):
        set_player(game, player)
        status = game.status()
        assert status["model_player"] == player
        assert status["checkpoint"] == str(path.resolve())
        assert status["model_info"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert game.checkpoint is None and game.status()["single_model"]["checkpoint"] is None


def test_turn_and_referee_decision_route_to_the_corresponding_model(game, models):
    select_both(game, models)
    for player in (0, 0, 1, 1, 0):
        set_player(game, player)
        game.command("preview", {})
        payload = game.planner_worker.payloads[-1]
        assert payload["checkpoint"] == str(models[player].resolve())
        assert payload["checkpoint_sha256"] == hashlib.sha256(models[player].read_bytes()).hexdigest()
        assert payload["state"]["player"] == player
    set_player(game, 1)
    game.session.state = replace(game.session.state, pending_choices=("accept", "play_again"))
    game.command("preview", {})
    assert game.planner_worker.payloads[-1]["checkpoint"] == str(models[1].resolve())


def test_clearing_one_side_does_not_fall_back_to_the_other_or_single_model(game, models):
    game.apply_model(models[0])
    select_both(game, models)
    set_player(game, 0)
    result = game.command("model", {"player": 0, "path": ""})
    assert result["checkpoint"] is None and result["model_info"] is None
    assert result["ai_models"][1]["checkpoint"] == str(models[1].resolve())
    assert result["single_model"]["checkpoint"] == str(models[0].resolve())
    game.command("preview", {})
    assert game.planner_worker.payloads[-1]["checkpoint"] is None


def test_mode_changes_and_new_frames_preserve_all_three_choices(game, models):
    game.apply_model(models[0])
    select_both(game, models)
    for mode in ("human_ai", "practice", "ai_ai"):
        status = game.command("new", {"mode": mode, "layout": "attack"})
        assert [slot["checkpoint"] for slot in status["ai_models"]] == [str(p.resolve()) for p in models]
        assert status["single_model"]["checkpoint"] == str(models[0].resolve())
        if mode != "ai_ai":
            assert status["model_player"] is None and status["checkpoint"] == str(models[0].resolve())


@pytest.mark.parametrize("player", [-1, 2, True, "0", 0.0])
def test_invalid_seat_is_rejected_without_changing_assignments(game, models, player):
    select_both(game, models)
    before = game.model_slots()
    with pytest.raises(ValueError, match="所属玩家"):
        game.command("model", {"player": player, "path": str(models[0])})
    assert game.model_slots() == before


def test_failed_load_keeps_both_previous_models(game, models, tmp_path):
    select_both(game, models)
    before = game.model_slots()
    with pytest.raises(ValueError, match="找不到"):
        game.command("model", {"player": 1, "path": str(tmp_path / "missing.pt")})
    invalid = tmp_path / "invalid.pt"
    invalid.write_bytes(b"invalid checkpoint")
    with pytest.raises(ValueError, match="模型无法加载"):
        game.command("model", {"player": 1, "path": str(invalid)})
    assert game.model_slots() == before


def test_same_weights_in_different_files_do_not_overwrite_the_other_path(game, models, tmp_path):
    duplicate = tmp_path / "duplicate.pt"
    shutil.copy2(models[0], duplicate)
    select_both(game, [models[0], duplicate])
    old_second = dict(game.ai_model_infos[1])
    identity = dict(game.ai_model_infos[0], worker_pid=12345)
    game.planner_worker.messages.append({"kind": "loaded", "model": identity})
    status = game.status()
    assert status["ai_models"][0]["model_info"]["worker_pid"] == 12345
    assert status["ai_models"][1]["model_info"] == old_second
    assert status["ai_models"][1]["checkpoint"] == str(duplicate.resolve())


def test_stale_options_cannot_cross_a_turn_or_model_change(game, models):
    select_both(game, models)
    game.command("preview", {})
    old_id = game.planning_job
    old_plan = plan(game, game.ai_model_infos[0])
    set_player(game, 1)
    game.command("preview", {})
    game.planner_worker.messages.append({"kind": "option", "id": old_id,
                                        "plan": old_plan, "elapsed": .2})
    assert game.status()["preview"] is None
    current = plan(game, game.ai_model_infos[1])
    game.planner_worker.messages.append({"kind": "option", "id": game.planning_job,
                                        "plan": current, "elapsed": .3})
    status = game.status()
    assert status["preview"]["model_player"] == 1
    assert status["preview"]["policy_identity"]["path"] == str(models[1].resolve())


@pytest.mark.parametrize("next_player", [0, 1])
def test_stroke_completion_preloads_the_actual_next_players_model(game, models, next_player):
    select_both(game, models)
    game._append_option(plan(game, game.ai_model_infos[0]))
    game.command("fire", {"noise": False})
    game.future.set_result({"next_state": replace(game.session.state, player=next_player).to_dict()})
    status = game.status()
    assert game.planner_worker.preloads[-1] == str(models[next_player].resolve())
    assert status["checkpoint"] == str(models[next_player].resolve())
    assert game.session.history[-1]["ideal"]["model_player"] == 0


def test_legacy_checkpoint_argument_initializes_both_ai_slots(tmp_path, monkeypatch, models):
    monkeypatch.setattr(game_server, "PlanningWorker", Worker)
    monkeypatch.setattr(game_server, "ProcessPoolExecutor", Executor)
    game = game_server.GameController(mode="ai_ai", layout="attack", checkpoint=models[0],
                                      settings_path=tmp_path / "settings.json")
    try:
        assert [slot["checkpoint"] for slot in game.model_slots()] == [str(models[0].resolve())]*2
        assert len(game.planner_worker.loaded) == 1
    finally:
        game.close()


@pytest.mark.integration
def test_real_planning_process_calls_each_selected_network(models, tmp_path):
    game = game_server.GameController(mode="ai_ai", layout="attack",
                                      settings_path=tmp_path / "settings.json")
    game.search = replace(SearchConfig.quick(), max_candidates=8, cem_iterations=0,
                          response_depth=0, robust_samples=1, continuation_top_k=1,
                          continuation_candidates=1)
    game.planning_settings = PlanningSettings(profile="fast", first_seconds=3, total_seconds=8)
    try:
        select_both(game, models)
        for player in (0, 1, 0):
            set_player(game, player)
            game.command("preview", {})
            status = game.wait_for_planning(timeout=30)
            preview = status["preview"]
            assert status["error"] is None
            assert preview["model_player"] == player
            assert preview["policy_identity"] == status["ai_models"][player]["model_info"]
            assert preview["policy_identity"]["path"] == str(models[player].resolve())
            assert preview["model_usage"]["actor_rank_calls"] >= 1
            assert preview["nominal"]["trajectories"]["cue"]
    finally:
        game.close()
