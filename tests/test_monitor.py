import json
import threading
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest

from snooker_ai.monitor import RunReader, make_handler, read_jsonl_page
from snooker_ai.recording import ShotRecorder, compact_paths


def test_pagination_does_not_drop_a_concurrent_partial_utf8_append(tmp_path):
    index = tmp_path / "index.jsonl"
    first = json.dumps({"text": "第一杆"}, ensure_ascii=False).encode() + b"\n"
    second = json.dumps({"text": "第二杆"}, ensure_ascii=False).encode() + b"\n"
    index.write_bytes(first + second[:12])
    page = read_jsonl_page(index)
    assert page == {"rows": [{"text": "第一杆"}], "next_cursor": len(first)}
    with index.open("ab") as stream:
        stream.write(second[12:])
    assert read_jsonl_page(index, page["next_cursor"])["rows"] == [{"text": "第二杆"}]


def test_recording_exposes_plan_before_actual_and_appends_only_completed_strokes(tmp_path):
    recorder = ShotRecorder(tmp_path, 0, 1, trajectories=True)
    record = recorder.begin(
        {"stage": "one_red", "episode": 1, "player": 0, "stroke": 1, "nominal": {"foul_points": 0}}
    )
    reader = RunReader(tmp_path)
    assert reader.shot("rank_0/actor_1", 1)["status"] == "planned"
    assert reader.page("rank_0/actor_1", 0, 10)["rows"] == []
    actual = dict(
        points=1, foul_points=0, foul_reasons=[], foul_category=None, execution_constraints={}
    )
    recorder.finish(record, actual, {})
    assert reader.shot("rank_0/actor_1", 1)["actual"]["points"] == 1
    assert reader.page("rank_0/actor_1", 0, 10)["rows"][0]["sequence"] == 1
    assert ShotRecorder(tmp_path, 0, 1, True).sequence == 1


def test_foul_evidence_is_saved_even_without_trajectory_recording(tmp_path):
    recorder = ShotRecorder(tmp_path, 0, 0, trajectories=False)
    record = recorder.begin(
        {
            "stage": "one_red",
            "episode": 1,
            "player": 0,
            "stroke": 1,
            "state_before": {"phase": "red"},
            "nominal": {"foul_points": 0, "shot": {"target_id": "red1"}},
            "candidate_diagnostics": {"foul_fallback": False},
        }
    )
    actual = dict(
        points=0,
        foul_points=4,
        foul_reasons=["wrong_first_contact"],
        foul_category="wrong_first_contact",
        first_contacts=["yellow"],
        execution_constraints={},
    )
    recorder.finish(record, actual, {})
    reader = RunReader(tmp_path)
    assert reader.shot("rank_0/actor_0", 1)["actual"]["first_contacts"] == ["yellow"]
    summary = reader.page("rank_0/actor_0", 0, 1)["rows"][0]
    assert summary["nominal_shot"]["target_id"] == "red1"
    assert summary["first_contacts"] == ["yellow"]


def test_compaction_preserves_stationary_intervals_and_motion_endpoints():
    paths = {"cue": [[0, 1, 1], [1, 1, 1], [2, 1, 1], [3, 1.1, 1], [4, 1.1, 1], [5, 1.1, 1]]}
    assert compact_paths(paths)["cue"] == [[0, 1, 1], [2, 1, 1], [3, 1.1, 1], [5, 1.1, 1]]


@pytest.mark.parametrize(
    "actor", ["../outside", "rank_0/../../etc", "rank_0/actor_0/..", "/rank_0/actor_0"]
)
def test_viewer_cannot_read_outside_the_run_directory(tmp_path, actor):
    with pytest.raises(ValueError):
        RunReader(tmp_path).actor_root(actor)


def test_http_serves_ui_and_empty_run_without_importing_gpu_modules(tmp_path):
    import sys

    reader = RunReader(tmp_path)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(reader))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    before = set(sys.modules)
    try:
        for asset in ("/", "/monitor.js", "/monitor.css"):
            with urlopen(base + asset, timeout=5) as response:
                assert response.status == 200 and len(response.read()) > 100
        with urlopen(base + "/api/status", timeout=5) as response:
            assert json.load(response)["actors"] == []
        with pytest.raises(HTTPError) as error:
            urlopen(base + "/api/shot?actor=../etc&sequence=1", timeout=5)
        assert error.value.code == 400
        assert not any(
            name not in before and (name.startswith("torch") or name.startswith("pooltool"))
            for name in sys.modules
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.integration
def test_native_env_logs_independent_ideal_and_actual_trajectories(tmp_path):
    from snooker_ai.environment import SelfPlayEnv

    env = SelfPlayEnv(
        seed=17,
        stage="one_red",
        max_candidates=8,
        search_iterations=0,
        record_dir=tmp_path,
        record_shots=True,
        domain_randomization=False,
    )
    env.reset()
    _, _, _, _, info = env.step(0)
    record = RunReader(tmp_path).shot("rank_0/actor_0", 1)
    assert record["status"] == "completed"
    assert record["nominal"]["paths"]["cue"] == record["actual"]["paths"]["cue"]
    assert record["actual"]["foul_reasons"] == list(info["foul_reasons"])
    assert record["candidate_diagnostics"]["foul_fallback"] is False
