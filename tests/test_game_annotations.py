import json
from dataclasses import asdict
from time import monotonic, sleep
from uuid import uuid4

import pytest

from snooker_ai.annotations import load_annotations, save_annotation
from snooker_ai.game_server import GameController
from snooker_ai.model import Shot, State


def await_job(controller):
    deadline = monotonic() + 120
    while controller.future is not None and monotonic() < deadline:
        controller.collect()
        sleep(0.02)
    assert controller.future is None
    assert controller.error is None


def canonical(raw):
    return State.from_dict(raw).to_dict()


def test_annotation_preserves_cue_cushion_event_and_rejects_bad_rating(tmp_path):
    identity = uuid4().hex
    cushion = {"type": "ball_linear_cushion", "ids": ["cue", "9"], "time": .5,
               "position_m": [0.9, 3.54], "cushion_side": "top"}
    record = {"annotation_id": identity, "annotation_time": "2026-12-04T00:00:00+00:00",
              "before": {}, "ideal": {"shot": {}, "execution": {}},
              "actual": {"executed_shot": {}, "table": {}, "physics": {}, "uncertainty": {},
                         "outcome": {"events": [cushion, {**cushion, "ids": ["red1", "9"]}],
                                     "final_positions": {"cue": [0.8, 3.0]}},
                         "next_state": {}, "points": 0, "foul_points": 0, "foul_reasons": [],
                         "noise_enabled": False, "seed": 42}}
    with pytest.raises(ValueError, match="0–100"):
        save_annotation(tmp_path, record, attempt_id=identity, rating=101)
    save_annotation(tmp_path, record, attempt_id=identity, rating=55)
    original = list(load_annotations(tmp_path))[0]
    assert original["cue_cushion_contacts"] == [cushion]
    assert original["note_tags"] == [] and original["manual_results"] == {}
    with pytest.raises(ValueError, match="预设战术"):
        save_annotation(tmp_path, record, attempt_id=identity, rating=55, note_tags=["unknown"])
    with pytest.raises(ValueError, match="人工判定"):
        save_annotation(tmp_path, record, attempt_id=identity, rating=55, manual_results={"attack": "auto"})
    assert list(load_annotations(tmp_path)) == [original]
    region = {"shapes": [{"kind": "circle", "x": .8, "y": 3., "radius": .15}]}
    save_annotation(tmp_path, record, attempt_id=identity, rating=55,
                    desired_cue_m=[0, 0], desired_cue_region=region)
    saved = list(load_annotations(tmp_path))[0]
    assert saved["desired_cue_m"] is None and saved["cue_in_desired_region"] is True
    assert saved["desired_cue_region"]["shapes"] == region["shapes"]


@pytest.mark.integration
def test_import_edit_compact_and_legacy_rows_without_overwriting_data(tmp_path):
    controller = GameController(mode="layout_lab", layout="attack",
                                annotations_path=tmp_path / "saved", settings_path=tmp_path / "settings.json")
    try:
        controller.command("preview", {"shot": asdict(Shot(0, .8, top=-.2, target_id="red1"))})
        await_job(controller)
        controller.command("annotate_try", {})
        await_job(controller)
        if controller.last_record["actual"]["foul_points"]:
            pytest.fail("The fixture must be a legal trial")
        attempt = controller.last_record["annotation_id"]
        controller.command("annotate_save", {"attempt_id": attempt, "rating": 65, "note": "旧标注"})
        legacy = list(load_annotations(controller.annotations_path))[0]
        compact = {**legacy, "id": uuid4().hex, "rating": None, "note": "",
                   "candidate": {"frame_id": uuid4().hex, "position": 1, "index": 1,
                                 "count": 1, "advanced": True},
                   "outcome": {**legacy["outcome"], "trajectories": {}, "trajectories_3d": {}}}
        upload = "\n".join(json.dumps(row, ensure_ascii=False) for row in (legacy, compact))
        imported = controller.annotation_import(upload)
        assert imported["annotation_imported_count"] == 2
        assert imported["annotation_selected"]["id"] == compact["id"]
        assert imported["annotation_saved"] is None
        assert imported["state"] == canonical(compact["state"])
        with pytest.raises(ValueError, match="第 3 行"):
            controller.annotation_import(upload + "\n{}")
        assert controller.status()["annotation_imported_count"] == 2

        controller.command("annotate_checkout", {"attempt_id": compact["id"], "view": "after",
                                                "prepare_replay": True})
        await_job(controller)
        assert controller.last_record["actual"]["outcome"]["trajectories"]["cue"]
        assert controller.session.state.to_dict() == canonical(compact["next_state"])
        notes = ["escape_failed_no_chance", "escape_failed_free_ball", "cue_ball_potted"]
        controller.command("annotate_save", {"attempt_id": compact["id"], "rating": 82,
                                            "note": "母球回到开球区", "note_tags": notes,
                                            "manual_results": {"escape": "failure"}})
        exported = list(map(json.loads, controller.annotation_export().decode("utf-8").splitlines()))
        assert [row["rating"] for row in exported] == [65, 82]
        assert exported[1]["candidate"] == compact["candidate"]
        assert exported[1]["outcome"] == compact["outcome"]
        assert exported[1]["note_tags"] == notes
        assert exported[1]["manual_results"] == {"escape": "failure"}
        reimported = controller.annotation_import(upload)
        assert [row["rating"] for row in reimported["annotation_history"]] == [65, 82]
        restored = controller.command("annotate_checkout", {"attempt_id": compact["id"], "view": "before"})
        assert restored["annotation_selected"]["label"]["manual_results"] == {"escape": "failure"}
        assert restored["annotation_selected"]["label"]["note_tags"] == notes
    finally:
        controller.close()


@pytest.mark.integration
def test_supplements_follow_their_candidates_in_history_and_both_exports(tmp_path):
    controller = GameController(mode="layout_lab", layout="attack", annotations_path=tmp_path / "saved",
                                settings_path=tmp_path / "settings.json")
    try:
        frame = uuid4().hex
        state = controller.session.state.to_dict()
        shot = asdict(Shot(0, .8, top=-.2, target_id="red1"))
        rows = []
        for position in (1, 2, 3):
            for index in (1, 2):
                rows.append(dict(
                    schema_version=1, source="manual_simulated_stroke", id=uuid4().hex, created_at="2026-12-01",
                    state={**state, "scores": [position, 0]}, next_state={**state, "scores": [position+1, 0]},
                    table=asdict(controller.table), physics=asdict(controller.physics),
                    uncertainty=asdict(controller.uncertainty), shot=shot, executed_shot=shot,
                    rating=None, seed=42, noise_enabled=False, points=0, foul_points=0, foul_reasons=[],
                    outcome=dict(final_positions={}, events=[]),
                    candidate=dict(frame_id=frame, position=position, index=index, count=2, advanced=index == 1),
                ))
        source = "\n".join(map(json.dumps, rows))
        controller.annotation_import(source)
        target = rows[2]["id"]
        controller.command("annotate_checkout", {"attempt_id": target, "view": "before"})
        controller.command("annotate_save", {"attempt_id": target, "rating": 45})
        controller.command("annotate_checkout", {"attempt_id": rows[4]["id"], "view": "before"})
        controller.command("annotate_save", {"attempt_id": rows[4]["id"], "rating": 55})
        extra = []
        for speed in (.8, 1.05):
            controller.command("annotate_checkout", {"attempt_id": target, "view": "before"})
            controller.command("preview", {"shot": {**shot, "cue_speed_mps": speed}})
            await_job(controller)
            controller.command("annotate_try", {})
            await_job(controller)
            status = controller.status()
            selected = status["annotation_selected"]
            extra.append(selected["id"])
            target = selected["id"]  # Retry from a supplement too.
            assert selected["supplement_index"] == len(extra)
            assert selected["supplement_for"] == {"frame_id": frame, "position": 2}
            assert status["annotation_history"][3+len(extra)]["id"] == target
            assert target not in controller.annotation_export().decode()
            controller.command("annotate_save", {"attempt_id": target, "rating": 85})

        exported = controller.annotation_export().decode()
        expected = [row["id"] for row in rows]
        expected[4:4] = extra
        lines = [json.loads(line) for line in exported.splitlines()]
        assert [row["id"] for row in lines] == expected
        assert [r["candidate"] for r in lines if r.get("candidate")] == [r["candidate"] for r in rows]
        rated = controller.annotation_export(rated_only=True).splitlines()
        assert [json.loads(line)["id"] for line in rated] == [rows[2]["id"], *extra, rows[4]["id"]]
        for upload in (source, exported):
            restored = controller.annotation_import(upload)
            assert [row["id"] for row in restored["annotation_history"]] == expected
            assert len(controller.annotation_export().splitlines()) == len(expected)
        controller.command("annotate_checkout", {"attempt_id": rows[2]["id"], "view": "after"})
        assert controller._supplement_group(controller.session.state.to_dict()) == (frame, 3)
        assert controller._supplement_group(state) is None
    finally:
        controller.close()


@pytest.mark.integration
def test_manual_annotation_replays_same_position_and_trains(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from snooker_ai.network import Policy
    from snooker_ai.train_annotations import main

    torch.set_num_threads(1)
    root = tmp_path / "data"
    controller = GameController(mode="layout_lab", layout="attack", annotations_path=root,
                                settings_path=tmp_path / "settings.json")
    try:
        given = controller.session.state.to_dict()
        status = controller.command("layout_import", {"state": given})
        assert status["state"] == given
        with pytest.raises(ValueError, match="手动调整"):
            controller.command("annotate_try", {})
        saved_ids = []
        expected_area = {"shapes": [{"kind": "circle", "x": 1.4, "y": 1.78, "radius": .25}]}
        for speed, score in ((0.8, 90), (1.05, 65)):
            shot = Shot(0, speed, top=-.2, target_id="red1", intent="attack")
            controller.command("preview", {"shot": asdict(shot)})
            await_job(controller)
            controller.command("annotate_try", {"desired_cue_region": expected_area})
            await_job(controller)
            record = controller.last_record
            identity = record["annotation_id"]
            saved_ids.append(identity)
            assert record["actual"]["foul_points"] == 0
            assert "shot_metrics" not in record["actual"]
            assert record["actual"]["outcome"]["trajectories"]["cue"]
            after = canonical(record["actual"]["next_state"])
            assert controller.session.state.to_dict() == after and after != given
            assert controller.session.preview is None and not controller.session.history
            status = controller.status()
            assert status["annotation_selected"]["initial_region"]["shapes"] == expected_area["shapes"]
            assert status["annotation_selected"]["view"] == "after"
            if len(saved_ids) == 1:
                controller.command("preview", {"shot": asdict(Shot(90, .8, target_id="blue"))})
                await_job(controller)
                assert canonical(controller.session.preview["input_state"]) == after
                assert controller.last_record is record
            with pytest.raises(ValueError, match="已更新"):
                controller.command("annotate_save", {"attempt_id": "stale", "rating": score})
            manual_results = {"attack": "failure", "long_pot": "success"} if score == 90 else {}
            note_tags = ["attack_position", "attack_two_way"] if score == 90 else []
            payload = {"attempt_id": identity, "rating": score, "manual_results": manual_results,
                       "note_tags": note_tags,
                       "desired_cue_region": expected_area, "note": "训练测试"}
            controller.command("annotate_save", payload)
            controller.command("annotate_save", payload)
            restored = controller.command("annotate_checkout", {"attempt_id": identity, "view": "before"})
            assert restored["state"] == given and restored["record"]["annotation_autoplay"] is False
            label = restored["annotation_selected"]["label"]
            assert label["rating"] == score and label["note_tags"] == note_tags
            assert label["manual_results"] == manual_results
        examples = list(load_annotations(root))
        assert len(examples) == 2 and {r["rating"] for r in examples} == {65, 90}
        rated = {row["rating"]: row for row in examples}
        assert rated[90]["manual_results"] == {"attack": "failure", "long_pot": "success"}
        assert rated[90]["note_tags"] == ["attack_position", "attack_two_way"]
        assert not rated[65]["manual_results"] and not rated[65]["note_tags"]
        assert all(State.from_dict(r["state"]).to_dict() == given
                   and r["source"] == "manual_simulated_stroke" for r in examples)
        assert all(r["executed_shot"]["cue_speed_mps"] == r["shot"]["cue_speed_mps"] for r in examples)
        assert all(r["cue_destination_m"] and r["outcome"]["events"] for r in examples)
        first = controller.command("annotate_checkout", {"attempt_id": saved_ids[0], "view": "after"})
        assert first["state"] == canonical(first["record"]["actual"]["next_state"])
        assert [row["rating"] for row in first["annotation_history"]] == [90, 65]
        continued = controller.command("annotate_continue", {})
        assert continued["state"] == first["state"] and continued["annotation_selected"] is None
        assert len(continued["annotation_history"]) == 2
        controller.command("preview", {"shot": asdict(Shot(90, .8, target_id="blue"))})
        await_job(controller)
        controller.command("annotate_try", {})
        await_job(controller)
        assert canonical(controller.last_record["before"]) == first["state"]
        assert len(controller.status()["annotation_history"]) == 3
        controller.command("new", {"mode": "layout_lab", "layout": "attack"})
        assert len(controller.status()["annotation_history"]) == 3
    finally:
        controller.close()
    for algorithm in ("ppo", "candidate_double_q"):
        output = tmp_path / f"{algorithm}.pt"
        monkeypatch.setattr("sys.argv", ["train_annotations", "--dataset", str(root), "--out", str(output),
                                        "--device", "cpu", "--algorithm", algorithm, "--epochs", "1"])
        main()
        policy = Policy(output, "cpu")
        assert policy.algorithm == algorithm
        if algorithm == "candidate_double_q":
            checkpoint = torch.load(output, map_location="cpu", weights_only=True)
            assert checkpoint["target_model"] and checkpoint["replay_state"] is None
