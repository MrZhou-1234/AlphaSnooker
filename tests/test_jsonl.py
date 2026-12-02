import json
from pathlib import Path

from snooker_ai.jsonl import append_jsonl, inspect_file, repair_file


def test_append_jsonl_writes_one_object_per_line(tmp_path):
    path = tmp_path / "metrics.jsonl"
    append_jsonl(path, {"update": 1, "points": 10})
    append_jsonl(path, {"update": 2, "points": 12})
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert [json.loads(line)["update"] for line in lines] == [1, 2]


def test_repair_splits_concatenated_objects_and_keeps_valid_lines(tmp_path):
    path = tmp_path / "history.jsonl"
    path.write_text(
        '{"update": 130, "status": "rejected"}{"update": 140, "status": "rejected"}\n'
        '{"update": 150, "status": "rejected"}\n',
        encoding="utf-8",
    )
    before = inspect_file(path)
    assert before["malformed"] == 1
    result = repair_file(path, apply=True)
    assert result["changed"] is True
    assert result["split_objects"] == 1
    after = inspect_file(path)
    assert after["malformed"] == 0
    assert after["objects"] == 3
    assert Path(result["backup"]).is_file()


def test_repair_is_idempotent(tmp_path):
    path = tmp_path / "metrics.jsonl"
    append_jsonl(path, {"update": 1})
    result = repair_file(path, apply=False)
    assert result["changed"] is False
    assert result["split_objects"] == 0
