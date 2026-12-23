from dataclasses import replace
import json

import pytest

from snooker_ai.annotation_acceptance import check_isolation
from snooker_ai.annotation_safety_audit import physical_key, write_annotation_packs
from snooker_ai.model import Ball, Shot, State


def row(identity, frame, source, x, *, score=0):
    state = State((Ball("cue", "white", x, .8), Ball("red1", "red", 1, 2)), scores=(score, 0))
    return {"id": identity, "state": state.to_dict(), "rating": None,
            "candidate": {"frame_id": frame, "source_group": source, "position": 1}}


def test_group_and_geometry_leakage_are_checked_even_without_scores():
    train = [row("a", "f1", "match-1", .6)]
    heldout = row("b", "f2", "match-2", .8)
    report = check_isolation(train, [heldout])
    assert report["holdout"]["geometry"] == 1 and report["holdout"]["rated"] == 0
    with pytest.raises(ValueError, match='"origin": 1'):
        check_isolation(train,[row("b","f2","match-1",.8)])
    with pytest.raises(ValueError, match='"geometry": 1'):
        check_isolation(train,[row("b","f2","match-2",.6,score=50)])


def test_pack_positions_are_unique_and_ids_do_not_change(tmp_path):
    first, second = row("a","f1","match-1",.6), row("b","f2","match-2",.8)
    write_annotation_packs([{"split":"annotation","rows":[first]},
                            {"split":"holdout","rows":[second]},
                            {"split":"annotation","rows":[second]}], tmp_path)
    saved = [json.loads(line) for line in (tmp_path/"annotation.jsonl").read_text().splitlines()]
    assert [r["candidate"]["position"] for r in saved] == [1,2]
    assert [r["id"] for r in saved] == ["a","b"]
    assert second["candidate"]["position"] == 1


def test_new_physical_rod_ignores_relabelled_intent_and_target():
    original = Shot(90, 1.5, target_id="red1", intent="safety")
    assert physical_key(original) == physical_key(replace(original,target_id="red2",intent="snooker"))
    assert physical_key(original) != physical_key(replace(original,cue_position=(.6,.8)))
