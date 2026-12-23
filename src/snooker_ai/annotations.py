"""Storage for rated manual strokes and their server-generated physics records."""
from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from uuid import UUID

from .game_layout import coordinates
from .landing_region import checked_region, region_contains
from .model import Shot, State, TableConfig

SUCCESS_NOTE_TAGS = {
    "breakoff_baulk_snooker": "开球回到开球线后并做成斯诺克",
    "breakoff_baulk_cushion": "开球回到开球线后并贴库",
    "breakoff_baulk": "开球回到开球线后",
    "safety_baulk_snooker": "防守回到开球线后并做成斯诺克",
    "safety_baulk_cushion": "防守回到开球线后并贴库",
    "safety_baulk": "防守回到开球线后",
    "deep_safety": "沉底防守",
    "attack_two_way": "进攻同时控制母球位置不留简单机会",
    "attack_cluster": "进攻同时K球",
    "leave_object_on_cushion": "将球打到库边制造难度球",
    "attack_position": "进攻同时叫位下一球",
    "pot_without_position": "仅打进目标球但叫位失败",
}
FAILURE_NOTE_TAGS = {
    "attack_failed_leave_chance": "进攻失败漏球",
    "safety_failed_leave_chance": "防守失败漏球",
    "escape_failed_no_chance": "解斯诺克失败没漏球",
    "escape_failed_leave_chance": "解斯诺克失败漏球",
    "escape_failed_free_ball": "解斯诺克失败给自由球",
    "cue_ball_potted": "母球落袋",
}
NOTE_TAGS = {**SUCCESS_NOTE_TAGS, **FAILURE_NOTE_TAGS}
MANUAL_RESULT_KINDS = {
    "attack": "进攻",
    "safety": "防守",
    "snooker": "做斯诺克",
    "escape": "解斯诺克",
    "long_pot": "长台",
}


LABEL_FIELDS = ("rating", "note", "note_tags", "manual_results", "desired_cue_m",
                "desired_cue_region", "cue_in_desired_region")


def checked_rating(rating, *, pending=False):
    if pending and rating is None:
        return
    if type(rating) is not int or not 0 <= rating <= 100:
        raise ValueError("请输入 0–100 的整数评分")


def checked_feedback(note, note_tags, manual_results):
    if not isinstance(note, str) or len(note) > 500:
        raise ValueError("备注最多 500 字")
    if note_tags is None:
        note_tags = []
    if not isinstance(note_tags, list) or any(
        not isinstance(tag, str) or tag not in NOTE_TAGS for tag in note_tags
    ):
        raise ValueError("请从预设战术备注中选择")
    if manual_results is None:
        manual_results = {}
    if not isinstance(manual_results, dict) or any(
        kind not in MANUAL_RESULT_KINDS or result not in ("success", "failure")
        for kind, result in manual_results.items()
    ):
        raise ValueError("请选择人工判定类别及成功或失败")
    return note.strip(), list(dict.fromkeys(note_tags)), manual_results


def save_annotation(root, record, *, attempt_id, rating, note="", note_tags=None,
                    manual_results=None, desired_cue_m=None, desired_cue_region=None):
    if attempt_id != record.get("annotation_id"):
        raise ValueError("试杆记录已更新，请重新确认要评分的杆法")
    identity = UUID(attempt_id).hex
    checked_rating(rating)
    note, note_tags, manual_results = checked_feedback(note, note_tags, manual_results)
    result = record["actual"]
    table = TableConfig(**result["table"])
    region, mask = checked_region(desired_cue_region, table)
    if region is not None:
        desired_cue_m = None
    if desired_cue_m is not None:
        desired_cue_m = coordinates(desired_cue_m)
        if not (0 <= desired_cue_m[0] <= table.width and 0 <= desired_cue_m[1] <= table.length):
            raise ValueError("期望停点必须在球桌坐标范围内")
    outcome = result["outcome"]
    cue_destination = outcome["final_positions"].get("cue")
    saved = {
        "schema_version": 1, "id": identity, "created_at": record["annotation_time"],
        "source": "manual_simulated_stroke", "rating": rating, "note": note,
        "note_tags": note_tags, "manual_results": manual_results,
        "desired_cue_m": desired_cue_m, "desired_cue_region": region,
        "cue_in_desired_region": region_contains(region, mask, cue_destination, table),
        "state": record["before"],
        "shot": record["ideal"]["shot"], "executed_shot": result["executed_shot"],
        "requested_shot": record["ideal"]["execution"].get("requested_shot"),
        "table": result["table"], "physics": result["physics"], "uncertainty": result["uncertainty"],
        "outcome": outcome, "next_state": result["next_state"], "points": result["points"],
        "foul_points": result["foul_points"], "foul_reasons": result["foul_reasons"],
        "noise_enabled": result["noise_enabled"], "seed": result["seed"],
        "cue_destination_m": cue_destination,
        "cue_cushion_contacts": [event for event in outcome["events"]
                                 if "cushion" in event["type"] and event.get("ids", [])[:1] in (["cue"], ("cue",))],
    }
    if "imported_row" in record:
        # Replaying a compact row only fills the in-memory display cache.
        saved = {**record["imported_row"], **{key: saved[key] for key in LABEL_FIELDS}}
    elif result.get("supplement_for"):
        saved["supplement_for"] = result["supplement_for"]
    raw = json.dumps(saved, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{identity}.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(raw, encoding="utf-8")
    temporary.replace(path)
    return saved


def annotation_files(root):
    return sorted(Path(root).glob("*.json"))


def annotation_group(row):
    """Keep human additions separate from the planner's candidate numbering."""
    ref = row.get("candidate") or row.get("supplement_for")
    return (ref["frame_id"], ref["position"]) if ref else None


def position_key(state):
    # In hand, cue placement belongs to the shot. All other balls and the
    # complete game context (including score and turn) must still match.
    data = State.from_dict(state).to_dict()
    data["balls"] = sorted((b for b in data["balls"] if not data["cue_in_hand"] or b["id"] != "cue"),
                           key=lambda b: b["id"])
    return json.dumps(data, sort_keys=True, allow_nan=False)


def ordered_annotations(rows):
    """Group frames in encounter order, then positions, candidates and manual trials."""
    frames = {}
    for row in rows:
        group = annotation_group(row)
        key = ("frame", group[0]) if group else ("single", row["id"])
        frames.setdefault(key, []).append(row)

    def sort_key(row):
        group = annotation_group(row)
        candidate = row.get("candidate")
        return (group[1] if group else 0, not candidate, candidate["index"] if candidate else 0,
                str(row.get("created_at", "")))

    for frame in frames.values():
        yield from sorted(frame, key=sort_key)


def export_rated_annotations(root):
    # Avoid keeping all parsed trajectories in memory while sorting a large archive.
    def records():
        for path in annotation_files(root):
            raw = path.read_bytes()
            row = json.loads(raw)
            yield dict(id=row["id"], candidate=row.get("candidate"), supplement_for=row.get("supplement_for"),
                       created_at=row.get("created_at"), raw=raw)

    return b"".join(row["raw"] for row in ordered_annotations(records()))


def restore_supplements(rows, root):
    """Reopen previously saved additions only for positions in this file."""
    positions = {}
    for row in rows.values():
        if row.get("candidate"):
            group = annotation_group(row)
            if group not in positions:
                positions[group] = position_key(row["state"])
    if not positions:
        return positions
    for path in annotation_files(root):
        if path.stem in rows:
            continue
        raw = path.read_bytes()
        if b'"supplement_for"' not in raw:
            continue
        saved = json.loads(raw)
        if not saved.get("supplement_for"):
            continue
        group = annotation_group(saved)
        if group in positions and positions[group] == position_key(saved["state"]):
            rows.setdefault(saved["id"], saved)
    return positions


def reject_nonfinite(token):
    raise ValueError(f"无效 JSON 数值 {token}")


def checked_float(token):
    value = float(token)
    if not math.isfinite(value):
        reject_nonfinite(token)
    return value


def imported_rows(text, table, root):
    """Validate an entire upload before replacing the current working dataset."""
    result = {}
    supported_tables = {table}
    if table.corner_pocket_radius == TableConfig().corner_pocket_radius:
        supported_tables.add(replace(table, corner_pocket_radius=0.1016))
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line, parse_constant=reject_nonfinite, parse_float=checked_float)
            if row["schema_version"] != 1 or row["source"] != "manual_simulated_stroke":
                raise ValueError("不是支持的人工标注记录")
            identity = UUID(row["id"]).hex
            if identity in result:
                raise ValueError("试杆 ID 重复")
            row["id"] = identity
            checked_rating(row["rating"], pending=True)
            note, tags, labels = checked_feedback(row.get("note", ""), row.get("note_tags"), row.get("manual_results"))
            if TableConfig(**row["table"]) not in supported_tables:
                raise ValueError("球桌参数与当前游戏配置不同")
            State.from_dict(row["state"])
            State.from_dict(row["next_state"])
            Shot(**row["shot"])
            Shot(**row["executed_shot"])
            for key in ("final_positions", "events"):
                row["outcome"][key]
            for key in ("created_at", "physics", "uncertainty", "foul_points", "foul_reasons",
                        "points", "seed", "noise_enabled"):
                row[key]
            row.update(note=note, note_tags=tags, manual_results=labels)
            region, _ = checked_region(row.get("desired_cue_region"), table)
            row["desired_cue_region"] = region
            candidate = row.get("candidate")
            if candidate is not None:
                if (not isinstance(candidate, dict) or not isinstance(candidate.get("frame_id"), str)
                        or any(type(candidate.get(key)) is not int or candidate[key] < 1
                               for key in ("position", "index", "count"))
                        or candidate["index"] > candidate["count"]
                        or type(candidate.get("advanced")) is not bool):
                    raise ValueError("候选杆的局面编号或顺序无效")
            supplement = row.get("supplement_for")
            if supplement is not None and (
                candidate is not None or not isinstance(supplement, dict)
                or not isinstance(supplement.get("frame_id"), str)
                or type(supplement.get("position")) is not int or supplement["position"] < 1
            ):
                raise ValueError("人工补充杆的球形编号无效")
            local = root / f"{identity}.json"
            if local.is_file():
                edited = json.loads(local.read_text(encoding="utf-8"))
                immutable = ("state", "shot", "next_state", "candidate", "supplement_for")
                if any(edited.get(key) != row.get(key) for key in immutable):
                    raise ValueError("此 ID 已被本地另一条不同的试杆记录占用")
                row.update({key: edited.get(key) for key in LABEL_FIELDS})
            result[identity] = row
        except (KeyError, TypeError, AttributeError, ValueError) as error:
            raise ValueError(f"JSONL 第 {number} 行无法导入。{error}") from error
    if not result:
        raise ValueError("文件里没有可导入的标注杆")
    return result


def imported_trial(row, number):
    return {
        "number": number, "frame_number": 1, "before": row["state"],
        "annotation_id": row["id"], "annotation_time": row["created_at"], "imported_row": row,
        "ideal": {"shot": row["shot"], "nominal": row["outcome"], "execution": {}},
        "actual": {**row, "outcome": {"trajectories": {}, "trajectories_3d": {}, **row["outcome"]}},
        "initial_region": row.get("desired_cue_region"),
        "label": {key: row.get(key) for key in LABEL_FIELDS},
    }


def load_annotations(source):
    """Read the browser export or the game's directory of atomic records."""
    source = Path(source)
    files = annotation_files(source) if source.is_dir() else [source]
    for path in files:
        with path.open(encoding="utf-8-sig") as stream:
            if path.suffix.lower() == ".json":
                yield json.load(stream)
            else:
                for line in stream:
                    if line.strip():
                        yield json.loads(line)
