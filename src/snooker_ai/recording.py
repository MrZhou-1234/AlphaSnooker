"""Per-actor append-only stroke summaries and optional ideal/actual replays."""

from __future__ import annotations

import json
import time
from pathlib import Path


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def compact_paths(paths):
    """Drop stationary samples, retaining motion timing and micrometre precision."""
    result = {}
    for ball, path in paths.items():
        samples = [[round(float(t), 5), round(float(x), 6), round(float(y), 6)] for t, x, y in path]
        kept = []
        for j, point in enumerate(samples):
            if (
                j == 0
                or j == len(samples) - 1
                or point[1:] != samples[j - 1][1:]
                or point[1:] != samples[j + 1][1:]
            ):
                kept.append(point)
        result[ball] = kept
    return result


class ShotRecorder:
    def __init__(self, directory, rank, actor_id, trajectories=False):
        self.root = Path(directory) / "shots" / f"rank_{rank}" / f"actor_{actor_id}"
        self.root.mkdir(parents=True, exist_ok=True)
        self.trajectories = trajectories
        self.rank, self.actor_id = rank, actor_id
        self.sequence = self.latest = 0
        status_path = self.root / "status.json"
        if status_path.exists():
            status = json.loads(status_path.read_text(encoding="utf-8"))
            self.latest = status.get("latest", 0)
            self.sequence = max(status.get("latest", 0), status.get("pending", 0))

    def begin(self, record):
        self.sequence += 1
        record.update(
            schema_version=1,
            sequence=self.sequence,
            rank=self.rank,
            actor_id=self.actor_id,
            status="planned",
            recorded_at=time.time(),
        )
        if self.trajectories:
            atomic_json(self.root / f"{self.sequence:09d}.json", record)
        atomic_json(
            self.root / "status.json",
            {
                "latest": self.latest,
                "pending": self.sequence,
                "trajectories": self.trajectories,
                "updated_at": time.time(),
            },
        )
        return record

    def finish(self, record, actual, after):
        record.update(
            status="completed", actual=actual, state_after=after, completed_at=time.time()
        )
        if self.trajectories or actual["foul_points"]:
            atomic_json(self.root / f"{self.sequence:09d}.json", record)
        summary = {key: record[key] for key in ("sequence", "stage", "episode", "player", "stroke")}
        summary.update(
            points=actual["points"],
            foul_points=actual["foul_points"],
            foul_reasons=actual["foul_reasons"],
            foul_category=actual["foul_category"],
            nominal_foul=bool(record["nominal"]["foul_points"]),
            execution_constraints=actual["execution_constraints"],
            trajectories=self.trajectories,
            completed_at=record["completed_at"],
            phase=record.get("state_before", {}).get("phase"),
            first_contacts=actual.get("first_contacts", []),
            potted=actual.get("potted", []),
            nominal_shot=record["nominal"].get("shot"),
            executed_shot=actual.get("shot"),
            candidate_diagnostics=record.get("candidate_diagnostics", {}),
            shot_metrics=actual.get("shot_metrics"),
        )
        with (self.root / "index.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(summary, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
        self.latest = self.sequence
        atomic_json(
            self.root / "status.json",
            {
                "latest": self.latest,
                "pending": 0,
                "trajectories": self.trajectories,
                "updated_at": time.time(),
            },
        )
