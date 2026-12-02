"""Breaks by acting model, including zero visits, with a resumable run ledger.

Learner denotes the evolving training policy lineage, not frozen weights.
Historical opponents are identified by checkpoint bytes, not their mutable path.
Unfinished visits survive update boundaries but never a worker/frame reset.
"""

from __future__ import annotations

import json
from pathlib import Path

from .break_metrics import BreakMetrics, aggregate_break_reports


def identity(info):
    if info.get("learning_action", True):
        return "learner"
    return "opponent:" + str(info.get("opponent_sha256") or "unknown")


class ModelBreaks:
    def __init__(self):
        self.trackers, self.visits, self.updates = {}, {}, {}
        self.active, self.episode = {}, None

    def observe_info(self, info, terminal=False, truncated=False, update=None):
        episode = info.get("episode")
        reset = info.get("worker_recovered") or (
            self.episode is not None and episode is not None and episode != self.episode
        )
        if reset:
            for key in self.active.values():
                self.trackers[key].aborted_breaks += int(self.trackers[key].current > 0)
                self.trackers[key].current = 0
            self.active.clear()
        self.episode = episode
        if info.get("worker_recovered") or not info.get("is_stroke", True):
            return
        seat, key = int(info.get("player_before", 0)), identity(info)
        previous = self.active.get(seat)
        if previous is not None and previous != key:
            self.trackers[previous].aborted_breaks += int(self.trackers[previous].current > 0)
            self.trackers[previous].current = 0
        self.active[seat] = key
        tracker = self.trackers.setdefault(key, BreakMetrics())
        # Both seats may share learner identity. Only one is mid-visit; a turn
        # boundary finishes it, so their nonzero visits never get concatenated.
        ended = bool(info.get("visit_ended") or terminal)
        tracker.observe_info(info, terminal, truncated)
        if ended:
            self.visits[key] = self.visits.get(key, 0) + 1
            self.active.pop(seat, None)
        if update is not None:
            self.updates.setdefault(key, set()).add(int(update))
        if terminal or truncated:
            self.active.clear()

    def drain(self):
        result = {}
        for key, tracker in self.trackers.items():
            row = tracker.drain()
            row["all_completed_visits"] = self.visits.get(key, 0)
            row["policy_updates_observed"] = sorted(self.updates.get(key, ()))
            result[key] = row
        self.visits.clear()
        self.updates.clear()
        return result


def merge_models(reports):
    reports = list(reports)
    result = {}
    for key in sorted({key for report in reports for key in report}):
        rows = [report[key] for report in reports if key in report]
        merged = aggregate_break_reports(rows)
        merged["all_completed_visits"] = sum(row.get("all_completed_visits", 0) for row in rows)
        merged["mean_all_visits"] = (
            merged["break_points_sum"] / merged["all_completed_visits"]
            if merged["all_completed_visits"]
            else None
        )
        merged["policy_updates_observed"] = sorted(
            {u for row in rows for u in row.get("policy_updates_observed", ())}
        )
        result[key] = merged
    return result


class BreakLedger:
    """Cumulative COMPLETED visits from logged data, never invent older history."""

    def __init__(self, run_dir, resume_update):
        self.cumulative = {}
        self.start_update = int(resume_update) + 1
        path = Path(run_dir) / "metrics.jsonl"
        if path.is_file():
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if (
                        int(row.get("update", -1)) <= resume_update
                        and "model_breaks_cumulative" in row
                    ):
                        self.cumulative = row["model_breaks_cumulative"]
                        self.start_update = row.get("break_ledger_start_update", self.start_update)

    def record(self, trackers, *, device=None, distributed=False):
        local = merge_models(tracker.drain() for tracker in trackers)
        if distributed:
            import torch.distributed as dist

            reports = [None for _ in range(dist.get_world_size())]
            dist.all_gather_object(reports, local)
            local = merge_models(reports)
        for key, row in local.items():
            previous = self.cumulative.get(key, {})
            merged = merge_models([{key: previous}, {key: row}])[key]
            # Active visits are gauges, not values to accumulate over windows.
            for field in ("active_breaks", "active_max_break"):
                merged[field] = row[field]
            self.cumulative[key] = merged
        return {
            "model_breaks": local,
            "model_breaks_cumulative": dict(self.cumulative),
            "break_ledger_start_update": self.start_update,
            "break_metric_scope": "learner lineage versus SHA256 historical opponents; completed visits",
        }
