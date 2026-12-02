"""Completed nonzero visits, kept separate by actor and update boundary.

An active break is diagnostic, never a completed visit. Time-limited/reset
visits are counted separately and excluded from mean/count/50+/centuries.
Trackers live for the actor lifetime; draining an update does not reset them.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class BreakMetrics:
    current: int = 0
    values: list[int] = field(default_factory=list)
    truncated_values: list[int] = field(default_factory=list)
    aborted_breaks: int = 0

    def observe(self, break_points, terminal=False, *, truncated=False, visit_ended=False):
        """Observe one physical stroke's post-shot cumulative break.

        A miss/foul clears post-shot break_points, finishing the stored break.
        A scoring final ball is included before the true terminal flush. A
        forced time limit discards the still-active visit rather than recording
        a completed break; already ended visits in that frame remain counted.
        """
        points = int(break_points or 0)
        if points < 0:
            raise ValueError("Break points cannot be negative")
        if points > 0:
            if self.current and points < self.current:
                # Defensive protection if a caller missed a zero/turn boundary.
                self.finish()
            self.current = points
        elif self.current:
            self.finish()
        if terminal or visit_ended:
            self.finish()
        elif truncated:
            self.finish(truncated=True)

    def observe_info(self, info, terminal=False, truncated=False):
        """Consume environment info; referee choices are not physical visits."""
        if info.get("worker_recovered", False):
            self.aborted_breaks += int(self.current > 0)
            self.current = 0
            return
        if info.get("is_stroke", True):
            self.observe(
                info.get("break_points", 0), terminal=terminal, truncated=truncated,
                visit_ended=info.get("visit_ended", False),
            )
        elif terminal or truncated:
            self.finish(truncated=bool(truncated and not terminal))

    def finish(self, *, truncated=False):
        if self.current > 0:
            (self.truncated_values if truncated else self.values).append(self.current)
            self.current = 0

    def report(self):
        values = self.values
        count = len(values)
        total = sum(values)
        return {
            "max_break": max(values, default=0),
            "mean_break": total / count if count else 0.0,
            "breaks": count,
            "fifty_plus": sum(v >= 50 for v in values),
            "centuries": sum(v >= 100 for v in values),
            "break_points_sum": total,
            "active_breaks": int(self.current > 0),
            "active_max_break": self.current,
            "truncated_breaks": len(self.truncated_values),
            "aborted_breaks": self.aborted_breaks,
        }

    def drain(self):
        """Return this update's ended visits while retaining the active visit."""
        report = self.report()
        self.values.clear()
        self.truncated_values.clear()
        self.aborted_breaks = 0
        return report


def aggregate_break_reports(reports):
    """Merge sufficient statistics, rather than averaging actor/rank means."""
    reports = list(reports)
    result = {name: sum(row.get(name, 0) for row in reports) for name in (
        "breaks", "fifty_plus", "centuries", "break_points_sum",
        "active_breaks", "truncated_breaks", "aborted_breaks",
    )}
    result.update(
        max_break=max((row.get("max_break", 0) for row in reports), default=0),
        active_max_break=max((row.get("active_max_break", 0) for row in reports), default=0),
    )
    result["mean_break"] = (
        result["break_points_sum"] / result["breaks"] if result["breaks"] else 0.0
    )
    return result


def training_break_report(trackers, *, device=None, distributed=False):
    """Drain per-actor metrics; reduce sums and maxima across all PPO ranks."""
    report = aggregate_break_reports(tracker.drain() for tracker in trackers)
    if distributed:
        import torch
        from torch import distributed as dist

        names = ("breaks", "fifty_plus", "centuries", "break_points_sum",
                 "active_breaks", "truncated_breaks", "aborted_breaks")
        sums = torch.tensor([report[key] for key in names], dtype=torch.int64, device=device)
        maxima = torch.tensor([report["max_break"], report["active_max_break"]],
                              dtype=torch.int64, device=device)
        dist.all_reduce(sums, op=dist.ReduceOp.SUM)
        dist.all_reduce(maxima, op=dist.ReduceOp.MAX)
        report.update(zip(names, sums.cpu().tolist()))
        report["max_break"], report["active_max_break"] = maxima.cpu().tolist()
        report["mean_break"] = (
            report["break_points_sum"] / report["breaks"] if report["breaks"] else 0.0
        )
    report["break_metrics_scope"] = (
        "completed nonzero visits ending in this update, across all actors/ranks; "
        "active and time-limited visits excluded; active trackers reset on resume"
    )
    return report
