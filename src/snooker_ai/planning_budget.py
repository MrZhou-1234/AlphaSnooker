"""Planning guards and lightweight per-shot telemetry.

The wall-clock deadline remains the hard interactive guard.  The optional
physics-call budget lets a planner share one bounded pool across nominal,
execution and reply simulations instead of multiplying candidate counts.
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field


_ACTIVE_BUDGET: ContextVar["PlanningBudget | None"] = ContextVar(
    "snooker_interactive_budget", default=None
)


@dataclass
class PlanningTelemetry:
    """Per-shot accounting independent of candidate counts."""

    stage_seconds: dict[str, float] = field(default_factory=dict)
    stage_calls: dict[str, int] = field(default_factory=dict)
    total_calls: int = 0
    blocked_calls: int = 0
    first_legal_stage: str | None = None
    exhausted_stage: str | None = None
    stage_limit_hits: dict[str, int] = field(default_factory=dict)

    def snapshot(self) -> dict:
        return {
            "stage_seconds": dict(self.stage_seconds),
            "stage_calls": dict(self.stage_calls),
            "total_calls": self.total_calls,
            "blocked_calls": self.blocked_calls,
            "first_legal_stage": self.first_legal_stage,
            "exhausted_stage": self.exhausted_stage,
            "stage_limit_hits": dict(self.stage_limit_hits),
        }


class PlanningStopped(RuntimeError):
    pass


class PlanningBudget:
    def __init__(
        self,
        deadline,
        cancelled=None,
        *,
        max_physics_calls: int = 0,
        stage_limits: dict[str, int] | None = None,
    ):
        self.deadline = deadline
        self.cancelled = cancelled
        self.max_physics_calls = max(0, int(max_physics_calls or 0))
        self.stage_limits = {
            str(k): max(0, int(v)) for k, v in (stage_limits or {}).items()
        }
        self.telemetry = PlanningTelemetry()
        self._stage: str | None = None
        self._stage_started: float | None = None

    # -- wall clock / cancellation ----------------------------------------
    def check(self):
        if self.cancelled is not None and self.cancelled.is_set():
            self.telemetry.exhausted_stage = self._stage or "cancelled"
            raise PlanningStopped("cancelled")
        if time.monotonic() >= self.deadline:
            self.telemetry.exhausted_stage = self._stage or "deadline"
            raise PlanningStopped("deadline")

    # -- stage attribution -------------------------------------------------
    @contextmanager
    def stage(self, name: str):
        previous, previous_started = self._stage, self._stage_started
        self._stage, self._stage_started = str(name), time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - self._stage_started
            self.telemetry.stage_seconds[str(name)] = (
                self.telemetry.stage_seconds.get(str(name), 0.0) + elapsed
            )
            self._stage, self._stage_started = previous, previous_started

    @property
    def current_stage(self) -> str:
        return self._stage or "unspecified"

    def mark_first_legal(self, stage: str | None = None):
        if self.telemetry.first_legal_stage is None:
            self.telemetry.first_legal_stage = str(stage or self.current_stage)

    # -- shared physics-call budget ---------------------------------------
    def consume_physics_call(self, stage: str | None = None):
        stage = str(stage or self.current_stage)
        self.telemetry.total_calls += 1
        self.telemetry.stage_calls[stage] = self.telemetry.stage_calls.get(stage, 0) + 1

        stage_limit = self.stage_limits.get(stage)
        if stage_limit is not None and stage_limit > 0:
            if self.telemetry.stage_calls[stage] > stage_limit:
                self.telemetry.blocked_calls += 1
                self.telemetry.stage_limit_hits[stage] = (
                    self.telemetry.stage_limit_hits.get(stage, 0) + 1
                )
                self.telemetry.exhausted_stage = stage
                raise PlanningStopped(f"physics_stage_budget:{stage}")

        if self.max_physics_calls and self.telemetry.total_calls > self.max_physics_calls:
            self.telemetry.blocked_calls += 1
            self.telemetry.exhausted_stage = stage
            raise PlanningStopped("physics_call_budget")

    def snapshot(self) -> dict:
        return {
            **self.telemetry.snapshot(),
            "max_physics_calls": self.max_physics_calls,
            "stage_limits": dict(self.stage_limits),
        }


@contextmanager
def budget_scope(budget):
    token = _ACTIVE_BUDGET.set(budget)
    try:
        yield budget
    finally:
        _ACTIVE_BUDGET.reset(token)


@contextmanager
def planning_stage(name: str):
    """Attribute work and physics calls to a phase when a budget is active."""
    budget = _ACTIVE_BUDGET.get()
    if budget is None:
        yield
    else:
        with budget.stage(name):
            yield


def current_budget() -> PlanningBudget | None:
    return _ACTIVE_BUDGET.get()


def check_planning_budget():
    budget = _ACTIVE_BUDGET.get()
    if budget is not None:
        budget.check()


def consume_physics_call(stage: str | None = None):
    budget = _ACTIVE_BUDGET.get()
    if budget is not None:
        budget.consume_physics_call(stage)


def mark_first_legal(stage: str | None = None):
    budget = _ACTIVE_BUDGET.get()
    if budget is not None:
        budget.mark_first_legal(stage)


def planning_telemetry() -> dict:
    budget = _ACTIVE_BUDGET.get()
    return {} if budget is None else budget.snapshot()
