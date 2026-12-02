"""Optional wall-clock guard for interactive search; training has no time limit."""

from __future__ import annotations

import time
from contextlib import contextmanager
from contextvars import ContextVar

_ACTIVE_BUDGET = ContextVar("snooker_interactive_budget", default=None)


@contextmanager
def budget_scope(budget):
    token = _ACTIVE_BUDGET.set(budget)
    try:
        yield budget
    finally:
        _ACTIVE_BUDGET.reset(token)


def check_planning_budget():
    budget = _ACTIVE_BUDGET.get()
    if budget is not None:
        budget.check()


class PlanningStopped(RuntimeError):
    pass


class PlanningBudget:
    def __init__(self, deadline, cancelled=None):
        self.deadline = deadline
        self.cancelled = cancelled

    def check(self):
        if self.cancelled is not None and self.cancelled.is_set():
            raise PlanningStopped("cancelled")
        if time.monotonic() >= self.deadline:
            raise PlanningStopped("deadline")
