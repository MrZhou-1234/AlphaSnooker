# Planning budget and telemetry

The interactive planner can share one bounded pool of physics simulations across
candidate generation, execution screening, and opponent-reply review.

## Configuration

Set both limits under `search` in the configuration file.

```python
physics_call_budget: int = 0
# 0 = no physics-call limit (existing behavior)

physics_stage_limits: dict[str, int] = {}
# optional per-stage caps, e.g. {"reply_review": 24}
```

The wall-clock deadline and cancellation still apply. Physics-call limits are
active inside a `PlanningBudget`. Other planning and training runs are
unchanged unless a budget is supplied.

## What counts

The counters include attempted simulation calls. Subtract `blocked_calls` from
`total_calls` to exclude requests blocked by a call limit. Decisions that skip
the simulator use no calls. Stage names include the following.

```text
initial
candidate_search
execution_screen
reply_review
final_confirm
unspecified
```

The stage is passed through the planner's budget context and is not inferred
from candidate counts.

## Telemetry

A progressive plan can return the following telemetry.

```json
{
  "planning_telemetry": {
    "stage_seconds": {"candidate_search": 1.23, "execution_screen": 0.4},
    "stage_calls": {"candidate_search": 42, "execution_screen": 8},
    "total_calls": 50,
    "blocked_calls": 0,
    "first_legal_stage": "candidate_search",
    "exhausted_stage": null,
    "stage_limit_hits": {},
    "max_physics_calls": 160,
    "stage_limits": {"reply_review": 24}
  }
}
```

This distinguishes a slow physics call from a stage that repeatedly consumes
budget.

## Profiling recorded frames

Use the diagnostic script to compare baseline and budgeted planning on recorded
positions.

```bash
python scripts/profile_planning.py \
  --frames 'work/profile_states/*.json' \
  --config configs/tactical_training.json \
  --budget-calls 160 \
  --out work/profile_results.jsonl
```

It records baseline and budgeted status, wall time, selected intent, nominal
simulation count, and the full `planning_telemetry` snapshot. Use the same state
file for both runs and a separate seed batch for final validation.

## Defense evidence

Opponent-reply review records one of three outcomes.

```text
confirmed_leak       a legal scoring reply was observed
confirmed_no_leak    the probe completed without a scoring reply
unknown              no probe, budget stop, or simulation failure
```

`unknown` must not be treated as safe. The defensive ordering keeps existing
`prefer_no_leak` behavior and records this evidence for diagnostics.
