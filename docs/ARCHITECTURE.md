# Architecture

AlphaSnooker uses a **candidate-based** decision loop.

```text
table state
   │
   ▼
geometry, parameter search and optional learned proposals
   │
   ▼
physics simulation and route screening
   │  legal / filtered / scored candidates
   ▼
candidate features + context features
   │
   ▼
policy or Q head scores each candidate
   │
   ▼
selected shot
   │
   ▼
pooltool execution
   │
   ▼
next state / reward / terminal
```

## Main modules

| Module | Responsibility |
|---|---|
| `model.py` | State, shot, table and search configuration types |
| `physics.py` | Pooltool adapter and simulation failures |
| `planner.py` | Candidate generation, CEM/refinement, candidate diagnostics |
| `shot_proposals.py` | Optional continuous shot proposals conditioned on the position and target |
| `annotations.py`, `landing_region.py` | Rated shot records and cue-ball landing regions |
| `train_annotations.py`, `train_proposals.py` | Pairwise ranking and proposal training |
| `planning_budget.py` | Stage timing and physics-call limits |
| `tactics.py` | Route geometry, difficulty and risk helpers |
| `features.py` | State/candidate feature encoding |
| `network.py` | Candidate actor-critic and candidate Q networks |
| `train.py` | PPO training loop |
| `train_q.py` | Candidate Double Q training loop |
| `evaluate.py` | Paired, seat-swapped full-frame evaluation |
| `game.py` | Local browser game entry point |
| `tools/replay_*` | Standalone replay viewer and local server |

## Why candidates

A raw shot is a constrained physical action (cue direction, speed, spin,
elevation, target, pocket). Many combinations are illegal or impossible from a
given stance. Candidate generation narrows the action space using geometry and
physics, then the learned model ranks candidates.

The trade-off is that the learned policy can only choose from generated
candidates. Candidate generation, filtering, and ranking must therefore be
diagnosed separately. The optional proposal network can add new directions,
speeds, spin and elevation settings. These shots still go through physical
checks before the policy can select them.

## Evaluation

Evaluation is paired and seat-swapped:

- each seed is played twice with seats reversed;
- only complete frames contribute to the primary win-rate statistic;
- reports include paired win rate, confidence lower bound, sign-test p-value,
  break metrics, shot metrics, and physical stroke counts.
