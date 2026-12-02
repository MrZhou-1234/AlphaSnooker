# Evaluation and replay

## Paired evaluation

Install the `[train]` extra when evaluating learned policies.

```bash
python -m snooker_ai.evaluate \
  --policy-a models/policy_a.pt \
  --policy-b models/policy_b.pt \
  --config configs/tactical_training.json \
  --frames 200 \
  --stage full \
  --max-strokes 600 \
  --candidates 32 \
  --search-iterations 1 \
  --workers 16 \
  --device cpu \
  --record-states \
  --out runs/eval_paired
```

`--frames` must be even: each seed is played with both seat assignments.
The output contains `frame_*.json` and `report.json`.

## Recording states

Add:

```bash
--record-states
```

Each stroke then gets `state_before` and `state_after`, which is what the replay
viewer consumes.

## Replay

```bash
python tools/replay_server.py runs/eval_paired/frame_0000.json
```

The server opens a local browser page where you can select another frame. To
try the replay without running an evaluation, pass `tools/frame_0002.json` to the
same server.

The viewer displays:

- table and ball positions;
- score and current player;
- shot intent and points/fouls;
- per-frame aggregate statistics for both players;
- previous/next/auto-play controls.

## Interpreting reports

Prefer:

- paired win rate;
- 95% lower bound;
- sign-test p-value;
- completed/incomplete frame counts.

Do not select a checkpoint from a single 100-frame batch. Use a fresh seed batch
for confirmation.
