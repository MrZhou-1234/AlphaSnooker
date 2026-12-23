# Training notes

This repository contains reference training code, not a turnkey reproduction of
the published experiments.

## PPO

The PPO trainer uses a candidate-conditioned actor-critic:

```text
state context + candidate features -> candidate logits + state value
```

Training is on-policy with multiple actors. See:

```bash
python -m snooker_ai.train --help
```

## Candidate Double Q

The Q trainer scores each candidate and uses a target network with Double-DQN
action selection. Replay is prioritized. See:

```bash
python -m snooker_ai.train_q --help
```

## Learning from rated shots

Install the `[train]` extra. The following CPU examples use one position with
two illustrative scores and a third unrated shot. They verify the data flow.
Use independently rated positions and held-out frames to measure playing strength.

Fine-tune a ranker on pairs of scored shots from the same position.

```bash
python -m snooker_ai.train_annotations --dataset examples/annotation-demo.jsonl --checkpoint checkpoints/ppo-130.pt --out runs/demo/ranker.pt --device cpu --epochs 1
```

Train a separate network to propose shot parameters from high-rated examples.
The game can use both networks together.

```bash
python -m snooker_ai.train_proposals --dataset examples/annotation-demo.jsonl --out runs/demo/proposer.pt --epochs 1 --device cpu
python -m snooker_ai.game --config configs/game_v5.json --checkpoint runs/demo/ranker.pt --shot-proposal-checkpoint runs/demo/proposer.pt
```

For your own data, replace the example file with an exported JSONL file.
Choose fresh output paths on subsequent runs. The
[annotation guide](manual_shot_annotation.zh-CN.md) covers collection and filtering.

## Important reproducibility caveats

- Report the search configuration because it can change playing strength.
- Training and evaluation seeds must be recorded separately.
- A 100-frame evaluation is only 50 paired samples and has wide confidence
  intervals.
- Checkpoint selection should use paired, seat-swapped evaluation, not raw
  training reward.
- Do not compare checkpoints evaluated under different planners, physics
  settings, or seed batches.

## Data and checkpoints

The repository includes PPO-130 and DQN-90 inference weights, two sample
replays and a synthetic annotation example. Keep training checkpoints, replay
buffers and personal annotations outside version control.

If a full Double Q training checkpoint has an incompatible replay signature
after the planner change, use `--reset-replay` when resuming. This starts a
fresh replay buffer and preserves compatible model, target and optimizer state.
Keep the original checkpoint. Review older rail-first corner pots under the new
physics before using those ratings for training.
