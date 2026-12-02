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

## Important reproducibility caveats

- Search configuration materially changes strength; always report it.
- Training and evaluation seeds must be recorded separately.
- A 100-frame evaluation is only 50 paired samples and has wide confidence
  intervals.
- Checkpoint selection should use paired, seat-swapped evaluation, not raw
  training reward.
- Do not compare checkpoints evaluated under different planners, physics
  settings, or seed batches.

## Data and checkpoints

Training data, replay buffers, model weights, and evaluation frames are not
included. Store them outside the repository or publish them as release assets
with explicit licenses.
