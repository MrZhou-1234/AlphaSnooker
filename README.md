# AlphaSnooker

**English** | [简体中文](README.zh-CN.md)

**Source-available, non-commercial snooker AI research.**

AlphaSnooker is an experimental snooker AI built around physics-based candidate
search, learned candidate ranking, and self-play. It combines a pooltool
simulation/planner with candidate-conditioned neural policies (PPO and
Candidate Double Q).

> This is a research prototype, not a commercial product or an official rules
> engine. It is **not affiliated with DeepMind, AlphaGo, AlphaZero, or any
> professional snooker organization**.

## Status

- **v7.0.0** uses the `shared_shot_quality_v7_corner_entry` planner.
  It favors direct corner entries, screens risky rail-first pots and probes
  the opponent's scoring replies after a safety. The pocket model still needs
  validation on a physical table.
- You can now review shots, mark cue-ball landing areas and rate alternatives
  from the same position. An optional network can propose new shot parameters
  for the planner to check. No trained proposal model is bundled.
- Two champion inference checkpoints are included in `checkpoints/`. Full
  training checkpoints, replay buffers, and training logs are kept separately.
  The two example frames in `tools/` can be replayed without trained weights.
- Training and evaluation scripts are provided as reference implementations;
  reproducing the full experiments requires substantial CPU/GPU resources.
- The project is **source-available for non-commercial use only**. It is not
  OSI-approved open source.

## Features

- Pooltool-based shot simulation and candidate generation.
- Cue-ball/object-ball route checks, cushion and escape handling.
- Risk screening and candidate filtering.
- Candidate-conditioned PPO training.
- Candidate Double Q training with prioritized replay.
- Full-frame, seat-swapped evaluation with paired statistics.
- Optional recorded games and a standalone browser replay viewer.

## Requirements

- Use Python 3.12 for the pinned installation below.
- The physics stack uses `pooltool-billiards==0.6.0` and the versions in
  `constraints-physics.txt`. On Windows and Linux, pooltool requires a Panda3D
  development build from the Panda3D archive, including for headless simulation.
- The game and replay use a browser. Training and loading a learned policy,
  including in the headless evaluator, require PyTorch (`[train]`).

## Install

Create and activate a Python 3.12 virtual environment from the repository root.

```powershell
# Windows PowerShell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

```bash
# Linux/macOS
python3.12 -m venv .venv
source .venv/bin/activate
```

Install the game, planner, and heuristic evaluator with:

```bash
python -m pip install --upgrade pip
python -m pip install --extra-index-url https://archive.panda3d.org/simple/ -c constraints-physics.txt -e .
```

For training or checkpoint-based play and evaluation, use the same command with
`-e ".[train]"` in place of `-e .`.

## Quick start

### Browser game

```bash
python -m snooker_ai.game
```

Open the localhost URL printed in the terminal. On Windows, double-click
[`start.cmd`](start.cmd) in the project root.

### Try shot annotation

```bash
python -m snooker_ai.game --config configs/game_v5.json --mode layout_lab
```

The profile keeps its original filename and uses the V7 planner. Under
**人工标注**, click **导入 JSONL** and open the included
[three-shot example](examples/annotation-demo.jsonl). Replay the three ways
to play the last black, rate the unscored shot, click **保存本杆标注** and
then **导出当前文件**. The example and its ratings are synthetic.
See the [annotation guide in Chinese](docs/manual_shot_annotation.zh-CN.md)
and [training examples](docs/TRAINING.md#learning-from-rated-shots).

### Bundled models

These are the retained champions of their respective training runs:

| Model | Training update | Checkpoint |
|---|---:|---|
| PPO | 130 | [`checkpoints/ppo-130.pt`](checkpoints/ppo-130.pt) |
| Candidate Double Q (DQN) | 90 | [`checkpoints/dqn-90.pt`](checkpoints/dqn-90.pt) |

Install the `[train]` extra, then select a checkpoint in the game's model
settings. In AI vs AI mode, each seat can load its own checkpoint. Use the
same files as `--policy-a` and `--policy-b` in the headless evaluator.
These exports are for play and evaluation. Resuming training requires the
full training checkpoints.

### Headless evaluation

Run a short, seat-swapped evaluation without model files:

```text
python -m snooker_ai.evaluate --policy-a heuristic --policy-b heuristic --stage endgame --frames 2 --max-strokes 40 --candidates 8 --search-iterations 0 --no-register-rating --record-states --out runs/eval_example
```

The evaluator writes per-frame JSON and a `report.json`. See
[evaluation and replay](docs/EVALUATION_AND_REPLAY.md) for checkpoint comparisons
and result interpretation. The [planning budget notes](docs/PLANNING_BUDGET.md)
explain timing and physics-call limits.

### Replay a recorded frame

Start the local replay server with a bundled example:

```bash
python tools/replay_server.py tools/frame_0002.json
```

The server opens the viewer in your browser. Select another recording from the
page or pass its path to the server. On Windows, run `launch_replay.cmd` or drag a
recording onto it. The viewer shows the table, ball positions, score, per-stroke
information, and both players' statistics.

## Repository layout

```text
src/snooker_ai/        Core package: physics, planner, policies, training, eval
tests/                 Unit and integration tests
configs/               Search/game/evaluation configurations
benchmarks/            Small benchmark fixtures
examples/              Example state/config files
checkpoints/           Bundled PPO130/DQN90 inference weights
scripts/               Local launch and verification helpers
tools/                 Standalone replay viewer/server
docs/                  Architecture, training, evaluation and replay notes
LICENSES/              Third-party license texts
```

Full training checkpoints, replay buffers, and training logs are kept outside
this repository.

## Tests

```bash
python -m pip install --extra-index-url https://archive.panda3d.org/simple/ -c constraints-physics.txt -e ".[train,dev,ratings]"
python -m pytest -q
```

Some integration tests require pooltool and may be CPU-heavy.

## Contributing

We welcome collaborators interested in developing and improving AlphaSnooker.
Open a GitHub Issue to discuss an idea or report a reproducible problem, or
submit a Pull Request with a focused change. Work on shot planning, physics
validation, gameplay, and evaluation is welcome.

## License

Original AlphaSnooker code and the bundled inference checkpoints are licensed
under the **PolyForm Noncommercial License 1.0.0**. See `LICENSE`.
Full training checkpoints are separate and are not included in this repository.

Commercial use is not permitted without a separate written license. This project
is **not OSI-approved open source**; it is source-available for non-commercial
research, study, and evaluation.

Third-party components remain under their own licenses. See `NOTICE.md` and
`LICENSES/`.

## Disclaimer

This software is provided for research and educational purposes, without
warranty. Snooker rules and physics are approximated; do not use this project
for officiating, betting, safety-critical decisions, or commercial deployment.
