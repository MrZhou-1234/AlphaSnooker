"""Named skill layouts and mirrored held-out evaluation inputs (metres)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .model import Ball, COLOURS, PhysicsConfig, State, TableConfig

SKILLS = (
    "stun",
    "stun_run_through",
    "drag",
    "plant_2",
    "plant_3",
    "squeeze_plant",
    "develop_cannon",
    "two_way",
    "position_zone",
    "cross_double",
    "figure_eight",
    "cannon_safety",
    "multi_escape",
    "swerve",
    "insurance",
    "clearance",
    "pink_black",
    "respotted_black",
)


def skill_state(
    name, table=TableConfig(), physics=PhysicsConfig(), *, mirror=False, jitter=0.0, rng=None
):
    if name not in SKILLS:
        raise ValueError(f"Unknown skill: {name}")
    w, l = table.width, table.length
    balls = [Ball(c, c, *table.spots[c]) for c in COLOURS]
    reds = [Ball("red1", "red", 1.08, 2.65)]
    cue = (0.68, 2.13)
    phase = "red"
    on = "yellow"
    hand = False
    if name in ("plant_2", "plant_3", "squeeze_plant"):
        last = np.array((1.35, 3.04))
        direction = np.array((w, l)) - last
        direction /= np.linalg.norm(direction)
        spacing = 2 * physics.radius + 0.0001 if name == "squeeze_plant" else 0.28
        count = 3 if name == "plant_3" else 2
        reds = [
            Ball(f"red{i + 1}", "red", *(last - (count - 1 - i) * spacing * direction))
            for i in range(count)
        ]
        cue = tuple(reds[0].xy - 0.6 * direction)
    elif name in ("cross_double", "figure_eight"):
        reds = [Ball("red1", "red", physics.radius + 0.035, 2.8)]
        cue = (0.55, 0.46)
    elif name in ("multi_escape", "swerve"):
        cue = (0.72, 1.05)
        reds = [Ball("red1", "red", 0.72, 2.10)]
        balls = [
            replace(b, x=0.77 if name == "swerve" else 0.72, y=1.28) if b.id == "blue" else b
            for b in balls
        ]
    elif name in ("develop_cannon", "insurance", "cannon_safety"):
        cue = (0.45, 2.1)
        reds = [
            Ball("red1", "red", 1.15, 2.42),
            Ball("red2", "red", 1.45, 2.32),
            Ball("red3", "red", 1.45 + 2 * physics.radius + 0.001, 2.32),
            Ball("red4", "red", 0.3, 2.7),
        ]
    elif name == "two_way":
        cue = (0.43, 0.5)
        reds = [Ball("red1", "red", 1.28, 2.85)]
    elif name == "position_zone":
        reds += [Ball("red2", "red", 0.35, 2.3), Ball("red3", "red", 1.45, 2.4)]
    elif name in ("clearance", "pink_black", "respotted_black"):
        reds = []
        phase = "clearance"
        on = "yellow" if name == "clearance" else "pink"
        cue = (0.45, 1.2)
        if name == "pink_black":
            balls = [b for b in balls if b.id in ("pink", "black")]
        if name == "respotted_black":
            balls = [b for b in balls if b.id == "black"]
            on = "black"
            phase = "respotted_black"
            hand = True
            cue = (0.7, 0.5)
    state = State(
        tuple(balls + reds + [Ball("cue", "white", *cue)]),
        phase=phase,
        clearance_on=on,
        cue_in_hand=hand,
    )
    if mirror:
        state = replace(state, balls=tuple(replace(b, x=w - b.x) for b in state.balls))
    if jitter:
        rng = np.random.default_rng(540213) if rng is None else rng
        for _ in range(50):
            perturbed = replace(
                state,
                balls=tuple(
                    replace(
                        b,
                        x=b.x + float(rng.normal(0, jitter)),
                        y=b.y + float(rng.normal(0, jitter)),
                    )
                    for b in state.balls
                ),
            )
            try:
                perturbed.validate(table, physics)
            except ValueError:
                continue
            state = perturbed
            break
    state.validate(table, physics)
    return state
