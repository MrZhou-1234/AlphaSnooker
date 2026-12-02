from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from .model import COLOURS, Ball, PhysicsConfig, State, TableConfig
from .rules import free_position


def initial_rack(table=TableConfig(), physics=PhysicsConfig(), *, rows=5, gap=0.0003):
    r = physics.radius
    balls = [Ball(c, c, *table.spots[c]) for c in COLOURS]
    apex = table.spots["pink"][1] + 2 * r + min(0.001, gap)
    spacing = 2 * r + gap
    for row in range(rows):
        for col in range(row + 1):
            x = table.width / 2 + (col - row / 2) * spacing
            y = apex + row * spacing * math.sqrt(3) / 2
            balls.append(Ball(f"red{sum(range(row + 1)) + col + 1}", "red", x, y))
    balls.append(Ball("cue", "white", table.width / 2 + 0.14, table.baulk_y - 0.10))
    return State(tuple(balls), cue_in_hand=True)


def fixed_curriculum_start(stage, table=TableConfig(), physics=PhysicsConfig()):
    """Requested training starts; all six colours spotted and cue in the D.

    Six reds are a layout curriculum for standard fifteen-red rules, so replay
    need not mix international six-red foul-rule variants with standard play.
    Two-micrometre clearance regularizes contact roots in the compact rack.
    """
    if stage in ("six_red", "full"):
        return initial_rack(table,physics,rows=3 if stage=="six_red" else 5,gap=2e-6)
    if stage != "one_red":
        raise ValueError("Fixed-start curriculum supports one_red, six_red and full only")
    balls=[Ball(c,c,*table.spots[c]) for c in COLOURS]
    balls.append(Ball("red1","red",table.width/2,(table.spots["blue"][1]+table.spots["pink"][1])/2))
    balls.append(Ball("cue","white",table.width/2+.14,table.baulk_y-.10))
    result=State(tuple(balls),cue_in_hand=True)
    result.validate(table,physics)
    return result


def practice_state(rng, red_count=3, table=TableConfig(), physics=PhysicsConfig(), difficult=False):
    balls = [Ball(c, c, *table.spots[c]) for c in COLOURS]
    for i in range(red_count + 1):
        for _ in range(1000):
            xy = (
                float(rng.uniform(0.10, table.width - 0.10)),
                float(rng.uniform(0.15, table.length - 0.15)),
            )
            if free_position(xy, balls, table, physics.radius):
                balls.append(
                    Ball(
                        "cue" if i == red_count else f"red{i + 1}",
                        "white" if i == red_count else "red",
                        *xy,
                    )
                )
                break
        else:
            raise ValueError("Unable to generate non-overlapping practice state")
    s = State(tuple(balls), phase="red" if red_count else "clearance")
    if difficult:
        kind = int(rng.integers(4))
        for _ in range(100):
            if kind == 3:
                # Back obstruction by an off-ball behind the cue along its
                # direct target line. Other escape directions remain available.
                target = s.by_id[s.legal_ids[0]]
                direction = target.xy - s.cue.xy
                direction /= max(float(np.linalg.norm(direction)), 1e-12)
                xy = s.cue.xy - direction * rng.uniform(2.1 * physics.radius, 0.18)
                ball_id = "blue"
            else:
                ball_id = "cue" if kind == 0 else s.legal_ids[0]
                gap = rng.uniform(0.0005, 0.008) if kind < 2 else rng.uniform(0.008, 0.04)
                r = physics.radius
                side = int(rng.integers(4))
                xy = (
                    r + gap
                    if side == 0
                    else table.width - r - gap
                    if side == 1
                    else rng.uniform(0.15, table.width - 0.15),
                    r + gap
                    if side == 2
                    else table.length - r - gap
                    if side == 3
                    else rng.uniform(0.15, table.length - 0.15),
                )
            if free_position(xy, [b for b in s.balls if b.id != ball_id], table, physics.radius):
                s = replace(
                    s,
                    balls=tuple(
                        replace(b, x=float(xy[0]), y=float(xy[1])) if b.id == ball_id else b
                        for b in s.balls
                    ),
                )
                break
    s.validate(table, physics)
    return s


def curriculum_state(rng, stage, table=TableConfig(), physics=PhysicsConfig()):
    if stage == "skills":
        from .skill_scenarios import SKILLS, skill_state
        return skill_state(str(rng.choice(SKILLS)), table, physics,
                           mirror=bool(rng.integers(2)), jitter=.001, rng=rng)
    if stage in ("score_tactics", "endgame", "six_red_match"):
        if stage == "six_red_match":
            s = initial_rack(table, physics)
            red_ids = {b.id for b in s.reds[:6]}
            return replace(
                s,
                balls=tuple(b for b in s.balls if b.colour != "red" or b.id in red_ids),
                ruleset="six_red",
            )
        s = practice_state(
            rng,
            int(rng.choice((0, 1, 3, 6))) if stage == "score_tactics" else 0,
            table,
            physics,
            difficult=bool(rng.random() < 0.3),
        )
        if stage == "endgame":
            on = str(rng.choice(COLOURS))
            s = replace(
                s,
                balls=tuple(
                    b
                    for b in s.balls
                    if b.colour == "white" or b.colour in COLOURS[COLOURS.index(on) :]
                ),
                clearance_on=on,
            )
        return randomize_score(s, rng)
    if stage == "full":
        return initial_rack(table, physics)
    if stage == "clearance":
        return practice_state(rng, 0, table, physics)
    if stage in ("one_red", "three_red", "six_red"):
        return practice_state(
            rng,
            {"one_red": 1, "three_red": 3, "six_red": 6}[stage],
            table,
            physics,
            difficult=bool(rng.random() < 0.25),
        )
    if stage == "difficult":
        return practice_state(rng, 3, table, physics, difficult=True)
    if stage == "mixed":
        return curriculum_state(
            rng,
            rng.choice(["clearance", "one_red", "three_red", "six_red", "full", "difficult"]),
            table,
            physics,
        )
    raise ValueError(f"Unknown curriculum stage: {stage}")


def randomize_score(state, rng):
    from .strategy import remaining_points

    maximum = remaining_points(state)
    margin = int(
        rng.choice(
            (
                0,
                1,
                -1,
                maximum - 1,
                maximum,
                maximum + 1,
                maximum + 4,
                maximum + 8,
                -maximum + 1,
                -maximum,
                -maximum - 1,
                -maximum - 4,
                -maximum - 8,
            )
        )
    )
    base = int(rng.integers(0, 71))
    scores = (base + max(0, margin), base + max(0, -margin))
    return replace(state, scores=scores)


def example_states(table=TableConfig(), physics=PhysicsConfig()):
    colours = [Ball(c, c, *table.spots[c]) for c in COLOURS]
    # Straight red to right middle. Cue has room to stop/draw for black.
    attack = State(
        tuple(
            colours
            + [
                Ball("cue", "white", 1.02, table.length / 2),
                Ball("red1", "red", 1.36, table.length / 2),
            ]
        )
    )
    safety = State(
        tuple(
            colours
            + [
                Ball("cue", "white", 0.28, 0.45),
                Ball("red1", "red", 0.88, 2.4),
                Ball("red2", "red", 1.02, 2.45),
                Ball("red3", "red", 0.79, 2.51),
            ]
        ),
        scores=(45, 37),
    )
    clearance = practice_state(np.random.default_rng(73), 0, table, physics)
    return {
        "attack": attack,
        "safety": safety,
        "clearance": clearance,
        "breakoff": initial_rack(table, physics),
        "in_hand": replace(safety, cue_in_hand=True),
    }
