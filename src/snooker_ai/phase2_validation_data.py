"""Balanced geometry-diverse fixed cases for Phase2 validation, never training.

Tags describe initial opportunities/constraints, not guaranteed outcomes. Bank
and jaw setups are constructive geometric probes, not claims of a measured pot.
Every state is validated and globally deduplicated without scores/player/IDs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from .cueing import assess_cueing, make_executable
from .cushion_shots import is_cue_on_cushion
from .geometry import angle, path_clear, unit
from .model import Ball, PhysicsConfig, Shot, State, TableConfig, UncertaintyConfig, load_config
from .recording import atomic_json
from .robustness_data import DATASET_VERSION, GROUPS, shot_dict
from .scenarios import initial_rack, practice_state
from .snookers import snooker_assessment
from .tactical_routes import clear_segments, escape_routes, rail_route, route_speed


def geometry_hash(state):
    balls = sorted((b.colour, round(float(b.x), 9), round(float(b.y), 9)) for b in state.balls)
    return hashlib.sha256(json.dumps(balls, separators=(",", ":")).encode()).hexdigest()


def _mirror(state, annotations, flip_x, flip_y, table):
    def xy(point):
        return [
            table.width - point[0] if flip_x else point[0],
            table.length - point[1] if flip_y else point[1],
        ]

    transformed = replace(
        state,
        balls=tuple(replace(ball, x=xy(ball.xy)[0], y=xy(ball.xy)[1]) for ball in state.balls),
    )
    annotations = dict(annotations, mirror_x=flip_x, mirror_y=flip_y)
    if "pocket_id" in annotations:
        pocket = annotations["pocket_id"]
        if flip_x:
            pocket = ("r" if pocket[0] == "l" else "l") + pocket[1]
        if flip_y and pocket[1] != "c":
            pocket = pocket[0] + ("t" if pocket[1] == "b" else "b")
        annotations["pocket_id"] = pocket
    for field in ("object_route", "geometric_escape_route"):
        if field in annotations:
            annotations[field] = [xy(point) for point in annotations[field]]
    return transformed, annotations


def _direct(rng, table, physics, underhit=False):
    pocket_id = tuple(table.pockets)[int(rng.integers(len(table.pockets)))]
    pocket = np.array(table.pockets[pocket_id], float)
    direction = unit(np.array((table.width / 2, table.length / 2)) - pocket)
    theta = rng.uniform(-0.18, 0.18)
    direction = np.array(
        (
            direction[0] * math.cos(theta) - direction[1] * math.sin(theta),
            direction[0] * math.sin(theta) + direction[1] * math.cos(theta),
        )
    )
    distance = rng.uniform(0.60, 1.05) if underhit else rng.uniform(0.28, 0.85)
    target = pocket + distance * direction
    cue = target + rng.uniform(0.20, 0.60) * direction
    state = State((Ball("cue", "white", *cue), Ball("red1", "red", *target)), scores=(40, 40))
    return state, {
        "pocket_id": pocket_id,
        "target_id": "red1",
        "probe_speed_mps": 0.1 if underhit else 0.9,
        "cue_object_distance_m": float(np.linalg.norm(cue - target)),
        "object_pocket_distance_m": float(distance),
        "straight_geometric_approach": True,
    }


def _jaw(rng, table, physics):
    dx = rng.uniform(0.14, 0.40)
    target = np.array((table.width - dx, table.length / 2 + rng.uniform(0.12, 0.65) * dx))
    pocket = np.array(table.pockets["rc"])
    outgoing = unit(pocket - target)
    cut = rng.uniform(0.25, 0.90) * (-1 if rng.random() < 0.5 else 1)
    incoming = np.array(
        (
            outgoing[0] * math.cos(cut) - outgoing[1] * math.sin(cut),
            outgoing[0] * math.sin(cut) + outgoing[1] * math.cos(cut),
        )
    )
    ghost = target - 2 * physics.radius * outgoing
    cue = ghost - rng.uniform(0.30, 0.85) * incoming
    state = State(
        (
            Ball("cue", "white", *cue),
            Ball("pink", "pink", *target),
            Ball("black", "black", table.width * 0.45, table.length * 0.82),
        ),
        phase="clearance",
        clearance_on="pink",
        scores=(60, 59),
    )
    return state, {
        "pocket_id": "rc",
        "target_id": "pink",
        "probe_speed_mps": 0.8,
        "jaw_sensitive_geometry": True,
        "approach_alignment": float(abs(outgoing[0])),
        "cut_angle_rad": float(abs(cut)),
        "scope": "Varied oblique side-pocket approach; not an asserted physical jaw contact",
    }


def _bank(rng, table, physics):
    target = np.array(
        (rng.uniform(0.38, 0.73) * table.width, rng.uniform(0.25, 0.60) * table.length)
    )
    points = rail_route(target, np.array(table.pockets["rc"]), (2,), table, physics.radius)
    if points is None:
        raise ValueError("No constructive one-rail object route")
    direction = unit(points[1] - points[0])
    cue = target - rng.uniform(0.20, 0.60) * direction
    state = State((Ball("cue", "white", *cue), Ball("red1", "red", *target)), scores=(40, 40))
    return state, {
        "pocket_id": "rc",
        "target_id": "red1",
        "object_route": [p.tolist() for p in points],
        "object_rail_count": 1,
        "probe_speed_mps": 1.8,
        "scope": "A constructive bank opportunity, not a required or guaranteed pot",
    }


def _blocked(rng, table, physics):
    cue = np.array((rng.uniform(0.14, 0.44) * table.width, rng.uniform(0.13, 0.37) * table.length))
    target = np.array(
        (rng.uniform(0.52, 0.85) * table.width, rng.uniform(0.57, 0.86) * table.length)
    )
    direction = unit(target - cue)
    normal = np.array((-direction[1], direction[0]))
    fraction = rng.uniform(0.27, 0.70)
    blocker = cue + fraction * (target - cue) + rng.uniform(-0.30, 0.30) * physics.radius * normal
    state = State(
        (Ball("cue", "white", *cue), Ball("red1", "red", *target), Ball("blue", "blue", *blocker)),
        scores=(40, 40),
    )
    state.validate(table, physics)
    if path_clear(state, cue, target, {"cue", "red1"}, physics.radius):
        raise ValueError("Direct centre line must be blocked")
    if snooker_assessment(state, table, physics).full_ball_available:
        raise ValueError("Full-ball direct contact must be obstructed")
    routes = [
        row for row in escape_routes(state, table, physics, max_rails=1, limit=8) if row[0] == 1
    ]
    if not routes:
        raise ValueError("No unobstructed geometric one-cushion escape")
    route = routes[0]
    return state, {
        "target_id": "red1",
        "ensure_direct_blocked": True,
        "blocker_fraction": float(fraction),
        "geometric_escape_available": True,
        "geometric_escape_route": [p.tolist() for p in route[3]],
        "scope": "Geometric escape exists; noise/physics legality is measured by validation",
    }


def _near_cushion(rng, index, table, physics):
    r = physics.radius
    rail = index % 4
    gap = r + rng.uniform(0.001, 0.014)
    if rail in (0, 1):
        cue = np.array(
            (gap if rail == 0 else table.width - gap, rng.uniform(0.35, table.length - 0.35))
        )
        if abs(cue[1] - table.length / 2) < 0.13:
            raise ValueError("Keep near-cushion white away from the middle-pocket opening")
        target = cue + np.array(
            ((1 if rail == 0 else -1) * rng.uniform(0.35, 0.95), rng.uniform(-0.20, 0.20))
        )
    else:
        cue = np.array(
            (rng.uniform(0.28, table.width - 0.28), gap if rail == 2 else table.length - gap)
        )
        target = cue + np.array(
            (rng.uniform(-0.18, 0.18), (1 if rail == 2 else -1) * rng.uniform(0.40, 1.35))
        )
    state = practice_state(rng, 3, table, physics, difficult=True)
    state = replace(
        state,
        balls=tuple(
            replace(ball, x=float(cue[0]), y=float(cue[1]))
            if ball.id == "cue"
            else replace(ball, x=float(target[0]), y=float(target[1]))
            if ball.id == "red1"
            else ball
            for ball in state.balls
        ),
        cue_in_hand=False,
        scores=(40, 42),
    )
    state.validate(table, physics)
    if not path_clear(state, cue, target, {"cue", "red1"}, r):
        raise ValueError("Keep at least one directly visible primary target for the rest-seed test")
    if not is_cue_on_cushion(state, table, physics):
        raise ValueError("Near-cushion flag must actually trigger")
    probe = Shot(angle(target - cue), 0.7, target_id="red1", intent="safety", elevation_deg=0)
    low = assess_cueing(state, probe, table, physics)
    executable = make_executable(state, probe, table, physics)
    if low.feasible or executable is None or executable.elevation_deg <= 0:
        raise ValueError("Require a measured rail/shaft constraint with an executable raised cue")
    return state, {
        "target_id": "red1",
        "near_cushion": True,
        "rest_or_backhand_restricted": True,
        "cushion_rest_seeds_triggered": True,
        "rail_index": rail,
        "cue_boundary_distance_m": float(gap),
        "flat_cue_obstacle": low.obstacle,
        "flat_cue_clearance_m": low.clearance_m,
        "executable_elevation_deg": executable.elevation_deg,
        "scope": "Real cueing clearance constraint; no asserted shot success",
    }


def _probe(state, annotations, table, physics):
    if "geometric_escape_route" in annotations:
        points = [np.array(p) for p in annotations["geometric_escape_route"]]
        shot = Shot(
            angle(points[1] - points[0]),
            route_speed(sum(np.linalg.norm(b - a) for a, b in zip(points, points[1:])), 1, physics),
            target_id="red1",
            intent="escape",
        )
    elif "target_id" in annotations:
        target_id = annotations["target_id"]
        target = state.by_id[target_id].xy
        if "object_route" in annotations:
            points = [np.array(p) for p in annotations["object_route"]]
            direction = unit(points[1] - points[0])
        elif "pocket_id" in annotations:
            direction = unit(np.array(table.pockets[annotations["pocket_id"]]) - target)
        else:
            direction = unit(target - state.cue.xy)
        ghost = target - 2 * physics.radius * direction
        shot = Shot(
            angle(ghost - state.cue.xy),
            annotations.get("probe_speed_mps", 0.7),
            target_id=target_id,
            pocket_id=annotations.get("pocket_id"),
            intent="bank"
            if "object_route" in annotations
            else "safety"
            if annotations.get("near_cushion")
            else "attack",
        )
    else:
        return []
    executable = make_executable(state, shot, table, physics)
    return (
        [{"label": "constructive_geometry_only", "shot": shot_dict(executable)}]
        if executable
        else []
    )


def build_dataset(
    count_per_tag=20,
    seed=20261031,
    table=TableConfig(),
    physics=PhysicsConfig(),
    uncertainty=UncertaintyConfig(),
    include_opening=True,
):
    if count_per_tag < 1:
        raise ValueError("count_per_tag must be positive")
    cases, seen = [], set()
    for index in range(count_per_tag):
        for tag_index, tag in enumerate(GROUPS):
            for attempt in range(300):
                rng = np.random.default_rng(
                    np.random.SeedSequence([seed, tag_index, index, attempt])
                )
                try:
                    if tag in ("direct", "underhit"):
                        state, annotations = _direct(rng, table, physics, tag == "underhit")
                    elif tag == "jaw-sensitive":
                        state, annotations = _jaw(rng, table, physics)
                    elif tag == "bank":
                        state, annotations = _bank(rng, table, physics)
                    elif tag == "cue-cushion-first":
                        state, annotations = _blocked(rng, table, physics)
                    elif tag == "safety/escape":
                        state, annotations = _near_cushion(rng, index, table, physics)
                    elif tag == "in-hand":
                        state = replace(
                            practice_state(rng, (1, 3, 6)[index % 3], table, physics),
                            cue_in_hand=True,
                            scores=(27, 27),
                        )
                        annotations = {"cue_in_hand": True}
                    else:
                        state = (
                            initial_rack(table, physics)
                            if index == 0 and include_opening
                            else practice_state(rng, 15, table, physics)
                        )
                        state = replace(state, scores=(0, 0))
                        annotations = {"red_count": 15, "opening_rack": index == 0 and include_opening}
                    # Full and in-hand use the true D orientation; other layouts
                    # are mirrored to cover all four physical rail directions.
                    if tag not in ("full", "in-hand", "safety/escape"):
                        state, annotations = _mirror(
                            state, annotations, bool(index % 2), bool((index // 2) % 2), table
                        )
                    state.validate(table, physics)
                    identity = geometry_hash(state)
                    if identity in seen:
                        raise ValueError("Repeated physical geometry independent of score or IDs")
                    if tag == "cue-cushion-first":
                        if snooker_assessment(state, table, physics).full_ball_available:
                            raise ValueError("Mirrored direct route must stay blocked")
                        points = [np.array(p) for p in annotations["geometric_escape_route"]]
                        if not clear_segments(state, points, {"cue", "red1"}, physics.radius):
                            raise ValueError("Escape route was obstructed")
                    seen.add(identity)
                    cases.append(
                        {
                            "id": f"{tag.replace('/', '-')}-{index:04d}",
                            "tags": [tag],
                            "state": state.to_dict(),
                            "probes": _probe(state, annotations, table, physics),
                            "case_annotations": {
                                **annotations,
                                "geometry_sha256_without_scores_or_ids": identity,
                            },
                            "source": {
                                "generator": "phase2-balanced-geometries-v1",
                                "seed": seed,
                                "tag_index": tag_index,
                                "case_within_tag": index,
                                "attempt": attempt,
                            },
                        }
                    )
                    break
                except ValueError:
                    continue
            else:
                raise ValueError(f"Could not construct validated diverse state: {tag}/{index}")
    return {
        "dataset_version": DATASET_VERSION,
        "seed": seed,
        "table": asdict(table),
        "physics": asdict(physics),
        "uncertainty": asdict(uncertainty),
        "cases": cases,
        "skipped_records": [],
        "count_per_tag": count_per_tag,
        "geometry_unique_cases": len(seen),
        "limitations": [
            "Artificial stress suite, not match strength or real-table calibration.",
            "Geometry, not score changes, defines independent states.",
            "Setup labels/probes do not certify successful physical execution.",
            "Difficult new cases may fail existing gates; thresholds are not relaxed.",
        ],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--count-per-tag", type=int, default=20)
    p.add_argument("--seed", type=int, default=20261031)
    p.add_argument("--config")
    p.add_argument("--no-opening-rack",action="store_true",help="Independent geometry tests exclude the universal repeated opening rack")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    target = Path(args.out)
    if target.exists():
        raise FileExistsError(
            "Dataset already exists; choose a new --out, never overwrite fixed inputs"
        )
    table, physics, uncertainty, _ = load_config(args.config)
    result = build_dataset(args.count_per_tag, args.seed, table, physics, uncertainty, include_opening=not args.no_opening_rack)
    atomic_json(target, result)
    print(
        json.dumps(
            {
                "out": str(target),
                "cases": len(result["cases"]),
                "cases_per_tag": args.count_per_tag,
                "unique_geometries": result["geometry_unique_cases"],
                "near_cushion_restricted_cases": sum(
                    bool(c["case_annotations"].get("rest_or_backhand_restricted"))
                    for c in result["cases"]
                ),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
