"""Versioned, fixed decision states. No state is inferred from a stroke-only log."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from .cueing import make_executable
from .geometry import angle, unit
from .model import Ball, PhysicsConfig, Shot, State, TableConfig, UncertaintyConfig
from .scenarios import example_states, initial_rack, practice_state

DATASET_VERSION = 1


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def shot_dict(shot):
    return asdict(shot)


def make_shot(data):
    data = dict(data)
    if data.get("cue_position") is not None:
        data["cue_position"] = tuple(data["cue_position"])
    return Shot(**data)


def _template(group, index, rng, table, physics):
    """Tags describe a setup, NOT a claim about its selected action's success."""
    samples = example_states(table, physics)
    if group in ("direct", "underhit"):
        # An unobstructed straight red into the right middle pocket. Vary distance.
        y = table.length / 2
        target_x = float(rng.uniform(table.width * 0.70, table.width * 0.83))
        cue_x = float(rng.uniform(table.width * 0.54, target_x - 0.12))
        state = replace(samples["attack"], balls=tuple(
            replace(b, x=target_x if b.id == "red1" else cue_x, y=y)
            if b.id in ("cue", "red1") else b for b in samples["attack"].balls
        ))
        shot = Shot(0.0, 0.10 if group == "underhit" else 0.85,
                    target_id="red1", pocket_id="rc", intent="attack")
    elif group == "jaw-sensitive":
        # Observed side-pocket approach, not a fabricated reconstruction of a frame log.
        target = (table.width - 0.2825619861508102,
                  table.length / 2 + 0.0238066046294858)
        cue = (table.width * 0.4008362394632107,
               table.length * 0.32818861587492794)
        jx = (index % 20 - 10) * 0.0012
        jy = (index // 20 % 20 - 10) * 0.0012
        state = State((Ball("pink", "pink", target[0] + jx, target[1] + jy),
                       Ball("black", "black", table.width * .52054034 + jy,
                            table.length * .69780308 + jx),
                       Ball("cue", "white", cue[0] + jy, cue[1] + jx)), phase="clearance",
                      clearance_on="pink", scores=(60 + index, 59))
        # Offset the observed aim very slightly across these distinct fixed setups.
        state = replace(state, balls=tuple(
            replace(b, y=b.y + (index % 5 - 2) * 0.001)
            if b.id == "pink" else b for b in state.balls))
        shot = Shot(41.55384711502257, .65, elevation_deg=1.0,
                    target_id="pink", pocket_id="rc", intent="attack")
    elif group == "bank":
        # A one-cushion object-ball route, probed without assuming it is a good pot.
        red = np.array((table.width * (.57 + .002 * (index % 20 - 10)),
                        table.length * (.38 + .002 * (index // 20 % 20 - 10))))
        pocket = np.asarray(table.pockets["rc"])
        mirror = np.array((pocket[0], 2 * physics.radius - pocket[1]))
        direction = unit(mirror - red)
        cue = red - direction * .45
        state = State((Ball("red1", "red", *red), Ball("cue", "white", *cue)))
        shot = Shot(angle(direction), 1.8, target_id="red1", pocket_id="rc", intent="bank")
    elif group == "cue-cushion-first":
        # The off-ball blocks the direct line; a necessary kick remains available.
        cue = np.array((table.width * (.31 + .001 * (index % 20 - 10)),
                        table.length * (.27 + .001 * (index // 20 % 20 - 10))))
        red = np.array((table.width * (.61 + .001 * (index // 20 % 20 - 10)),
                        table.length * (.68 + .001 * (index % 20 - 10))))
        blocker = (cue + red) / 2
        state = State((Ball("cue", "white", *cue), Ball("red1", "red", *red),
                       Ball("blue", "blue", *blocker)))
        mirror = np.array((2 * physics.radius - red[0], red[1]))
        shot = Shot(angle(mirror - cue), 1.5, target_id="red1", intent="escape")
    elif group == "safety/escape":
        state = practice_state(rng, 3, table, physics, difficult=True)
        state = replace(state, scores=(40 + index % 3, 42))
        direction = state.by_id[state.on_ids[0]].xy - state.cue.xy
        shot = Shot(angle(direction), .45, target_id=state.on_ids[0], intent="safety")
    elif group == "in-hand":
        state = practice_state(rng, (1, 3, 6)[index % 3], table, physics)
        state = replace(state, cue_in_hand=True, scores=(27, 26 + index % 3))
        shot = None
    else:
        if index:
            state = practice_state(rng, 15, table, physics)
        else:
            state = initial_rack(table, physics)
        state = replace(state, scores=(0, 0))
        shot = None
    state.validate(table, physics)
    probe = make_executable(state, shot, table, physics) if shot is not None else None
    return state, ([{"label": group, "shot": shot_dict(probe)}] if probe else [])


GROUPS = ("direct", "underhit", "jaw-sensitive", "bank", "cue-cushion-first",
          "safety/escape", "in-hand", "full")


def build_dataset(count=40, seed=20261017, table=TableConfig(), physics=PhysicsConfig(),
                  uncertainty=UncertaintyConfig(), records=()):
    if count < 1:
        raise ValueError("Dataset count must be positive")
    cases, skipped, seen = [], [], set()
    # Prefer actual decision records; fill missing cases with fixed templates.
    for record_path in records:
        source = Path(record_path)
        files = sorted(source.rglob("*.json")) if source.is_dir() else [source]
        for path in files:
            if len(cases) >= count:
                break
            record = json.loads(path.read_text(encoding="utf-8-sig"))
            entries = record.get("strokes", [record])
            accepted = False
            for entry in entries:
                if len(cases) >= count:
                    break
                before = entry.get("observed_state") or entry.get("state_before")
                if not before:
                    continue
                accepted = True
                state = State.from_dict(before)
                t = TableConfig(**entry.get("table", record.get("table", asdict(table))))
                p = PhysicsConfig(**entry.get("physics", record.get("physics", asdict(physics))))
                state.validate(t, p)
                key = hashlib.sha256(json.dumps(state.to_dict(), sort_keys=True).encode()).hexdigest()
                if key in seen:
                    continue
                seen.add(key)
                shot = entry.get("nominal", {}).get("shot")
                cases.append({"id": f"record-{len(cases):04d}", "tags": ["recorded"],
                              "state": state.to_dict(), "table": asdict(t), "physics": asdict(p),
                              "uncertainty": entry.get("uncertainty", record.get("uncertainty", asdict(uncertainty))),
                              "probes": [{"label": "recorded", "shot": shot}] if shot else [],
                              "source": {"path": str(path), "sha256": digest(path)}})
            if not accepted:
                skipped.append({"path": str(path), "reason": "no_complete_decision_state"})
    for index in range(count - len(cases)):
        group = GROUPS[index % len(GROUPS)]
        rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
        state, probes = _template(group, index // len(GROUPS), rng, table, physics)
        # Close scores are not hidden behind overwhelming randomized initial leads.
        if group not in ("full", "jaw-sensitive", "safety/escape", "in-hand"):
            state = replace(state, scores=((38, 40), (40, 38), (40, 40))[index % 3])
        cases.append({"id": f"{group.replace('/', '-')}-{index:04d}", "tags": [group],
                      "state": state.to_dict(), "probes": probes,
                      "source": {"generator": "fixed-templates-v1", "seed": seed,
                                 "index": index}})
    return {"dataset_version": DATASET_VERSION, "seed": seed,
            "table": asdict(table), "physics": asdict(physics),
            "uncertainty": asdict(uncertainty), "cases": cases, "skipped_records": skipped,
            "limitations": ["Artificial decision-state suite, not a match-win benchmark.",
                            "Setup tags do not assert physical pot or escape success.",
                            "No decision state reconstructed from incomplete frame logs."]}


def load_dataset(path):
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if data.get("dataset_version") != DATASET_VERSION or not data.get("cases"):
        raise ValueError("Unsupported or empty robustness dataset")
    identities = [case["id"] for case in data["cases"]]
    if len(identities) != len(set(identities)):
        raise ValueError("Duplicate case identities")
    for case in data["cases"]:
        table = TableConfig(**case.get("table", data["table"]))
        physics = PhysicsConfig(**case.get("physics", data["physics"]))
        State.from_dict(case["state"]).validate(table, physics)
        for probe in case.get("probes", []):
            make_shot(probe["shot"]).validate(physics)
    return data
