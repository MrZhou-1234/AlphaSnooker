"""Replay an actor diagnostic with its exact executed stroke and sampled physics."""

import argparse
import json
from pathlib import Path

from .model import PhysicsConfig, Shot, State, TableConfig, write_json
from .physics import PooltoolSimulator
from .rules import adjudicate


def replay(path, out=None):
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    table = TableConfig(**data["table"])
    physics = PhysicsConfig(**data["actual_physics"])
    state = State.from_dict(data["before"])
    shot = Shot(**data["executed_shot"])
    result = PooltoolSimulator(table, physics).simulate(
        state, shot, execution=True, trajectories=bool(out)
    )
    transition = adjudicate(state, shot, result, table, physics)
    transition.state.validate(table, physics)
    report = {
        "ok": True,
        "final_positions": result.final_positions,
        "potted": result.potted,
        "first_contacts": result.first_contacts,
        "points": transition.points,
        "foul_points": transition.foul_points,
        "duration": result.duration,
    }
    if out:
        write_json(
            out,
            dict(report, trajectories=result.trajectories, state_after=transition.state.to_dict()),
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("diagnostic")
    parser.add_argument("--out")
    args = parser.parse_args()
    print(json.dumps(replay(args.diagnostic, args.out), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
