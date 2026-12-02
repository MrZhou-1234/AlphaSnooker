"""Generate a runnable FORMAT example. These observations are synthetic, not measured."""

from dataclasses import asdict, replace
from pathlib import Path

from snooker_ai.cueing import make_executable
from snooker_ai.model import Ball, PhysicsConfig, Shot, State, TableConfig, write_json
from snooker_ai.physics import PooltoolSimulator


def main():
    state = State((Ball("cue", "white", 0.3, 0.3), Ball("red1", "red", 1.2, 3.0)))
    truth = replace(PhysicsConfig(), rolling_friction=0.014)
    simulator = PooltoolSimulator(physics=truth)
    trials = []
    for speed in (0.22, 0.32, 0.45):
        shot = Shot(35, speed, target_id="red1")
        shot = make_executable(state, shot, TableConfig(), truth)
        outcome = simulator.simulate(state, shot)
        trials.append(
            {
                "state": state.to_dict(),
                "shot": asdict(shot),
                "observed_final_positions": {"cue": outcome.final_positions["cue"]},
            }
        )
    path = Path(__file__).resolve().parent.parent / "demo/calibration_synthetic.json"
    write_json(
        path,
        {
            "source": "SYNTHETIC FORMAT EXAMPLE - not real-table data",
            "synthetic_truth_rolling_friction": truth.rolling_friction,
            "trials": trials,
        },
    )
    print(path)


if __name__ == "__main__":
    main()
