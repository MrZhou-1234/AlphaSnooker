"""Metric actuator command adapter; preparing a command never sends it."""

from __future__ import annotations

import argparse
import hashlib
import json
import socket
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from .cueing import cue_axis, require_executable
from .model import Shot, State, load_config, write_json
from .physics import apply_placement


@dataclass(frozen=True)
class ActuatorCalibration:
    table_to_robot_rotation: tuple = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    table_to_robot_translation: tuple = (0.0, 0.0, 0.0)
    speed_polynomial: tuple = (0.0, 1.0)
    max_cue_speed: float = 3.0
    max_elevation_deg: float = 20.0
    min_xyz: tuple = (-2.0, -2.0, -1.0)
    max_xyz: tuple = (4.0, 5.0, 3.0)
    protocol_version: int = 1

    def __post_init__(self):
        for values in (
            self.table_to_robot_translation,
            self.speed_polynomial,
            self.min_xyz,
            self.max_xyz,
        ):
            if not np.isfinite(values).all():
                raise ValueError("Actuator calibration must be finite")
        if any(
            len(v) != 3 for v in (self.table_to_robot_translation, self.min_xyz, self.max_xyz)
        ) or np.any(np.asarray(self.min_xyz) >= np.asarray(self.max_xyz)):
            raise ValueError("Invalid actuator workspace")


class Transport(Protocol):
    def request(self, command: dict) -> dict: ...


class JsonTcpTransport:
    def __init__(self, host, port, timeout=10):
        self.host, self.port, self.timeout = host, int(port), timeout

    def request(self, command):
        with socket.create_connection((self.host, self.port), self.timeout) as connection:
            connection.sendall((json.dumps(command, separators=(",", ":")) + "\n").encode())
            response = b""
            while b"\n" not in response:
                part = connection.recv(4096)
                if not part:
                    raise ConnectionError("Actuator closed before acknowledging")
                response += part
                if len(response) > 65536:
                    raise ValueError("Oversized actuator response")
        return json.loads(response.split(b"\n", 1)[0])


def prepare(state, shot, table, physics, calibration=ActuatorCalibration()):
    if shot.decision:
        raise ValueError("Referee decisions are not actuator strokes")
    state = apply_placement(state, shot, table, physics)
    state.validate(table, physics)
    shot.validate(physics)
    require_executable(state, shot, table, physics)
    if state.pending_choices:
        raise ValueError("Referee decision is pending")
    if (
        shot.cue_speed_mps > calibration.max_cue_speed
        or shot.elevation_deg > calibration.max_elevation_deg
    ):
        raise ValueError("Stroke exceeds calibrated actuator limits")
    rotation = np.asarray(calibration.table_to_robot_rotation, float)
    if (
        rotation.shape != (3, 3)
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
        or np.linalg.det(rotation) < 0
    ):
        raise ValueError("Robot rotation must be a proper orthogonal matrix")
    point, axis = cue_axis(state, shot, physics)
    point = rotation @ point + np.asarray(calibration.table_to_robot_translation)
    axis = rotation @ axis
    if np.any(point < calibration.min_xyz) or np.any(point > calibration.max_xyz):
        raise ValueError("Contact point outside configured robot workspace")
    butt = point + axis * (physics.cue_length + physics.cue_backstroke)
    if np.any(butt < calibration.min_xyz) or np.any(butt > calibration.max_xyz):
        raise ValueError("Cue sweep extends outside configured robot workspace")
    speed = float(
        np.polynomial.polynomial.polyval(shot.cue_speed_mps, calibration.speed_polynomial)
    )
    if not np.isfinite(speed) or speed < 0:
        raise ValueError("Invalid calibrated actuator speed")
    fingerprint = hashlib.sha256(
        json.dumps({"state": state.to_dict(), "shot": asdict(shot)}, sort_keys=True).encode()
    ).hexdigest()
    return {
        "protocol_version": calibration.protocol_version,
        "command_id": fingerprint,
        "kind": "snooker_stroke",
        "units": {"position": "m", "cue_speed": "m/s", "angle": "degree"},
        "contact_point_robot": point.tolist(),
        "cue_backward_axis_robot": axis.tolist(),
        "cue_speed_mps": shot.cue_speed_mps,
        "actuator_speed_command": speed,
        "elevation_deg": shot.elevation_deg,
        "side": shot.side,
        "top": shot.top,
        "target_id": shot.target_id,
    }


def execute(command, transport: Transport):
    reply = transport.request(command)
    if reply.get("command_id") != command["command_id"] or reply.get("status") not in (
        "accepted",
        "completed",
    ):
        raise RuntimeError("Actuator did not acknowledge this command")
    return reply


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--state", required=True)
    p.add_argument("--shot", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--config")
    p.add_argument("--calibration")
    p.add_argument("--send", action="store_true")
    p.add_argument("--host")
    p.add_argument("--port", type=int)
    args = p.parse_args()
    table, physics, _, _ = load_config(args.config)
    state = State.from_dict(json.loads(Path(args.state).read_text(encoding="utf-8-sig")))
    shot = Shot(**json.loads(Path(args.shot).read_text(encoding="utf-8-sig")))
    calibration = (
        ActuatorCalibration(**json.loads(Path(args.calibration).read_text(encoding="utf-8-sig")))
        if args.calibration
        else ActuatorCalibration()
    )
    command = prepare(state, shot, table, physics, calibration)
    write_json(args.out, command)
    if args.send:
        if not args.host or not args.port:
            p.error("--send requires --host and --port")
        print(json.dumps(execute(command, JsonTcpTransport(args.host, args.port))))


if __name__ == "__main__":
    main()
