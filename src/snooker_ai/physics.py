from __future__ import annotations

import importlib
import os
import threading
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .cueing import ExecutionBlocked, assess_cueing, require_executable
from .model import Outcome, PhysicsConfig, Shot, State, TableConfig
from .pockets import ShelfPocketResolver
from .table_geometry import ball_position_issue, make_pooltool_table

_IMPORT_LOCK = threading.Lock()


def import_pooltool():
    # pooltool 0.6 creates configuration directories while importing. Keep those
    # inside the working directory, without changing HOME/USERPROFILE or user config.
    with _IMPORT_LOCK:
        runtime = Path.cwd() / "work" / ".snooker-cache" / str(os.getpid())
        runtime.mkdir(parents=True, exist_ok=True)
        with patch.object(Path, "home", return_value=runtime):
            pt = importlib.import_module("pooltool")
        if pt.__version__ != "0.6.0":
            raise RuntimeError(f"Expected pooltool-billiards 0.6.0, got {pt.__version__}")
        return pt


class SimulationFailure(RuntimeError):
    pass


def describe_collision(event, table, rejected):
    """Keep contact kinematics for route checks, without changing the resolver."""
    kind, ids = str(event.event_type), list(event.ids)
    record = {"type": "pocket_rejection"
              if "ball_pocket" in kind and (*ids, float(event.time)) in rejected else kind,
              "ids": ids, "time": float(event.time)}
    if "ball_ball" in kind:
        record["balls"] = {}
        for agent in event.agents:
            initial, final = agent.initial, agent.final
            if initial is None or not hasattr(initial, "state"):
                continue
            rvw = initial.state.rvw
            info = {"position_m": rvw[0].tolist(), "velocity_before_mps": rvw[1].tolist(),
                    "omega_before_rps": rvw[2].tolist()}
            if final is not None and hasattr(final, "state"):
                info["velocity_after_mps"] = final.state.rvw[1].tolist()
                info["omega_after_rps"] = final.state.rvw[2].tolist()
            record["balls"][initial.id] = info
        return record
    if "cushion" not in kind or not event.agents or event.agents[0].initial is None:
        return record
    initial = event.agents[0].initial.state.rvw
    record.update(position_m=initial[0, :2].tolist(), velocity_before_mps=initial[1, :2].tolist())
    final = event.agents[0].final
    if final is not None:
        record["velocity_after_mps"] = final.state.rvw[1, :2].tolist()
    if "linear_cushion" in kind:
        segment = table.cushion_segments.linear[ids[1]]
        ends = np.asarray((segment.p1[:2], segment.p2[:2]))
        for side, axis, coordinate in (("left", 0, 0), ("right", 0, table.w),
                                        ("bottom", 1, 0), ("top", 1, table.l)):
            if np.all(np.abs(ends[:, axis]-coordinate) < 1e-7):
                record["cushion_side"] = side
                break
    elif "circular_cushion" in kind:
        jaw = table.cushion_segments.circular[ids[1]]
        x, y = jaw.center[:2]
        side = "left" if x < 0 else "right" if x > table.w else "bottom" if y < 0 else "top"
        record["cushion_side"] = side
        corners = {k: pocket for k, pocket in table.pockets.items() if k in ("lb", "rb", "lt", "rt")}
        corner = min(corners, key=lambda k: np.linalg.norm(jaw.center[:2]-corners[k].center[:2]))
        if np.linalg.norm(jaw.center[:2]-corners[corner].center[:2]) < .3:
            record["cushion_corner"] = corner
    return record


def apply_placement(state: State, shot: Shot, table: TableConfig, physics: PhysicsConfig):
    if state.cue_in_hand:
        if shot.cue_position is None or (
            state.hand_area == "d" and not table.in_d(shot.cue_position)
        ):
            raise ValueError("In-hand stroke requires a cue_position inside the D")
        state = replace(
            state,
            balls=tuple(
                replace(b, x=shot.cue_position[0], y=shot.cue_position[1]) if b.id == "cue" else b
                for b in state.balls
            ),
            cue_in_hand=False,
        )
        state.validate(table, physics)
    elif shot.cue_position is not None:
        raise ValueError("Cannot move cue ball when it is not in hand")
    return state


class PooltoolSimulator:
    def __init__(self, table=TableConfig(), physics=PhysicsConfig()):
        self.table_config, self.physics = table, physics
        self.pt = import_pooltool()
        from pooltool.physics.engine import PhysicsEngine
        from pooltool.physics.resolve.ball_ball.friction import AverageBallBallFriction
        from pooltool.physics.resolve.resolver import default_resolver

        from .collision_compat import StableFrictionalInelastic

        self.table = make_pooltool_table(table).copy()
        resolver = default_resolver()
        # Unlike the default speed-dependent Alciatore model, this explicitly uses
        # BallParams.u_b, so calibrating ball_friction actually changes simulation.
        resolver.ball_ball = StableFrictionalInelastic(friction=AverageBallBallFriction())
        self.pocket_resolver = ShelfPocketResolver(table)
        resolver.ball_pocket = self.pocket_resolver
        self.engine = PhysicsEngine(resolver=resolver)
        self.calls = 0

    def simulate(
        self, state: State, shot: Shot, trajectories=False, execution=False, trajectory_dt=0.025
    ) -> Outcome:
        if shot.decision:
            from .rules import resolve_decision

            after = resolve_decision(state, shot.decision, self.table_config, self.physics)
            return Outcome(
                {b.id: (b.x, b.y) for b in after.balls},
                trajectories={b.id: [[0, b.x, b.y]] for b in after.balls} if trajectories else {},
            )
        shot.validate(self.physics)
        placed = apply_placement(state, shot, self.table_config, self.physics)
        if placed.referee_required:
            raise ValueError(f"Referee resolution required: {placed.referee_required}")
        if shot.target_id not in placed.legal_ids:
            raise ValueError("Shot must nominate a legal target")
        assessment = assess_cueing(placed, shot, self.table_config, self.physics)
        if execution and assessment.support_clearance_m < -1e-9:
            raise ExecutionBlocked(
                f"Cue support intersects {assessment.support_obstacle}; "
                "resample a physically executable stroke instead of assigning a foul"
            )
        if execution and assessment.ball_contacts:
            # Actual contact between the cue and other balls is a rules foul.
            return Outcome(
                {b.id: (b.x, b.y) for b in placed.balls},
                execution_fouls=tuple(
                    f"cue_obstruction:ball:{i}" for i in assessment.ball_contacts
                ),
                trajectories={b.id: [[0.0, b.x, b.y]] for b in placed.balls}
                if trajectories
                else {},
            )
        require_executable(placed, shot, self.table_config, self.physics, collision_only=execution)
        # Count only actual physics work. Decision/rules shortcuts above do not
        # consume the shared planning budget.
        from .planning_budget import consume_physics_call

        consume_physics_call()
        if self.physics.backend == "mujoco":
            from .mujoco_physics import MuJoCoSimulator

            self.calls += 1
            return MuJoCoSimulator(self.table_config, self.physics).simulate(
                placed, shot, trajectories, trajectory_dt
            )
        r = self.physics.radius
        touching = [
            b
            for b in placed.balls
            if b.id != "cue" and abs(np.linalg.norm(b.xy - placed.cue.xy) - 2 * r) < 1e-7
        ]
        engine_cue_xy = placed.cue.xy.copy()
        if touching:
            phi = np.radians(shot.phi_deg)
            direction = np.array((np.cos(phi), np.sin(phi)))
            if any(float(direction @ (b.xy - placed.cue.xy)) > 1e-9 for b in touching):
                return Outcome(
                    {b.id: (b.x, b.y) for b in placed.balls},
                    execution_fouls=("push_stroke",),
                    referee_facts={"push_stroke": True},
                    trajectories={b.id: [[0.0, b.x, b.y]] for b in placed.balls}
                    if trajectories
                    else {},
                )
            # Separate only the engine's contact root, by less than validation tolerance.
            engine_cue_xy = engine_cue_xy + 2e-8 * direction
        p = self.physics
        balls = {
            b.id: self.pt.Ball.create(
                b.id,
                xy=tuple(engine_cue_xy) if b.id == "cue" else (b.x, b.y),
                R=p.radius * p.variation(b.id).radius_scale,
                m=p.mass * p.variation(b.id).mass_scale,
                u_s=p.sliding_friction,
                u_r=p.rolling_friction,
                u_sp_proportionality=p.spin_friction,
                u_b=p.ball_friction * p.variation(b.id).friction_scale,
                e_b=p.ball_restitution,
                e_c=p.cushion_restitution,
                f_c=p.cushion_friction,
                g=p.gravity,
            )
            for b in placed.balls
        }
        from attrs import evolve
        from pooltool.objects.cue.datatypes import CueSpecs

        specs = evolve(
            CueSpecs.default(),
            M=p.cue_mass,
            end_mass=p.cue_end_mass,
            tip_radius=p.cue_tip_radius,
            length=p.cue_length,
            shaft_radius_at_tip=p.cue_shaft_radius,
            shaft_radius_at_butt=p.cue_butt_radius,
        )
        cue = self.pt.Cue(cue_ball_id="cue", specs=specs)
        cue.set_state(
            V0=shot.cue_speed_mps,
            phi=shot.phi_deg % 360,
            a=shot.side,
            b=shot.top,
            theta=shot.elevation_deg,
        )
        system = self.pt.System(cue=cue, table=self.table.copy(), balls=balls)
        self.pocket_resolver.interactions.clear()
        self.calls += 1
        field_events = []
        try:
            if p.surface.active:
                from .surface import simulate_field

                field_events = simulate_field(system, self.engine, p)
            else:
                self.pt.simulate(
                    system,
                    engine=self.engine,
                    inplace=True,
                    max_events=p.max_events,
                    t_final=p.max_shot_seconds,
                )
        except (ValueError, RuntimeError, ArithmeticError, AssertionError) as e:
            raise SimulationFailure(f"pooltool failed [{type(e).__name__}]: {e!r}") from e
        if (
            sum(e.event_type != self.pt.EventType.NONE for e in system.events) >= p.max_events
            or system.t >= p.max_shot_seconds
        ):
            raise SimulationFailure("Simulation budget exceeded; truncated shot rejected")
        if any(
            np.linalg.norm(b.state.rvw[1:]) > 1e-7
            for b in system.balls.values()
            if b.state.s != self.pt.constants.pocketed
        ):
            raise SimulationFailure("Simulation ended with moving balls")
        if any(not np.isfinite(b.state.rvw).all() for b in system.balls.values()):
            raise SimulationFailure("Non-finite simulated ball state")
        ev = self.pt.EventType
        potted = tuple(
            i for i, b in system.balls.items() if b.state.s == self.pt.constants.pocketed
        )
        pocket_events = [e for e in system.events if e.event_type == ev.BALL_POCKET]
        interactions = [
            dict(record, time=float(e.time))
            for e, record in zip(pocket_events, self.pocket_resolver.interactions, strict=True)
        ]
        rejected = {
            (e["ball_id"], e["pocket_id"], e["time"]) for e in interactions if not e["accepted"]
        }
        contacts = [e for e in system.events if e.event_type == ev.BALL_BALL and "cue" in e.ids]
        first = (
            tuple(
                dict.fromkeys(
                    i
                    for e in contacts
                    if abs(e.time - contacts[0].time) < 1e-8
                    for i in e.ids
                    if i != "cue"
                )
            )
            if contacts
            else ()
        )
        positions = {
            i: (float(b.xyz[0]), float(b.xyz[1]))
            for i, b in system.balls.items()
            if i not in potted
        }
        for i, xy in positions.items():
            issue = ball_position_issue(xy, self.table_config, p.radius, tolerance=1e-4)
            if issue:
                raise SimulationFailure(
                    f"Ball {i} stopped at x={xy[0]:.12g}, y={xy[1]:.12g}: {issue}"
                )
        initial = next(
            (s for s in system.balls["cue"].history if np.linalg.norm(s.rvw[1]) > 1e-8), None
        )
        paths = {}
        if trajectories:
            if not p.surface.active:
                self.pt.continuize(system, dt=trajectory_dt, inplace=True)
            for i, b in system.balls.items():
                samples = [
                    [float(s.t), float(s.rvw[0, 0]), float(s.rvw[0, 1])]
                    for s in b.history_cts
                    if s.s != self.pt.constants.pocketed
                ]
                samples.extend(
                    [float(s.t), float(s.rvw[0, 0]), float(s.rvw[0, 1])]
                    for s in b.history
                    if s.s != self.pt.constants.pocketed
                )
                for e in system.events:
                    if (
                        e.event_type == ev.BALL_POCKET
                        and e.ids[0] == i
                        and e.agents[0].initial is not None
                    ):
                        agent_initial = e.agents[0].initial
                        samples.append(
                            [
                                float(e.time),
                                float(agent_initial.state.rvw[0, 0]),
                                float(agent_initial.state.rvw[0, 1]),
                            ]
                        )
                paths[i] = [
                    v for _, v in sorted({round(row[0], 12): row for row in samples}.items())
                ]
        return Outcome(
            positions,
            potted,
            first,
            duration=float(system.t),
            trajectories=paths,
            initial_cue_velocity=initial.rvw[1].tolist() if initial else [],
            initial_cue_omega=initial.rvw[2].tolist() if initial else [],
            pocket_interactions=interactions,
            events=[
                describe_collision(e, self.table, rejected)
                for e in system.events
                if e.event_type
                in (ev.BALL_BALL, ev.BALL_LINEAR_CUSHION, ev.BALL_CIRCULAR_CUSHION, ev.BALL_POCKET)
            ]
            + field_events,
        )
