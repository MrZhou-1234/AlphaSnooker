"""Optional small-step cloth fields using pooltool's collision resolvers.

This split integrator has a configurable time resolution; it is not an exact
event solver for spatially varying forces. Uniform cloth uses the exact backend.
"""

from __future__ import annotations

import math

import numpy as np


def simulate_field(system, engine, physics):
    from attrs import evolve
    from pooltool import constants
    from pooltool.events import EventType, null_event
    from pooltool.evolution.event_based.simulate import get_next_event
    from pooltool.objects.ball.datatypes import BallState
    from pooltool.physics.evolve import evolve_ball_motion

    f = physics.surface
    rng = np.random.default_rng(f.seed)
    bases = {i: b.params for i, b in system.balls.items()}
    nap = np.array((math.cos(math.radians(f.nap_axis_deg)), math.sin(math.radians(f.nap_axis_deg))))
    collisions = 0
    field_events = []
    system.reset_history()
    system._update_history(null_event(time=0))
    for _ in range(math.ceil(physics.max_shot_seconds / f.integration_dt) + physics.max_events + 1):
        for i, ball in system.balls.items():
            base = bases[i]
            xy = ball.state.rvw[0, :2]
            v = ball.state.rvw[1, :2]
            speed = np.linalg.norm(v)
            thermal = math.exp(
                f.temperature_coefficient * (f.temperature_c - 20)
                + f.humidity_coefficient * (f.humidity - 0.5)
            )
            rolling = sliding = thermal
            if speed > 1e-12:
                rolling *= 1 + f.nap_strength * float(v / speed @ nap)
            for patch in f.patches:
                weight = math.exp(
                    -0.5
                    * float(np.linalg.norm(xy - np.array((patch.x, patch.y))) / patch.radius) ** 2
                )
                rolling *= 1 + weight * (patch.rolling_scale - 1)
                sliding *= 1 + weight * (patch.sliding_scale - 1)
            ball.params = evolve(base, u_r=base.u_r * rolling, u_s=base.u_s * sliding)
        event = get_next_event(system)
        if not np.isfinite(event.time):
            break
        dt = min(f.integration_dt, max(0.0, float(event.time - system.t)))
        resolve = event.time <= system.t + dt + 1e-12
        for ball in system.balls.values():
            p = ball.params
            old = ball.state
            rvw, s = evolve_ball_motion(old.s, old.rvw, p.R, p.m, p.u_s, p.u_sp, p.u_r, p.g, dt)
            if old.s not in (constants.stationary, constants.pocketed):
                v = rvw[1, :2]
                speed = float(np.linalg.norm(v))
                if speed > 1e-9:
                    unit = v / speed
                    lateral = -p.u_r * p.g * f.nap_strength * (nap - float(nap @ unit) * unit)
                    slope = -(5 / 7) * p.g * np.array((f.tilt_x, f.tilt_y))
                    extra = lateral + slope
                    rvw[0, :2] += 0.5 * extra * dt**2
                    rvw[1, :2] += extra * dt
                    if s == constants.rolling:
                        rvw[2, :2] = (-rvw[1, 1] / p.R, rvw[1, 0] / p.R)
            # The event resolver, rather than the integrator, owns transition state changes.
            ball.state = BallState(rvw, old.s if resolve else s, system.t + dt)
        if resolve:
            if event.event_type == EventType.BALL_BALL and rng.random() < f.kick_probability:
                for i in event.ids:
                    b = system.balls[i]
                    b.params = evolve(b.params, u_b=min(1, b.params.u_b * f.kick_friction_scale))
                field_events.append(
                    {"type": "bad_contact", "ids": list(event.ids), "time": float(event.time)}
                )
            engine.resolver.resolve(system, event)
            system._update_history(event)
            collisions += 1
        else:
            system._update_history(null_event(time=system.t + dt))
        if collisions >= physics.max_events or system.t >= physics.max_shot_seconds:
            raise RuntimeError("Surface integration budget exceeded")
    for i, b in system.balls.items():
        b.params = bases[i]
    return field_events
