"""Optional full 3D rigid-body backend: finite slate, jaw solids and pocket liners.

Contact coefficients require backend-specific calibration. This does not assert
that a generic engine or an unmeasured pocket mesh reproduces a particular table.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from functools import lru_cache

import numpy as np
from scipy.spatial import Delaunay

from .cueing import cue_axis
from .model import Outcome
from .table_geometry import render_geometry


def _numbers(values):
    return " ".join(format(float(x), ".10g") for x in values)


def build_xml(table, physics, balls):
    root = ET.Element("mujoco", model="snooker_3d")
    ET.SubElement(root, "compiler", angle="radian", autolimits="true")
    ET.SubElement(
        root,
        "option",
        timestep=str(physics.timestep_3d),
        gravity=f"0 0 {-physics.gravity}",
        integrator="implicitfast",
        iterations="80",
        tolerance="1e-10",
    )
    defaults = ET.SubElement(root, "default")
    ET.SubElement(
        defaults,
        "geom",
        condim="6",
        friction=f"{physics.sliding_friction} {physics.spin_friction * physics.radius * 0.02} {physics.rolling_friction * physics.radius}",
        solref="-2000000 -1000",
        solimp=".95 .99 .001",
        margin="0",
    )
    assets = ET.SubElement(root, "asset")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(
        world,
        "light",
        pos=f"{table.width / 2} {table.length / 2} 4",
        dir="0 0 -1",
        diffuse=".9 .9 .9",
    )
    geom = render_geometry(table)
    pockets = geom["pockets"]
    points = []
    for x in np.linspace(0, table.width, 13):
        for y in np.linspace(0, table.length, 25):
            points.append((x, y))
    for pocket in pockets:
        cx, cy = pocket["center"]
        r = pocket["radius"]
        for a in np.linspace(0, 2 * math.pi, 129)[:-1]:
            x, y = cx + r * math.cos(a), cy + r * math.sin(a)
            if 0 <= x <= table.width and 0 <= y <= table.length:
                points.append((x, y))
        # Exact intersections with the rectangular slate boundary.
        for x in (0, table.width):
            d = r * r - (x - cx) ** 2
            if d >= 0:
                for y in (cy - math.sqrt(d), cy + math.sqrt(d)):
                    if 0 <= y <= table.length:
                        points.append((x, y))
        for y in (0, table.length):
            d = r * r - (y - cy) ** 2
            if d >= 0:
                for x in (cx - math.sqrt(d), cx + math.sqrt(d)):
                    if 0 <= x <= table.width:
                        points.append((x, y))
    points = np.unique(np.round(points, 10), axis=0)
    points = np.array(
        [
            p
            for p in points
            if all(np.linalg.norm(p - np.array(q["center"])) >= q["radius"] - 1e-7 for q in pockets)
        ]
    )
    triangles = Delaunay(points).simplices
    for index, ix in enumerate(triangles):
        xy = points[ix]
        probes = np.vstack((xy.mean(0), (xy + np.roll(xy, 1, axis=0)) / 2))
        if any(
            np.any(np.linalg.norm(probes - np.array(p["center"]), axis=1) < p["radius"] - 0.00005)
            for p in pockets
        ):
            continue
        vertices = np.vstack(
            (np.column_stack((xy, np.zeros(3))), np.column_stack((xy, np.full(3, -0.035))))
        )
        name = f"slate_{index}"
        ET.SubElement(assets, "mesh", name=name, vertex=_numbers(vertices.reshape(-1)))
        ET.SubElement(
            world, "geom", name=name, type="mesh", mesh=name, rgba=".08 .30 .18 1", group="0"
        )
    e = physics.cushion_restitution
    zeta = -math.log(max(0.01, e)) / math.sqrt(math.pi**2 + math.log(max(0.01, e)) ** 2)
    cushion_ref = f"-2000000 {-2 * zeta * math.sqrt(2000000)}"
    for segment in geom["linear"]:
        a, b = np.array(segment["p1"]), np.array(segment["p2"])
        axis = b - a
        length = np.linalg.norm(axis)
        inward = np.array((-axis[1], axis[0])) / length
        if inward @ (np.array((table.width / 2, table.length / 2)) - (a + b) / 2) < 0:
            inward = -inward
        position = (a + b) / 2 - 0.035 * inward
        ET.SubElement(
            world,
            "geom",
            name="rail_" + segment["id"],
            type="box",
            pos=_numbers((*position, table.cushion_height / 2)),
            size=_numbers((length / 2, 0.035, table.cushion_height / 2)),
            euler=f"0 0 {math.atan2(axis[1], axis[0])}",
            friction=f"{physics.cushion_friction} .0001 .0001",
            solref=cushion_ref,
            rgba=".12 .38 .23 1",
        )
    for jaw in geom["circular"]:
        ET.SubElement(
            world,
            "geom",
            name="jaw_" + jaw["id"],
            type="cylinder",
            pos=_numbers((*jaw["center"], table.cushion_height / 2)),
            size=_numbers((jaw["radius"], table.cushion_height / 2)),
            solref=cushion_ref,
            rgba=".12 .38 .23 1",
        )
    for pocket in pockets:
        cx, cy = pocket["center"]
        radius = pocket["radius"]
        depth = 0.18
        for k in range(32):
            a, b = 2 * math.pi * k / 32, 2 * math.pi * (k + 1) / 32
            vertices = []
            for z, r in ((-0.01, radius), (-depth, 0.72 * radius)):
                for rr in (r, r + 0.018):
                    for angle in (a, b):
                        vertices.append((cx + rr * math.cos(angle), cy + rr * math.sin(angle), z))
            name = f"liner_{pocket['id']}_{k}"
            ET.SubElement(
                assets, "mesh", name=name, vertex=_numbers(np.array(vertices).reshape(-1))
            )
            ET.SubElement(
                world,
                "geom",
                name=name,
                type="mesh",
                mesh=name,
                solref="-100000 -1200",
                friction=".35 .01 .01",
                rgba=".12 .09 .07 1",
            )
        ET.SubElement(
            world,
            "geom",
            name="net_" + pocket["id"],
            type="cylinder",
            pos=_numbers((cx, cy, -depth - 0.01)),
            size=_numbers((radius * 0.8, 0.01)),
            solref="-10000 -2000",
            friction=".7 .03 .03",
            rgba=".05 .05 .05 1",
        )
    colours = {
        "white": (0.98, 0.98, 0.93, 1),
        "red": (0.75, 0.04, 0.04, 1),
        "yellow": (0.95, 0.78, 0.03, 1),
        "green": (0.05, 0.5, 0.12, 1),
        "brown": (0.4, 0.18, 0.06, 1),
        "blue": (0.04, 0.2, 0.8, 1),
        "pink": (0.95, 0.4, 0.6, 1),
        "black": (0.025, 0.025, 0.025, 1),
    }
    for identity, colour in balls:
        v = physics.variation(identity)
        r = physics.radius * v.radius_scale
        m = physics.mass * v.mass_scale
        body = ET.SubElement(
            world, "body", name="ball_" + identity, pos=f"{table.width / 2} {table.length / 2} {r}"
        )
        ET.SubElement(body, "freejoint", name="joint_" + identity)
        be = physics.ball_restitution
        bz = -math.log(max(0.01, be)) / math.sqrt(math.pi**2 + math.log(max(0.01, be)) ** 2)
        ET.SubElement(
            body,
            "geom",
            name="ball_" + identity,
            type="sphere",
            size=str(r),
            mass=str(m),
            rgba=_numbers(colours[colour]),
            friction=f"{physics.ball_friction * v.friction_scale} .00001 .00001",
            solref=f"-2000000 {-2 * bz * math.sqrt(2000000)}",
        )
    cue = ET.SubElement(world, "body", name="cue_body", pos="0 0 1", gravcomp="1")
    ET.SubElement(cue, "freejoint", name="cue_joint")
    ET.SubElement(
        cue,
        "geom",
        name="cue_shaft",
        type="capsule",
        fromto=f"{-physics.cue_length} 0 0 -.01 0 0",
        size=str(physics.cue_shaft_radius),
        mass=str(physics.cue_mass * 0.9),
        rgba=".65 .4 .15 1",
        solref="-3000000 -1200",
    )
    ET.SubElement(
        cue,
        "geom",
        name="cue_tip",
        type="sphere",
        size=str(physics.cue_shaft_radius),
        mass=str(physics.cue_mass * 0.1),
        friction=".7 .001 .001",
        rgba=".2 .5 .7 1",
        solref="-3000000 -800",
    )
    return ET.tostring(root, encoding="unicode")


@lru_cache(maxsize=16)
def _model(table, physics, signature):
    try:
        import mujoco
    except ImportError as error:
        raise RuntimeError("Install the physics3d extra to use the MuJoCo backend") from error
    return mujoco.MjModel.from_xml_string(build_xml(table, physics, signature))


class MuJoCoSimulator:
    def __init__(self, table, physics):
        self.table, self.physics = table, physics

    def simulate(self, state, shot, trajectories=False, trajectory_dt=0.025):
        import mujoco

        p = self.physics
        t = self.table
        model = _model(t, p, tuple((b.id, b.colour) for b in state.balls))
        data = mujoco.MjData(model)
        addresses = {}
        body_ids = {}
        geom_ids = {}
        for b in state.balls:
            j = model.joint("joint_" + b.id).id
            qa = int(model.jnt_qposadr[j])
            va = int(model.jnt_dofadr[j])
            data.qpos[qa : qa + 3] = (b.x, b.y, p.radius * p.variation(b.id).radius_scale)
            data.qpos[qa + 3 : qa + 7] = (1, 0, 0, 0)
            addresses[b.id] = (qa, va)
            body_ids[b.id] = model.body("ball_" + b.id).id
            geom_ids[model.geom("ball_" + b.id).id] = b.id
        tip, backward = cue_axis(state, shot, p)
        forward = -backward
        j = model.joint("cue_joint").id
        cqa = int(model.jnt_qposadr[j])
        cva = int(model.jnt_dofadr[j])
        data.qpos[cqa : cqa + 3] = tip - forward * (p.cue_shaft_radius + 2e-5)
        phi, theta = np.radians((shot.phi_deg, shot.elevation_deg))
        data.qpos[cqa + 3 : cqa + 7] = (
            math.cos(phi / 2) * math.cos(theta / 2),
            -math.sin(phi / 2) * math.sin(theta / 2),
            math.cos(phi / 2) * math.sin(theta / 2),
            math.sin(phi / 2) * math.cos(theta / 2),
        )
        data.qvel[cva : cva + 3] = forward * shot.cue_speed_mps
        mujoco.mj_forward(model, data)
        paths = {b.id: [] for b in state.balls}
        xyz = {b.id: [] for b in state.balls}
        events = []
        first = ()
        potted = []
        off = []
        capture = {}
        settle = 0.0
        last_sample = -1.0
        tip_contacts = 0
        tip_active = False
        last_tip_end = -1.0
        object_during_tip = False
        body_touch = set()
        jumped = set()
        contact_prev = set()
        first_velocity = []
        first_omega = []
        pocket_geometry = render_geometry(t)["pockets"]
        surface = p.surface
        field_rng = np.random.default_rng(surface.seed)
        nap = np.array(
            (
                math.cos(math.radians(surface.nap_axis_deg)),
                math.sin(math.radians(surface.nap_axis_deg)),
            )
        )
        jump_crossings = []
        flight_origin = None
        previous_cue_xy = state.cue.xy.copy()

        def sample(force=False):
            nonlocal last_sample
            if not trajectories:
                return
            if not force and data.time - last_sample < trajectory_dt - 1e-12:
                return
            for b in state.balls:
                if b.id in potted or b.id in off:
                    continue
                qa, _ = addresses[b.id]
                v = data.qpos[qa : qa + 3]
                paths[b.id].append([float(data.time), float(v[0]), float(v[1])])
                xyz[b.id].append([float(data.time), *v.tolist()])
            last_sample = data.time

        sample(True)
        for _ in range(math.ceil(p.max_shot_seconds / p.timestep_3d)):
            velocity_before_step = data.qvel.copy()
            if data.time > 0.02:
                data.qvel[cva : cva + 6] = 0
                data.qpos[cqa : cqa + 3] = (-5, -5, 2)
            if surface.active:
                data.xfrc_applied[:] = 0
                for identity, (qa, va) in addresses.items():
                    v = data.qvel[va : va + 2]
                    speed = np.linalg.norm(v)
                    if speed > 1e-5:
                        unit = v / speed
                        accel = -p.rolling_friction * p.gravity * surface.nap_strength * (
                            nap - float(nap @ unit) * unit
                        ) - p.gravity * np.array((surface.tilt_x, surface.tilt_y))
                        data.xfrc_applied[body_ids[identity], :2] = (
                            model.body_mass[body_ids[identity]] * accel
                        )
                mujoco.mj_step1(model, data)
                for contact in data.contact[: data.ncon]:
                    a, b = int(contact.geom1), int(contact.geom2)
                    ia, ib = geom_ids.get(a), geom_ids.get(b)
                    name = model.geom(b if ia else a).name
                    if (ia or ib) and name.startswith("slate_"):
                        identity = ia or ib
                        qa, va = addresses[identity]
                        xy = data.qpos[qa : qa + 2]
                        v = data.qvel[va : va + 2]
                        speed = np.linalg.norm(v)
                        thermal = math.exp(
                            surface.temperature_coefficient * (surface.temperature_c - 20)
                            + surface.humidity_coefficient * (surface.humidity - 0.5)
                        )
                        rolling = sliding = thermal
                        if speed > 1e-8:
                            rolling *= 1 + surface.nap_strength * float(v / speed @ nap)
                        for patch in surface.patches:
                            weight = math.exp(
                                -0.5
                                * (np.linalg.norm(xy - np.array((patch.x, patch.y))) / patch.radius)
                                ** 2
                            )
                            rolling *= 1 + weight * (patch.rolling_scale - 1)
                            sliding *= 1 + weight * (patch.sliding_scale - 1)
                        contact.friction[:2] = p.sliding_friction * sliding
                        contact.friction[3:] = p.rolling_friction * p.radius * rolling
                    elif (
                        ia
                        and ib
                        and tuple(sorted((a, b))) not in contact_prev
                        and field_rng.random() < surface.kick_probability
                    ):
                        contact.friction[:2] *= surface.kick_friction_scale
                        events.append(
                            {"type": "bad_contact", "ids": [ia, ib], "time": float(data.time)}
                        )
                mujoco.mj_step2(model, data)
            else:
                mujoco.mj_step(model, data)
            current = set()
            tip_now = False
            event_now = False
            contacts = list(data.contact[: data.ncon])
            tip_now = any(
                (
                    geom_ids.get(int(c.geom1)) == "cue"
                    and model.geom(int(c.geom2)).name.startswith("cue_")
                )
                or (
                    geom_ids.get(int(c.geom2)) == "cue"
                    and model.geom(int(c.geom1)).name.startswith("cue_")
                )
                for c in contacts
            )
            for contact in contacts:
                a, b = int(contact.geom1), int(contact.geom2)
                ia, ib = geom_ids.get(a), geom_ids.get(b)
                na, nb = model.geom(a).name, model.geom(b).name
                pair = tuple(sorted((a, b)))
                current.add(pair)
                cue_contact = (
                    ia == "cue" and nb.startswith("cue_") or ib == "cue" and na.startswith("cue_")
                )
                if cue_contact:
                    tip_now = True
                if ia and ib and pair not in contact_prev:
                    ids = [ia, ib]
                    kinematics = {}
                    for identity in ids:
                        qa, va = addresses[identity]
                        kinematics[identity] = {
                            "position_m": data.qpos[qa:qa+3].tolist(),
                            "velocity_before_mps": velocity_before_step[va:va+3].tolist(),
                            "omega_before_rps": velocity_before_step[va+3:va+6].tolist(),
                            "velocity_after_mps": data.qvel[va:va+3].tolist(),
                            "omega_after_rps": data.qvel[va+3:va+6].tolist(),
                        }
                    events.append({"type": "ball_ball", "ids": ids, "time": float(data.time),
                                   "balls": kinematics, "sampling_dt": p.timestep_3d})
                    event_now = True
                    if "cue" in ids:
                        first_time = next(
                            (
                                e["time"]
                                for e in events
                                if e["type"] == "ball_ball" and "cue" in e["ids"]
                            ),
                            float(data.time),
                        )
                        if data.time - first_time <= p.timestep_3d * 1.01:
                            first = tuple(dict.fromkeys((*first, *(i for i in ids if i != "cue"))))
                    if "cue" in ids and tip_now:
                        object_during_tip = True
                elif ia or ib:
                    identity = ia or ib
                    name = nb if ia else na
                    if name.startswith("cue_") and identity != "cue":
                        body_touch.add(identity)
                    if pair not in contact_prev and (
                        name.startswith("rail_") or name.startswith("jaw_")
                    ):
                        events.append(
                            {
                                "type": "ball_linear_cushion"
                                if name.startswith("rail_")
                                else "ball_circular_cushion",
                                "ids": [identity, name.split("_", 1)[1]],
                                "time": float(data.time),
                            }
                        )
                        event_now = True
            if (
                tip_now
                and not tip_active
                and (last_tip_end < 0 or data.time - last_tip_end > 2 * p.timestep_3d)
            ):
                tip_contacts += 1
            if tip_active and not tip_now:
                last_tip_end = data.time
            tip_active = tip_now
            contact_prev = current
            _, cueva = addresses["cue"]
            if not first_velocity and np.linalg.norm(data.qvel[cueva : cueva + 3]) > 0.01:
                first_velocity = data.qvel[cueva : cueva + 3].tolist()
                first_omega = data.qvel[cueva + 3 : cueva + 6].tolist()
            cueqa, _ = addresses["cue"]
            cue_position = data.qpos[cueqa : cueqa + 3]
            if cue_position[2] > p.radius + 0.001 and flight_origin is None:
                flight_origin = previous_cue_xy.copy()
            if flight_origin is not None and cue_position[2] <= p.radius + 0.001:
                for crossing in jump_crossings:
                    if crossing.get("landing_xy") is None:
                        crossing.update(
                            landing_xy=cue_position[:2].tolist(),
                            landing_time=float(data.time),
                            object_landing_xy=data.qpos[
                                addresses[crossing["ball_id"]][0] : addresses[crossing["ball_id"]][
                                    0
                                ]
                                + 2
                            ].tolist(),
                        )
                flight_origin = None
            previous_cue_xy = cue_position[:2].copy()
            for b in state.balls:
                if b.id in potted or b.id in off:
                    continue
                qa, va = addresses[b.id]
                position = data.qpos[qa : qa + 3]
                speed = np.linalg.norm(data.qvel[va : va + 6])
                r = p.radius * p.variation(b.id).radius_scale
                if position[2] > 3 * r:
                    jumped.add(b.id)
                    if b.id == "cue":
                        for other, (oqa, _) in addresses.items():
                            if (
                                other != "cue"
                                and other not in set(potted) | set(off)
                                and np.linalg.norm(position[:2] - data.qpos[oqa : oqa + 2]) < 2 * r
                            ):
                                if not any(
                                    c["ball_id"] == other and c.get("landing_xy") is None
                                    for c in jump_crossings
                                ):
                                    jump_crossings.append(
                                        {
                                            "ball_id": other,
                                            "time": float(data.time),
                                            "entry_xy": (
                                                flight_origin
                                                if flight_origin is not None
                                                else state.cue.xy
                                            ).tolist(),
                                            "landing_xy": None,
                                        }
                                    )
                if position[2] < -0.12:
                    pocket = min(
                        pocket_geometry,
                        key=lambda q: np.linalg.norm(position[:2] - np.array(q["center"])),
                    )
                    inside = (
                        np.linalg.norm(position[:2] - np.array(pocket["center"]))
                        < pocket["radius"] + r
                    )
                    if inside and speed < 0.12:
                        capture[b.id] = capture.get(b.id, 0) + p.timestep_3d
                        if capture[b.id] > 0.05:
                            sample(True)
                            potted.append(b.id)
                            events.append(
                                {
                                    "type": "ball_pocket",
                                    "ids": [b.id, pocket["id"]],
                                    "time": float(data.time),
                                }
                            )
                    elif not inside:
                        sample(True)
                        off.append(b.id)
                        events.append(
                            {"type": "ball_off_table", "ids": [b.id], "time": float(data.time)}
                        )
                if b.id in potted or b.id in off:
                    data.qvel[va : va + 6] = 0
                    data.qpos[qa : qa + 3] = (-10 - len(potted) - len(off), -10, -2)
            moving = False
            for b in state.balls:
                if b.id in potted or b.id in off:
                    continue
                qa, va = addresses[b.id]
                moving |= (
                    np.linalg.norm(data.qvel[va : va + 2]) > 0.001
                    or abs(data.qvel[va + 2]) > max(0.002, 2 * p.gravity * p.timestep_3d)
                    or np.linalg.norm(data.qvel[va + 3 : va + 6]) > 0.03
                    or abs(data.qpos[qa + 2] - p.radius * p.variation(b.id).radius_scale) > 0.001
                )
            settle = 0 if moving or data.time < 0.1 else settle + p.timestep_3d
            sample(event_now)
            if settle > 0.15:
                break
        else:
            from .physics import SimulationFailure

            diagnostic = {
                i: {
                    "position": data.qpos[q : q + 3].round(6).tolist(),
                    "velocity": data.qvel[v : v + 6].round(6).tolist(),
                }
                for i, (q, v) in addresses.items()
                if i not in set(potted) | set(off)
            }
            raise SimulationFailure(
                f"3D simulation did not settle within its time budget: {diagnostic}"
            )
        sample(True)
        final = {
            b.id: tuple(float(v) for v in data.qpos[addresses[b.id][0] : addresses[b.id][0] + 2])
            for b in state.balls
            if b.id not in set(potted) | set(off)
        }
        fouls = tuple("cue_obstruction:ball:" + i for i in sorted(body_touch))
        facts = {
            "double_hit": tip_contacts > 1,
            "push_stroke": object_during_tip,
            "airborne_balls": sorted(jumped),
            "backend": "mujoco",
            "timestep": p.timestep_3d,
        }
        # Airborne motion alone is not a foul. A jump over an object ball is.
        if jump_crossings:
            from .jump_rules import illegal_crossings

            illegal = illegal_crossings(state, shot, jump_crossings, events, p.radius)
            facts["jump_over_balls"] = sorted({c["ball_id"] for c in jump_crossings})
            facts["jump_shot"] = bool(illegal)
            facts["illegal_jump_over_balls"] = list(illegal)
        return Outcome(
            final,
            tuple(potted),
            first,
            tuple(off),
            float(data.time),
            paths if trajectories else {},
            first_velocity,
            first_omega,
            events,
            [{"ball_id": i, "accepted": True} for i in potted],
            fouls,
            facts,
            xyz if trajectories else {},
        )
