"""One source of table geometry for simulation and ball-position validation.

The ball-centre rectangle inset by R is only a sufficient interior bound. The
rounded pocket mouths contain valid centres outside that rectangle. Coordinates
are validated against pooltool 0.6.0's actual segments and capture circles.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

POSITION_TOLERANCE_M = 1e-4


@lru_cache(maxsize=64)
def make_pooltool_table(table):
    from .physics import import_pooltool

    pt = import_pooltool()
    from pooltool.objects.table.specs import SnookerTableSpecs

    specs = SnookerTableSpecs(
        l=table.length,
        w=table.width,
        cushion_height=table.cushion_height,
        corner_pocket_width=table.corner_pocket_width,
        side_pocket_width=table.side_pocket_width,
        corner_pocket_depth=table.corner_pocket_depth,
        side_pocket_depth=table.side_pocket_depth,
        corner_pocket_radius=table.corner_pocket_radius,
        side_pocket_radius=table.side_pocket_radius,
        corner_jaw_radius=table.corner_jaw_radius,
        side_jaw_radius=table.side_jaw_radius,
        corner_pocket_angle=table.corner_pocket_angle,
        side_pocket_angle=table.side_pocket_angle,
    )
    return pt.Table.from_table_specs(specs)


@dataclass(frozen=True)
class BoundaryGeometry:
    starts: np.ndarray
    axes: np.ndarray
    lengths_squared: np.ndarray
    inward_normals: np.ndarray
    line_ids: tuple[str, ...]
    jaw_centres: np.ndarray
    jaw_radii: np.ndarray
    jaw_ids: tuple[str, ...]
    pocket_centres: np.ndarray
    pocket_radii: np.ndarray
    pocket_ids: tuple[str, ...]


@lru_cache(maxsize=64)
def boundary_geometry(table):
    physical = make_pooltool_table(table)
    linear = tuple(physical.cushion_segments.linear.values())
    circular = tuple(physical.cushion_segments.circular.values())
    pockets = tuple(physical.pockets.values())
    starts = np.asarray([c.p1[:2] for c in linear])
    axes = np.asarray([c.p2[:2] - c.p1[:2] for c in linear])
    lengths = np.einsum("ij,ij->i", axes, axes)
    normals = np.column_stack((-axes[:, 1], axes[:, 0])) / np.sqrt(lengths)[:, None]
    reference = np.asarray((table.width / 2, table.length / 2))
    direction = np.einsum("ij,ij->i", reference - starts, normals)
    normals *= np.where(direction >= 0, 1, -1)[:, None]
    return BoundaryGeometry(
        starts,
        axes,
        lengths,
        normals,
        tuple(c.id for c in linear),
        np.asarray([c.center[:2] for c in circular]),
        np.asarray([c.radius for c in circular]),
        tuple(c.id for c in circular),
        np.asarray([p.center[:2] for p in pockets]),
        np.asarray([p.radius for p in pockets]),
        tuple(p.id for p in pockets),
    )


def ball_position_issue(xy, table, radius, tolerance=POSITION_TOLERANCE_M):
    point = np.asarray(xy, dtype=float)
    if point.shape != (2,) or not np.isfinite(point).all():
        return "non-finite or malformed coordinates"
    x, y = point
    if not supported_footprint(point, table, tolerance):
        return "outside the table footprint and pocket approaches"
    # Far from every pocket and cushion, no boundary object can intersect a ball.
    margin = max(radius, table.corner_pocket_radius, table.side_pocket_radius)
    if margin <= x <= table.width - margin and margin <= y <= table.length - margin:
        return None
    geometry = boundary_geometry(table)
    delta = point - geometry.starts
    projection = np.einsum("ij,ij->i", delta, geometry.axes) / geometry.lengths_squared
    closest = geometry.starts + np.clip(projection, 0, 1)[:, None] * geometry.axes
    distances = np.linalg.norm(point - closest, axis=1)
    intersections = np.flatnonzero(distances < radius - tolerance)
    if len(intersections):
        i = int(intersections[0])
        return f"intersects cushion {geometry.line_ids[i]} by {radius - distances[i]:.9g} m"
    signed = np.einsum("ij,ij->i", delta, geometry.inward_normals)
    behind = np.flatnonzero((projection >= 0) & (projection <= 1) & (signed < -tolerance))
    if len(behind):
        return f"behind cushion {geometry.line_ids[int(behind[0])]}"
    gaps = np.linalg.norm(point - geometry.jaw_centres, axis=1) - geometry.jaw_radii
    intersections = np.flatnonzero(gaps < radius - tolerance)
    if len(intersections):
        i = int(intersections[0])
        return f"intersects pocket jaw {geometry.jaw_ids[i]} by {radius - gaps[i]:.9g} m"
    captures = np.flatnonzero(
        np.linalg.norm(point - geometry.pocket_centres, axis=1) < geometry.pocket_radii - tolerance
    )
    if len(captures):
        return f"inside pocket capture region {geometry.pocket_ids[int(captures[0])]} but not marked pocketed"
    return None


def supported_footprint(point, table, tolerance=POSITION_TOLERANCE_M):
    """Nominal bed plus the supported approaches between the jaws of each mouth.

    A pocket opening interrupts the rectangular cushion nose. Its supported slate
    extends past x=0/width (and at corners y=0/length) toward the capture centre.
    This envelope is only a broad phase: all line, jaw and capture exclusions in
    ball_position_issue still apply. It neither moves a ball nor declares a pot.
    """
    x, y = point
    if -tolerance <= x <= table.width + tolerance and -tolerance <= y <= table.length + tolerance:
        return True
    physical = make_pooltool_table(table)
    for pocket in physical.pockets.values():
        cx, cy = pocket.center[:2]
        tx, ty = np.clip(cx, 0, table.width), np.clip(cy, 0, table.length)
        if pocket.id in {"lc", "rc"}:
            half = table.side_pocket_width / 2 + table.side_jaw_radius
            bounds = (min(cx, tx), max(cx, tx), cy - half, cy + half)
        else:
            half = table.corner_pocket_width + table.corner_jaw_radius
            bounds = (min(cx, tx), max(cx, tx), min(cy, ty), max(cy, ty))
            # The corner approach joins the adjoining bed along either axis.
            bounds = (
                bounds[0] if cx < 0 else table.width - half,
                half if cx < 0 else bounds[1],
                bounds[2] if cy < 0 else table.length - half,
                half if cy < 0 else bounds[3],
            )
        left, right, bottom, top = bounds
        if (
            left - tolerance <= x <= right + tolerance
            and bottom - tolerance <= y <= top + tolerance
        ):
            return True
    return False


def ball_position_allowed(xy, table, radius):
    return ball_position_issue(xy, table, radius) is None


def render_geometry(table):
    physical = make_pooltool_table(table)
    return {
        "linear": [
            {"id": c.id, "p1": c.p1[:2].tolist(), "p2": c.p2[:2].tolist()}
            for c in physical.cushion_segments.linear.values()
        ],
        "circular": [
            {"id": c.id, "center": c.center[:2].tolist(), "radius": float(c.radius)}
            for c in physical.cushion_segments.circular.values()
        ],
        "pockets": [
            {"id": p.id, "center": p.center[:2].tolist(), "radius": float(p.radius)}
            for p in physical.pockets.values()
        ],
        "slate_triangles": slate_triangles(table),
    }


@lru_cache(maxsize=64)
def slate_triangles(table):
    """Triangulate the visible slate around physical pocket capture boundaries."""
    import math

    from scipy.spatial import Delaunay

    pockets = make_pooltool_table(table).pockets.values()
    points = [
        (x, y) for x in np.linspace(0, table.width, 13) for y in np.linspace(0, table.length, 25)
    ]
    for pocket in pockets:
        cx, cy = pocket.center[:2]
        r = pocket.radius
        for a in np.linspace(0, 2 * math.pi, 129)[:-1]:
            x, y = cx + r * math.cos(a), cy + r * math.sin(a)
            if 0 <= x <= table.width and 0 <= y <= table.length:
                points.append((x, y))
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
    points = np.asarray(
        [
            v
            for v in points
            if all(np.linalg.norm(v - p.center[:2]) >= p.radius - 1e-7 for p in pockets)
        ]
    )
    result = []
    for indices in Delaunay(points).simplices:
        xy = points[indices]
        probes = np.vstack((xy.mean(0), (xy + np.roll(xy, 1, axis=0)) / 2))
        if any(
            np.any(np.linalg.norm(probes - p.center[:2], axis=1) < p.radius - 0.00005)
            for p in pockets
        ):
            continue
        result.append(xy.tolist())
    return result
