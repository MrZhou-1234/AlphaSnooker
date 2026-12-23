"""Visual rail deck only. Physical cushion and capture geometry is unchanged."""

import math

import numpy as np
from scipy.spatial import Delaunay


def _inside(points, polygon, include_boundary=True):
    """Vectorized even/odd test, including polygon edges."""
    points = np.atleast_2d(points)
    a = np.asarray(polygon)
    b = np.roll(a, -1, axis=0)
    x, y = points[:, 0, None], points[:, 1, None]
    dy = b[:, 1] - a[:, 1]
    crossing = ((a[:, 1] > y) != (b[:, 1] > y)) & (
        x < a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / np.where(abs(dy) > 1e-15, dy, 1)
    )
    edge = b - a
    delta = points[:, None, :] - a
    projection = np.clip(
        np.sum(delta * edge, axis=2) / np.maximum(np.sum(edge * edge, axis=1), 1e-20), 0, 1
    )
    boundary = np.linalg.norm(delta - projection[..., None] * edge, axis=2).min(axis=1) < 1e-8
    inside = np.sum(crossing, axis=1) % 2 == 1
    return (inside | boundary) if include_boundary else (inside & ~boundary)


def _triangles(polygon, holes=(), clip=None):
    """Conforming boundary samples, then reject triangles outside the surface."""
    lo, hi = np.min(polygon, axis=0), np.max(polygon, axis=0)
    holes = [
        h for h in holes if np.all(np.max(h, axis=0) >= lo) and np.all(np.min(h, axis=0) <= hi)
    ]
    outlines = [np.asarray(polygon)] + [np.asarray(h) for h in holes]
    if clip is not None:
        outlines.append(np.asarray(clip))
    points = [p for outline in outlines for p in outline]
    # Sample long straight edges as well as curves. Otherwise unconstrained
    # Delaunay diagonals can run from one pocket to the next across a small
    # concavity, leaving metre-long gaps when rejected by the inside test.
    for outline in outlines:
        for a, b in zip(outline, np.roll(outline, -1, axis=0)):
            count = max(1, math.ceil(float(np.linalg.norm(b - a)) / 0.02))
            points.extend(a + (b - a) * t for t in np.linspace(0, 1, count + 1)[1:-1])
    # Insert all polygon/hole intersections so Delaunay cannot leave long spikes
    # where an opening crosses a cushion or the edge of the cloth.
    for i, first in enumerate(outlines):
        a, ab = first, np.roll(first, -1, axis=0) - first
        for second in outlines[i + 1 :]:
            c, cd = second, np.roll(second, -1, axis=0) - second

            def cross(u, v):
                return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]

            den = cross(ab[:, None], cd[None])
            delta = c[None] - a[:, None]
            valid = abs(den) > 1e-14
            denominator = np.where(valid, den, 1)
            t, u = cross(delta, cd[None]) / denominator, cross(delta, ab[:, None]) / denominator
            ii, jj = np.nonzero(valid & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1))
            points.extend(a[ii] + t[ii, jj, None] * ab[ii])
    points = np.unique(np.round(points, 10), axis=0)
    keep = _inside(points, polygon)
    if clip is not None:
        keep &= _inside(points, clip)
    for hole in holes:
        keep &= ~_inside(points, hole, include_boundary=False)
    points = points[keep]
    if len(points) < 3:
        return []
    triangles = points[Delaunay(points).simplices]
    probes = np.stack(
        (
            triangles.mean(1),
            (triangles[:, 0] + triangles[:, 1]) / 2,
            (triangles[:, 1] + triangles[:, 2]) / 2,
            (triangles[:, 2] + triangles[:, 0]) / 2,
        ),
        axis=1,
    )
    valid = _inside(probes.reshape(-1, 2), polygon).reshape(-1, 4).all(1)
    if clip is not None:
        valid &= _inside(probes.reshape(-1, 2), clip).reshape(-1, 4).all(1)
    for hole in holes:
        # Boundary edges belong to both surfaces; only the hole interior is void.
        valid &= ~_inside(probes.reshape(-1, 2), hole, include_boundary=False).reshape(-1, 4).any(1)
    return triangles[valid].tolist()


def _rounded_rect(x0, y0, x1, y1, r):
    result = []
    for x, y, start in (
        (x1 - r, y1 - r, 0),
        (x0 + r, y1 - r, 90),
        (x0 + r, y0 + r, 180),
        (x1 - r, y0 + r, 270),
    ):
        result.extend(
            (x + r * math.cos(a), y + r * math.sin(a))
            for a in np.radians(np.linspace(start, start + 90, 13))
        )
    return result


def _largest_surface(triangles):
    """Remove hidden facing remnants disconnected by the pocket opening."""
    vertices = [{tuple(np.round(p, 8)) for p in tri} for tri in triangles]
    edges = {}
    for i, triangle in enumerate(triangles):
        keys = [tuple(np.round(p, 8)) for p in triangle]
        for a, b in zip(keys, keys[1:] + keys[:1]):
            edges.setdefault(tuple(sorted((a, b))), []).append(i)
    adjacent = [set() for _ in triangles]
    for indices in edges.values():
        for i in indices:
            adjacent[i].update(indices)
    unused, groups = set(range(len(vertices))), []
    while unused:
        start = unused.pop()
        group, todo = {start}, [start]
        while todo:
            for neighbor in adjacent[todo.pop()] & unused:
                unused.remove(neighbor)
                group.add(neighbor)
                todo.append(neighbor)
        groups.append(group)
    if not groups:
        return []

    def area(group):
        tri = np.asarray([triangles[i] for i in group])
        a, b = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        return np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum()

    return [triangles[i] for i in sorted(max(groups, key=area))]


def _jaw_end(point, geometry):
    point = np.asarray(point)
    jaw = min(
        geometry["circular"], key=lambda j: abs(np.linalg.norm(point - j["center"]) - j["radius"])
    )
    center, radius = np.asarray(jaw["center"]), jaw["radius"]
    candidates = []
    for line in geometry["linear"]:
        for p, other in ((line["p1"], line["p2"]), (line["p2"], line["p1"])):
            p = np.asarray(p)
            if np.linalg.norm(p - point) > 1e-6 and abs(np.linalg.norm(p - center) - radius) < 1e-6:
                candidates.append((p, np.asarray(other)))
    tangent, end = candidates[0]
    start = math.atan2(*(point - center)[::-1])
    finish = math.atan2(*(tangent - center)[::-1])
    span = (finish - start + math.pi) % (2 * math.pi) - math.pi
    arc = [
        center + radius * np.array((math.cos(a), math.sin(a)))
        for a in np.linspace(start, start + span, 49)
    ]
    return arc + [end]


def pocket_surfaces(table, geometry):
    """Visible cloth, six continuous cushion tops and recessed leather openings.

    Collision circles are implicit geometric helpers, not visible cylinders. The
    reachable front of every hole stays on the original capture circle; the rear
    of corner pockets is narrowed behind the jaws where balls cannot approach.
    Works on old recorded geometry too, without importing pooltool or torch.
    """
    w, length, border, depth = table.width, table.length, 0.14, 0.055
    holes = []
    for pocket in geometry["pockets"]:
        cx, cy = pocket["center"]
        r = pocket["radius"]
        if pocket["id"] in {"lc", "rc"}:
            inward = 1 if cx < w / 2 else -1
            # Exact forward capture semicircle, a recessed rounded rear throat.
            front = [
                [cx + inward * r * math.cos(a), cy + r * math.sin(a)]
                for a in np.linspace(-math.pi / 2, math.pi / 2, 65)
            ]
            rear = [
                [cx + inward * 0.065 * math.cos(a), cy + r * math.sin(a)]
                for a in np.linspace(math.pi / 2, 3 * math.pi / 2, 65)
            ]
            outline = front + rear[1:-1]
        else:
            # At a corner the two inward axes are at +/-45 degrees, regardless
            # of table aspect ratio; keep the original exposed arc between them.
            sx, sy = (1 if cx < w / 2 else -1), (1 if cy < length / 2 else -1)
            direction = math.atan2(sy, sx)
            # Span the opening between the two rounded jaws. Preserve the
            # original outline on recordings with a larger capture circle.
            half_arc = max(math.radians(36), math.asin(min(1., table.corner_pocket_width / (2*r))))
            angles = np.linspace(direction - half_arc, direction + half_arc, 73)
            front = np.array([[cx + r * math.cos(a), cy + r * math.sin(a)] for a in angles])
            a, b = front[-1], front[0]
            back = np.array((cx - sx * 0.035, cy - sy * 0.035))

            # Two cubic curves join the capture arc to a smooth, compact back.
            def curve(p0, p1, p2, p3):
                return [
                    (1 - t) ** 3 * p0
                    + 3 * (1 - t) ** 2 * t * p1
                    + 3 * (1 - t) * t * t * p2
                    + t**3 * p3
                    for t in np.linspace(0, 1, 49)
                ]

            tangent = np.array((-sy, sx)) * min(0.045, r / 2)
            offset = np.array((sx, sy)) * min(0.055, r / 2)
            rear = curve(a, a - offset, back + tangent, back)
            rear += curve(back, back - tangent, b - offset, b)[1:]
            outline = [p.tolist() for p in front] + [p.tolist() for p in rear[1:-1]]
        holes.append({"id": pocket["id"], "outline": outline, "entry_count": len(front)})
    cutouts = [h["outline"] for h in holes]
    cushions = []
    for line in geometry["linear"]:
        a, b = np.array(line["p1"]), np.array(line["p2"])
        if np.linalg.norm(b - a) < 0.5:
            continue
        axis = (b - a) / np.linalg.norm(b - a)
        normal = np.array((-axis[1], axis[0]))
        if normal @ (np.array((w / 2, length / 2)) - (a + b) / 2) > 0:
            normal *= -1
        front = _jaw_end(a, geometry)[::-1] + _jaw_end(b, geometry)
        back = [p + normal * (depth - float((p - a) @ normal)) for p in (front[-1], front[0])]
        polygon = [p.tolist() for p in front + back]
        tops = _largest_surface(_triangles(polygon, cutouts))
        tri = np.asarray(tops)

        def on_top(point):
            delta = point - tri
            edge = np.roll(tri, -1, axis=1) - tri
            signs = edge[:, :, 0] * delta[:, :, 1] - edge[:, :, 1] * delta[:, :, 0]
            return np.any(np.all(signs >= -1e-9, axis=1) | np.all(signs <= 1e-9, axis=1))

        faces = []
        for p, q in zip(front, front[1:]):
            # Only physical surfaces outside the visible void are exposed.
            if on_top((p + q) / 2) and not any(_inside([(p + q) / 2], h)[0] for h in cutouts):
                faces.append([p.tolist(), q.tolist()])
        cushions.append({"id": line["id"], "triangles": tops, "faces": faces})
    outer = _rounded_rect(-border, -border, w + border, length + border, 0.105)
    inner = [
        [-depth, -depth],
        [w + depth, -depth],
        [w + depth, length + depth],
        [-depth, length + depth],
    ]
    cloth = _triangles(inner, cutouts)
    deck = _triangles(outer, [inner, *cutouts])
    leather = []
    for hole in holes:
        pocket = next(p for p in geometry["pockets"] if p["id"] == hole["id"])
        cx, cy = pocket["center"]
        if hole["id"] in {"lc", "rc"}:
            bounds = (
                (-border, cy - 0.08, -0.018, cy + 0.08)
                if cx < w / 2
                else (w + 0.018, cy - 0.08, w + border, cy + 0.08)
            )
        else:
            bounds = (
                -border if cx < w / 2 else w - 0.10,
                -border if cy < length / 2 else length - 0.10,
                0.10 if cx < w / 2 else w + border,
                0.10 if cy < length / 2 else length + border,
            )
        plate = _rounded_rect(*bounds, 0.025)
        leather.append(
            {"id": hole["id"], "triangles": _triangles(plate, [inner, *cutouts], clip=outer)}
        )
    return {
        "version": 2,
        "cloth": cloth,
        "deck": deck,
        "cushions": cushions,
        "pockets": holes,
        "leather": leather,
        "border": border,
    }


def rail_deck(table, geometry):
    # The decorative outer cabinet is lower than the collision rail top. Its
    # wider back gives the corner liners a supported, flush mounting surface.
    w, length, border, rounding = table.width, table.length, 0.18, 0.09
    points = [
        (x, y)
        for x in np.linspace(-border, w + border, 43)
        for y in np.linspace(-border, length + border, 73)
    ]
    for pocket in geometry["pockets"]:
        cx, cy = pocket["center"]
        for angle in np.linspace(0, 2 * math.pi, 161)[:-1]:
            for offset in (0, 0.002):
                points.append(
                    (
                        cx + (pocket["radius"] + offset) * math.cos(angle),
                        cy + (pocket["radius"] + offset) * math.sin(angle),
                    )
                )
    for x in (0, w):
        points.extend((x, y) for y in np.linspace(-border, length + border, 101))
    for y in (0, length):
        points.extend((x, y) for x in np.linspace(-border, w + border, 65))
    for cx in (-border + rounding, w + border - rounding):
        for cy in (-border + rounding, length + border - rounding):
            points.extend(
                (cx + rounding * math.cos(a), cy + rounding * math.sin(a))
                for a in np.linspace(0, 2 * math.pi, 65)
            )

    def inside(p, tolerance=1e-8):
        x, y = p
        if (
            x < -border - tolerance
            or x > w + border + tolerance
            or y < -border - tolerance
            or y > length + border + tolerance
        ):
            return False
        if tolerance < x < w - tolerance and tolerance < y < length - tolerance:
            return False
        cx = np.clip(x, -border + rounding, w + border - rounding)
        cy = np.clip(y, -border + rounding, length + border - rounding)
        if math.hypot(x - cx, y - cy) > rounding + tolerance:
            return False
        return all(
            math.hypot(x - p["center"][0], y - p["center"][1]) >= p["radius"] - tolerance
            for p in geometry["pockets"]
        )

    points = np.unique(np.round([p for p in points if inside(p)], 10), axis=0)
    triangles = []
    for indices in Delaunay(points).simplices:
        tri = points[indices]
        probes = np.vstack((tri.mean(0), (tri + np.roll(tri, 1, axis=0)) / 2))
        if all(inside(p, 0.00005) for p in probes):
            triangles.append(tri.tolist())
    return triangles
