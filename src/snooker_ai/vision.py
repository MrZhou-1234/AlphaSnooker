"""Offline video and frame interface with metric calibration and identity tracking.

The default colour/circle detector is a configurable baseline. Real-table
accuracy requires camera and colour calibration, held-out recordings and review.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from .model import State, TableConfig, write_json


def _cv():
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError("Install snooker-ai[vision] for video detection") from error
    return cv2


def homography(image_xy, world_xy):
    image = np.asarray(image_xy, dtype=float)
    world = np.asarray(world_xy, dtype=float)
    if image.shape != world.shape or image.ndim != 2 or image.shape[1] != 2 or len(image) < 4:
        raise ValueError("At least four paired 2D points are required")
    if (
        not np.isfinite(image).all()
        or not np.isfinite(world).all()
        or any(np.linalg.norm(x - x.mean(0), axis=1).mean() < 1e-12 for x in (image, world))
    ):
        raise ValueError("Calibration points must be finite and distinct")

    def normalize(x):
        mean = x.mean(0)
        scale = np.sqrt(2) / np.linalg.norm(x - mean, axis=1).mean()
        matrix = np.array(((scale, 0, -scale * mean[0]), (0, scale, -scale * mean[1]), (0, 0, 1.0)))
        return np.column_stack((x, np.ones(len(x)))) @ matrix.T, matrix

    a, ta = normalize(image)
    b, tb = normalize(world)
    rows = []
    for (x, y, _), (u, v, _) in zip(a, b):
        rows.extend(
            ([-x, -y, -1, 0, 0, 0, u * x, u * y, u], [0, 0, 0, -x, -y, -1, v * x, v * y, v])
        )
    if np.linalg.matrix_rank(np.asarray(rows)) < 8:
        raise ValueError("Calibration points are degenerate")
    _, _, vh = np.linalg.svd(np.asarray(rows), full_matrices=True)
    h = np.linalg.inv(tb) @ vh[-1].reshape(3, 3) @ ta
    return h / (h[2, 2] if abs(h[2, 2]) > 1e-12 else np.linalg.norm(h))


@dataclass
class CameraCalibration:
    image_to_world: list
    width: float = 1.778
    length: float = 3.569
    plane_height_m: float = 0.02625
    pixel_std: float = 0.5
    fit_rmse_m: float = 0.0
    camera_matrix: list | None = None
    distortion: list | None = None
    rotation: list | None = None
    translation: list | None = None

    def __post_init__(self):
        matrix = np.asarray(self.image_to_world, float)
        if (
            matrix.shape != (3, 3)
            or not np.isfinite(matrix).all()
            or abs(np.linalg.det(matrix)) < 1e-15
        ):
            raise ValueError("Invalid camera homography")
        if min(self.width, self.length, self.pixel_std) <= 0 or self.fit_rmse_m < 0:
            raise ValueError("Invalid calibration dimensions or uncertainty")

    def metric_point(self, pixel, height=None):
        pixel = np.asarray(pixel, dtype=float)
        if (
            self.camera_matrix is not None
            and self.rotation is not None
            and self.translation is not None
        ):
            cv = _cv()
            uv = cv.undistortPoints(
                pixel.reshape(1, 1, 2),
                np.asarray(self.camera_matrix, float),
                np.asarray(self.distortion or [0] * 5, float),
            )[0, 0]
            r = np.asarray(self.rotation, float)
            origin = -r.T @ np.asarray(self.translation, float)
            direction = r.T @ np.array((*uv, 1.0))
            z = self.plane_height_m if height is None else height
            if abs(direction[2]) < 1e-12:
                raise ValueError("Camera ray is parallel to the ball plane")
            return (origin + direction * ((z - origin[2]) / direction[2]))[:2]
        p = np.asarray(self.image_to_world, float) @ np.array((*pixel, 1.0))
        if abs(p[2]) < 1e-12:
            raise ValueError("Point projects to infinity")
        return p[:2] / p[2]

    def covariance(self, pixel):
        p = np.asarray(pixel, float)
        eps = 0.01
        j = np.column_stack(
            [
                (
                    self.metric_point(p + np.eye(2)[i] * eps)
                    - self.metric_point(p - np.eye(2)[i] * eps)
                )
                / (2 * eps)
                for i in range(2)
            ]
        )
        return j @ (np.eye(2) * self.pixel_std**2) @ j.T + np.eye(2) * self.fit_rmse_m**2

    def plane_homography(self):
        if self.camera_matrix is None or self.rotation is None or self.translation is None:
            return np.asarray(self.image_to_world, float)
        r = np.asarray(self.rotation, float)
        t = np.asarray(self.translation, float)
        projection = np.asarray(self.camera_matrix, float) @ np.column_stack(
            (r[:, 0], r[:, 1], t + r[:, 2] * self.plane_height_m)
        )
        return np.linalg.inv(projection)


@dataclass
class Detection:
    colour: str
    x: float
    y: float
    confidence: float
    pixel: tuple[float, float]
    covariance: list = field(default_factory=list)


class CircleColourDetector:
    def __init__(self, calibration, colour_rgb=None, radius_m=0.02625, pixels_per_m=500):
        self.calibration = calibration
        self.radius = radius_m
        self.scale = pixels_per_m
        self.prototypes = colour_rgb or {
            "white": [245, 245, 235],
            "red": [205, 40, 40],
            "yellow": [245, 210, 35],
            "green": [40, 150, 65],
            "brown": [125, 75, 35],
            "blue": [35, 95, 205],
            "pink": [240, 125, 160],
            "black": [25, 25, 25],
        }

    def detect(self, bgr):
        cv = _cv()
        c = self.calibration
        scale = self.scale
        metric_h = c.plane_homography()
        source = (
            cv.undistort(
                bgr, np.asarray(c.camera_matrix, float), np.asarray(c.distortion or [0] * 5, float)
            )
            if c.camera_matrix is not None and c.rotation is not None and c.translation is not None
            else bgr
        )
        h = np.diag((scale, scale, 1.0)) @ metric_h
        rect = cv.warpPerspective(source, h, (round(c.width * scale), round(c.length * scale)))
        gray = cv.GaussianBlur(cv.cvtColor(rect, cv.COLOR_BGR2GRAY), (5, 5), 1)
        radius = self.radius * scale
        circles = cv.HoughCircles(
            gray,
            cv.HOUGH_GRADIENT,
            dp=1,
            minDist=radius * 1.65,
            param1=80,
            param2=12,
            minRadius=max(2, int(radius * 0.75)),
            maxRadius=int(radius * 1.25),
        )
        if circles is None:
            return []
        colours = list(self.prototypes)
        prototypes = cv.cvtColor(
            np.uint8([[self.prototypes[k] for k in colours]]), cv.COLOR_RGB2LAB
        )[0].astype(float)
        inverse = np.linalg.inv(metric_h)
        result = []
        for x, y, r in circles[0]:
            lo = np.maximum((int(x - r * 0.6), int(y - r * 0.6)), 0)
            hi = np.minimum(
                (int(x + r * 0.6) + 1, int(y + r * 0.6) + 1), (rect.shape[1], rect.shape[0])
            )
            patch = rect[lo[1] : hi[1], lo[0] : hi[0]]
            if patch.size == 0:
                continue
            lab = cv.cvtColor(patch, cv.COLOR_BGR2LAB).reshape(-1, 3)
            # Exclude the brightest specular highlights before estimating the colour.
            keep = lab[:, 0] <= np.quantile(lab[:, 0], 0.8)
            colour = np.median(lab[keep], axis=0)
            distances = np.linalg.norm(prototypes - colour, axis=1)
            best = int(distances.argmin())
            confidence = float(np.exp(-distances[best] / 35))
            world = np.array((x / scale, y / scale))
            pixel = inverse @ np.array((*world, 1.0))
            pixel = pixel[:2] / pixel[2]
            if c.camera_matrix is not None and c.rotation is not None and c.translation is not None:
                pixel = cv.projectPoints(
                    np.array([[world[0], world[1], c.plane_height_m]], float),
                    cv.Rodrigues(np.asarray(c.rotation, float))[0],
                    np.asarray(c.translation, float),
                    np.asarray(c.camera_matrix, float),
                    np.asarray(c.distortion or [0] * 5, float),
                )[0][0, 0]
            metric = c.metric_point(pixel)
            result.append(
                Detection(
                    colours[best],
                    *map(float, metric),
                    confidence,
                    tuple(map(float, pixel)),
                    c.covariance(pixel).tolist(),
                )
            )
        return result


class BallTracker:
    def __init__(self, max_speed=6.0, minimum_confidence=0.35):
        self.max_speed = max_speed
        self.threshold = minimum_confidence
        self.tracks = {}
        self.next_red = 1
        self.time = None

    def update(self, detections, time):
        if self.time is not None and time <= self.time:
            raise ValueError("Frame timestamps must increase")
        dt = 1 / 30 if self.time is None else time - self.time
        visible = set()
        review = []
        for colour in sorted({d.colour for d in detections}):
            ds = [d for d in detections if d.colour == colour]
            existing = [key for key, t in self.tracks.items() if t["colour"] == colour]
            assigned = set()
            if existing:
                predicted = [
                    np.array(self.tracks[i]["xy"]) + dt * np.array(self.tracks[i]["velocity"])
                    for i in existing
                ]
                cost = np.array(
                    [[np.linalg.norm(np.array((d.x, d.y)) - p) for d in ds] for p in predicted]
                )
                rows, cols = linear_sum_assignment(cost)
                for i, j in zip(rows, cols):
                    if cost[i, j] > self.max_speed * dt + 0.08:
                        continue
                    key = existing[i]
                    old = np.array(self.tracks[key]["xy"])
                    d = ds[j]
                    self.tracks[key].update(
                        xy=[d.x, d.y],
                        velocity=((np.array((d.x, d.y)) - old) / dt).tolist(),
                        confidence=d.confidence,
                        seen=time,
                        covariance=d.covariance,
                    )
                    visible.add(key)
                    assigned.add(j)
            for j, d in enumerate(ds):
                if j in assigned:
                    continue
                key = "cue" if colour == "white" else colour
                if colour == "red":
                    key = f"red{self.next_red}"
                    self.next_red += 1
                if key in self.tracks:
                    review.append("duplicate_" + key)
                    continue
                self.tracks[key] = {
                    "colour": colour,
                    "xy": [d.x, d.y],
                    "velocity": [0.0, 0.0],
                    "confidence": d.confidence,
                    "seen": time,
                    "covariance": d.covariance,
                }
                visible.add(key)
        for key in visible:
            if self.tracks[key]["confidence"] < self.threshold:
                review.append("low_confidence_" + key)
        missing = sorted(set(self.tracks) - visible)
        self.time = time
        return {
            "time": time,
            "balls": [
                {
                    "id": key,
                    "colour": self.tracks[key]["colour"],
                    "x": self.tracks[key]["xy"][0],
                    "y": self.tracks[key]["xy"][1],
                    "confidence": self.tracks[key]["confidence"],
                    "covariance": self.tracks[key]["covariance"],
                }
                for key in sorted(visible)
            ],
            "missing_ids": missing,
            "review_reasons": review,
            "needs_review": bool(review or missing),
        }

    def confirm_potted(self, identities):
        for identity in identities:
            if identity not in self.tracks:
                raise ValueError(f"Unknown tracked ball: {identity}")
        for identity in identities:
            self.tracks.pop(identity)


def observed_state(observation, context, table=TableConfig(), physics=None):
    from .model import PhysicsConfig

    if observation["needs_review"]:
        raise ValueError("Observation has unresolved missing or ambiguous balls")
    state = State.from_dict(
        {
            **context,
            "balls": [{k: b[k] for k in ("id", "colour", "x", "y")} for b in observation["balls"]],
        }
    )
    state.validate(table, physics or PhysicsConfig())
    return state


def compare_trajectories(predicted, observations):
    from .game_logic import trajectory_position

    errors = []
    for frame in observations:
        for b in frame["balls"]:
            path = predicted.get(b["id"])
            if path:
                xy = trajectory_position(path, frame["time"])
                errors.append(
                    {
                        "time": frame["time"],
                        "ball_id": b["id"],
                        "error_m": float(
                            np.linalg.norm(np.asarray(xy) - np.array((b["x"], b["y"])))
                        ),
                    }
                )
    return {
        "samples": len(errors),
        "rmse_m": float(np.sqrt(np.mean([e["error_m"] ** 2 for e in errors]))) if errors else None,
        "errors": errors,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("calibrate")
    fit.add_argument("--points", required=True)
    fit.add_argument("--out", required=True)
    video = sub.add_parser("video")
    video.add_argument("--input", required=True)
    video.add_argument("--calibration", required=True)
    video.add_argument("--out", required=True)
    video.add_argument("--every", type=int, default=3)
    args = p.parse_args()
    if args.command == "video" and args.every < 1:
        p.error("--every must be positive")
    if args.command == "calibrate":
        d = json.loads(Path(args.points).read_text(encoding="utf-8-sig"))
        h = homography(d["image_points"], d["world_points"])
        c = CameraCalibration(h.tolist(), plane_height_m=d.get("plane_height_m", 0.02625))
        errors = [
            np.linalg.norm(c.metric_point(a) - b)
            for a, b in zip(d["image_points"], d["world_points"])
        ]
        c.fit_rmse_m = float(np.sqrt(np.mean(np.square(errors))))
        write_json(args.out, asdict(c))
        return
    cv = _cv()
    cal = CameraCalibration(**json.loads(Path(args.calibration).read_text(encoding="utf-8-sig")))
    detector = CircleColourDetector(cal)
    tracker = BallTracker()
    capture = cv.VideoCapture(args.input)
    if not capture.isOpened():
        raise ValueError("Cannot open video")
    fps = capture.get(cv.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        fps = 30
    index = 0
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with out.open("w", encoding="utf-8") as stream:
            while True:
                ok, image = capture.read()
                if not ok:
                    break
                if index % args.every == 0:
                    stream.write(
                        json.dumps(
                            tracker.update(detector.detect(image), index / fps), ensure_ascii=False
                        )
                        + "\n"
                    )
                index += 1
    finally:
        capture.release()


if __name__ == "__main__":
    main()
