from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

VALUES = {"red": 1, "yellow": 2, "green": 3, "brown": 4, "blue": 5, "pink": 6, "black": 7}
COLOURS = tuple(c for c in VALUES if c != "red")


@dataclass(frozen=True)
class TableConfig:
    width: float = 1.778
    length: float = 3.569
    baulk_y: float = 0.737
    d_radius: float = 0.292
    corner_pocket_width: float = 0.083
    side_pocket_width: float = 0.087
    corner_pocket_depth: float = 0.036
    side_pocket_depth: float = 0.02413
    # pooltool tests the BALL CENTRE against this circle. Use half the
    # nominal 83 mm mouth as a starting estimate, independent of jaw curvature.
    # The previous 101.6 mm capture circle extended 65.6 mm onto the bed.
    corner_pocket_radius: float = 0.0415
    side_pocket_radius: float = 0.042672
    corner_jaw_radius: float = 0.1016
    side_jaw_radius: float = 0.0635
    cushion_height: float = 0.028
    rail_top_width: float = 0.12
    corner_pocket_angle: float = 0.0
    side_pocket_angle: float = 0.0
    corner_shelf_depth: float = 0.012
    side_shelf_depth: float = 0.008
    pocket_drop_clearance: float = 0.006
    pocket_lip_restitution: float = 0.35
    pocket_lip_friction: float = 0.20

    def __post_init__(self):
        angles = {"corner_pocket_angle", "side_pocket_angle"}
        if not all(
            math.isfinite(v) and (v >= 0 if k in angles else v > 0) for k, v in asdict(self).items()
        ):
            raise ValueError("Table parameters must be finite and positive")
        if max(self.corner_pocket_angle, self.side_pocket_angle) >= 45:
            raise ValueError("Pocket facing angles must be below 45 degrees")
        if max(self.pocket_lip_restitution, self.pocket_lip_friction) > 1:
            raise ValueError("Pocket lip restitution and friction must be <= 1")
        if (
            self.corner_shelf_depth >= self.corner_pocket_radius
            or self.side_shelf_depth >= self.side_pocket_radius
        ):
            raise ValueError("Pocket shelf must be smaller than the capture radius")
        if not (self.d_radius < self.baulk_y < self.length / 2 and self.d_radius < self.width / 2):
            raise ValueError("Invalid baulk line / D dimensions")

    @property
    def spots(self):
        x = self.width / 2
        return {
            "yellow": (x + self.d_radius, self.baulk_y),
            "green": (x - self.d_radius, self.baulk_y),
            "brown": (x, self.baulk_y),
            "blue": (x, self.length / 2),
            "pink": (x, self.length * 0.75),
            "black": (x, self.length - 0.324),
        }

    @property
    def pockets(self):
        c = self.corner_pocket_depth / math.sqrt(2)
        s = self.side_pocket_depth
        return {
            "lb": (-c, -c),
            "lc": (-s, self.length / 2),
            "lt": (-c, self.length + c),
            "rb": (self.width + c, -c),
            "rc": (self.width + s, self.length / 2),
            "rt": (self.width + c, self.length + c),
        }

    def in_d(self, xy):
        x, y = xy
        return (
            y <= self.baulk_y + 1e-9
            and math.hypot(x - self.width / 2, y - self.baulk_y) <= self.d_radius + 1e-9
        )


@dataclass(frozen=True)
class SurfacePatch:
    x: float
    y: float
    radius: float
    rolling_scale: float = 1.0
    sliding_scale: float = 1.0


@dataclass(frozen=True)
class BallVariation:
    id: str
    radius_scale: float = 1.0
    mass_scale: float = 1.0
    friction_scale: float = 1.0


@dataclass(frozen=True)
class SurfaceConfig:
    nap_strength: float = 0.0
    nap_axis_deg: float = 90.0
    tilt_x: float = 0.0
    tilt_y: float = 0.0
    temperature_c: float = 20.0
    humidity: float = 0.5
    temperature_coefficient: float = 0.0
    humidity_coefficient: float = 0.0
    kick_probability: float = 0.0
    kick_friction_scale: float = 3.0
    integration_dt: float = 0.002
    seed: int = 42
    patches: tuple[SurfacePatch, ...] = ()

    def __post_init__(self):
        if not all(math.isfinite(v) for k, v in asdict(self).items() if k != "patches"):
            raise ValueError("Surface parameters must be finite")
        if (
            not 0 <= self.humidity <= 1
            or not 0 <= self.kick_probability <= 1
            or not 0 <= self.nap_strength < 0.8
        ):
            raise ValueError("Invalid surface probability, humidity or anisotropy")
        if not 0 < self.integration_dt <= 0.02 or max(abs(self.tilt_x), abs(self.tilt_y)) > 0.01:
            raise ValueError("Surface integrator supports small measured slopes only")
        if any(p.radius <= 0 or min(p.rolling_scale, p.sliding_scale) <= 0 for p in self.patches):
            raise ValueError("Invalid surface patch")
        if any(not all(math.isfinite(v) for v in asdict(p).values()) for p in self.patches):
            raise ValueError("Surface patches must be finite")

    @property
    def active(self):
        return bool(
            self.nap_strength
            or self.tilt_x
            or self.tilt_y
            or self.patches
            or self.kick_probability
            or self.temperature_coefficient
            or self.humidity_coefficient
        )


@dataclass(frozen=True)
class PhysicsConfig:
    radius: float = 0.02625
    mass: float = 0.142
    sliding_friction: float = 0.20
    rolling_friction: float = 0.010
    spin_friction: float = 0.4444444444
    ball_restitution: float = 0.95
    ball_friction: float = 0.05
    cushion_restitution: float = 0.85
    cushion_friction: float = 0.20
    gravity: float = 9.81
    cue_mass: float = 0.478
    cue_end_mass: float = 0.00473
    cue_tip_radius: float = 0.0106045
    cue_length: float = 1.45
    cue_shaft_radius: float = 0.00475
    cue_butt_radius: float = 0.015
    cue_backstroke: float = 0.18
    cue_clearance: float = 0.0005
    max_elevation_deg: float = 20.0
    max_elevated_cue_speed: float = 2.0
    max_cue_speed: float = 5.0
    max_tip_offset: float = 0.65
    max_events: int = 10000
    max_shot_seconds: float = 90.0
    surface: SurfaceConfig = SurfaceConfig()
    per_ball: tuple[BallVariation, ...] = ()
    backend: str = "pooltool"
    timestep_3d: float = 0.0005

    def __post_init__(self):
        if isinstance(self.surface, dict):
            d = dict(self.surface)
            d["patches"] = tuple(
                SurfacePatch(**p) if isinstance(p, dict) else p for p in d.get("patches", ())
            )
            object.__setattr__(self, "surface", SurfaceConfig(**d))
        object.__setattr__(
            self,
            "per_ball",
            tuple(BallVariation(**b) if isinstance(b, dict) else b for b in self.per_ball),
        )
        if not all(
            math.isfinite(v) and v > 0
            for k, v in asdict(self).items()
            if k not in ("surface", "per_ball", "backend")
        ):
            raise ValueError("Physics parameters must be finite and positive")
        if any(
            v > 1 for v in (self.ball_restitution, self.cushion_restitution, self.max_tip_offset)
        ):
            raise ValueError("Restitution and tip limit must be <= 1")
        elevation_limit = 80 if self.backend == "mujoco" else 25
        if self.max_elevation_deg > elevation_limit or self.cue_shaft_radius > self.cue_butt_radius:
            raise ValueError("Unsupported cue elevation or inverted cue taper")
        if self.cue_butt_radius >= self.radius or self.cue_backstroke >= self.cue_length:
            raise ValueError("Cue dimensions are outside the supported geometric range")
        if any(min(b.radius_scale, b.mass_scale, b.friction_scale) <= 0 for b in self.per_ball):
            raise ValueError("Invalid per-ball variation")
        if any(
            not all(math.isfinite(v) for k, v in asdict(b).items() if k != "id")
            for b in self.per_ball
        ) or len({b.id for b in self.per_ball}) != len(self.per_ball):
            raise ValueError("Per-ball variations must be finite and unique")
        if self.backend not in ("pooltool", "mujoco"):
            raise ValueError("Unknown physics backend")
        if self.backend == "pooltool" and any(
            b.radius_scale != 1 or b.mass_scale != 1 for b in self.per_ball
        ):
            raise ValueError(
                "Unequal masses/radii require backend='mujoco'; pooltool's default collision model assumes equal balls"
            )
        if not 0.00005 <= self.timestep_3d <= 0.002:
            raise ValueError("3D timestep must be between 0.00005 and 0.002 seconds")

    def variation(self, ball_id):
        return next((b for b in self.per_ball if b.id == ball_id), BallVariation(ball_id))


@dataclass(frozen=True)
class UncertaintyConfig:
    # Canonical V5 execution uses physical units and a fixed table.
    execution_model: str = "physical_units_v1"
    fixed_world: bool = True
    position_std_m: float = 0.0
    aim_std_arcmin: float = 1 / 3
    aim_max_arcmin: float = 1.0
    tip_position_std_mm: float = 0.10
    tip_position_max_mm: float = 0.50
    ball_speed_std_cms: float = 1.0
    ball_speed_max_cms: float = 3.0
    elevation_std_arcmin: float = 1 / 3
    elevation_max_arcmin: float = 1.0
    # Compatibility-only parameters, used when execution_model='legacy'.
    aim_std_deg: float = 0.06
    speed_relative_std: float = 0.015
    tip_std: float = 0.008
    friction_relative_std: float = 0.03
    restitution_std: float = 0.008
    pocket_geometry_relative_std: float = 0.015
    difficulty_noise_gain: float = 1.0
    free_stance_noise_scale: float = 0.65
    elevation_std_deg: float = 0.10
    execution_bias: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)
    execution_covariance: tuple[tuple[float, ...], ...] = ()

    def __post_init__(self):
        if not all(
            math.isfinite(v) and v >= 0
            for k, v in asdict(self).items()
            if k not in ("execution_bias", "execution_covariance", "execution_model", "fixed_world")
        ):
            raise ValueError("Uncertainty parameters must be finite and nonnegative")
        if self.execution_model not in ("physical_units_v1", "legacy"):
            raise ValueError("Unknown execution uncertainty model")
        if not isinstance(self.fixed_world, bool):
            raise ValueError("fixed_world must be boolean")
        if self.aim_max_arcmin > 1:
            raise ValueError("V5 aiming error must not exceed one arcminute")
        if self.execution_model == "physical_units_v1" and (
                self.execution_covariance or any(self.execution_bias)):
            raise ValueError("Legacy covariance/bias has incompatible units; select execution_model='legacy' explicitly")
        if not 0 < self.free_stance_noise_scale <= 1:
            raise ValueError("Free-stance actuator scale must be in (0, 1]")
        object.__setattr__(self, "execution_bias", tuple(self.execution_bias))
        object.__setattr__(
            self, "execution_covariance", tuple(tuple(r) for r in self.execution_covariance)
        )
        if len(self.execution_bias) != 5 or not np.isfinite(self.execution_bias).all():
            raise ValueError("Execution bias requires five finite values")
        if self.execution_covariance:
            c = np.asarray(self.execution_covariance)
            if (
                c.shape != (5, 5)
                or not np.isfinite(c).all()
                or not np.allclose(c, c.T)
                or np.linalg.eigvalsh(c).min() < -1e-12
            ):
                raise ValueError("Execution covariance must be a positive semidefinite 5x5 matrix")


@dataclass(frozen=True)
class SearchConfig:
    seed: int = 42
    max_candidates: int = 96
    cem_iterations: int = 3
    population: int = 48
    elites: int = 8
    robust_top_k: int = 6
    robust_samples: int = 16
    response_candidates: int = 12
    response_depth: int = 1
    continuation_top_k: int = 4
    continuation_candidates: int = 4
    risk_aversion: float = 0.6
    lower_tail_weight: float = 0.3
    learned_value_weight: float = 6.0
    tree_simulations: int = 0
    tree_depth: int = 4
    directed_safety: bool = True
    simple_attack_priority: bool = True
    skill_budget: int = 24
    tactical_trials: int = 4
    tactical_top_k: int = 2
    continuation_depth: int = 2
    continuation_width: int = 2
    reply_probe_budget: int = 6
    # Optional end-of-slate defensive review, including independent confirmation.
    safety_review_budget: int = 0
    cushion_rest_seeds: bool = False
    fixed_match_layout: bool = False
    escape_risk_screen: bool = False
    escape_risk_samples: int = 8
    escape_risk_top_k: int = 8
    difficulty_calibration_path: str | None = None
    in_hand_candidates: int = 12
    in_hand_assess_top_k: int = 4
    in_hand_assess_samples: int = 8
    in_hand_confirm_top_k: int = 3
    in_hand_confirm_samples: int = 128
    shot_feedback_budget: int = 12
    shot_proposal_checkpoint: str | None = None
    shot_proposal_budget: int = 8
    physics_call_budget: int = 0
    physics_stage_limits: dict[str, int] = field(default_factory=dict)
    escape_refine_budget: int = 16
    escape_assess_top_k: int = 3
    escape_assess_samples: int = 8
    escape_polish_budget: int = 12
    escape_polish_samples: int = 12
    escape_exposure_weight: float = 4.0
    escape_reference_one: tuple[float, ...] = (0.90, 0.95, 0.97)
    escape_reference_two: tuple[float, ...] = (0.80, 0.90, 0.95)
    escape_reference_multi: tuple[float, ...] = (0.50, 0.80, 0.90)

    def __post_init__(self):
        if (not 1 <= self.in_hand_candidates <= 32 or not 0<=self.in_hand_assess_top_k<=16
                or self.in_hand_assess_samples<1 or not 1<=self.in_hand_confirm_top_k<=8
                or self.in_hand_confirm_samples<32 or self.shot_feedback_budget < 0
                or self.escape_refine_budget < 0 or self.escape_assess_top_k < 0
                or self.escape_assess_samples < 1 or self.escape_polish_budget < 0
                or self.escape_polish_samples < 1 or not math.isfinite(self.escape_exposure_weight)
                or self.escape_exposure_weight < 0):
            raise ValueError("Invalid placement/feedback/escape budget")
        if type(self.safety_review_budget) is not int or not 0 <= self.safety_review_budget <= 128:
            raise ValueError("Safety review budget must be an integer from 0 to 128")
        for name in ('escape_reference_one','escape_reference_two','escape_reference_multi'):
            values=tuple(getattr(self,name));object.__setattr__(self,name,values)
            if len(values)!=3 or any(not math.isfinite(v) or not 0<=v<=1 for v in values) or tuple(sorted(values))!=values:
                raise ValueError("Escape reference rates require three nondecreasing probabilities")
        if (
            min(
                self.max_candidates,
                self.population,
                self.elites,
                self.robust_top_k,
                self.robust_samples,
                self.response_candidates,
                self.continuation_top_k,
                self.continuation_candidates,
            )
            < 1
        ):
            raise ValueError("Search budgets must be positive")
        if self.cem_iterations < 0 or not 0 <= self.response_depth <= 3:
            raise ValueError("Invalid search depth or iteration count")
        if self.escape_risk_samples < 1 or self.escape_risk_top_k < 1:
            raise ValueError("Escape execution screen budgets must be positive")
        if self.difficulty_calibration_path is not None and not isinstance(self.difficulty_calibration_path, str):
            raise ValueError("Difficulty calibration path must be a string or null")
        if (self.shot_proposal_checkpoint is not None
                and (not isinstance(self.shot_proposal_checkpoint, str) or not self.shot_proposal_checkpoint.strip())):
            raise ValueError("Shot proposal checkpoint must be a nonempty path or null")
        if type(self.shot_proposal_budget) is not int or not 0 <= self.shot_proposal_budget <= 32:
            raise ValueError("Shot proposal budget must be an integer between 0 and 32")
        if self.elites > self.population or not 0 <= self.lower_tail_weight <= 1:
            raise ValueError("Invalid elite count / lower-tail weight")
        if (self.skill_budget < 0 or self.tactical_trials < 0 or self.tactical_top_k < 0
                or self.reply_probe_budget < 0 or not 1 <= self.continuation_depth <= 3
                or not 1 <= self.continuation_width <= 4):
            raise ValueError("Invalid tactical search budget")
        if not math.isfinite(self.risk_aversion) or self.risk_aversion < 0:
            raise ValueError("Invalid risk aversion")
        if (
            self.tree_simulations < 0
            or not 1 <= self.tree_depth <= 32
            or not math.isfinite(self.learned_value_weight)
            or self.learned_value_weight < 0
        ):
            raise ValueError("Invalid tree budget or learned value weight")

    @classmethod
    def quick(cls):
        return cls(
            max_candidates=24,
            cem_iterations=1,
            population=12,
            elites=4,
            robust_top_k=3,
            robust_samples=4,
            response_candidates=4,
        )


@dataclass(frozen=True)
class Ball:
    id: str
    colour: str
    x: float
    y: float

    @property
    def xy(self):
        return np.array((self.x, self.y), dtype=float)


@dataclass(frozen=True)
class EscapeAttempt:
    position_key: str
    target_id: str
    controls: tuple[float, ...]
    rails: int
    signed_miss_m: float
    shortfall_m: float
    failure_kind: str
    legal: bool = False
    cue_position: tuple[float, float] | None = None
    path_length_m: float = 0.0

    def __post_init__(self):
        object.__setattr__(self,'controls',tuple(float(v) for v in self.controls))
        if self.cue_position is not None:object.__setattr__(self,'cue_position',tuple(self.cue_position))
        if (len(self.controls)!=5 or not all(math.isfinite(v) for v in (*self.controls,self.signed_miss_m,self.shortfall_m,self.path_length_m))
                or self.rails<0 or self.path_length_m<0):raise ValueError("Invalid observed escape feedback")


@dataclass(frozen=True)
class State:
    balls: tuple[Ball, ...]
    phase: str = "red"
    player: int = 0
    scores: tuple[int, int] = (0, 0)
    clearance_on: str = "yellow"
    cue_in_hand: bool = False
    break_points: int = 0
    stroke: int = 0
    referee_required: str | None = None
    free_ball: bool = False
    hand_area: str = "d"
    ruleset: str = "standard"
    winner: int | None = None
    result_reason: str | None = None
    pending_choices: tuple[str, ...] = ()
    foul_before: str | None = None
    fouler: int | None = None
    miss_count: int = 0
    miss_warned: bool = False
    miss_key: str | None = None
    miss_called: bool = False
    opponent_profile: tuple[float, float, float] = (0.0, 0.0, 0.0)
    learner_seat: int | None = None
    match_frames: tuple[int, int] = (0, 0)
    match_best_of: int = 1
    aggregate_margin: int = 0
    aggregate_frames_left: int = 0
    escape_history: tuple[EscapeAttempt, ...] = ()

    def __post_init__(self):
        object.__setattr__(self,'escape_history',tuple(
            EscapeAttempt(**r) if isinstance(r,dict) else r for r in self.escape_history))

    @property
    def by_id(self):
        return {b.id: b for b in self.balls}

    @property
    def cue(self):
        return self.by_id["cue"]

    @property
    def reds(self):
        return tuple(b for b in self.balls if b.colour == "red")

    @property
    def on_ids(self):
        if self.phase == "red":
            return tuple(b.id for b in self.reds)
        if self.phase == "colour":
            return tuple(b.id for b in self.balls if b.colour in COLOURS)
        if self.phase in ("clearance", "respotted_black"):
            colour = "black" if self.phase == "respotted_black" else self.clearance_on
            return tuple(b.id for b in self.balls if b.colour == colour)
        return ()

    @property
    def legal_ids(self):
        if self.free_ball and self.phase != "finished":
            return tuple(b.id for b in self.balls if b.id != "cue")
        return self.on_ids

    def validate(self, table=TableConfig(), physics=PhysicsConfig()):
        from .table_geometry import ball_position_issue

        if self.referee_required:
            raise ValueError(f"Referee resolution required: {self.referee_required}")
        if self.phase not in ("red", "colour", "clearance", "respotted_black", "finished"):
            raise ValueError("Unknown phase")
        if self.player not in (0, 1) or len(self.scores) != 2 or min(self.scores) < 0:
            raise ValueError("Invalid player or scores")
        if (len(self.match_frames) != 2 or min(self.match_frames) < 0
                or self.match_best_of < 1 or self.match_best_of % 2 != 1
                or self.aggregate_frames_left < 0):
            raise ValueError("Invalid match context")
        if self.clearance_on not in COLOURS:
            raise ValueError("Invalid clearance colour")
        if self.hand_area not in ("d", "table") or self.ruleset not in (
            "standard",
            "six_red",
            "shootout",
        ):
            raise ValueError("Invalid hand area or ruleset")
        if self.winner not in (None, 0, 1) or self.fouler not in (None, 0, 1):
            raise ValueError("Invalid winner or fouler")
        ids = [b.id for b in self.balls]
        if len(ids) != len(set(ids)) or ids.count("cue") != 1:
            raise ValueError("Ball ids must be unique and include cue")
        if self.cue.colour != "white" or len(self.reds) > 16:
            raise ValueError("Invalid cue / red count")
        for c in COLOURS:
            if sum(b.colour == c for b in self.balls) > 1:
                raise ValueError("Duplicate colour")
        r = physics.radius
        for i, b in enumerate(self.balls):
            if b.colour not in (*VALUES, "white") or (b.colour == "white" and b.id != "cue"):
                raise ValueError(f"Invalid colour: {b.colour}")
            ball_radius = r * physics.variation(b.id).radius_scale
            issue = ball_position_issue((b.x, b.y), table, ball_radius)
            if issue:
                raise ValueError(
                    f"Ball outside playable geometry: {b.id} at x={b.x:.12g}, y={b.y:.12g}: {issue}"
                )
            for other in self.balls[:i]:
                if (
                    np.linalg.norm(b.xy - other.xy)
                    < ball_radius + r * physics.variation(other.id).radius_scale - 1e-7
                ):
                    raise ValueError(f"Overlapping balls: {b.id}, {other.id}")
        if self.phase != "finished" and not self.legal_ids:
            raise ValueError("No ball on in this phase")
        if self.phase in ("clearance", "respotted_black") and self.reds:
            raise ValueError("Reds cannot remain during clearance")
        if self.phase == "clearance" and any(
            b.colour in COLOURS and VALUES[b.colour] < VALUES[self.clearance_on] for b in self.balls
        ):
            raise ValueError("Lower colours remain during clearance")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        d = dict(data)
        d["balls"] = tuple(Ball(**b) for b in d["balls"])
        d["scores"] = tuple(d.get("scores", (0, 0)))
        d["pending_choices"] = tuple(d.get("pending_choices", ()))
        d["opponent_profile"] = tuple(d.get("opponent_profile", (0.0, 0.0, 0.0)))
        d["match_frames"] = tuple(d.get("match_frames", (0, 0)))
        return cls(**d)


@dataclass(frozen=True)
class Shot:
    phi_deg: float
    cue_speed_mps: float
    side: float = 0.0
    top: float = 0.0
    elevation_deg: float = 0.0
    target_id: str | None = None
    pocket_id: str | None = None
    intent: str = "safety"
    cue_position: tuple[float, float] | None = None
    decision: str | None = None
    technique: str = ""
    contact_sequence: tuple[str, ...] = ()
    object_goal: tuple[float, float] | None = None
    contact_spin: float | None = None

    def __post_init__(self):
        object.__setattr__(self, "contact_sequence", tuple(self.contact_sequence))
        if self.cue_position is not None:
            object.__setattr__(self, "cue_position", tuple(self.cue_position))
        if self.object_goal is not None:
            object.__setattr__(self, "object_goal", tuple(self.object_goal))

    def validate(self, physics=PhysicsConfig()):
        if not all(
            math.isfinite(v)
            for v in (self.phi_deg, self.cue_speed_mps, self.side, self.top, self.elevation_deg)
        ):
            raise ValueError("Shot parameters must be finite")
        if not 0 < self.cue_speed_mps <= physics.max_cue_speed:
            raise ValueError("Cue speed outside configured limit")
        if math.hypot(self.side, self.top) > physics.max_tip_offset + 1e-9:
            raise ValueError("Tip offset outside conservative miscue limit")
        if not 0 <= self.elevation_deg <= physics.max_elevation_deg:
            raise ValueError("Cue elevation exceeds the configured backend range")
        if self.elevation_deg > 5 and self.cue_speed_mps > physics.max_elevated_cue_speed:
            raise ValueError("Elevated stroke exceeds the conservative no-jump speed limit")

    def vector(self):
        return np.array((self.phi_deg, self.cue_speed_mps, self.side, self.top))

    def with_vector(self, v, physics):
        a, b = float(v[2]), float(v[3])
        f = min(1.0, physics.max_tip_offset / max(math.hypot(a, b), 1e-9))
        return replace(
            self,
            phi_deg=float(v[0] % 360),
            cue_speed_mps=float(np.clip(v[1], 0.08, physics.max_cue_speed)),
            side=a * f,
            top=b * f,
            elevation_deg=float(np.clip(v[4], 0, physics.max_elevation_deg))
            if len(v) > 4
            else self.elevation_deg,
        )


@dataclass
class Outcome:
    final_positions: dict[str, tuple[float, float]]
    potted: tuple[str, ...] = ()
    first_contacts: tuple[str, ...] = ()
    off_table: tuple[str, ...] = ()
    duration: float = 0.0
    trajectories: dict[str, list] = field(default_factory=dict)
    initial_cue_velocity: list[float] = field(default_factory=list)
    initial_cue_omega: list[float] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)
    pocket_interactions: list[dict] = field(default_factory=list)
    execution_fouls: tuple[str, ...] = ()
    referee_facts: dict = field(default_factory=dict)
    trajectories_3d: dict[str, list] = field(default_factory=dict)


def load_config(path=None):
    d = json.loads(Path(path).read_text(encoding="utf-8-sig")) if path else {}
    unknown = set(d) - {"table", "physics", "uncertainty", "search", "reward"}
    if unknown:
        raise ValueError(f"Unknown configuration sections: {unknown}")
    return (
        TableConfig(**d.get("table", {})),
        physics_from_dict(d.get("physics", {})),
        UncertaintyConfig(**d.get("uncertainty", {})),
        SearchConfig(**d.get("search", {})),
    )


def physics_from_dict(data):
    d = dict(data)
    if isinstance(d.get("surface"), dict):
        s = dict(d["surface"])
        s["patches"] = tuple(SurfacePatch(**p) for p in s.get("patches", ()))
        d["surface"] = SurfaceConfig(**s)
    d["per_ball"] = tuple(
        BallVariation(**b) if isinstance(b, dict) else b for b in d.get("per_ball", ())
    )
    return PhysicsConfig(**d)


def write_json(path, data):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
