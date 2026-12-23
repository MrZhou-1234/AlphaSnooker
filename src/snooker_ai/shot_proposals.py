"""Generate continuous shot parameters from the layout and a tactical goal."""
from __future__ import annotations

import math
from functools import lru_cache
from itertools import zip_longest
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .features import BALL_DIM, FEATURE_VERSION, GLOBAL_DIM, encode
from .model import Shot
from .planning_budget import check_planning_budget

PROPOSAL_FORMAT = "snooker-shot-proposals-v1"
INTENTS = ("attack", "safety", "snooker")
MODES = 3
ROUTE_DIM = 13


def layout_features(state, table, physics):
    obs = encode(state, (), table, physics, 0)
    return obs["balls"], obs["ball_mask"], obs["global"]


def route_features(state, table, physics, target_id, intent, pocket_id):
    cue, target = state.cue.xy, state.by_id[target_id].xy
    aim = target
    pocket_xy = table.pockets.get(pocket_id)
    if pocket_xy is not None:
        direction = np.asarray(pocket_xy) - target
        aim = target - (2 * physics.radius / max(np.linalg.norm(direction), 1e-6)) * direction
    delta = aim - cue
    anchor = math.atan2(delta[1], delta[0])
    scale = np.asarray((table.width, table.length))
    pocket = np.asarray(pocket_xy) / scale if pocket_xy is not None else (0., 0.)
    route = np.asarray([
        *(cue / scale), *(target / scale), *pocket, math.cos(anchor), math.sin(anchor),
        np.linalg.norm(delta) / table.length, pocket_xy is not None,
        *(intent == kind for kind in INTENTS),
    ], dtype=np.float32)
    return route, anchor


def shot_parameters(shot, physics, anchor):
    aim = math.radians(shot.phi_deg) - anchor
    return np.asarray([
        math.sin(aim), math.cos(aim), shot.cue_speed_mps / physics.max_cue_speed,
        shot.side / physics.max_tip_offset, shot.top / physics.max_tip_offset,
        shot.elevation_deg / physics.max_elevation_deg,
    ], dtype=np.float32)


class ShotProposalNetwork(nn.Module):
    """Multiple continuous parameter vectors per target and tactical goal."""

    def __init__(self):
        super().__init__()
        self.ball_encoder = nn.Sequential(nn.Linear(BALL_DIM, 48), nn.GELU(), nn.Linear(48, 48))
        self.head = nn.Sequential(
            nn.Linear(48 + GLOBAL_DIM + ROUTE_DIM, 96), nn.GELU(),
            nn.Linear(96, 96), nn.GELU(), nn.Linear(96, MODES * 7),
        )
        with torch.no_grad():
            bias = self.head[-1].bias.view(MODES, 7)
            bias[:, 2] = 1.0  # Start near the geometric aim.
            bias[:, 3] = -1.0
            bias[:, 5] = torch.tensor([0., -0.3, 0.3])
            bias[:, 6] = -3.0

    def forward(self, balls, mask, context, route):
        encoded = self.ball_encoder(balls)
        pooled = (encoded * mask[..., None]).sum(dim=-2) / mask.sum(dim=-1, keepdim=True).clamp_min(1)
        output = self.head(torch.cat((pooled, context, route), dim=-1)).reshape(-1, MODES, 7)
        params = torch.cat((output[..., 1:3], output[..., 3:4].sigmoid(),
                            output[..., 4:6].tanh(), output[..., 6:].sigmoid()), dim=-1)
        return output[..., 0], params


def rollout_contexts(state, table, families):
    targets = sorted(state.legal_ids, key=lambda key: (
        np.linalg.norm(state.by_id[key].xy - state.cue.xy), key,
    ))
    for intent, aimed_pocket in families:
        if not aimed_pocket:
            yield intent, [(target, None) for target in targets]
            continue
        routes = []
        for target_id in targets:
            target = state.by_id[target_id].xy
            incoming = target - state.cue.xy
            for pocket_id, xy in table.pockets.items():
                check_planning_budget()
                outgoing = np.asarray(xy) - target
                distance = np.linalg.norm(outgoing)
                cosine = np.dot(incoming, outgoing) / max(np.linalg.norm(incoming) * distance, 1e-6)
                if cosine > 0.1:
                    routes.append((float(cosine / (0.4 + distance)), target_id, pocket_id))
        yield intent, [(target, pocket) for _, target, pocket in sorted(routes, reverse=True)]


class ShotProposer:
    def __init__(self, model, families):
        self.model = model.eval()
        self.families = families

    @torch.inference_mode()
    def propose(self, state, table, physics, limit):
        # Hand placement and referee choices continue through their existing special paths.
        if not limit or state.cue_in_hand or state.pending_choices or not state.legal_ids:
            return []
        groups = list(rollout_contexts(state, table, self.families))
        context_limit = min(limit, max(len(groups), (limit + 1) // 2))
        contexts = [(groups[i][0], *variant) for row in zip_longest(*(rows for _, rows in groups))
                    for i, variant in enumerate(row) if variant is not None][:context_limit]
        if not contexts:
            return []
        routes, anchors = zip(*(route_features(state, table, physics, target, intent, pocket)
                               for intent, target, pocket in contexts))
        balls, mask, game = (torch.from_numpy(value).unsqueeze(0).expand(len(contexts), *value.shape)
                             for value in layout_features(state, table, physics))
        check_planning_budget()
        weights, outputs = self.model(balls, mask, game, torch.from_numpy(np.stack(routes)))
        params = outputs.gather(1, weights.argsort(dim=1, descending=True)[..., None].expand_as(outputs)).numpy()
        proposals = []
        for mode in range(MODES):
            for (intent, target, pocket), anchor, alternatives in zip(contexts, anchors, params):
                sin_aim, cos_aim, speed, side, top, elevation = alternatives[mode]
                if not np.isfinite(alternatives[mode]).all() or math.hypot(sin_aim, cos_aim) < 1e-6:
                    continue
                elevation = float(elevation * physics.max_elevation_deg)
                speed_limit = physics.max_elevated_cue_speed if elevation > 5 else physics.max_cue_speed
                shot = Shot(0., 0.1, target_id=target, pocket_id=pocket, intent=intent)
                params_si = (math.degrees(anchor + math.atan2(sin_aim, cos_aim)),
                             min(float(speed * physics.max_cue_speed), speed_limit),
                             side * physics.max_tip_offset, top * physics.max_tip_offset, elevation)
                proposals.append(shot.with_vector(params_si, physics))
                if len(proposals) >= limit:
                    return proposals
        return proposals


def load_shot_proposer(path):
    file = Path(path).resolve(strict=True)
    details = file.stat()
    return _load_shot_proposer(str(file), details.st_mtime_ns, details.st_size)


@lru_cache(maxsize=4)
def _load_shot_proposer(path, modified_ns, size):
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    if (not isinstance(artifact, dict) or artifact.get("format") != PROPOSAL_FORMAT
            or artifact.get("feature_version") != FEATURE_VERSION):
        raise ValueError(f"Invalid shot proposal checkpoint: {path}")
    families = tuple(tuple(row) for row in artifact["families"])
    if not families or any(len(row) != 2 or row[0] not in INTENTS or type(row[1]) is not bool
                           for row in families):
        raise ValueError(f"Invalid shot proposal tactical families: {path}")
    with torch.random.fork_rng(devices=[]):
        model = ShotProposalNetwork()
    model.load_state_dict(artifact["model"])
    return ShotProposer(model, families)
