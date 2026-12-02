from __future__ import annotations

import math

import numpy as np

from .cueing import assess_cueing, rail_gap
from .geometry import effective_pocket_width, option_tolerance, position_metrics, visibility
from .model import COLOURS, VALUES

MAX_BALLS = 23
BALL_DIM = 14
GLOBAL_DIM = 38
CANDIDATE_DIM = 90
FEATURE_VERSION = 4


def encode(state, candidates, table, physics, max_candidates):
    balls = np.zeros((MAX_BALLS, BALL_DIM), dtype=np.float32)
    ball_mask = np.zeros(MAX_BALLS, dtype=bool)
    for j, b in enumerate(sorted(state.balls, key=lambda b: b.id)):
        balls[j, :2] = (b.x / table.width, b.y / table.length)
        balls[j, 2 + (["white", "red", *COLOURS].index(b.colour))] = 1
        balls[j, 10:13] = (b.id in state.legal_ids, b.id == "cue", VALUES.get(b.colour, 0) / 7)
        balls[j, 13] = rail_gap(b.xy, table, physics.radius) / table.width
        ball_mask[j] = True
    phases = ["red", "colour", "clearance", "respotted_black", "finished"]
    global_features = np.zeros(GLOBAL_DIM, dtype=np.float32)
    global_features[phases.index(state.phase)] = 1
    me = state.player
    global_features[5:12] = (
        (state.scores[me] - state.scores[1 - me]) / 147,
        state.scores[me] / 147,
        state.scores[1 - me] / 147,
        len(state.reds) / 15,
        state.cue_in_hand,
        state.break_points / 147,
        VALUES[state.clearance_on] / 7,
    )
    from .strategy import cluster_metrics, score_context

    context = score_context(state)
    global_features[12:28] = (
        context.available / 147,
        context.points_to_tie / 147,
        context.penalty_to_tie / 147,
        context.penalty_to_win / 147,
        context.opponent_penalty_to_tie / 147,
        context.needs_penalties,
        context.opponent_needs_penalties,
        context.risk_scale / 2,
        context.snookers_at_four / 10,
        context.snookers_at_seven / 10,
        state.free_ball,
        bool(state.pending_choices),
        state.miss_count / 5,
        state.miss_warned,
        state.hand_area == "table",
        0.5 if state.ruleset == "six_red" else float(state.ruleset == "shootout"),
    )
    global_features[28:31] = state.opponent_profile
    global_features[31] = state.learner_seat is None or state.player == state.learner_seat
    needed = state.match_best_of // 2 + 1
    global_features[32:] = (
        state.match_frames[me]/needed, state.match_frames[1-me]/needed,
        state.match_frames[me] == needed-1, state.match_frames[1-me] == needed-1,
        (state.aggregate_margin if me == 0 else -state.aggregate_margin)/147,
        min(1., state.aggregate_frames_left/10),
    )
    rows = np.zeros((max_candidates, CANDIDATE_DIM), dtype=np.float32)
    mask = np.zeros(max_candidates, dtype=bool)
    successor_balls = np.zeros((max_candidates, MAX_BALLS, BALL_DIM), dtype=np.float32)
    successor_mask = np.zeros((max_candidates, MAX_BALLS), dtype=bool)
    for j, c in enumerate(candidates[:max_candidates]):
        a, tr = c.shot, c.transition
        phi = math.radians(a.phi_deg)
        target = state.by_id[a.target_id]
        landing = c.outcome.final_positions.get("cue", (0, 0))
        placement = a.cue_position if a.cue_position is not None else (state.cue.x, state.cue.y)
        cueing = assess_cueing(state, a, table, physics)
        following = position_metrics(tr.state, table, physics)
        width, tolerance = 0.0, 0.0
        if a.pocket_id in table.pockets:
            import numpy.linalg as la

            pocket = np.asarray(table.pockets[a.pocket_id])
            outgoing = pocket - target.xy
            outgoing /= max(float(la.norm(outgoing)), 1e-12)
            ghost = target.xy - 2 * physics.radius * outgoing
            incoming = ghost - np.asarray(placement)
            dc, do = float(la.norm(incoming)), float(la.norm(pocket - target.xy))
            cut = float(np.dot(incoming / max(dc, 1e-12), outgoing))
            width = effective_pocket_width(target.xy, a.pocket_id, table, physics.radius)
            tolerance = option_tolerance(cut, dc, do, width, physics.radius)
        rows[j, :38] = (
            math.sin(phi),
            math.cos(phi),
            a.cue_speed_mps / physics.max_cue_speed,
            a.side,
            a.top,
            a.intent == "attack",
            a.intent == "safety",
            a.intent == "escape",
            a.intent == "bank",
            VALUES[target.colour] / 7,
            target.x / table.width,
            target.y / table.length,
            landing[0] / table.width,
            landing[1] / table.length,
            tr.points / 8,
            tr.foul_points / 7,
            tr.kept_turn,
            c.value / 20,
            len(tr.state.legal_ids) / 15,
            visibility(tr.state, physics),
            "cue" in c.outcome.potted,
            c.outcome.duration / 30,
            placement[0] / table.width,
            placement[1] / table.length,
            tr.state.phase == "finished",
            a.elevation_deg / physics.max_elevation_deg,
            cueing.noise_multiplier / 4,
            rail_gap(placement, table, physics.radius) / table.width,
            rail_gap(target.xy, table, physics.radius) / table.width,
            width / 0.1,
            tolerance / 0.01,
            following["quality"] / 7,
            following["tolerance_rad"] / 0.01,
            following["cut_cos"],
            following["cue_distance_m"] / table.length,
            following["accessible_targets"] / 15,
            (c.continuation_value or 0) / 20,
            c.continuation_value is not None,
        )
        context_after = score_context(tr.state, state.player)
        clusters = cluster_metrics(tr.state, table, physics)
        rows[j, 38:62] = (
            *(
                a.intent == kind
                for kind in (
                    "plant",
                    "develop",
                    "contain",
                    "deny_snooker",
                    "snooker",
                    "multi_escape",
                    "multi_bank",
                )
            ),
            *(
                a.decision == d
                for d in (
                    "accept",
                    "play_again",
                    "replace",
                    "ball_in_hand",
                    "choose_self",
                    "choose_opponent",
                )
            ),
            context_after.margin / 147,
            context_after.available / 147,
            context_after.penalty_to_tie / 147,
            context_after.opponent_needs_penalties,
            context_after.needs_penalties,
            clusters["tied"] / 15,
            clusters["rail"] / 15,
            clusters["pocket_threats"] / 15,
            clusters["spread"] / table.length,
            bool(a.decision),
            tr.state.free_ball,
        )
        tactics = getattr(c, "tactics", {}) or {}
        rows[j, 62:70] = (
            tactics.get("attack_success_prior") or 0.0,
            tactics.get("next_pot_success_prior") or 0.0,
            tactics.get("combined_pot_and_position_prior") or 0.0,
            tactics.get("opponent_best_attack_prior") or 0.0,
            bool(tactics.get("after_snookered", False)),
            tactics.get("cueing_multiplier", 1.0) / 4,
            (tactics.get("best_attack_value") or 0.0) / 20,
            (tactics.get("best_defense_value") or 0.0) / 20,
        )
        zone = tactics.get("position_zone", {})
        develop = tactics.get("development", {})
        branches = tactics.get("branches", {})
        reply = tactics.get("reply_probe", {})
        control = tactics.get("stroke_control", {})
        rows[j, 70:] = (
            zone.get("zone_score", 0), zone.get("arrival_alignment", 0), bool(zone.get("inside")),
            develop.get("open_after", 0)/15, min(3, len(develop.get("backup_reds", [])))/3,
            len(develop.get("insurance_reds", []))/15, develop.get("unnecessarily_opened", 0)/15,
            tactics.get("contact_sequence", {}).get("verified") is True,
            min(3, tactics.get("contact_sequence", {}).get("double_kiss_count", 0))/3,
            branches.get("score_rate", 0), branches.get("foul_or_failure_rate", 0),
            branches.get("position_zone_hit_rate", 0), branches.get("miss_opponent_attack_prior") or 0,
            bool(branches.get("two_way_supported")), bool(branches.get("samples")),
            bool(reply.get("available")), bool(reply.get("legal_contacts_found")),
            bool(reply.get("scoring_replies_found")),
            float(np.clip(control.get("spin_ratio", 0), -2, 2))/2,
            tactics.get("continuation_line", {}).get("depth_reached", 0)/3,
        )
        for k, b in enumerate(sorted(tr.state.balls, key=lambda b: b.id)):
            successor_balls[j, k, :2] = (b.x / table.width, b.y / table.length)
            successor_balls[j, k, 2 + ["white", "red", *COLOURS].index(b.colour)] = 1
            successor_balls[j, k, 10:13] = (
                b.id in tr.state.legal_ids,
                b.id == "cue",
                VALUES.get(b.colour, 0) / 7,
            )
            successor_balls[j, k, 13] = rail_gap(b.xy, table, physics.radius) / table.width
            successor_mask[j, k] = True
        mask[j] = True
    return {
        "balls": balls,
        "ball_mask": ball_mask,
        "global": global_features,
        "candidates": rows,
        "candidate_mask": mask,
        "successor_balls": successor_balls,
        "successor_mask": successor_mask,
    }


def stack_observations(observations):
    return {k: np.stack([o[k] for o in observations]) for k in observations[0]}
