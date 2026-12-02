"""Actual-outcome stroke counters, independent of rewards and neural features.

Safety success is a legal handover leaving a low practical scoring threat.
The referee's snooker decision remains separate from tactical shot quality.
"""
from __future__ import annotations

import math
from collections import defaultdict

from .safety import ATTACKABLE_THREAT, DEFENSIVE_STROKES, EASY_REPLY_LIMITS, HIGH_QUALITY_THREAT, assess_reply
from .tactical_reward import is_attack

METRIC_VERSION = "actual-stroke-v3"
LONG_POT_DISTANCE_M = 6 * 0.3048
COUNT_KEYS = (
    "defensive_strokes", "safety_legal", "safety_successes", "snooker_successes",
    "safety_unassessed", "safety_actual_replies", "safety_scoring_replies",
    "attack_strokes", "attack_pots", "long_pot_attempts",
    "long_pot_successes",
)


def metric_definitions():
    return {
        "version": METRIC_VERSION,
        "source": "intended action class; actual executed outcome and resulting ball positions",
        "defensive_intents": sorted(DEFENSIVE_STROKES),
        "safety_success": "legal handover with low scoring threat, or a frame won by the defender",
        "snooker_success": "legal defense leaving a rules-defined snooker",
        "reply_threat": {"high_quality_max": HIGH_QUALITY_THREAT, "attackable_min": ATTACKABLE_THREAT,
                         "scope": "engineering score; positive bounded scoring probes can raise threat"},
        "safety_reply_concession_rate": "legal scoring next stroke per observed opponent reply after a legal defensive handover",
        "easy_pot": {**EASY_REPLY_LIMITS,
                     "scope": "geometric engineering threshold, not calibrated pot probability"},
        "long_pot_distance_m": LONG_POT_DISTANCE_M,
        "long_pot_distance": "cue centre to intended first target centre at stroke start, after in-hand placement",
        "pot_success": "attack yielding legal scoring points; foul pots do not succeed",
        "zero_denominator": None,
        "scope": "all executed strokes including fouls; referee decisions and recovered worker gaps excluded",
    }


def empty_counts():
    return dict.fromkeys(COUNT_KEYS, 0)


def has_easy_direct_pot(state, table, physics, uncertainty):
    from .safety import easy_reply

    return easy_reply(state, table, physics, uncertainty) is not None


def stroke_metrics(before, intended, executed, outcome, transition, table, physics, uncertainty,
                   *, reply_simulator=None):
    """Classify misses/fouls by intended task, never by whether they scored."""
    counts = empty_counts()
    detail = {"version": METRIC_VERSION, "counts": counts}
    if intended.decision or executed.decision:
        return detail
    legal = not bool(transition.foul_points)
    if intended.intent in DEFENSIVE_STROKES:
        counts["defensive_strokes"] = 1
        counts["safety_legal"] = int(legal)
        after = transition.state
        if legal and after is None:
            counts["safety_unassessed"] = 1
            detail["reply_assessment"] = "missing_final_positions"
        elif legal and after.phase == "finished":
            counts["safety_successes"] = int(after.winner == before.player)
            detail["reply_assessment"] = "frame_finished"
        elif legal and after.player != before.player:
            if after.pending_choices or after.referee_required or after.cue_in_hand or not after.legal_ids:
                counts["safety_unassessed"] = 1
                detail["reply_assessment"] = "unresolved_reply"
            else:
                risk = assess_reply(after, table, physics, uncertainty, simulator=reply_simulator, max_trials=2)
                counts["safety_successes"] = int(risk["defense_grade"] == "high_quality")
                counts["snooker_successes"] = int(risk["opponent_snookered"])
                for field in ("opponent_easy_direct_pot", "opponent_attack_available", "opponent_snookered",
                              "opponent_reply_threat", "defense_grade", "physical_reply"):
                    if field in risk:
                        detail[field] = risk[field]
                detail["reply_assessment"] = "actual_final_positions"
        else:
            detail["reply_assessment"] = "foul" if not legal else "kept_turn"
    elif is_attack(intended) or intended.intent in {"attack", "bank", "multi_bank", "plant"}:
        counts["attack_strokes"] = 1
        scored = bool(legal and transition.points > 0 and outcome.potted)
        counts["attack_pots"] = int(scored)
        if intended.target_id in before.by_id:
            xy = executed.cue_position if executed.cue_position is not None else before.cue.xy
            target = before.by_id[intended.target_id]
            distance = math.hypot(float(xy[0]) - target.x, float(xy[1]) - target.y)
            detail["cue_target_distance_m"] = distance
            counts["long_pot_attempts"] = int(distance + 1e-12 >= LONG_POT_DISTANCE_M)
            counts["long_pot_successes"] = int(scored and counts["long_pot_attempts"])
    detail["labels"] = stroke_labels(detail, intended)
    return detail


def stroke_labels(detail, intended):
    """Only emit subtypes of the executed stroke's primary tactical label."""
    counts = detail["counts"]
    if counts["defensive_strokes"]:
        unknown = bool(counts["safety_unassessed"])
        labels = [{"kind": "safety", "success": None if unknown else bool(counts["safety_successes"])}]
        if intended.intent == "snooker" or detail.get("opponent_snookered"):
            labels.append({"kind": "snooker", "success": None if unknown else bool(counts["snooker_successes"])})
        return labels
    if counts["attack_strokes"]:
        labels = [{"kind": "attack", "success": bool(counts["attack_pots"])}]
        if counts["long_pot_attempts"]:
            labels.append({"kind": "long pot", "success": bool(counts["long_pot_successes"])})
        return labels
    return []


def report_counts(counts):
    result = {key: int(counts.get(key, 0)) for key in COUNT_KEYS}
    for name, numerator, denominator in (
        ("safety_legal_rate", "safety_legal", "defensive_strokes"),
        ("safety_success_rate", "safety_successes", "defensive_strokes"),
        ("snooker_success_rate", "snooker_successes", "defensive_strokes"),
        ("safety_reply_concession_rate", "safety_scoring_replies", "safety_actual_replies"),
        ("long_pot_success_rate", "long_pot_successes", "long_pot_attempts"),
        ("pot_success_rate", "attack_pots", "attack_strokes"),
    ):
        result[name] = result[numerator] / result[denominator] if result[denominator] else None
    result["shot_metric_version"] = METRIC_VERSION
    return result


def aggregate_reports(reports):
    reports = list(reports)
    if not reports or any(r is None or r.get("shot_metric_version") != METRIC_VERSION for r in reports):
        return None
    return report_counts({key: sum(r.get(key, 0) for r in reports) for key in COUNT_KEYS})


def pair_fields(reports):
    available = len(reports) == 2 and all(r is not None for r in reports)
    result = {"shot_metrics_available": available, "a_b_shot_statistics": reports if available else None,
              "shot_metric_definitions": metric_definitions()}
    for name in ("safety_legal_rate", "safety_success_rate", "snooker_success_rate", "safety_reply_concession_rate",
                 "long_pot_success_rate", "pot_success_rate"):
        result["a_b_" + name + "s"] = [r.get(name) if r else None for r in reports]
    return result


class ShotMetrics:
    def __init__(self):
        self.counts = empty_counts()

    def observe(self, detail):
        for key in COUNT_KEYS:
            self.counts[key] += detail.get("counts", {}).get(key, 0)

    def observe_reply(self, scored):
        self.counts["safety_actual_replies"] += 1
        self.counts["safety_scoring_replies"] += int(scored)

    def report(self):
        return report_counts(self.counts)


class TrainingShotMetrics:
    def __init__(self):
        self.groups = defaultdict(ShotMetrics)

    def observe(self, info):
        if info.get("worker_recovered") or not info.get("is_stroke", True):
            return
        detail = info.get("shot_metrics")
        if detail is not None:
            role = "learner" if info.get("learning_action", True) else "opponent"
            self.groups[role].observe(detail)
        realized = info.get("realized_safety_reply")
        if realized is not None:
            role = "learner" if realized["defender_learning"] else "opponent"
            self.groups[role].observe_reply(realized["scored"])

    def report(self):
        own = self.groups.get("learner", ShotMetrics()).report()
        return {**own, "shot_statistics_by_role": {k: v.report() for k, v in self.groups.items()}}

    def distributed_report(self, device, distributed=False):
        if not distributed:
            return self.report()
        import torch
        from torch import distributed as dist

        groups = {}
        for role in ("learner", "opponent"):
            c = self.groups.get(role, ShotMetrics()).counts
            vector = torch.tensor([c[k] for k in COUNT_KEYS], dtype=torch.int64, device=device)
            dist.all_reduce(vector)
            groups[role] = report_counts(dict(zip(COUNT_KEYS, vector.cpu().tolist())))
        return {**groups["learner"], "shot_statistics_by_role": groups}
