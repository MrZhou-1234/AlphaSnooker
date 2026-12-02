from __future__ import annotations

import argparse
import copy
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from .break_metrics import BreakMetrics, aggregate_break_reports
from .model import SearchConfig, load_config, write_json
from .physics import PooltoolSimulator
from .planner import Planner, perturb_physics, sample_execution_shot, wilson
from .pockets import perturb_table
from .match_metrics import ShotMetrics, aggregate_reports, pair_fields, stroke_metrics
from .rules import adjudicate
from .scenarios import curriculum_state
from .shot_quality import PLANNING_VERSION
from .tactical_acceptance import actual_route, stratum_context

_WORKER: dict = {}


def _break_fields(metrics):
    """One sufficient-statistics representation for serial/parallel/merged runs."""
    return {
        "a_b_break_metrics": metrics,
        "a_b_mean_breaks": [row["mean_break"] for row in metrics],
        "a_b_break_counts": [row["breaks"] for row in metrics],
        "a_b_fifty_plus": [row["fifty_plus"] for row in metrics],
        "a_b_centuries": [row["centuries"] for row in metrics],
        "break_metrics_available": True,
        "break_metrics_scope": (
            "completed nonzero visits across evaluated frames; unfinished visits "
            "at the stroke limit are excluded; legacy best-break field unchanged"
        ),
    }


def paired_evidence(results, seed):
    """Treat each complete seat-swapped seed pair as one independent unit."""
    paired_scores = []
    for first, second in zip(results[::2], results[1::2]):
        if (first["paired_seed"] != second["paired_seed"]
                or {first["a_seat"], second["a_seat"]} != {0, 1}):
            raise ValueError("Broken seat-swapped evaluation pair")
        if first["complete"] and second["complete"]:
            scores = {"win": 1.0, "draw": 0.5, "loss": 0.0}
            paired_scores.append(
                (scores[first["a_outcome"]] + scores[second["a_outcome"]]) / 2.0
            )
    lower = None
    if paired_scores:
        samples = np.asarray(paired_scores, dtype=np.float64)
        rng = np.random.default_rng(20261017 + seed)
        indices = rng.integers(0, len(samples), size=(4096, len(samples)))
        lower = float(np.quantile(samples[indices].mean(axis=1), 0.05))
    positive = sum(score > 0.5 for score in paired_scores)
    negative = sum(score < 0.5 for score in paired_scores)
    decisive = positive + negative
    pvalue = float(binomtest(positive, decisive, 0.5, alternative="greater").pvalue) if decisive else 1.0
    return {
        "paired_completed_pairs": len(paired_scores),
        "paired_a_win_rate": float(np.mean(paired_scores)) if paired_scores else None,
        "paired_a_win_rate_lower95": lower,
        "paired_interval_method": "seed-pair bootstrap one-sided 95%, 4096 resamples",
        "paired_positive_pairs": positive,
        "paired_negative_pairs": negative,
        "paired_tied_pairs": len(paired_scores) - decisive,
        "paired_sign_pvalue": pvalue,
        "paired_sign_method": "one-sided exact binomial sign test, tied pairs excluded",
    }


def _validate_merge_inputs(reports):
    """Refuse mismatched policies/protocols or recycled confirmation evidence."""
    def canonical(value):
        return json.dumps(value, sort_keys=True, allow_nan=False)

    first = reports[0]
    batch_fields = {"seed", "frames", "out", "workers", "register_rating",
                    "policy_a", "policy_b", "config",
                    "record_states", "record_values", "ratings_db", "merged_reports"}
    seen_seeds = set()
    reference = None
    for report in reports:
        identities = report.get("policy_identities")
        protocol = report.get("rating_protocol")
        config = report.get("config")
        if (not isinstance(identities, list) or len(identities) != 2
                or not all(isinstance(identity, dict) and identity.get("id")
                           for identity in identities)
                or not isinstance(protocol, dict) or not protocol
                or not isinstance(config, dict)):
            raise ValueError("Cannot merge unverified reports without policy identities, protocol and config")
        # Identity is checkpoint content and A/B order, not a frozen copy's path
        # or display name. The resolved protocol verifies config-file contents.
        identity = (canonical([item["id"] for item in identities]), canonical(protocol), canonical({
            key: value for key, value in config.items() if key not in batch_fields
        }))
        if reference is None:
            reference = identity
        elif reference != identity:
            raise ValueError("Cannot merge reports with different policy identities, protocol or configuration")
        rows = report.get("results")
        frames = report.get("frames")
        if (not isinstance(frames, int) or isinstance(frames, bool) or frames < 2
                or frames % 2 or not isinstance(rows, list) or len(rows) != frames):
            raise ValueError("Merged reports require every requested frame in complete seed pairs")
        if [row.get("frame") for row in rows] != list(range(frames)):
            raise ValueError("Frame numbers must be unique and ordered within each report")
        complete = wins = losses = draws = 0
        for a, b in zip(rows[::2], rows[1::2]):
            seed = a.get("paired_seed")
            if (not isinstance(seed, int) or isinstance(seed, bool)
                    or b.get("paired_seed") != seed
                    or {a.get("a_seat"), b.get("a_seat")} != {0, 1}):
                raise ValueError("Broken seat-swapped seed pair")
            if seed in seen_seeds:
                raise ValueError("Overlapping or duplicate paired seed in confirmation reports")
            seen_seeds.add(seed)
            for row in (a, b):
                if not isinstance(row.get("complete"), bool):
                    raise ValueError("Frame completion must be explicit")
                outcome = row.get("a_outcome")
                if row["complete"]:
                    if outcome not in ("win", "loss", "draw"):
                        raise ValueError("Completed frame has an invalid outcome")
                    complete += 1
                    wins += outcome == "win"
                    losses += outcome == "loss"
                    draws += outcome == "draw"
                elif outcome != "incomplete":
                    raise ValueError("Incomplete frame must not be counted as a result")
        expected = {"completed": complete, "incomplete_excluded_from_win_rate": frames - complete,
                    "a_wins": wins, "a_losses": losses, "a_draws": draws}
        if any(not isinstance(report.get(key), int) or isinstance(report.get(key), bool)
               or report[key] != value for key, value in expected.items()):
            raise ValueError("Report aggregate counts disagree with its frame results")
    return first


def merge_reports(reports):
    """Combine independent seed batches into one paired report.

    Used by the two-stage promotion gate: a candidate that passes the quick
    screen is re-played on a second, non-overlapping seed batch, and the
    promotion decision is made on the combined evidence rather than on the
    noisier first batch alone.
    """
    reports = list(reports)
    if not reports:
        raise ValueError("No reports to merge")
    if any(not isinstance(report, dict) or not report for report in reports):
        raise ValueError("Every confirmation batch must contain a valid report")
    first = _validate_merge_inputs(reports)
    results, offset = [], 0
    for report in reports:
        for row in report.get("results", []):
            results.append({**row, "frame": int(row.get("frame", 0)) + offset})
        offset += int(report.get("frames", len(report.get("results", []))))
    results.sort(key=lambda row: row["frame"])
    evidence = paired_evidence(results, int(first.get("config", {}).get("seed", 0)))
    frames = sum(int(report.get("frames", 0)) for report in reports)
    completed = sum(int(report.get("completed", 0)) for report in reports)
    incomplete = sum(int(report.get("incomplete_excluded_from_win_rate", 0)) for report in reports)
    wins = sum(int(report.get("a_wins", 0)) for report in reports)
    losses = sum(int(report.get("a_losses", 0)) for report in reports)
    draws = sum(int(report.get("a_draws", 0)) for report in reports)

    def pair_sum(key):
        return [sum(int(report.get(key, [0, 0])[index]) for report in reports) for index in (0, 1)]

    def pair_max(key):
        return [max(int(report.get(key, [0, 0])[index]) for report in reports) for index in (0, 1)]

    route_keys = set()
    for report in reports:
        route_keys.update(report.get("selected_scoring_route_diagnostics", {}))
    routes = {
        key: sum(int(report.get("selected_scoring_route_diagnostics", {}).get(key, 0))
                 for report in reports)
        for key in sorted(route_keys)
    }
    pots, strokes, fouls = pair_sum("a_b_scoring_stroke_counts"), pair_sum("a_b_physical_strokes"), pair_sum("a_b_foul_counts")
    seconds = [sum(float(report.get("a_b_decision_seconds", [0.0, 0.0])[index])
                   for report in reports) for index in (0, 1)]
    decisions = pair_sum("a_b_decision_counts")
    report = dict(first)
    report.update({
        "frames": frames,
        "completed": completed,
        "incomplete_excluded_from_win_rate": incomplete,
        "a_wins": wins,
        "a_losses": losses,
        "a_draws": draws,
        "a_scored_win_rate_completed": (wins + 0.5 * draws) / completed if completed else None,
        **evidence,
        "a_win_rate_completed": wins / completed if completed else None,
        "a_win_rate_wilson95": wilson(wins, completed) if completed else None,
        "a_b_scoring_stroke_rates": [pots[index] / max(1, strokes[index]) for index in (0, 1)],
        "a_b_foul_rates": [fouls[index] / max(1, strokes[index]) for index in (0, 1)],
        "a_b_best_breaks": pair_max("a_b_best_breaks"),
        "a_b_physical_strokes": strokes,
        "a_b_foul_counts": fouls,
        "a_b_scoring_stroke_counts": pots,
        "a_b_decision_seconds": seconds,
        "a_b_decision_counts": decisions,
        "a_b_mean_decision_seconds": [seconds[index] / max(1, decisions[index]) for index in (0, 1)],
        "selected_scoring_route_diagnostics": routes,
        "results": results,
        "config": {**first.get("config", {}), "frames": frames,
                   "merged_reports": len(reports)},
    })
    if all(isinstance(row.get("a_b_break_metrics"), list)
           and len(row["a_b_break_metrics"]) == 2 for row in reports):
        report.update(_break_fields([
            aggregate_break_reports(row["a_b_break_metrics"][index] for row in reports)
            for index in (0, 1)
        ]))
    else:
        # Older cached reports contain only best break: never invent their
        # missing visit counts or average them as zero-score visits.
        report.update(
            a_b_break_metrics=None, a_b_mean_breaks=[None, None],
            a_b_break_counts=[None, None], a_b_fifty_plus=[None, None],
            a_b_centuries=[None, None], break_metrics_available=False,
            break_metrics_scope="unavailable: at least one legacy report has no visit statistics",
        )
    report.update(pair_fields([aggregate_reports(
        row.get("a_b_shot_statistics", [None, None])[identity]
        if row.get("a_b_shot_statistics") else None for row in reports
    ) for identity in (0, 1)]))
    return report


def _init_worker(payload):
    """Load immutable evaluation config once per worker process."""
    _WORKER.clear()
    _WORKER.update(payload)
    table, physics, uncertainty, search_config = load_config(payload.get("config"))
    _WORKER.update(table=table, physics=physics, uncertainty=uncertainty,
                   search_config=search_config, policies={})
    sides=[]
    for key in ("config_a", "config_b"):
        path=payload.get(key)
        if path:
            t,p,u,side=load_config(path)
            if (asdict(t),asdict(p),asdict(u)) != (asdict(table),asdict(physics),asdict(uncertainty)):
                raise ValueError("Side configs may change search only; physical domains must match")
            sides.append(side)
        else:
            sides.append(search_config)
    _WORKER["side_search"] = sides


def _worker_policy(name):
    if name in ("heuristic", "random"):
        return None
    policies = _WORKER["policies"]
    if name not in policies:
        from .network import Policy

        policy = Policy(_WORKER["frozen"][name], _WORKER["device"])
        policy.max_candidates = int(_WORKER["candidates"])
        policies[name] = policy
    return policies[name]


def _play_frame(task):
    """Play one independent evaluation frame; safe to run in a worker process."""
    from .tactical_planning import search_options

    table, physics, uncertainty = _WORKER["table"], _WORKER["physics"], _WORKER["uncertainty"]
    frame, seed = int(task["frame"]), int(task["seed"])
    a_seat = frame % 2
    rng = np.random.default_rng(seed)
    if getattr(_WORKER["search_config"], "fixed_match_layout", False) and task["stage"] == "full":
        from .scenarios import fixed_curriculum_start
        state = fixed_curriculum_start("full",table,physics)
    else:
        state = curriculum_state(rng, task["stage"], table, physics)
    state = replace(state, player=0, ruleset=(
        "six_red" if task["stage"] == "six_red_match" else task["ruleset"]
    ))
    initial_scores = state.scores
    initial_state = state.to_dict() if task["record_states"] else None
    physics_actual = perturb_physics(physics, uncertainty, rng) if task["noise"] else physics
    actual_table = perturb_table(table, uncertainty, rng) if task["noise"] else table
    simulator = PooltoolSimulator(actual_table, physics_actual)
    search = SearchConfig(
        **search_options(_WORKER["search_config"]),
        seed=seed,
        max_candidates=int(task["candidates"]),
        cem_iterations=int(task["search_iterations"]),
        population=int(task["candidates"]),
        elites=min(8, int(task["candidates"])),
        robust_top_k=1,
        robust_samples=1,
        response_depth=0,
        directed_safety=task["directed_safety"],
        simple_attack_priority=task["simple_attack_priority"],
    )
    planners = [
        Planner(actual_table, physics, uncertainty, replace(
            search, **search_options(_WORKER["side_search"][0 if index == a_seat else 1]),
            seed=seed + index))
        for index in (0, 1)
    ]
    if _WORKER.get("legacy_root_b"):
        from .legacy_agent import Backend, LegacyPlanner
        if "legacy_backend" not in _WORKER:
            _WORKER["legacy_backend"]=Backend(_WORKER["legacy_root_b"])
        legacy_search=replace(search,**search_options(_WORKER["side_search"][1]),seed=seed+1-a_seat)
        planners[1-a_seat]=LegacyPlanner(_WORKER["legacy_backend"],actual_table,physics,uncertainty,
            legacy_search,_WORKER["frozen"][task["policy_b"]],_WORKER["device"])
    policy_a, policy_b = task["policy_a"], task["policy_b"]
    policies = {}
    for name in (policy_a, policy_b):
        policy = _worker_policy(name)
        if policy is not None:
            policies[name] = policy
    pots, fouls, strokes, breaks = [0, 0], [0, 0], [0, 0], [0, 0]
    break_trackers = [BreakMetrics(), BreakMetrics()]
    shot_trackers = [ShotMetrics(), ShotMetrics()]
    pending_safety_reply = None
    decision_seconds, decision_counts = [0.0, 0.0], [0, 0]
    risk_route_counts = {"target_jaw_before_pot": 0, "cue_cushion_before_first_ball": 0,
                         "target_cushion_before_pot": 0, "total_scoring_intent": 0}
    log, value_samples = [], []
    decision_latencies=[[],[]]
    while state.phase != "finished" and state.stroke < int(task["max_strokes"]):
        identity = 0 if state.player == a_seat else 1
        name = policy_a if identity == 0 else policy_b
        decision_started = time.perf_counter()
        # Keep search randomness attached to the seat, not the model identity.
        # Identical policies must replay the same game when the labels swap.
        candidates = planners[state.player].policy_candidates(
            state, int(task["candidates"]),
            risk_top_k=task["policy_risk_top_k"],
            risk_samples=task["policy_risk_samples"],
            noise=task["noise"],
        )
        if task["record_values"] and identity == 0 and name in policies:
            value_samples.append(
                {
                    "frame_id": str(seed),
                    "value": policies[name].value(state, actual_table, physics),
                    "player": state.player,
                }
            )
        if getattr(planners[state.player], "externally_selected", False):
            chosen=candidates[0]
        elif name == "random":
            chosen = candidates[int(rng.integers(len(candidates)))]
        elif name == "heuristic":
            chosen = candidates[0]
        else:
            chosen = policies[name].rank(state, candidates, actual_table, physics)[0]
        elapsed_decision = time.perf_counter() - decision_started
        decision_seconds[identity] += elapsed_decision
        decision_latencies[identity].append(elapsed_decision)
        decision_counts[identity] += 1
        nominal_route = chosen.tactics.get("nominal_route", {})
        if chosen.transition.points:
            risk_route_counts["total_scoring_intent"] += 1
            for flag in ("target_jaw_before_pot", "cue_cushion_before_first_ball",
                         "target_cushion_before_pot"):
                risk_route_counts[flag] += bool(nominal_route.get(flag))
        shot, execution_constraints = sample_execution_shot(
            chosen.shot, state, actual_table, physics, uncertainty, rng, task["noise"]
        )
        outcome = simulator.simulate(state, shot, execution=True)
        tr = adjudicate(state, shot, outcome, actual_table, physics,intended_shot=chosen.shot)
        shot_detail = stroke_metrics(state, chosen.shot, shot, outcome, tr,
                                     actual_table, physics, uncertainty, reply_simulator=simulator)
        if pending_safety_reply is not None and pending_safety_reply[0] == state.player and not shot.decision:
            scored = bool(tr.points and not tr.foul_points)
            shot_trackers[pending_safety_reply[1]].observe_reply(scored)
            pending_safety_reply[2]["actual_opponent_reply_scored"] = scored
        pending_safety_reply = ((tr.state.player, identity, shot_detail)
                                if shot_detail.get("reply_assessment") == "actual_final_positions"
                                else None)
        shot_trackers[identity].observe(shot_detail)
        pots[identity] += bool(tr.points)
        fouls[identity] += bool(tr.foul_points)
        strokes[identity] += not bool(shot.decision)
        breaks[identity] = max(breaks[identity], tr.state.break_points)
        if not shot.decision:
            break_trackers[identity].observe(
                tr.state.break_points, terminal=tr.state.phase == "finished",
                visit_ended=(tr.state.player != state.player
                             or tr.state.referee_required == "respotted_black_player_selection"),
            )
        log.append(
            {
                "shot_metrics": shot_detail,
                "stroke": state.stroke,
                "player": state.player,
                "policy": name,
                "shot": asdict(shot),
                "points": tr.points,
                "foul_points": tr.foul_points,
                "break_points": tr.state.break_points,
                "scores": tr.state.scores,
                "foul_reasons": tr.reasons,
                "execution_constraints": execution_constraints,
                "nominal_route": nominal_route,
                "actual_route": actual_route(outcome, chosen.shot.target_id),
                "stratum": stratum_context(state, chosen.shot, getattr(chosen, "outcome", None), actual_table, physics),
                "policy_risk_screen": chosen.tactics.get("policy_risk_screen"),
                "quality_screen": chosen.tactics.get("quality_screen"),
                "next_position": chosen.tactics.get("position"),
                "defense": chosen.tactics.get("defense"),
                "candidate_diagnostics": dict(planners[state.player].last_candidate_diagnostics),
            }
        )
        if task["record_states"]:
            log[-1].update(
                state_before=state.to_dict(),
                nominal={"shot": asdict(chosen.shot), "points": chosen.transition.points},
                candidate_diagnostics=copy.deepcopy(
                    getattr(planners[state.player], "last_candidate_diagnostics", {})
                ),
            )
        state = tr.state
        if task["record_states"]:
            log[-1]["state_after"] = state.to_dict()
        if state.referee_required == "respotted_black_player_selection":
            state = replace(state, player=int(rng.integers(2)), referee_required=None)
    complete = state.phase == "finished"
    for tracker in break_trackers:
        tracker.finish(truncated=not complete)
    break_reports = [tracker.report() for tracker in break_trackers]
    shot_reports = [tracker.report() for tracker in shot_trackers]
    policy_by_seat = {a_seat: policy_a, 1 - a_seat: policy_b}
    margin = state.scores[a_seat] - state.scores[1 - a_seat]
    winner = (
        state.winner
        if state.winner is not None
        else (a_seat if margin > 0 else 1 - a_seat if margin < 0 else None)
    )
    result = {
        "frame": frame,
        "paired_seed": seed,
        "a_seat": a_seat,
        "complete": complete,
        "a_outcome": (
            "incomplete" if not complete else "draw" if winner is None
            else "win" if winner == a_seat else "loss"
        ),
        "scores": state.scores,
        "initial_scores": initial_scores,
        "strokes": state.stroke,
        "a_margin": margin,
        "max_stroke_limit": int(task["max_strokes"]),
        **_break_fields(break_reports),
        **pair_fields(shot_reports),
    }
    game_metrics = {
        "schema_version": "game_metrics_v1",
        "frame": frame,
        "complete": complete,
        "players": [
            {
                "seat": seat,
                "policy": policy_by_seat[seat],
                "total_points": int(state.scores[seat]),
                "fouls": int(fouls[identity]),
                "strokes": int(strokes[identity]),
                "pots": int(pots[identity]),
                "single_break_scores": [int(value) for value in break_trackers[identity].values],
                "single_break_max": int(break_reports[identity].get("max_break", 0)),
                "single_break_mean": float(break_reports[identity].get("mean_break", 0.0)),
                "fifty_plus": int(break_reports[identity].get("fifty_plus", 0)),
                "centuries": int(break_reports[identity].get("centuries", 0)),
                "break_points_sum": int(break_reports[identity].get("break_points_sum", 0)),
                "breaks": int(break_reports[identity].get("breaks", 0)),
                **shot_reports[identity],
            }
            for seat in (0, 1)
            for identity in (0 if seat == a_seat else 1,)
        ],
    }
    frame_record = {
        "result": result,
        "strokes": log,
        "decision_latencies": decision_latencies,
        "game_metrics": game_metrics,
    }
    if initial_state is not None:
        frame_record.update(initial_state=initial_state, table=asdict(actual_table),
                            physics=asdict(physics), uncertainty=asdict(uncertainty))
    return {
        "result": result,
        "frame_record": frame_record,
        "pots": pots,
        "fouls": fouls,
        "strokes": strokes,
        "breaks": breaks,
        "break_metrics": break_reports,
        "shot_statistics": shot_reports,
        "game_metrics": game_metrics,
        "decision_seconds": decision_seconds,
        "decision_counts": decision_counts,
        "decision_latencies": decision_latencies,
        "risk_route_counts": risk_route_counts,
        "value_samples": value_samples,
        "winner": winner,
    }


def _task(frame, args):
    return {
        "frame": frame,
        "seed": args.seed + frame // 2,
        "stage": args.stage,
        "ruleset": getattr(args, "ruleset", "standard"),
        "max_strokes": args.max_strokes,
        "candidates": args.candidates,
        "search_iterations": args.search_iterations,
        "noise": bool(getattr(args, "noise", False)),
        "policy_a": args.policy_a,
        "policy_b": args.policy_b,
        "policy_risk_top_k": getattr(args, "policy_risk_top_k", 4),
        "policy_risk_samples": getattr(args, "policy_risk_samples", 3),
        "directed_safety": getattr(args, "directed_safety", True),
        "simple_attack_priority": getattr(args, "simple_attack_priority", True),
        "record_states": bool(getattr(args, "record_states", False)),
        "record_values": bool(getattr(args, "record_values", False)),
    }


def run(args):
    if getattr(args, "planning_version", PLANNING_VERSION) != PLANNING_VERSION:
        raise ValueError("Requested planning version differs from the installed planner")
    if args.frames < 2 or args.frames % 2:
        raise ValueError("Use an even number >=2 for paired, seat-swapped evaluation")
    if min(args.max_strokes, args.candidates) < 1 or args.search_iterations < 0:
        raise ValueError("Invalid evaluation search or stroke budget")
    if min(getattr(args, "policy_risk_top_k", 4), getattr(args, "policy_risk_samples", 3)) < 0:
        raise ValueError("Policy risk budgets cannot be negative")
    workers = int(getattr(args, "workers", 1) or 1)
    if workers < 1:
        raise ValueError("workers must be positive")
    workers = min(workers, max(1, args.frames // 2))
    table, physics, uncertainty, _ = load_config(args.config)
    from .ratings.ai import evaluation_protocol, freeze_policy

    rating_protocol = evaluation_protocol(args, table, physics, uncertainty)
    from .robustness import source_identity
    rating_protocol["source_identity"] = source_identity()
    rating_protocol["side_search_configs"] = [
        asdict(load_config(getattr(args,key,None) or args.config)[3])
        for key in ("config_a","config_b")]
    legacy_root=getattr(args,"legacy_root_b",None)
    if legacy_root:
        import hashlib
        legacy=Path(legacy_root).resolve()/'src/snooker_ai'
        physical=('physics.py','pockets.py','rules.py','cueing.py','table_geometry.py')
        for name in physical:
            if (legacy/name).read_bytes().replace(b'\r\n',b'\n')!=(Path(__file__).parent/name).read_bytes().replace(b'\r\n',b'\n'):
                raise ValueError('Frozen baseline has different physics/rules: '+name)
        rating_protocol['frozen_baseline_source']={str(p.relative_to(legacy)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(legacy.rglob('*.py'))}
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    frozen, identities = {}, []
    for name in (args.policy_a, args.policy_b):
        if name not in frozen:
            frozen[name] = freeze_policy(name, output.parent.parent / "rating_models")
        identities.append(frozen[name][1])
    payload = {
        "config": args.config,
        "legacy_root_b":getattr(args,"legacy_root_b",None),
        "config_a": getattr(args,"config_a",None),
        "config_b": getattr(args,"config_b",None),
        "device": args.device,
        "candidates": args.candidates,
        "frozen": {name: frozen[name][0] for name in (args.policy_a, args.policy_b)
                   if name not in ("heuristic", "random")},
    }
    tasks = [_task(frame, args) for frame in range(args.frames)]
    wins, losses, draws, incomplete = 0, 0, 0, 0
    pots, fouls, strokes, breaks = [0, 0], [0, 0], [0, 0], [0, 0]
    decision_seconds, decision_counts = [0.0, 0.0], [0, 0]
    results, outputs, calibration_rows = [], [], []
    risk_route_counts = {"target_jaw_before_pot": 0, "cue_cushion_before_first_ball": 0,
                         "target_cushion_before_pot": 0, "total_scoring_intent": 0}

    def consume(output_row):
        nonlocal wins, losses, draws, incomplete
        result = output_row["result"]
        outputs.append(output_row)
        results.append(result)
        if result["complete"]:
            if output_row["winner"] == result["a_seat"]:
                wins += 1
            elif output_row["winner"] is not None:
                losses += 1
            else:
                draws += 1
        else:
            incomplete += 1
        for identity in (0, 1):
            pots[identity] += output_row["pots"][identity]
            fouls[identity] += output_row["fouls"][identity]
            strokes[identity] += output_row["strokes"][identity]
            breaks[identity] = max(breaks[identity], output_row["breaks"][identity])
            decision_seconds[identity] += output_row["decision_seconds"][identity]
            decision_counts[identity] += output_row["decision_counts"][identity]
        for key, value in output_row["risk_route_counts"].items():
            risk_route_counts[key] = risk_route_counts.get(key, 0) + value
        if output_row["value_samples"] and result["complete"] and output_row["winner"] is not None:
            calibration_rows.extend(
                {**row, "won": int(row["player"] == output_row["winner"])}
                for row in output_row["value_samples"]
            )
        write_json(output / f"frame_{result['frame']:04d}.json", output_row["frame_record"])
        print(json.dumps(result), flush=True)

    started = time.perf_counter()
    if workers == 1:
        _init_worker(payload)
        for task in tasks:
            consume(_play_frame(task))
    else:
        context = get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=context,
            initializer=_init_worker,
            initargs=(payload,),
        ) as pool:
            futures = [pool.submit(_play_frame, task) for task in tasks]
            for future in as_completed(futures):
                consume(future.result())
    results.sort(key=lambda row: row["frame"])
    evidence = paired_evidence(results, args.seed)
    completed = args.frames - incomplete
    report = {
        "rating_protocol": rating_protocol,
        "policy_identities": identities,
        "policy_a": args.policy_a,
        "policy_b": args.policy_b,
        "frames": args.frames,
        "completed": completed,
        "incomplete_excluded_from_win_rate": incomplete,
        "a_wins": int(wins),
        "a_losses": int(losses),
        "a_draws": int(draws),
        "a_scored_win_rate_completed":
            (wins + 0.5 * draws) / completed if completed else None,
        **evidence,
        "a_win_rate_completed": wins / completed if completed else None,
        "a_win_rate_wilson95": wilson(wins, completed) if completed else None,
        "a_b_scoring_stroke_rates": [pots[i] / max(1, strokes[i]) for i in (0, 1)],
        "a_b_foul_rates": [fouls[i] / max(1, strokes[i]) for i in (0, 1)],
        "a_b_best_breaks": breaks,
        **_break_fields([
            aggregate_break_reports(row["break_metrics"][identity] for row in outputs)
            for identity in (0, 1)
        ]),
        "a_b_physical_strokes": strokes,
        "a_b_foul_counts": fouls,
        "a_b_scoring_stroke_counts": pots,
        "a_b_decision_seconds": decision_seconds,
        "a_b_decision_counts": decision_counts,
        "a_b_mean_decision_seconds": [decision_seconds[i] / max(1, decision_counts[i]) for i in (0, 1)],
        "a_b_decision_latency_seconds": [
            {"p50": float(np.quantile(values,.5)), "p95": float(np.quantile(values,.95)), "count":len(values)} if values else None
            for identity in (0,1)
            for values in [[value for row in outputs for value in row.get("decision_latencies",[[],[]])[identity]]]
        ],
        "planning_version": PLANNING_VERSION,
        "config": {**vars(args), "planning_version": PLANNING_VERSION, "workers": workers},
        **pair_fields([aggregate_reports(row.get("shot_statistics", [None, None])[identity]
                                        for row in outputs) for identity in (0, 1)]),
        "selected_scoring_route_diagnostics": risk_route_counts,
        "results": results,
        "wall_seconds": time.perf_counter() - started,
        "limitation": "Simplified referee rules, simulated opponents and physics; not evidence of professional human strength.",
    }
    write_json(output / "report.json", report)
    if getattr(args, "register_rating", False) and identities[0]["id"] != identities[1]["id"]:
        try:
            from .ratings.ai import register_evaluation

            registered = register_evaluation(report, output / "report.json",
                                             getattr(args, "ratings_db", None))
            print(json.dumps({"elo_registration": registered}), flush=True)
        except Exception as error:
            # A database/ratings problem must not discard a completed evaluation
            # or change a training policy, optimizer or champion decision.
            print(json.dumps({"elo_warning": f"{type(error).__name__}: {error}"}), flush=True)
    if getattr(args, "record_values", False):
        (output / "value_labels.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in calibration_rows), encoding="utf8"
        )
    return report


def main():
    p = argparse.ArgumentParser(description="Paired seat-swapped benchmark")
    p.add_argument("--policy-a", default="heuristic", help="heuristic, random, or checkpoint path")
    p.add_argument("--policy-b", default="random")
    p.add_argument("--frames", type=int, default=20)
    p.add_argument(
        "--stage",
        default="three_red",
        choices=[
            "clearance",
            "one_red",
            "three_red",
            "six_red",
            "full",
            "difficult",
            "mixed",
            "score_tactics",
            "endgame",
            "six_red_match",
            "skills",
        ],
    )
    p.add_argument("--max-strokes", type=int, default=300)
    p.add_argument("--candidates", type=int, default=32)
    p.add_argument("--search-iterations", type=int, default=1)
    p.add_argument("--seed", type=int, default=10000)
    p.add_argument("--policy-risk-top-k", type=int, default=4)
    p.add_argument("--policy-risk-samples", type=int, default=3)
    p.add_argument("--noise", action="store_true")
    p.add_argument("--directed-safety", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--simple-attack-priority", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--record-states", action="store_true",
                   help="Record exact decision states for independent fixed-state diagnostics")
    p.add_argument("--ruleset", choices=("standard", "six_red", "shootout"), default="standard")
    p.add_argument(
        "--record-values",
        action="store_true",
        help="Export completed-frame labels for frame-grouped win-probability calibration",
    )
    p.add_argument("--config")
    p.add_argument("--legacy-root-b",help="Run B in a process-isolated frozen source package")
    p.add_argument("--config-a",help="A-only search config; same physical domain required")
    p.add_argument("--config-b",help="B-only search config; same physical domain required")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="runs/evaluation")
    p.add_argument("--workers", type=int, default=1,
                   help="Independent frame workers; each frame has its own RNG and seed")
    p.add_argument("--register-rating", action=argparse.BooleanOptionalAction, default=True,
                   help="Register complete paired results in the local versioned Elo league")
    p.add_argument("--ratings-db", help="Override SNOOKER_RATINGS_DB or ratings/league.sqlite3")
    args = p.parse_args()
    print(json.dumps(run(args), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
