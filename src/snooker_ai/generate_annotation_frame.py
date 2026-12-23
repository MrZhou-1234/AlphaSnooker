"""Generate one complete 15-red annotation frame with all root-pool candidates."""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, replace
from datetime import datetime, timezone
from itertools import groupby, islice
from pathlib import Path
from uuid import UUID, uuid4, uuid5

import numpy as np

from .cueing import make_executable
from .model import SearchConfig, Shot, State, TableConfig, load_config
from .network import Policy
from .physics import SimulationFailure
from .planner import Planner
from .planning_budget import PlanningBudget
from .progressive_planner import seed_shots
from .scenarios import fixed_curriculum_start
from .shot_feedback import direct_corner_correction, verified_direct_pot
from .shot_quality import PLANNING_VERSION

_worker_planner = None


def _initialize_worker(table, physics, uncertainty, search):
    global _worker_planner
    _worker_planner = Planner(table, physics, uncertainty, search)


def _evaluate_candidate(item):
    state, shot, goal = item
    return _worker_planner.evaluate(state, shot, goal)


class FramePlanner(Planner):
    """Use the interactive seeds with a fixed, reproducible root search budget."""

    executor = None

    def candidates(self, state, goal=None):
        if state.pending_choices:
            return super().candidates(state, goal)
        seed_budget = PlanningBudget(float("inf"))
        seeds = seed_shots(state, self.table, self.physics, False, seed_budget)
        limit = self.search.max_candidates
        shots, seen = [], set()
        for seed in islice(seeds, limit * 4):
            shot = make_executable(state, seed, self.table, self.physics)
            if shot is None or shot in seen:
                continue
            seen.add(shot)
            shots.append(shot)
            if len(shots) >= limit:
                break
        results = ([self.evaluate(state, shot, goal) for shot in shots] if self.executor is None
                   else self.executor.map(_evaluate_candidate, ((state, shot, goal) for shot in shots)))
        # Refine seeds before fixing the annotation slate. Keep one candidate
        # per seed and its original spin/speed, including uncorrectable misses.
        pool = []
        remaining = self.search.shot_feedback_budget
        for seed, candidate in zip(shots, results):
            if candidate is None:
                continue
            if remaining and seed.intent == "attack":
                adjusted = direct_corner_correction(state, seed, candidate.outcome, self.table, self.physics)
                if adjusted is not None and adjusted not in seen:
                    remaining -= 1
                    alternative = self.evaluate(state, adjusted, goal)
                    if verified_direct_pot(alternative, seed.pocket_id):
                        seen.add(adjusted)
                        candidate = alternative
            pool.append(candidate)
        if not any(not c.transition.foul_points for c in pool):
            for candidate in super().candidates(state, goal):
                if candidate.shot not in seen:
                    seen.add(candidate.shot)
                    pool.append(candidate)
        self.last_candidate_diagnostics = {}
        return sorted(pool, key=lambda candidate: candidate.value, reverse=True)

    def apply_preferences(self, state, selected, *, noise=True, pool=None):
        if state.cue_in_hand:
            # These placements and strokes still receive the normal finalist
            # execution checks. The interactive large placement sweep is omitted.
            return selected
        return super().apply_preferences(state, selected, noise=noise, pool=pool)


def resume_rows(path):
    if not path:
        return []
    # A copied .partial may end mid-position while its generating process exits.
    rows = []
    with Path(path).open(encoding="utf-8-sig") as file:
        for line in file:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                if file.readline():
                    raise
                break
    groups = []
    for position, batch in groupby(rows, key=lambda row: row["candidate"]["position"]):
        batch = list(batch)
        if len(batch) != batch[0]["candidate"]["count"]:
            break
        if position != len(groups) + 1 or not batch[0]["candidate"]["advanced"]:
            raise ValueError("The resumed annotation frame has an invalid main line")
        groups.append(batch)
    return groups


def compact_events(events):
    return [{key: value for key, value in event.items() if key != "balls"} for event in events]


def scoreless_tail(groups):
    count = 0
    for batch in reversed(groups):
        first = batch[0]
        if first["state"]["scores"] != first["next_state"]["scores"]:
            break
        count += 1
    return count


def write_frame(out, *, config=None, checkpoint=None, seed=42, max_decisions=350, workers=1, resume=None):
    table, physics, uncertainty, configured = load_config(config)
    search = replace(
        SearchConfig.quick(), seed=seed, max_candidates=12, cem_iterations=0,
        robust_samples=2, response_depth=0, response_candidates=2,
        skill_budget=4, tactical_trials=2, tactical_top_k=1, continuation_depth=1,
        continuation_top_k=1, reply_probe_budget=2, in_hand_candidates=6,
        in_hand_assess_top_k=2, in_hand_assess_samples=4, in_hand_confirm_top_k=1,
        in_hand_confirm_samples=32, escape_refine_budget=8, escape_assess_top_k=1,
        shot_feedback_budget=4, cushion_rest_seeds=configured.cushion_rest_seeds,
        simple_attack_priority=True, directed_safety=True,
    )
    policy = Policy(checkpoint, "cpu") if checkpoint else None
    planner = FramePlanner(table, physics, uncertainty, search, policy)
    state = fixed_curriculum_start("full", table, physics)
    groups = resume_rows(resume)
    if groups:
        first = groups[0][0]
        if first["candidate"]["frame_seed"] != seed or TableConfig(**first["table"]) != table:
            raise ValueError("The resumed annotation frame uses a different seed or table")
        frame_id, created = UUID(first["candidate"]["frame_id"]), first["created_at"]
        state = State.from_dict(groups[-1][0]["next_state"])
    else:
        frame_id, created = uuid4(), datetime.now(timezone.utc).isoformat()
    fixed = dict(table=asdict(table), physics=asdict(physics), uncertainty=asdict(uncertainty),
                 noise_enabled=False, created_at=created, schema_version=1, source="manual_simulated_stroke")
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_suffix(".partial")
    total = sum(map(len, groups))
    scoreless = scoreless_tail(groups)
    executor = (ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"),
                                    initializer=_initialize_worker,
                                    initargs=(table, physics, uncertainty, search))
                if workers > 1 else nullcontext())
    with executor as pool_executor, partial.open("x", encoding="utf-8", newline="\n") as output:
        planner.executor = pool_executor
        for batch in groups:
            for row in batch:
                row["outcome"]["events"] = compact_events(row["outcome"]["events"])
                row["cue_cushion_contacts"] = compact_events(row["cue_cushion_contacts"])
                output.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
        output.flush()
        for number in range(len(groups) + 1, max_decisions + 1):
            if state.phase == "finished":
                break
            observed = []
            plan = None
            tactics = ("auto", "safety")
            if state.phase == "clearance" and not state.pending_choices and scoreless >= 10:
                tactics = ("attack", *tactics)
            for tactic in tactics:
                try:
                    plan = planner.plan(state, tactic=tactic, observe_candidates=observed.extend)
                    selection_rule = {"attack": "expanded_clearance_attack",
                                      "auto": "normal", "safety": "fallback_safety"}[tactic]
                    break
                except SimulationFailure:
                    continue
            if plan is None:
                recovery = Planner(table, physics, uncertainty, replace(search, robust_top_k=8), policy)
                plan = recovery.plan(state, observe_candidates=observed.extend)
                selection_rule = "expanded_recovery"
            best = Shot(**plan["shot"])
            pool = {candidate.shot: candidate for candidate in observed}
            if best not in pool:
                candidate = planner.evaluate(state, best)
                if candidate is None:
                    raise RuntimeError("The top-priority stroke could not be replayed")
                pool[best] = candidate
            # Rank verified finalists first, then retain every other root candidate.
            order = list(dict.fromkeys((best, *(Shot(**item["shot"]) for item in plan["alternatives"]), *pool)))
            order = [shot for shot in order if shot in pool]
            before = state.to_dict()
            for index, shot in enumerate(order, start=1):
                candidate, chosen = pool[shot], index == 1
                transition, outcome = candidate.transition, candidate.outcome
                after = transition.state.to_dict()
                execution = asdict(shot)
                if chosen:
                    state = transition.state
                    if state.referee_required == "respotted_black_player_selection":
                        player = int(np.random.default_rng(seed + number + 1).integers(2))
                        state = replace(state, player=player, referee_required=None)
                    after = state.to_dict()
                physical = asdict(outcome)
                # Paths are regenerated from the exact stored stroke on first replay.
                physical["trajectories"] = {}
                physical["trajectories_3d"] = {}
                physical["events"] = compact_events(physical["events"])
                metadata = dict(frame_id=frame_id.hex, position=number, index=index,
                                count=len(order), advanced=chosen, frame_seed=seed,
                                planner=PLANNING_VERSION, candidate_budget=search.max_candidates,
                                selection_rule=selection_rule,
                                checkpoint=Path(checkpoint).name if checkpoint else None)
                row = dict(fixed, id=uuid5(frame_id, f"{number}/{index}").hex, rating=None, note="",
                           note_tags=[], manual_results={}, desired_cue_m=None, desired_cue_region=None,
                           cue_in_desired_region=None, state=before, next_state=after, shot=execution,
                           executed_shot=execution, requested_shot=None, outcome=physical,
                           points=transition.points, foul_points=transition.foul_points,
                           foul_reasons=transition.reasons, seed=seed + number, candidate=metadata,
                           cue_destination_m=outcome.final_positions.get("cue"),
                           cue_cushion_contacts=[e for e in physical["events"]
                                                 if "cushion" in e["type"] and tuple(e["ids"][:1]) == ("cue",)])
                output.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
            total += len(order)
            scoreless = scoreless + 1 if tuple(before["scores"]) == state.scores else 0
            output.flush()
            print(json.dumps({"position": number, "strokes": state.stroke, "candidates": len(order),
                              "scores": state.scores, "reds": len(state.reds), "phase": state.phase,
                              "total_candidates": total}), flush=True)
            if state.phase == "finished":
                break
        else:
            raise RuntimeError("Frame did not finish. The incomplete data was kept as .partial.")
    partial.replace(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--config")
    parser.add_argument("--checkpoint")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-decisions", type=int, default=350)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", type=Path, help="An existing .partial from the same seed/config")
    args = parser.parse_args(argv)
    if args.max_decisions < 1 or not 1 <= args.workers <= 32:
        parser.error("Decision cap must be positive and workers must be between 1 and 32")
    import torch

    torch.set_num_threads(1)
    write_frame(**vars(args))


if __name__ == "__main__":
    main()
