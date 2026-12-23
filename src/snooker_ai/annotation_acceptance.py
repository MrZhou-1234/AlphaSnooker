"""Check annotation isolation and compare trained checkpoints on held-out positions."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean

import numpy as np

from .annotation_safety_audit import physical_key
from .annotations import load_annotations
from .model import Shot, State
from .phase2_validation_data import geometry_hash
from .recording import atomic_json
from .robustness_data import digest


def origin(row):
    info = row.get("candidate") or {}
    if info.get("source_group") is not None:
        return f"source:{info['source_group']}"
    if info.get("frame_id"):
        return f"frame:{info['frame_id']}"
    return None


def read_split(path):
    rows = list(load_annotations(path))
    if not rows:
        raise ValueError(f"Empty annotation split: {path}")
    identities = set()
    for row in rows:
        if row["id"] in identities:
            raise ValueError(f"Duplicate annotation ID in {path}: {row['id']}")
        identities.add(row["id"])
    return rows


def check_isolation(train, holdout):
    def identifiers(rows):
        return {"row": {row["id"] for row in rows},
                "origin": {origin(row) for row in rows} - {None},
                "frame": {row["candidate"]["frame_id"] for row in rows if row.get("candidate")},
                "geometry": {geometry_hash(State.from_dict(row["state"])) for row in rows}}

    left, right = identifiers(train), identifiers(holdout)
    shared = {key: len(left[key] & right[key]) for key in left}
    if any(shared.values()):
        raise ValueError("Train/holdout overlap: " + json.dumps(shared))
    return {"shared": shared,
            "train": {"rows": len(train), "rated": sum(row.get("rating") is not None for row in train),
                      "source_groups": len(left["origin"]), "geometry": len(left["geometry"]),
                      "rows_without_origin": sum(origin(row) is None for row in train)},
            "holdout": {"rows": len(holdout), "rated": sum(row.get("rating") is not None for row in holdout),
                        "source_groups": len(right["origin"]), "geometry": len(right["geometry"]),
                        "rows_without_origin": sum(origin(row) is None for row in holdout)}}


def compare_rankers(rows, baseline, challenger, min_gap, min_groups):
    import torch

    from .features import stack_observations
    from .network import Policy, to_torch
    from .train_annotations import prepare_preferences

    torch.set_num_threads(1)
    base, tuned = Policy(baseline), Policy(challenger)
    if base.algorithm != tuned.algorithm:
        raise ValueError("Ranker comparison requires the same PPO or Double DQN architecture family")
    positions = defaultdict(list)
    for row in rows:
        if row.get("rating") is not None:
            key = [row["state"], row["table"], row["physics"], row["uncertainty"]]
            positions[json.dumps(key, sort_keys=True)].append(row)
    values, pairs_total = defaultdict(list), 0
    for key, position in positions.items():
        samples, pairs, _ = prepare_preferences(position, min_gap)
        if not pairs:
            continue
        obs = to_torch(stack_observations(samples), "cpu")
        scores = []
        with torch.inference_mode():
            for policy in (base, tuned):
                logits, _ = policy.model(obs)
                scores.append(mean(1.0 if logits[high,0] > logits[low,0] else
                                   .5 if logits[high,0] == logits[low,0] else 0.0
                                   for high,low,_ in pairs))
        values[origin(position[0]) or f"untracked:{key}"].append(scores)
        pairs_total += len(pairs)
    base_id = {"path": str(baseline), "sha256": digest(baseline)}
    tuned_id = {"path": str(challenger), "sha256": digest(challenger)}
    report = {"baseline": base_id, "challenger": tuned_id, "algorithm": base.algorithm,
              "usable_positions": sum(map(len, values.values())), "usable_pairs": pairs_total,
              "source_groups_with_pairs": len(values)}
    if not values:
        return {**report, "status": "waiting_for_heldout_preferences"}
    samples = np.asarray([np.mean(rows, axis=0) for rows in values.values()])
    changes = samples[:,1] - samples[:,0]
    lower = None
    if len(values) >= 2:
        rng = np.random.default_rng(621301)
        drawn = rng.integers(0, len(values), (4096,len(values)))
        lower = float(np.quantile(changes[drawn].mean(axis=1), .05))
    status = "insufficient_source_groups" if len(values) < min_groups else (
        "improved_on_heldout" if lower is not None and lower > 0 else "inconclusive")
    return {**report, "status": status, "baseline_pair_accuracy": float(samples[:,0].mean()),
            "challenger_pair_accuracy": float(samples[:,1].mean()), "accuracy_change": float(changes.mean()),
            "change_lower95": lower, "min_source_groups": min_groups,
            "averaging": "equal weight per source match, then per rated position"}


def summary_by_split(report):
    result = {}
    for split in sorted({case["split"] for case in report["cases"]}):
        cases = [case for case in report["cases"] if case["split"] == split]
        arms = sorted(cases[0]["arms"])
        entry = {"cases": len(cases), "rows": sum(len(case["rows"]) for case in cases),
                 "included_annotation_cases": sum(bool(case["rows"]) for case in cases), "arms": {}}
        for arm in arms:
            rounds = [case["arms"][arm] for case in cases]
            info = {"cases_with_legal_defense": sum(bool(row["nominal_legal_defenses"]) for row in rounds),
                    "verified_safe_coverage": sum(row["verified_safe_available"] for row in rounds),
                    "checked_defenses": dict(Counter(review["grade"] for row in rounds for review in row["reviewed"])),
                    "budget_stops": sum(bool(row["budget"]["stop"]) for row in rounds),
                    "allocated_root_slots": dict(Counter(row["budget"]["allocated"] for row in rounds)),
                    "verified_coverage_by_stratum": {
                        tag: [sum(case["arms"][arm]["verified_safe_available"]
                                  for case in cases if case["tag"] == tag),
                              sum(case["tag"] == tag for case in cases)]
                        for tag in sorted({case["tag"] for case in cases})},
                    "models": {name: {"defense_attribution": dict(Counter(
                        row["models"][name]["attribution"] for row in rounds)),
                        "overall_top_scoring": sum(bool(row["models"][name]["top_points"]) for row in rounds)}
                        for name in rounds[0]["models"]}}
            if arm != "baseline":
                info.update(new_candidates=sum(row["new_candidates"] for row in rounds),
                            new_legal_candidates=sum(row["new_legal_candidates"] for row in rounds),
                            new_legal_scoring_candidates=sum(row["new_legal_scoring_candidates"] for row in rounds))
                def verified_new(case):
                    alternate = case["arms"][arm]
                    originals = {physical_key(Shot(**row["shot"])) for row in case["arms"]["baseline"]["candidates"]}
                    generated = {physical_key(Shot(**row["shot"])) for row in alternate["candidates"]
                                 if row["origin"] == arm and not row["foul"]} - originals
                    return any(r["grade"] == "no_leak_observed" and physical_key(Shot(**r["shot"])) in generated
                               for r in alternate["reviewed"])

                info["cases_with_new_verified_defense"] = sum(verified_new(case) for case in cases)
                differences = [int(case["arms"][arm]["verified_safe_available"])
                               - int(case["arms"]["baseline"]["verified_safe_available"]) for case in cases]
                info["paired_coverage"] = {"gained": differences.count(1), "lost": differences.count(-1),
                                           "unchanged": differences.count(0)}
            entry["arms"][arm] = info
        result[split] = entry
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path)
    parser.add_argument("--holdout", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--challenger", type=Path)
    parser.add_argument("--physics-audit", type=Path,
                        help="Frozen baseline versus expanded/learned candidate audit JSON")
    parser.add_argument("--min-score-gap", type=int, default=5)
    parser.add_argument("--min-source-groups", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if (bool(args.train) != bool(args.holdout) or bool(args.baseline) != bool(args.challenger)
            or (args.baseline and not args.holdout) or (not args.train and not args.physics_audit)
            or args.min_source_groups < 2 or not 1 <= args.min_score_gap <= 100):
        parser.error("Provide both splits, both ranking models when comparing scores, or a physics audit")
    report = {}
    heldout_geometries = set()
    if args.train:
        train, holdout = read_split(args.train), read_split(args.holdout)
        report["isolation"] = check_isolation(train, holdout)
        heldout_geometries = {geometry_hash(State.from_dict(row["state"])) for row in holdout}
        if args.baseline:
            report["ranking"] = compare_rankers(holdout,args.baseline,args.challenger,
                                                args.min_score_gap,args.min_source_groups)
    if args.physics_audit:
        audit = json.loads(args.physics_audit.read_text(encoding="utf-8"))
        learned = "proposal" in audit["protocol"]
        if learned:
            geometries = {case["geometry"] for case in audit["cases"]}
            if any(case["split"] != "holdout" for case in audit["cases"]):
                parser.error("Learned proposals must be physically tested on the held-out roster only")
            if args.train and not geometries >= heldout_geometries:
                parser.error("Physics audit does not cover the supplied held-out positions")
            if args.train and geometries & {geometry_hash(State.from_dict(row["state"])) for row in train}:
                parser.error("Learned proposal physics audit overlaps training geometry")
        report["physics"] = {"protocol":audit["protocol"], "strata":summary_by_split(audit)}
    atomic_json(args.out, report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
