"""Import complete paired evaluations without conflating protocols or checkpoints."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import tempfile
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from .math import fit_elo
from .store import RatingStore, utc_now


def default_database():
    return Path(os.environ.get("SNOOKER_RATINGS_DB", "ratings/league.sqlite3"))


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode()).hexdigest()


def evaluation_protocol(args, table, physics, uncertainty):
    from ..shot_quality import PLANNING_VERSION

    behavior = ("planner", "geometry", "advanced_geometry", "physics", "pockets",
                "cueing", "rules", "scenarios", "shot_quality", "quality_screen",
                "route_quality", "strategy", "features", "network", "breakoff",
                "tactical_routes", "tactical_planning", "position_play", "stroke_control",
                "skill_scenarios", "mujoco_physics", "candidate_risk", "cushion_shots",
                "shot_difficulty", "difficulty_calibration")
    package = Path(__file__).resolve().parent.parent
    code = hashlib.sha256()
    for name in behavior:
        source = package / f"{name}.py"
        if source.is_file():
            code.update(name.encode())
            code.update(source.read_bytes().replace(b"\r\n", b"\n"))
    try:
        backend_version = importlib.metadata.version("pooltool-billiards")
    except importlib.metadata.PackageNotFoundError:
        backend_version = "unavailable"
    from ..model import load_config
    from ..tactical_planning import search_options
    tactical_settings = search_options(load_config(getattr(args, "config", None))[3])
    return {
        "schema": 1, "unit": "frame", "pairing": "same-seed-seat-swap-v1",
        "tactical_search": tactical_settings,
        "planning_version": PLANNING_VERSION, "code_fingerprint": code.hexdigest(),
        "physics_backend_version": backend_version,
        "stage": args.stage, "ruleset": getattr(args, "ruleset", "standard"),
        "max_strokes": args.max_strokes, "candidates": args.candidates,
        "search_iterations": args.search_iterations, "noise": args.noise,
        "policy_risk_top_k": getattr(args, "policy_risk_top_k", 4),
        "policy_risk_samples": getattr(args, "policy_risk_samples", 3),
        "directed_safety": getattr(args, "directed_safety", True),
        "simple_attack_priority": getattr(args, "simple_attack_priority", True),
        "table": asdict(table), "physics": asdict(physics), "uncertainty": asdict(uncertainty),
    }


def policy_identity(name, algorithm=None):
    if name in ("heuristic", "random"):
        return {"id": f"builtin:{name}", "name": name, "algorithm": name,
                "checkpoint": None, "update_number": None}
    path = Path(name).resolve()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    import torch

    data = torch.load(path, map_location="cpu", weights_only=True)
    update = int(data["update"]) if data.get("update") is not None else None
    algorithm = data.get("algorithm", algorithm or "ppo")
    return {"id": digest.hexdigest(), "name": f"{algorithm} · u{update}" if update is not None
            else path.stem, "algorithm": algorithm, "checkpoint": str(path),
            "update_number": update}


def freeze_policy(name, directory):
    """Copy one open source handle, then hash/load exactly those immutable bytes.

    Training may atomically replace latest.pt while evaluation starts. Hashing
    the path after loading its previous contents would mislabel the played model.
    """
    if name in ("heuristic", "random"):
        return name, policy_identity(name)
    source, directory = Path(name), Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        digest = hashlib.sha256()
        with source.open("rb") as src, tempfile.NamedTemporaryFile(
                dir=directory, suffix=".tmp", delete=False) as dst:
            temporary = Path(dst.name)
            for block in iter(lambda: src.read(1024 * 1024), b""):
                digest.update(block)
                dst.write(block)
        frozen = directory / f"{digest.hexdigest()}.pt"
        if frozen.exists():
            temporary.unlink()
        else:
            temporary.replace(frozen)
        identity = policy_identity(frozen)
        identity["source_checkpoint"] = str(source.resolve())
        return str(frozen.resolve()), identity
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def import_report(store, report, source, *, identities=None):
    protocol = report.get("rating_protocol")
    if not protocol:
        # Historical reports without a captured resolved configuration are kept
        # separate; do not read a potentially changed config file to invent it.
        config = report.get("config", {})
        protocol = {"schema": 0, "unit": "frame", "legacy_unverified": True,
                    "planning_version": report.get("planning_version", "unknown"),
                    "legacy_run": str(Path(source).resolve().parent.parent.parent),
                    **{k: config.get(k) for k in ("stage", "ruleset", "candidates",
                       "search_iterations", "max_strokes", "noise", "config",
                       "policy_risk_top_k", "policy_risk_samples", "directed_safety",
                       "simple_attack_priority")}}
    protocol_id = digest_json(protocol)
    identities = identities or report.get("policy_identities")
    if identities is None:
        identities = historical_identities(report, source)
    if len(identities) != 2 or identities[0]["id"] == identities[1]["id"]:
        raise ValueError("Ratings require two different verified identities")
    for identity in identities:
        if identity["id"] not in ("builtin:heuristic", "builtin:random"):
            if len(identity["id"]) != 64 or any(c not in "0123456789abcdef" for c in identity["id"]):
                raise ValueError("Checkpoint identity must be a SHA256")
    rows = report.get("results", [])
    if len(rows) % 2 or len(rows) < 2 or report.get("frames", len(rows)) != len(rows):
        raise ValueError("Report must contain every requested frame and even pairs")
    seen = set()
    accepted, excluded = [], 0
    score_map = {"win": 1.0, "loss": 0.0, "draw": 0.5}
    for first, second in zip(rows[::2], rows[1::2]):
        pair_seed = first["paired_seed"]
        if (pair_seed != second["paired_seed"] or pair_seed in seen
                or {first["a_seat"], second["a_seat"]} != {0, 1}):
            raise ValueError("Broken or duplicate seed pair")
        seen.add(pair_seed)
        if not first["complete"] or not second["complete"]:
            excluded += 2
            continue
        for row in (first, second):
            if row["a_outcome"] not in score_map:
                raise ValueError("Complete frame has invalid outcome")
            accepted.append({"seed": pair_seed, "seat": row["a_seat"],
                             "score": score_map[row["a_outcome"]]})
    # More than 10% incomplete pairs invalidate a rating batch. Keep it visible,
    # but never treat incomplete frames as draws or current-score wins.
    valid = bool(accepted) and excluded / len(rows) <= 0.10
    a, b = [identity["id"] for identity in identities]
    invalid_reason = None if valid else "too_many_incomplete_pairs"
    with store.connect() as db:
        previous_reports = db.execute(
            "SELECT a,b,payload FROM ai_reports WHERE protocol_id=? AND ((a=? AND b=?) OR (a=? AND b=?))",
            (protocol_id, a, b, b, a)).fetchall()
    existing_games = {}
    for previous in previous_reports:
        data = json.loads(previous["payload"])
        if not data["valid"]:
            continue
        for row in data["games"]:
            key = (row["seed"], row["seat"] if previous["a"] < previous["b"] else 1-row["seat"])
            existing_games[key] = row["score"] if previous["a"] < previous["b"] else 1-row["score"]
    for row in accepted:
        key = (row["seed"], row["seat"] if a < b else 1-row["seat"])
        score = row["score"] if a < b else 1-row["score"]
        if key in existing_games and existing_games[key] != score:
            valid, invalid_reason = False, "conflicting_duplicate_result"
    # Semantic key, not the report filename: importing a copy cannot add games.
    normalized = {"protocol": protocol_id, "a": a, "b": b,
                  "results": sorted(accepted, key=lambda row: (row["seed"], row["seat"])),
                  "excluded": excluded}
    report_id = digest_json(normalized)
    payload = {"protocol": protocol, "games": accepted, "valid": valid, "invalid_reason": invalid_reason,
               "excluded_frames": excluded, "requested_frames": len(rows),
               "foul_rates": report.get("a_b_foul_rates"),
               "scoring_rates": report.get("a_b_scoring_stroke_rates"),
               "best_breaks": report.get("a_b_best_breaks")}
    payload["auxiliary"] = {k: report.get(k) for k in (
        "a_b_physical_strokes", "a_b_foul_counts", "a_b_scoring_stroke_counts",
        "a_b_decision_seconds", "a_b_decision_counts")}
    with store.connect() as db:
        for item in identities:
            db.execute("INSERT OR IGNORE INTO ai_models VALUES (?,?,?,?,?,?)",
                       (item["id"], item["name"], item.get("algorithm"),
                        item.get("checkpoint"), item.get("update_number"), utc_now()))
        existing = db.execute("SELECT id FROM ai_reports WHERE id=?", (report_id,)).fetchone()
        db.execute("INSERT OR IGNORE INTO ai_reports VALUES (?,?,?,?,?,?,?)",
                   (report_id, str(source), protocol_id, a, b,
                    json.dumps(payload, ensure_ascii=False), utc_now()))
        if existing is None:
            db.execute("DELETE FROM metadata WHERE key=?", (f"ai_board:{protocol_id}",))
    return {"report_id": report_id, "protocol_id": protocol_id, "valid": valid,
            "added": existing is None, "accepted_frames": len(accepted) if valid else 0,
            "excluded_frames": excluded, "invalid_reason": invalid_reason}


def leaderboard(store, protocol_id=None, *, bootstrap=256, anchor=None):
    with store.connect() as db:
        reports = [dict(row) | {"data": json.loads(row["payload"])} for row in
                   db.execute("SELECT * FROM ai_reports ORDER BY imported,id")]
        models = {row["id"]: dict(row) for row in db.execute("SELECT * FROM ai_models")}
    protocols = {}
    for report in reports:
        item = protocols.setdefault(report["protocol_id"], {
            "id": report["protocol_id"], "protocol": report["data"]["protocol"],
            "reports": 0, "valid_reports": 0})
        item["reports"] += 1
        item["valid_reports"] += int(report["data"]["valid"])
    if not protocols:
        return {"protocols": [], "players": [], "matrix": [], "protocol_id": None}
    if protocol_id is None:
        # Prefer verified full-frame protocols over legacy or tactical leagues.
        protocol_id = max(protocols, key=lambda key: (
            not protocols[key]["protocol"].get("legacy_unverified", False),
            protocols[key]["protocol"].get("stage") == "full",
            protocols[key]["valid_reports"]))
    if protocol_id not in protocols:
        raise ValueError("Unknown rating protocol")
    selected = [r for r in reports if r["protocol_id"] == protocol_id]
    games, game_keys, matrix, stats = [], set(), {}, defaultdict(lambda: {
        "wins": 0, "losses": 0, "draws": 0})
    for report in selected:
        if not report["data"]["valid"]:
            continue
        for row in report["data"]["games"]:
            a, b = report["a"], report["b"]
            # Overlapping reports and label-swapped reruns are not new evidence.
            key = (tuple(sorted((a, b))), row["seed"], row["seat"] if a < b else 1-row["seat"])
            if key in game_keys:
                continue
            game_keys.add(key)
            cluster = f"{min(a,b)}:{max(a,b)}:{row['seed']}"
            games.append({"a": a, "b": b, "score": row["score"], "cluster": cluster})
            for first, other, score in ((a, b, row["score"]), (b, a, 1-row["score"])):
                stats[first]["wins" if score == 1 else "losses" if score == 0 else "draws"] += 1
                item = matrix.setdefault((first, other), {"a": first, "b": other,
                                                         "games": 0, "score_sum": 0})
                item["games"] += 1
                item["score_sum"] += score
    ids = sorted({g[k] for g in games for k in ("a", "b")})
    auxiliary = defaultdict(lambda: {"strokes": 0, "fouls": 0, "scoring_strokes": 0,
                                     "seconds": 0.0, "decisions": 0, "best_break": 0})
    # Auxiliary metrics describe their whole source batches, including any
    # incomplete frames. They are descriptive and never feed Elo or promotion.
    auxiliary_frames = set()
    for report in selected:
        payload = report["data"]
        a, b = report["a"], report["b"]
        frames = {(tuple(sorted((a,b))), g["seed"], g["seat"] if a < b else 1-g["seat"])
                  for g in payload["games"]}
        if not payload["valid"] or frames & auxiliary_frames:
            continue
        auxiliary_frames.update(frames)
        values = payload.get("auxiliary", {})
        for i, node in enumerate((report["a"], report["b"])):
            for source_key, target in (("a_b_physical_strokes","strokes"), ("a_b_foul_counts","fouls"),
                    ("a_b_scoring_stroke_counts","scoring_strokes"), ("a_b_decision_seconds","seconds"),
                    ("a_b_decision_counts","decisions")):
                if values.get(source_key):
                    auxiliary[node][target] += values[source_key][i]
            if payload.get("best_breaks"):
                auxiliary[node]["best_break"] = max(auxiliary[node]["best_break"], payload["best_breaks"][i])
    anchor_key = f"anchor:{protocol_id}"
    anchor = anchor or store.get(anchor_key)
    if anchor is not None and anchor not in ids:
        raise ValueError("Anchor is not present in this protocol's games")
    if anchor is None and ids:
        anchor = "builtin:heuristic" if "builtin:heuristic" in ids else min(
            ids, key=lambda key: (models[key]["update_number"] is None,
                                  models[key]["update_number"] or 0, key))
        store.put(anchor_key, anchor)
    fitted = fit_elo(games, anchor, bootstrap=bootstrap) if anchor else {}
    players = [{**models[key], **values, **stats[key]} for key, values in fitted.items()]
    for player in players:
        aux = auxiliary[player["id"]]
        player["foul_rate"] = aux["fouls"]/aux["strokes"] if aux["strokes"] else None
        player["scoring_stroke_rate"] = aux["scoring_strokes"]/aux["strokes"] if aux["strokes"] else None
        player["mean_decision_seconds"] = aux["seconds"]/aux["decisions"] if aux["decisions"] else None
        player["best_break"] = aux["best_break"]
    players.sort(key=lambda row: -(row["rating"] if row["rating"] is not None else -1e9))
    for item in matrix.values():
        item["score_rate"] = item["score_sum"] / item["games"]
    result = {"protocol_id": protocol_id, "protocols": list(protocols.values()),
              "protocol": protocols[protocol_id]["protocol"], "players": players,
              "matrix": list(matrix.values()), "anchor_id": anchor,
              "anchor_rating": 1500, "updated": utc_now(), "unit": "frame",
              "interval_method": "seed-pair bootstrap envelope with conservative paired-information approximation; weak 600-Elo prior; approximate 95%",
              "bootstrap_samples": bootstrap,
              "invalid_reports": sum(not r["data"]["valid"] for r in selected),
              "excluded_frames": sum(r["data"]["excluded_frames"] for r in selected)}
    return result


def scan_reports(store, root):
    added, errors = 0, []
    fingerprints = store.get("ai_scanned_files", {})
    for path in sorted(Path(root).glob("**/evaluations/**/report.json")):
        try:
            stat = path.stat()
            key = str(path.resolve())
            fingerprint = [stat.st_mtime_ns, stat.st_size]
            if fingerprints.get(key) == fingerprint:
                continue
            report = json.loads(path.read_text(encoding="utf-8"))
            result = import_report(store, report, path)
            added += int(result["added"])
            fingerprints[key] = fingerprint
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
            errors.append({"path": str(path), "error": str(error)})
    store.put("ai_scanned_files", fingerprints)
    return {"added": added, "errors": errors}


def historical_identities(report, source):
    if all(report.get(key) in ("heuristic", "random") for key in ("policy_a", "policy_b")):
        return [policy_identity(report[key]) for key in ("policy_a", "policy_b")]
    path = Path(source)
    history = path.parent.parent.parent / "best_history.jsonl"
    if history.is_file():
        for line in history.read_text(encoding="utf-8").splitlines():
            try:
                event = json.loads(line)
                recorded = Path(event.get("evaluation", ""))
                if recorded.parent.name != path.parent.name or recorded.name != path.name:
                    continue
                result = []
                for key in ("candidate_identity", "incumbent_identity"):
                    item = event[key]
                    update = item.get("update")
                    result.append({"id": item["sha256"], "name": f"历史模型 · u{update}",
                                   "algorithm": "historical", "checkpoint": None,
                                   "update_number": update})
                return result
            except (KeyError, ValueError, TypeError):
                continue
    raise ValueError("历史报告缺少冻结模型SHA256；请一并同步 best_history.jsonl，或用新版重新评测。不会读取已被替换的 best.pt 猜测历史身份。")


def register_evaluation(report, path, database=None):
    store = RatingStore(database or default_database())
    imported = import_report(store, report, path)
    if imported["added"]:
        table = leaderboard(store, imported["protocol_id"])
        store.put(f"ai_board:{imported['protocol_id']}", table)
    return imported
