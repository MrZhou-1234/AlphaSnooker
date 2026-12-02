from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

from .ai import default_database, import_report, leaderboard, scan_reports
from .http import CachedHTTP
from .pro import SEASONS, professional_board, sync_professionals
from .store import RatingStore


def evaluate_league(args, store):
    from argparse import Namespace

    import torch

    from ..evaluate import run as evaluate
    from .ai import freeze_policy, policy_identity

    torch.set_num_threads(1)
    root = Path(args.out)
    args.candidate, candidate = freeze_policy(args.candidate, root / "frozen_models")
    opponents = list(dict.fromkeys(freeze_policy(name, root / "frozen_models")[0]
                                   for name in args.opponents))
    if args.candidate in opponents:
        opponents.remove(args.candidate)
    if (not opponents or args.frames < 2 or args.frames % 2 or args.max_frames % 2
            or args.max_frames < args.frames or args.target_halfwidth < 0):
        raise ValueError("Need distinct opponents, even frames and max-frames >= frames")
    anchor_id = None
    if args.anchor:
        frozen_anchor, anchor_identity = freeze_policy(args.anchor,root/"frozen_models")
        anchor_id = anchor_identity["id"]
        if frozen_anchor not in opponents and anchor_id != candidate["id"]:
            raise ValueError("Explicit anchor must be in the fixed opponent pool")
        opponents.sort(key=lambda name:name != frozen_anchor)
    for opponent_index, opponent in enumerate(opponents):
        played, round_number = 0, 0
        opponent_id = policy_identity(opponent)["id"]
        if opponent_id == candidate["id"]:
            raise ValueError("Two paths refer to the same checkpoint")
        while played < args.max_frames:
            frames = min(args.frames * (2 ** round_number), args.max_frames - played)
            frames -= frames % 2
            if frames < 2:
                break
            # Every extension uses new seeds; repeated reports cannot fabricate
            # additional evidence. Reserve these seeds for evaluation, not training.
            seed = args.seed + opponent_index * 100000 + played // 2
            out = root / f"{candidate['id'][:12]}_vs_{opponent_id[:12]}_seed{seed}"
            report = evaluate(Namespace(
                policy_a=args.candidate, policy_b=opponent, stage=args.stage,
                frames=frames, max_strokes=args.max_strokes, candidates=args.candidates,
                search_iterations=args.search_iterations, seed=seed, noise=args.noise,
                ruleset="standard", config=args.config, device=args.device, out=str(out),
                policy_risk_top_k=2, policy_risk_samples=2, directed_safety=True,
                simple_attack_priority=True, record_values=False, register_rating=False))
            imported = import_report(store, report, out / "report.json")
            if not imported["valid"]:
                raise RuntimeError("Too many incomplete pairs; rating batch withheld. Increase max-strokes.")
            protocol_id = imported["protocol_id"]
            if anchor_id:
                with store.connect() as db:
                    known = db.execute("SELECT id FROM ai_models WHERE id=?", (anchor_id,)).fetchone()
                if known:
                    store.put(f"anchor:{protocol_id}", anchor_id)
            table = leaderboard(store, protocol_id, bootstrap=args.bootstrap)
            store.put(f"ai_board:{protocol_id}", table)
            played += frames
            entry = next(p for p in table["players"] if p["id"] == candidate["id"])
            interval = entry["interval95"]
            print(json.dumps({"elo": entry, "frames_this_opponent": played,
                              "protocol_id": protocol_id}, ensure_ascii=False), flush=True)
            if interval and (interval[1]-interval[0])/2 <= args.target_halfwidth:
                break
            round_number += 1
    return table


def parser():
    p = argparse.ArgumentParser(description="Independent AI and professional snooker Elo leagues")
    p.add_argument("--db", default=str(default_database()))
    commands = p.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="Local leaderboard and background updates")
    serve.add_argument("--port", type=int, default=8788)
    serve.add_argument("--runs", default="runs")
    serve.add_argument("--interval", type=int, default=21600)
    serve.add_argument("--auto-sync", action=argparse.BooleanOptionalAction, default=True)
    serve.add_argument("--open", action="store_true")
    sync = commands.add_parser("sync", help="Fetch completed results; never contacts restricted API")
    sync.add_argument("--seasons", type=int, nargs="+", default=list(SEASONS), choices=SEASONS)
    sync.add_argument("--as-of", help="ISO date; future results are withheld")
    sync.add_argument("--force", action="store_true")
    sync.add_argument("--watch", action="store_true")
    sync.add_argument("--interval", type=int, default=21600)
    scan = commands.add_parser("import-ai", help="Import existing paired reports idempotently")
    scan.add_argument("--runs", default="runs")
    scan.add_argument("--report")
    rank = commands.add_parser("ai-board")
    rank.add_argument("--protocol")
    rank.add_argument("--bootstrap", type=int, default=256)
    rank.add_argument("--anchor")
    pro = commands.add_parser("pro-board")
    pro.add_argument("--season", type=int, choices=SEASONS)
    pro.add_argument('--mode',choices=('outcome','performance'),default='outcome')
    details = commands.add_parser('sync-details',help='Resume verified WST match-performance collection')
    details.add_argument('--limit',type=int,default=40)
    details.add_argument('--force',action='store_true')
    league = commands.add_parser("evaluate", help="CPU/GPU inference only; no learning")
    add_evaluation_arguments(league)
    watch = commands.add_parser("watch-ai", help="Evaluate new immutable snapshots against a fixed pool")
    add_evaluation_arguments(watch, candidate_required=False)
    watch.add_argument("--snapshots", required=True)
    watch.add_argument("--every", type=int, default=50)
    watch.add_argument("--after-update", type=int, default=0)
    watch.add_argument("--poll-seconds", type=int, default=60)
    watch.add_argument("--once", action="store_true")
    return p


def add_evaluation_arguments(league, candidate_required=True):
    league.add_argument("--candidate", required=candidate_required)
    league.add_argument("--opponents", nargs="+", required=True)
    league.add_argument("--anchor")
    league.add_argument("--out", default="ratings/evaluations")
    league.add_argument("--stage", choices=("full", "six_red", "clearance", "score_tactics", "endgame"), default="full")
    league.add_argument("--frames", type=int, default=40)
    league.add_argument("--max-frames", type=int, default=200, help="Maximum frames per opponent")
    league.add_argument("--max-strokes", type=int, default=600)
    league.add_argument("--candidates", type=int, default=32)
    league.add_argument("--search-iterations", type=int, default=1)
    league.add_argument("--seed", type=int, default=983201)
    league.add_argument("--device", default="cpu")
    league.add_argument("--noise", action=argparse.BooleanOptionalAction, default=True)
    league.add_argument("--config")
    league.add_argument("--bootstrap", type=int, default=256)
    league.add_argument("--target-halfwidth", type=float, default=60)


def watch_league(args, store):
    from .ai import digest_json, freeze_policy

    if args.every < 1 or args.poll_seconds < 10:
        raise ValueError("Use every>=1 and poll-seconds>=10")
    signature = digest_json({k:v for k,v in vars(args).items() if k not in ("once", "poll_seconds")})
    key = f"watch_completed:{signature}"
    completed = store.get(key, [])
    pool_key = f"watch_pool:{signature}"
    fixed_pool = store.get(pool_key)
    if fixed_pool is None:
        fixed_pool = {"opponents":[freeze_policy(name,Path(args.out)/"fixed_opponents")[0]
                                   for name in args.opponents],
                      "anchor":freeze_policy(args.anchor,Path(args.out)/"fixed_opponents")[0]
                               if args.anchor else None}
        store.put(pool_key,fixed_pool)
    for checkpoint in fixed_pool["opponents"]+[fixed_pool["anchor"]]:
        if checkpoint and checkpoint not in ("heuristic","random") and not Path(checkpoint).is_file():
            raise FileNotFoundError(f"Frozen league opponent missing: {checkpoint}")
    while True:
        snapshots = []
        for path in Path(args.snapshots).glob("update_*.pt"):
            try:
                update = int(path.stem.split("_")[-1])
            except ValueError:
                continue
            if update > args.after_update and update % args.every == 0:
                snapshots.append((update,path))
        for update,path in sorted(snapshots):
            stat = path.stat()
            identity = f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"
            if identity in completed:
                continue
            print(json.dumps({"league_watch": "started", "update":update,
                              "checkpoint":str(path)},ensure_ascii=False),flush=True)
            evaluation = copy.deepcopy(args)
            evaluation.opponents = fixed_pool["opponents"]
            evaluation.anchor = fixed_pool["anchor"]
            evaluation.candidate = str(path)
            evaluation.out = str(Path(args.out)/f"watch_update_{update:06d}")
            evaluate_league(evaluation,store)
            completed.append(identity)
            store.put(key,completed)
            print(json.dumps({"league_watch":"completed","update":update}),flush=True)
        if args.once:
            return {"processed_snapshots":len(completed)}
        for _ in range(args.poll_seconds):
            time.sleep(1)


def main():
    args = parser().parse_args()
    store = RatingStore(args.db)
    if args.command == "serve":
        from .server import serve

        return serve(store, args)
    if args.command == "sync":
        from datetime import date

        if args.interval < 900:
            raise ValueError("Use interval >=900 seconds for polite source updates")
        client = CachedHTTP(store.path.parent / "http_cache", store)
        while True:
            value = sync_professionals(store, client, seasons=args.seasons,
                as_of=date.fromisoformat(args.as_of) if args.as_of else None,
                force=args.force,
                progress=lambda **data: print(json.dumps(data, ensure_ascii=False), flush=True))
            print(json.dumps(value, ensure_ascii=False), flush=True)
            if not args.watch:
                return
            # Bounded intervals keep Ctrl+C responsive and avoid blocking status.
            for _ in range(args.interval):
                time.sleep(1)
    if args.command == "import-ai":
        if args.report:
            path = Path(args.report)
            value = import_report(store, json.loads(path.read_text(encoding="utf-8")), path)
        else:
            value = scan_reports(store, args.runs)
    elif args.command == "ai-board":
        from .ai import policy_identity

        anchor = policy_identity(args.anchor)["id"] if args.anchor else None
        value = leaderboard(store, args.protocol, bootstrap=args.bootstrap, anchor=anchor)
        if anchor and value["protocol_id"]:
            store.put(f"anchor:{value['protocol_id']}", anchor)
        if value["protocol_id"]:
            store.put(f"ai_board:{value['protocol_id']}", value)
    elif args.command == "pro-board":
        value = professional_board(store, args.season, args.mode)
    elif args.command == 'sync-details':
        from .details import sync_details
        value = sync_details(store,CachedHTTP(store.path.parent/'http_cache',store),limit=args.limit,
            force=args.force,progress=lambda **data:print(json.dumps(data,ensure_ascii=False),flush=True))
    elif args.command == "watch-ai":
        value = watch_league(args,store)
    else:
        value = evaluate_league(args, store)
    print(json.dumps(value, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
