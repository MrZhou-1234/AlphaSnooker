"""Tiny real CPU training/resume and parallel evaluation checks in a private directory."""
import json
import subprocess
import sys
from pathlib import Path


def main():
    root = Path.cwd()
    out = root / "work/match_metrics_smoke"
    out.mkdir(exist_ok=True)
    config = out / "quick.json"
    config.write_text(json.dumps({"search": {"skill_budget": 0, "tactical_trials": 0,
        "reply_probe_budget": 0, "continuation_top_k": 1, "continuation_candidates": 1,
        "continuation_depth": 1, "continuation_width": 1, "shot_feedback_budget": 0,
        "escape_refine_budget": 0, "escape_risk_screen": False}}))
    common = ["--device", "cpu", "--stage", "one_red", "--actors", "2", "--rollout-steps", "2",
              "--candidates", "8", "--search-iterations", "0", "--config", str(config),
              "--max-strokes", "8", "--policy-risk-top-k", "0", "--policy-risk-samples", "0",
              "--no-league", "--no-directed-safety", "--no-simple-attack-priority",
              "--no-randomization", "--best-eval-every", "0", "--checkpoint-every", "1"]
    receipts = {}
    for name, module, extra in (
        ("PPO", "snooker_ai.train", ["--epochs", "1", "--minibatch", "4"]),
        ("DQN", "snooker_ai.train_q", ["--learning-starts", "4", "--batch-size", "4",
                                      "--gradient-steps", "1", "--replay-capacity", "32"]),
    ):
        run = out / name
        base = [sys.executable, "-m", module, "--out", str(run), *common, *extra]
        if not (run / "latest.pt").exists():
            subprocess.run([*base, "--updates", "1"], check=True)
            subprocess.run([*base, "--updates", "2", "--resume", str(run / "latest.pt")], check=True)
        rows = [json.loads(s) for s in (run / "metrics.jsonl").read_text().splitlines()]
        assert [r["update"] for r in rows] == [1, 2]
        for row in rows:
            assert row["shot_metric_version"] == "actual-stroke-v1"
            assert row["defensive_strokes"] + row["attack_strokes"] <= row["physical_strokes"]
            for rate in ("safety_legal_rate", "safety_success_rate", "snooker_success_rate",
                         "long_pot_success_rate", "pot_success_rate"):
                assert row[rate] is None or 0 <= row[rate] <= 1
        indices = list((run / "shots").glob("rank_*/actor_*/index.jsonl"))
        assert indices and all(json.loads(line).get("shot_metrics") is not None
            for path in indices for line in path.read_text().splitlines())
        receipts[name] = {"updates": [1, 2], "final_steps": rows[-1]["total_steps"],
                          "shot_metric_version": rows[-1]["shot_metric_version"]}
    # Two real worker processes, two disjoint seed pairs, and count-weighted merge.
    from argparse import Namespace
    from snooker_ai.evaluate import run, merge_reports

    reports = []
    for i, seed in enumerate((12341, 22341)):
        args = Namespace(policy_a=str(out / "PPO/latest.pt"), policy_b="heuristic",
            stage="one_red", frames=4, max_strokes=2, workers=2, candidates=8,
            search_iterations=0, config=str(config), seed=seed, device="cpu",
            out=str(out / f"eval_{i}"), policy_risk_top_k=0, policy_risk_samples=0,
            directed_safety=False, simple_attack_priority=False, noise=False,
            ruleset="standard", record_states=False, record_values=False, register_rating=False)
        report = run(args)
        assert report["shot_metrics_available"] and report["config"]["workers"] == 2
        reports.append(report)
    merged = merge_reports(reports)
    assert merged["shot_metrics_available"] and merged["frames"] == 8
    for i in (0, 1):
        for key in ("defensive_strokes", "safety_successes", "attack_strokes", "attack_pots",
                    "long_pot_attempts", "long_pot_successes"):
            assert merged["a_b_shot_statistics"][i][key] == sum(r["a_b_shot_statistics"][i][key] for r in reports)
    legacy = json.loads(json.dumps(reports[1]))
    legacy.pop("a_b_shot_statistics")
    assert not merge_reports([reports[0], legacy])["shot_metrics_available"]
    receipts["evaluation"] = {"workers": 2, "frames_tested": 8, "merge": "passed"}
    (out / "receipt.json").write_text(json.dumps(receipts, indent=2))
    print("MATCH_METRICS_SMOKE_PASSED " + json.dumps(receipts), flush=True)


if __name__ == "__main__":
    main()
