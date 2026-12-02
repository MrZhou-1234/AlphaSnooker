import json
from pathlib import Path

import pytest
import torch

import snooker_ai.recheck as recheck
from snooker_ai.best_model import atomic_copy, checkpoint_identity


def save(path, update):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(update=update, feature_version=3), path)
    return path


def screening(tmp_path, rates=(0.575, 0.5, 0.6)):
    source, history = tmp_path / "source", tmp_path / "history"
    source.mkdir()
    history.mkdir()
    baseline = save(source / "best.pt", 444)
    atomic_copy(baseline, history / "best.pt")
    events = [dict(status="initialized", update=444, best_identity=checkpoint_identity(baseline))]
    for update, rate in zip((90, 100, 110), rates):
        model = save(source / "snapshots" / f"update_{update:06d}.pt", update)
        config = dict(
            stage="one_red",
            seed=912731 + update * 97,
            frames=40,
            max_strokes=4,
            candidates=6,
            search_iterations=0,
            noise=False,
            ruleset="standard",
            config=None,
        )
        report = dict(config=config, frames=40, paired_a_win_rate=rate)
        path = history / "evaluations" / f"update_{update:06d}" / "report.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(report))
        events.append(
            dict(
                status="rejected",
                update=update,
                candidate_identity=checkpoint_identity(model),
                paired_a_win_rate=rate,
                evaluation=str(path),
            )
        )
    (history / "best_history.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    return source, history


def options(source, history, out, *extra):
    return recheck.parser().parse_args(
        [
            "--run",
            str(source),
            "--history",
            str(history),
            "--out",
            str(out),
            "--frames",
            "20",
            "--batch-frames",
            "4",
            "--workers",
            "1",
            "--device",
            "cpu",
            "--log-dir",
            str(out.parent / "logs"),
            *extra,
        ]
    )


def batch(parameters, outcome="win"):
    return dict(
        frames=parameters["frames"],
        results=[
            dict(
                frame=i,
                paired_seed=parameters["seed"] + i // 2,
                a_seat=i % 2,
                complete=True,
                a_outcome=outcome,
            )
            for i in range(parameters["frames"])
        ],
    )


def test_strict_entry_threshold_includes_575_but_excludes_exactly_50(tmp_path):
    source, history = screening(tmp_path)
    plan = recheck.run(options(source, history, tmp_path / "out", "--list-only"))
    assert [m["update"] for m in plan["selected"]] == [90, 110]
    assert plan["excluded"] == [dict(update=100, rate=0.5, reason="entry_rate_not_exceeded")]
    assert plan["baseline"]["update"] == 444 and not plan["missing_updates"]
    assert not (tmp_path / "out").exists()


def test_recheck_keeps_risk_settings_and_records_new_planner_version(tmp_path):
    from snooker_ai.shot_quality import PLANNING_VERSION

    source, history = screening(tmp_path)
    for path in history.glob("evaluations/*/report.json"):
        report = json.loads(path.read_text())
        report["config"].update(policy_risk_top_k=2, policy_risk_samples=2,
                                directed_safety=False, simple_attack_priority=True)
        path.write_text(json.dumps(report))
    plan = recheck.load_screening(options(source, history, tmp_path/"out"))
    assert plan["settings"]["policy_risk_top_k"] == 2
    assert plan["settings"]["policy_risk_samples"] == 2
    assert not plan["settings"]["directed_safety"]
    assert plan["settings"]["simple_attack_priority"]
    assert plan["settings"]["planning_version"] == PLANNING_VERSION
    assert plan["screening_planning_version"] == "legacy"


def test_mixed_planner_screening_reports_are_not_silently_compared(tmp_path):
    source, history = screening(tmp_path)
    path = next(history.glob("evaluations/*/report.json"))
    report = json.loads(path.read_text())
    report["config"]["planning_version"] = "a_different_planner"
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="different evaluation settings"):
        recheck.load_screening(options(source, history, tmp_path/"out"))


def test_initial_screening_must_finish_before_evaluation(tmp_path):
    source, history = screening(tmp_path)
    journal = history / "best_history.jsonl"
    journal.write_text("\n".join(journal.read_text().splitlines()[:-1]) + "\n")
    out = tmp_path / "out"
    args = options(source, history, out)
    assert recheck.load_screening(args)["missing_updates"] == [110]
    with pytest.raises(ValueError, match="not complete"):
        recheck.run(args)
    assert not out.exists()


def test_new_seeds_must_not_overlap_screening(tmp_path):
    source, history = screening(tmp_path)
    args = options(source, history, tmp_path / "out", "--seed", str(912731 + 90 * 97))
    with pytest.raises(ValueError, match="overlap"):
        recheck.run(args)


def test_every_model_faces_same_frozen_baseline_and_identical_new_seeds(tmp_path, monkeypatch):
    source, history = screening(tmp_path)
    before = {
        p: p.read_bytes() for parent in (source, history) for p in parent.rglob("*") if p.is_file()
    }
    seen = []

    def evaluate(p):
        candidate = checkpoint_identity(Path(p["policy_a"]))["update"]
        opponent = checkpoint_identity(Path(p["policy_b"]))["update"]
        seen.append((candidate, opponent, p["seed"], p["frames"]))
        return batch(p, "win" if candidate == 90 else "loss")

    monkeypatch.setattr(recheck, "simulate_batch", evaluate)
    out = tmp_path / "out"
    result = recheck.run(options(source, history, out))
    assert result["best_update"] == 90
    assert result["ranking"][0]["promoted"]
    assert checkpoint_identity(out / "best.pt")["update"] == 90
    assert {r[1] for r in seen} == {444}
    assert [r[2:] for r in seen if r[0] == 90] == [r[2:] for r in seen if r[0] == 110]
    assert len(seen) == 10
    assert all(p.read_bytes() == data for p, data in before.items())
    assert (out / "ranking.csv").is_file()
    assert len(list((tmp_path / "logs").glob("*.log"))) == 2
    original = list(seen)
    assert recheck.run(options(source, history, out)) == result
    assert seen == original


def test_batch_resume_reuses_finished_batches_and_retries_failure(tmp_path, monkeypatch):
    source, history = screening(tmp_path)
    out = tmp_path / "out"
    seen = []
    fail_once = True

    def evaluate(p):
        nonlocal fail_once
        update = checkpoint_identity(Path(p["policy_a"]))["update"]
        seen.append((update, p["seed"]))
        if update == 90 and p["seed"] == 2000002 and fail_once:
            fail_once = False
            raise RuntimeError("temporary physics failure")
        return batch(p)

    monkeypatch.setattr(recheck, "simulate_batch", evaluate)
    args = options(source, history, out)
    with pytest.raises(RuntimeError, match="Some rechecks failed"):
        recheck.run(args)
    assert not (out / "best.pt").exists()
    assert (out / "partial_summary.json").is_file()
    assert recheck.run(args)["complete"]
    assert seen.count((90, 2000000)) == 1
    assert seen.count((90, 2000002)) == 2
    assert seen.count((110, 2000000)) == 1


def test_resume_rejects_changed_settings(tmp_path, monkeypatch):
    source, history = screening(tmp_path)
    monkeypatch.setattr(recheck, "simulate_batch", lambda p: batch(p))
    out = tmp_path / "out"
    recheck.run(options(source, history, out))
    with pytest.raises(ValueError, match="inputs/code changed"):
        recheck.run(options(source, history, out, "--frames", "40"))


def test_holdout_batch_pairing_is_preserved_when_merged(tmp_path, monkeypatch):
    from snooker_ai.evaluate import paired_evidence

    source, history = screening(tmp_path)
    monkeypatch.setattr(recheck, "simulate_batch", lambda p: batch(p))
    out = tmp_path / "out"
    recheck.run(options(source, history, out))
    report = json.loads((out / "evaluations/update_000090/report.json").read_text())
    assert [r["frame"] for r in report["results"]] == list(range(20))
    assert sorted(set(r["paired_seed"] for r in report["results"])) == list(range(2000000, 2000010))
    whole = batch(dict(frames=20, seed=2000000))
    assert paired_evidence(whole["results"], 2000000) == paired_evidence(report["results"], 2000000)


def test_empty_shortlist_retains_initial_best_without_simulation(tmp_path, monkeypatch):
    source, history = screening(tmp_path, rates=(0.5, 0.45, None))

    def unexpected(_):
        pytest.fail("No model should be evaluated")

    monkeypatch.setattr(recheck, "simulate_batch", unexpected)
    out = tmp_path / "out"
    result = recheck.run(options(source, history, out))
    assert result["best_update"] == 444 and result["ranking"] == []


def test_failing_holdout_retains_initial_best(tmp_path, monkeypatch):
    source, history = screening(tmp_path)
    monkeypatch.setattr(recheck, "simulate_batch", lambda p: batch(p, "loss"))
    result = recheck.run(options(source, history, tmp_path / "out"))
    assert result["best_update"] == 444
    assert not any(r["promoted"] for r in result["ranking"])


@pytest.mark.parametrize("which", ["candidate", "baseline"])
def test_changed_source_models_are_detected(tmp_path, which):
    source, history = screening(tmp_path)
    if which == "candidate":
        save(source / "snapshots/update_000090.pt", 91)
    else:
        save(history / "best.pt", 445)
    with pytest.raises(ValueError, match="(Checkpoint update|does not match)"):
        recheck.run(options(source, history, tmp_path / "out"))


def test_source_and_history_cannot_be_output_directories(tmp_path):
    source, history = screening(tmp_path)
    for out in (source, source / "nested", history, history / "nested"):
        with pytest.raises(ValueError, match="outside"):
            recheck.run(options(source, history, out))


def test_holm_corrects_the_entire_candidate_family():
    assert recheck.holm_adjust([0.01, 0.03, 0.04]) == pytest.approx([0.03, 0.06, 0.06])
    assert recheck.holm_adjust([1, 0.01, 0.04, 0.03]) == pytest.approx([1, 0.04, 0.09, 0.09])
    assert recheck.holm_adjust([]) == []


def test_multiple_comparison_guard_can_reject_individually_significant_models(tmp_path):
    source, history = screening(tmp_path)
    args = options(source, history, tmp_path / "out")
    args.min_completed_pairs = 5
    plan = recheck.load_screening(args)
    reports = [
        dict(
            update=u,
            frames=20,
            incomplete_excluded_from_win_rate=0,
            paired_completed_pairs=10,
            paired_a_win_rate=0.8,
            paired_a_win_rate_lower95=0.6,
            paired_sign_pvalue=p,
            a_wins=16,
            a_losses=4,
            a_draws=0,
        )
        for u, p in ((90, 0.03), (110, 0.04))
    ]
    rows, winner = recheck.rank_reports(reports, plan, args)
    assert all(not r["promoted"] for r in rows)
    assert winner["update"] == 444
    args.p_adjust = "none"
    assert any(r["promoted"] for r in recheck.rank_reports(reports, plan, args)[0])


def test_invalid_or_unpaired_cache_cannot_enter_aggregate():
    parameters = dict(frames=4, seed=10)
    report = batch(parameters)
    report["results"][1]["paired_seed"] = 99
    with pytest.raises(ValueError, match="seed/seat"):
        recheck.validate_batch(report, parameters)


def test_initial_final_champion_is_not_matched_against_itself(tmp_path):
    source, history = screening(tmp_path)
    champion = source / "snapshots/update_000110.pt"
    atomic_copy(champion, history / "best.pt")
    journal = history / "best_history.jsonl"
    events = [json.loads(line) for line in journal.read_text().splitlines()]
    events[-1]["status"] = "promoted"
    journal.write_text("".join(json.dumps(e) + "\n" for e in events))
    plan = recheck.load_screening(options(source, history, tmp_path / "out"))
    assert plan["baseline"]["update"] == 110
    assert [c["update"] for c in plan["selected"]] == [90]
    assert any(c["reason"] == "already_fixed_baseline" for c in plan["excluded"])


def test_process_lock_prevents_duplicate_output_writers_and_releases(tmp_path):
    from snooker_ai.evaluation_store import exclusive_evaluation

    with exclusive_evaluation(tmp_path):
        with pytest.raises(RuntimeError, match="already using"):
            with exclusive_evaluation(tmp_path):
                pass
    with exclusive_evaluation(tmp_path):
        pass


def test_invalid_frame_count_cannot_enter_aggregate():
    report = batch(dict(frames=4, seed=10))
    report["results"].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        recheck.validate_batch(report, dict(frames=4, seed=10))
