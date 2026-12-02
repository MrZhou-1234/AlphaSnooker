import json
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest

from snooker_ai.best_model import challenge
from snooker_ai.model import COLOURS, PhysicsConfig, TableConfig
from snooker_ai.scenarios import fixed_curriculum_start

T, P = TableConfig(), PhysicsConfig()


@pytest.mark.parametrize("stage,reds,rows", [("one_red", 1, 1), ("six_red", 6, 3), ("full", 15, 5)])
def test_requested_fixed_course_positions(stage, reds, rows):
    s = fixed_curriculum_start(stage, T, P)
    s.validate(T, P)
    assert len(s.reds) == reds and len(s.balls) == reds + 7
    assert s.cue_in_hand and T.in_d(s.cue.xy) and s.scores == (0, 0)
    for colour in COLOURS:
        assert tuple(s.by_id[colour].xy) == T.spots[colour]
    if stage == "one_red":
        assert s.reds[0].x == T.width / 2
        assert s.reds[0].y == (T.spots["blue"][1] + T.spots["pink"][1]) / 2
    else:
        ys = sorted(set(b.y for b in s.reds))
        assert len(ys) == rows
        assert [sum(b.y == y for b in s.reds) for y in ys] == list(range(1, rows + 1))
        assert min(ys) > T.spots["pink"][1]
        assert min(
            np.linalg.norm(a.xy - b.xy) for i, a in enumerate(s.reds) for b in s.reds[i + 1 :]
        ) == pytest.approx(2 * P.radius + 2e-6)


@pytest.mark.parametrize(
    "score,saved", [(0.50, False), (0.525, True), (0.625, True), (0.40, False)]
)
def test_unpromoted_above_half_is_retained_before_pruning(tmp_path, monkeypatch, score, saved):
    candidate = tmp_path / "candidates/update_000010.pt"
    candidate.parent.mkdir()
    candidate.write_bytes(b"new candidate")
    (tmp_path / "best.pt").write_bytes(b"incumbent")
    mod = types.ModuleType("snooker_ai.evaluate")
    mod.run = lambda args: dict(
        frames=100,
        incomplete_excluded_from_win_rate=0,
        paired_completed_pairs=50,
        paired_a_win_rate=score,
        paired_a_win_rate_lower95=0.45,
        paired_sign_pvalue=0.25,
        a_wins=round(score * 100),
        a_losses=100 - round(score * 100),
        a_draws=0,
    )
    monkeypatch.setitem(sys.modules, "snooker_ai.evaluate", mod)
    event = challenge(
        tmp_path,
        candidate,
        update=10,
        stage="full",
        config=None,
        frames=100,
        max_strokes=600,
        candidates=32,
        search_iterations=1,
        seed=44,
        device="cpu",
        min_win_rate=0.55,
        min_paired_lower=0.5,
        min_completed_pairs=10,
        max_incomplete_fraction=0.1,
        keep_candidates=0,
        workers=24,
        confirm_frames=0,
    )
    assert event["status"] == "rejected" and not candidate.exists()
    assert (tmp_path / "best.pt").read_bytes() == b"incumbent"
    retained = list((tmp_path / "above50_not_promoted").glob("*.pt"))
    assert bool(retained) == saved
    if saved:
        assert retained[0].read_bytes() == b"new candidate"
        assert (
            json.loads(retained[0].with_suffix(".json").read_text())["paired_a_win_rate"] == score
        )


@pytest.mark.parametrize("stage", ["six_red", "full"])
def test_compact_rack_can_be_broken_by_real_physics(stage):
    from snooker_ai.breakoff import breakoff_seeds
    from snooker_ai.cueing import make_executable
    from snooker_ai.physics import PooltoolSimulator

    s = fixed_curriculum_start(stage, T, P)
    sim = PooltoolSimulator(T, P)
    for i, shot in enumerate(breakoff_seeds(s, T, P)):
        shot = make_executable(s, shot, T, P)
        assert shot is not None
        outcome = sim.simulate(s, shot)
        assert outcome.first_contacts and outcome.first_contacts[0] in s.legal_ids
        assert np.isfinite(np.asarray(list(outcome.final_positions.values()))).all()
        if i == 2:
            break


@pytest.mark.parametrize("algorithm", ["ppo", "double_q"])
def test_course_commands_keep_100_full_frames_and_parallel_workers(algorithm, tmp_path):
    from snooker_ai.course_training import stage_command

    args = SimpleNamespace(
        algorithm=algorithm,
        out=tmp_path,
        config=tmp_path / "config.json",
        device="cuda:0",
        seed=1,
        actors=8,
        eval_workers=24,
    )
    for end, stage in ((20, "one_red"), (50, "six_red"), (100, "full")):
        argv = stage_command(args, end, stage, None if end == 20 else tmp_path / "latest.pt")
        assert argv[argv.index("--updates") + 1] == str(end)
        assert argv[argv.index("--stage") + 1] == stage
        assert argv[argv.index("--best-eval-stage") + 1] == "full"
        assert argv[argv.index("--best-eval-frames") + 1] == "100"
        assert argv[argv.index("--best-eval-workers") + 1] == "24"
        assert argv[argv.index("--best-eval-confirm-frames") + 1] == "0"
        assert "--fixed-start-layout" in argv and "--reset-replay" not in argv
