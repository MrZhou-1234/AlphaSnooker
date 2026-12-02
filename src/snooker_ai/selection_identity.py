"""Bind training metadata and replay to actual candidate and transition code."""
import hashlib
from pathlib import Path

FILES=("scenarios.py","planner.py","candidate_risk.py","attack_priority.py","quality_screen.py",
       "placement.py","shot_feedback.py","escape_control.py","tactical_policy.py","tactical_reward.py","execution_units.py",
       "route_quality.py","geometry.py","advanced_geometry.py","shot_quality.py","shot_seeds.py",
       "tactical_planning.py","tactical_routes.py","tactics.py","strategy.py","safety.py","breakoff.py",
       "position_play.py","stroke_control.py","cushion_shots.py","cueing.py","shot_difficulty.py",
       "pockets.py","table_geometry.py","model.py","rules.py","physics.py","features.py",
       "snookers.py","referee.py","jump_rules.py","surface.py","collision_compat.py","tree_search.py")


def candidate_source_identity(directory=None):
    root=Path(directory) if directory is not None else Path(__file__).parent
    return {name:hashlib.sha256((root/name).read_bytes().replace(b"\r\n",b"\n")).hexdigest() for name in FILES}


def replay_source_identity(directory=None):
    """Rewards and step/termination semantics also invalidate old Q replay."""
    root=Path(directory) if directory is not None else Path(__file__).parent
    return {**candidate_source_identity(root),
            'tactical_reward.py':hashlib.sha256((root/'tactical_reward.py').read_bytes().replace(b'\r\n',b'\n')).hexdigest(),
            'environment.py':hashlib.sha256((root/'environment.py').read_bytes().replace(b'\r\n',b'\n')).hexdigest()}
