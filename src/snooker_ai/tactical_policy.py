"""Small, shared difficulty preferences; never make an illegal stroke playable."""

from .attack_priority import simple_attack
from .strategy import score_context
from .tactical_reward import difficulty_context, is_attack


def apply_difficulty_preferences(planner, state, candidates):
    # Minimal referee/recovery adapters need not expose physical diagnostics.
    # Do not fabricate observed-route evidence for such adapters.
    candidates = [c for c in candidates if hasattr(c, "tactics") and hasattr(c, "outcome")]
    easy = any(simple_attack(c, state, planner.physics) for c in candidates)
    defenses = [
        c
        for c in candidates
        if not c.transition.points
        and not c.transition.foul_points
        and c.tactics.get("defense")
        and not c.tactics.get("nominal_attack_miss")
    ]
    # Absence of a defense in a finite search is UNKNOWN, not proof it is bad.
    poor_defense = bool(defenses) and all(
        c.tactics["defense"].get("opponent_attack_prior", 0) > 0.60 for c in defenses
    )
    needs_penalties = score_context(state).needs_penalties
    for candidate in candidates:
        shot = candidate.shot
        if shot.decision:
            continue
        context = difficulty_context(state, shot, candidate.outcome, planner.table, planner.physics)
        candidate.tactics["tactical_difficulty"] = context
        adjustment = 0.0
        exploratory = False
        if is_attack(shot) and not candidate.transition.foul_points:
            d = context.get("difficulty")
            if d is not None:
                adjustment -= 0.15 * d
            f = context["features"]
            challenging = (
                f.get("stance") != "free"
                and (f.get("cut_angle_deg") or 0) >= 45
                and (f.get("cue_distance_m") or 0) >= planner.table.length / 2
            )
            if (
                not easy
                and poor_defense
                and not needs_penalties
                and challenging
                and candidate.transition.points
            ):
                adjustment += 0.10
                exploratory = True
        candidate.value += adjustment
        candidate.tactics["difficulty_preference"] = dict(
            adjustment=adjustment,
            conditional_hard_attack_exploration=exploratory,
            easy_attack_available=easy,
            all_tested_defenses_poor=poor_defense,
        )
    return candidates


def reserve_bank_pockets(pool, selected):
    """Reserve at most one nominally legal scoring bank per pocket TYPE.

    Runs only after the shared quality gate; no rejected candidate is restored.
    Leaves strongest action and sole defense intact, and never forces a bank.
    """
    selected = list(selected)
    if len(selected) < 6:
        return selected
    for side in (False, True):

        def relevant(c):
            return (
                bool(c.transition.points)
                and not c.transition.foul_points
                and c.tactics.get("nominal_route", {}).get("target_rail_before_pot")
                and (c.shot.pocket_id in {"lc", "rc"}) == side
            )

        if any(relevant(c) for c in selected):
            continue
        candidate = next(
            (c for c in sorted(pool, key=lambda c: c.value, reverse=True) if relevant(c)), None
        )
        if candidate is None:
            continue
        indices = [
            i
            for i, c in enumerate(selected)
            if i > 0
            and c.transition.points
            and not c.tactics.get("nominal_route", {}).get("target_rail_before_pot")
        ]
        if indices:
            selected[min(indices, key=lambda i: selected[i].value)] = candidate
    return sorted(selected, key=lambda c: c.value, reverse=True)
