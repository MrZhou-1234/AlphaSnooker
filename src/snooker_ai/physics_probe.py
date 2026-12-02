"""Pre-execution physics observations, independent of validation executions.

The fixed probe stream is an inference input, never the outcome being predicted.
Its cost is explicit and cached by state, controls and the complete noise domain.
"""

from functools import lru_cache

PROBE_SCHEMA = "configured_physics_probe_v1"
PROBE_SEED = 73190317
PROBE_SAMPLES = 16


@lru_cache(maxsize=2048)
def _counts(state, shot, table, physics, uncertainty, samples):
    from .difficulty_data import geometry_group, _trial

    group = geometry_group({"state": state.to_dict()}, table, physics)
    contact = score = errors = 0
    for index in range(samples):
        row = _trial(state, shot, table, physics, uncertainty, PROBE_SEED, group, index)
        if row.get("simulation_error"):
            errors += 1
        elif not row["foul_points"]:
            contact += bool(row["first_contacts"])
            score += row["points"] > 0
    return int(contact), int(score), int(errors)


def observe(state, shot, table, physics, uncertainty, *, samples=PROBE_SAMPLES):
    if samples != PROBE_SAMPLES:
        raise ValueError("Probe budget is part of the frozen calibration protocol")
    misses = _counts.cache_info().misses
    contact, score, errors = _counts(state, shot, table, physics, uncertainty, samples)
    return {
        "schema": PROBE_SCHEMA,
        "samples": samples,
        "contact": contact,
        "score": score,
        "errors": errors,
        "seed": PROBE_SEED,
        "scope": "configured simulator before actual execution",
        "simulations_performed": samples if _counts.cache_info().misses > misses else 0,
    }


def validate(probe):
    if not isinstance(probe, dict) or probe.get("schema") != PROBE_SCHEMA:
        return False
    if probe.get("samples") != PROBE_SAMPLES or probe.get("seed") != PROBE_SEED:
        return False
    values = [probe.get(k) for k in ("contact", "score", "errors")]
    return all(isinstance(v, int) and 0 <= v <= PROBE_SAMPLES for v in values) and (
        probe["score"] <= probe["contact"] and probe["contact"] + probe["errors"] <= PROBE_SAMPLES
    )
