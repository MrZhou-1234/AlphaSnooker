"""Observed style summaries and a bounded historical-opponent cache."""

from __future__ import annotations

from pathlib import Path

import numpy as np


class OpponentModel:
    def __init__(self, prior_strength=8):
        self.counts = np.full(2, float(prior_strength))
        self.success = np.zeros((2, 3), dtype=float)

    def observe(self, player, shot, transition):
        if shot.decision:
            return
        self.counts[player] += 1
        self.success[player] += np.array(
            (
                bool(transition.points),
                bool(transition.foul_points),
                shot.intent in ("safety", "snooker", "contain", "deny_snooker"),
            ),
            dtype=float,
        )

    def profile(self, player):
        return tuple(float(x) for x in self.success[player] / self.counts[player])


class HistoricalOpponents:
    def __init__(self, directory, fraction=0.5):
        self.directory = Path(directory) if directory else None
        self.fraction = fraction
        self.cache = {}

    def choose(self, rng):
        if self.directory is None or rng.random() >= self.fraction:
            return None, None
        paths = sorted(self.directory.glob("update_*.pt"))
        if not paths:
            return None, None
        # Uniform snapshots include early styles instead of only the latest checkpoint.
        path = paths[int(rng.integers(len(paths)))]
        key = (str(path.resolve()), path.stat().st_mtime_ns)
        if key not in self.cache:
            from .network import Policy

            self.cache[key] = Policy(path, "cpu")
            while len(self.cache) > 2:
                self.cache.pop(next(iter(self.cache)))
        return self.cache[key], str(path)
