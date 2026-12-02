"""Anchored Bradley--Terry scores on the Elo scale, with paired uncertainty."""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

SCALE = np.log(10.0) / 400.0


def expected_score(a, b):
    return float(expit((a - b) * SCALE))


def fit_elo(games, anchor, *, anchor_rating=1500.0, bootstrap=256, seed=20261020):
    """Fit a connected pool, keeping an anchor fixed. Games are not independent pairs.

    Each game has a,b,score,cluster. Clusters are resampled within matchup strata;
    this retains the two seat-swapped games together and keeps the graph connected.
    A weak fixed Gaussian prior prevents infinite scores after all wins/losses.
    Bootstrap intervals are approximate, conditional on this pool and protocol.
    """
    if bootstrap < 0:
        raise ValueError("bootstrap must be nonnegative")
    nodes = sorted({str(g[k]) for g in games for k in ("a", "b")} | {str(anchor)})
    adjacency = defaultdict(set)
    for game in games:
        a, b, score = str(game["a"]), str(game["b"]), float(game["score"])
        if a == b or not np.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Invalid Elo game")
        adjacency[a].add(b)
        adjacency[b].add(a)
    connected, frontier = {str(anchor)}, [str(anchor)]
    while frontier:
        for other in adjacency[frontier.pop()] - connected:
            connected.add(other)
            frontier.append(other)
    usable = [g for g in games if str(g["a"]) in connected]
    variables = [node for node in nodes if node in connected and node != str(anchor)]
    index = {node: i for i, node in enumerate(variables)}
    design = np.zeros((len(usable), len(variables)), dtype=float)
    scores = np.array([g["score"] for g in usable], dtype=float)
    for row, game in enumerate(usable):
        for key, sign in (("a", 1), ("b", -1)):
            if str(game[key]) in index:
                design[row, index[str(game[key])]] = sign
    # Parameter units are Elo differences / 400. The 600 Elo prior is weak,
    # explicit and remains unchanged between fitting and bootstrap refits.
    precision = (400 / 600) ** 2

    def solve(weights, start=None):
        if not variables:
            return np.empty(0)

        def objective(x):
            z = design @ x * np.log(10.0)
            loss = np.sum(weights * (np.logaddexp(0, z) - scores * z))
            grad = design.T @ (weights * (expit(z) - scores)) * np.log(10.0)
            return loss + precision * np.dot(x, x) / 2, grad + precision * x

        result = minimize(objective, np.zeros(len(variables)) if start is None else start,
                          jac=True, method="L-BFGS-B", options={"maxiter": 250})
        if not result.success and np.linalg.norm(result.jac, ord=np.inf) > 1e-4:
            raise RuntimeError(f"Elo fitting failed: {result.message}")
        return result.x

    point = solve(np.ones(len(usable)))
    if variables:
        p = expit(design @ point * np.log(10.0))
        # The two frames of a seed pair may be fully correlated. A conservative
        # information floor treats two frames as at most one independent result.
        information = (design.T @ ((p * (1-p) / 2)[:, None] * design)
                       * np.log(10.0) ** 2 + np.eye(len(variables)) * precision)
        standard_error = np.sqrt(np.maximum(0, np.diag(np.linalg.inv(information)))) * 400
    else:
        standard_error = np.empty(0)
    strata = defaultdict(lambda: defaultdict(list))
    for row, game in enumerate(usable):
        matchup = tuple(sorted((str(game["a"]), str(game["b"]))))
        strata[matchup][str(game["cluster"])].append(row)
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(bootstrap):
        weights = np.zeros(len(usable))
        for clusters in strata.values():
            blocks = list(clusters.values())
            for block_id, count in Counter(rng.integers(len(blocks), size=len(blocks))).items():
                weights[blocks[block_id]] += count
        samples.append(solve(weights, point))
    counts, pairs, opponents = Counter(), defaultdict(set), defaultdict(set)
    for game in games:
        for key, other in (("a", "b"), ("b", "a")):
            node = str(game[key])
            counts[node] += 1
            pairs[node].add(str(game["cluster"]))
            opponents[node].add(str(game[other]))
    output = {}
    for node in nodes:
        rating = anchor_rating if node == str(anchor) else (
            anchor_rating + point[index[node]] * 400 if node in index else None)
        interval = None
        if node in index and samples:
            interval = (anchor_rating + 400 * np.quantile(
                np.asarray(samples)[:, index[node]], [0.025, 0.975])).tolist()
        if node in index:
            lower = float(rating - 1.96 * standard_error[index[node]])
            upper = float(rating + 1.96 * standard_error[index[node]])
            interval = [min(lower, interval[0]), max(upper, interval[1])] if interval else [lower, upper]
        # An anchor's zero-width interval is a convention, not measured certainty.
        output[node] = {
            "rating": round(float(rating), 1) if rating is not None else None,
            "interval95": [round(float(x), 1) for x in interval] if interval else None,
            "games": counts[node], "seed_pairs": len(pairs[node]),
            "opponents": len(opponents[node]), "anchor": node == str(anchor),
            "connected": node in connected,
            "provisional": len(pairs[node]) < 50 or len(opponents[node]) < 2,
        }
    return output


def chronological_elo(games, *, initial=1500.0, k=24.0):
    """Match-level professional Elo, with deterministic chronological replay.

    Same timestamp/day is updated as one batch from pre-batch ratings; therefore
    unknown within-day order and page order cannot change the result. No margin
    bonuses, prize money, season reset or ratings copied from another sport.
    """
    ratings, history = {}, defaultdict(list)
    groups = defaultdict(list)
    for game in games:
        score = float(game["score"])
        if not np.isfinite(score) or not 0 <= score <= 1 or game["a"] == game["b"]:
            raise ValueError("Invalid professional result")
        groups[game["date"]].append(game)
    for date in sorted(groups):
        deltas = defaultdict(float)
        for game in sorted(groups[date], key=lambda item: item["id"]):
            a, b = game["a"], game["b"]
            ratings.setdefault(a, initial)
            ratings.setdefault(b, initial)
            delta = k * (float(game["score"]) - expected_score(ratings[a], ratings[b]))
            deltas[a] += delta
            deltas[b] -= delta
        for player in sorted(deltas):
            ratings[player] += deltas[player]
            history[player].append({"date": date, "rating": round(ratings[player], 1)})
    return ratings, dict(history)
