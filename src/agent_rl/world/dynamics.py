"""Fit the next-load distribution under matched interventions on a shared queue."""
from collections import Counter
from dataclasses import dataclass

import numpy as np

from ..concurrent.env import LAST, refill

LEVELS = 18  # active count clipped at eight, crossed with a burst indicator
PRIOR = 5


def state(active, arrivals):
    return 2 * min(active, 8) + int(arrivals >= 2)


@dataclass(frozen=True)
class Trial:
    load: int
    bids: tuple[float, ...]  # descending individual savings, before allocation
    successors: tuple[int, ...]  # next load after grants 0 .. min(2, demand)


@dataclass
class Dynamics:
    conditional: np.ndarray
    pooled: np.ndarray
    histogram: Counter


def estimate(trials):
    """Branch on the same observed queue, so every feasible grant has support.

    P(z' | load, capped demand, grants) is shrunk toward the corresponding
    average over grants. Pooled and conditional models share data and features.
    """
    counts = np.zeros((LEVELS, 3, 3, LEVELS))
    histogram = Counter()
    for row in trials:
        d = min(2, len(row.bids))
        if (len(row.successors) != d + 1 or not 0 <= row.load < LEVELS
                or any(v < 0 or not np.isfinite(v) for v in row.bids)
                or tuple(sorted(row.bids, reverse=True)) != row.bids):
            raise ValueError("Incomplete intervention or invalid bids")
        for j, nxt in enumerate(row.successors):
            if not 0 <= nxt < LEVELS:
                raise ValueError("Invalid successor load")
            counts[row.load, d, j, nxt] += 1
        histogram[row.load, row.bids] += 1
    if not histogram:
        raise ValueError("Empty intervention panel")
    # Give each clock tick unit weight irrespective of its number of branches.
    marginal = counts.sum(axis=2) / np.arange(1, 4)[None, :, None]
    overall = marginal.sum(axis=(0, 1)) / sum(histogram.values())
    by_load = marginal.sum(axis=1)
    by_load = (by_load + PRIOR * overall) / (by_load.sum(axis=-1, keepdims=True) + PRIOR)
    base = (marginal + PRIOR * by_load[:, None]) / (marginal.sum(axis=-1, keepdims=True) + PRIOR)
    pooled = np.repeat(base[:, :, None], 3, axis=2)
    # Center each action effect on its own matched set. Keep the same pooled
    # mean even after shrinkage, so removing conditioning changes only effects.
    effect = counts - marginal[:, :, None]
    support = counts.sum(axis=-1, keepdims=True)
    conditional = pooled + np.where(support > 0, effect / (support + PRIOR), 0)
    return Dynamics(conditional, pooled, histogram)


def plan(model, bucket, *, conditioned=True):
    """Minimize missed local savings and future opportunity costs by UTC tick.

    Return the continuation cost for each action, before observing replies.
    The spend j changes both the refill-adjusted balance and predicted load.
    """
    cap, _ = bucket
    transition = model.conditional if conditioned else model.pooled
    hist = model.histogram
    z = np.array([s for s, _ in hist])
    d = np.array([min(2, len(bids)) for _, bids in hist])
    weights = np.array(list(hist.values()), dtype=float)
    mass = np.bincount(z, weights=weights, minlength=LEVELS)
    lost = np.full((len(hist), cap + 1), np.inf)
    for i, (_, bids) in enumerate(hist):
        lost[i, 0] = sum(bids)
        for j, value in enumerate(bids[:cap], 1):
            lost[i, j] = lost[i, j - 1] - value

    future = np.zeros((LAST + 1, LEVELS, 3, cap + 1, cap + 1))
    v = np.zeros((LEVELS, cap + 1))
    for now in range(LAST, 6, -1):
        expected = transition @ v
        for b in range(cap + 1):
            f = future[now, :, :, b]
            for j in range(b + 1):
                f[:, :, j] = expected[:, :, j, refill(bucket, now + 1, b - j)]
            best = (lost[:, :b + 1] + f[z, d, :b + 1]).min(axis=1)
            cost = np.bincount(z, weights=weights * best, minlength=LEVELS)
            v[:, b] = (cost + PRIOR * cost.sum() / weights.sum()) / (mass + PRIOR)
    return np.round(future, 6)


def grants(bids, left, cost):
    """Tie-break toward the larger immediate grant, as for the previous planner."""
    limit = min(len(bids), left)
    if cost is None:
        return limit
    best, objective, total = 0, cost[0], 0.0
    for j in range(1, limit + 1):
        total += bids[j - 1]
        if cost[j] - total <= objective:
            best, objective = j, cost[j] - total
    return best
