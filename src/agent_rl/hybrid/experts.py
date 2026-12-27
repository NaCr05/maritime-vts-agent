"""Long-horizon experts. Only the training fold is available at fit time."""
from collections import defaultdict
from functools import lru_cache
from math import log1p
from random import Random

import numpy as np

from .horizon import WIDTH
from .routing import ANCHOR, FQ, SL, UNIT


def blocks(state):
    result = []
    for start in range(0, len(state.cells), WIDTH):
        cells = state.cells[start:start + WIDTH]
        hits = sum(c.hit is True for c in cells)
        result.append([hits, hits + sum(c.hit is None for c in cells)])
    return result


def observe(state):
    """Fixed-length representation of the information purchased so far."""
    features = [log1p(sum(state.sizes)) / 8, state.remaining / 12]
    for cell, n in zip(state.cells, state.sizes):
        features.extend([float(cell.stage == stage) for stage in ("scan", "join", "backup")])
        features.extend([float(cell.hit is True), (cell.left or 0) / max(n, 1),
                         (cell.right or 0) / max(n, 1), cell.price / 2])
    return features


def cheap_first(state):
    return min(state.calls, key=lambda i: (state.cells[i].price, state.cells[i].stage != "scan", i))


class Neighbors:
    """Replan the next section from the 10 most similar training histories.

    Estimate how much a resolved section advances each still-possible
    verdict in nearby worlds, divided by the estimated price to resolve it.
    """
    def __init__(self, train):
        self.sizes = np.array([log1p(sum(a.sizes)) / 8 for a in train])
        final = [tuple(p[-1] for p in a._paths) for a in train]
        self.hit = np.array([[c.hit for c in row] for row in final])
        self.counts = np.array([[[c.left / max(n, 1), c.right / max(n, 1)]
                                 for c, n in zip(row, a.sizes)] for row, a in zip(final, train)])
        self.cost = np.array([[sum(c.price for c in p) for p in a._paths] for a in train])

    def __call__(self, state):
        d = (self.sizes - log1p(sum(state.sizes)) / 8) ** 2
        for i, (cell, n) in enumerate(zip(state.cells, state.sizes)):
            if cell.hit is not None:
                d += self.hit[:, i] != cell.hit
            if cell.left is not None and n:
                d += ((self.counts[:, i] - [cell.left / n, cell.right / n]) ** 2).sum(axis=1)
        k = min(len(d), 10) - 1
        near = d <= np.partition(d, k)[k] + 1e-12
        gain = {}
        for block, (low, high) in enumerate(blocks(state)):
            start = WIDTH * block
            hits = self.hit[near, start:start + WIDTH].copy()
            for i, c in enumerate(state.cells[start:start + WIDTH]):
                if c.hit is not None:
                    hits[:, i] = c.hit
            yes = hits.sum(axis=1) >= 2
            for j in state.calls:
                if not start <= j < start + WIDTH:
                    continue
                c = state.cells[j]
                benefit = 1.0 if state.goal == "count" else np.mean(np.where(
                    yes, hits[:, j - start] / max(1, 2 - low),
                    ~hits[:, j - start] / max(1, high - 1)))
                price = max(1.0, self.cost[near, j].mean()) if c.stage == "scan" else c.price
                gain[j] = benefit / price
        return max(gain, key=gain.get)


def _keys(state):
    """Nested state-action bins, from tool and local evidence to exact position."""
    bounds = blocks(state)
    keys = {}
    for i in state.calls:
        cell = state.cells[i]
        block = i // WIDTH
        other = bounds[1 - block] if len(bounds) == 2 else None
        pending = 0 if not other or other[0] >= 2 or other[1] < 2 else other[1] - other[0]
        broad = block, cell.stage, cell.price
        context = broad, tuple(bounds[block]), pending
        density = (cell.left or 0) * (cell.right or 0) / max(1, state.sizes[i])
        density_bin = sum(density >= threshold for threshold in (0.1, 1.0, 3.0))
        keys[i] = (broad, context, (context, density_bin, i))
    return keys


@lru_cache(maxsize=256)
def transitions(audit, budget, seed):
    """Independent training data per audit. No cross-case state or fitted values."""
    rng = Random(seed)
    samples = []
    seen = set()
    for source in ("fixed", "cheap", "random", "random"):
        state = audit.start(budget)
        while state.calls:
            if state not in seen:
                seen.add(state)
                for i, keys in _keys(state).items():
                    successor = audit.step(state, i)
                    cost = -UNIT * state.cells[i].price
                    terminal = successor.proof is not None
                    # Only the supervised teacher can see the best continuation.
                    needed = audit.minimum(successor)
                    # A failed action gets the same label as any other
                    # impossible one. Price only breaks ties among successes.
                    teacher = cost + 1 - UNIT * needed if needed <= successor.remaining else 0.0
                    future = tuple(_keys(successor).values())
                    samples.append((state.remaining, keys, teacher, cost, terminal,
                                    successor.remaining, future))
            i = (state.calls[0] if source == "fixed" else cheap_first(state)
                 if source == "cheap" else rng.choice(state.calls))
            state = audit.step(state, i)
    return samples


def _predict(table, keys):
    value = 0.0
    for j, key in enumerate(keys):
        if key in table:
            total, count = table[key]
            prior = 0 if not j else 4
            value = (total + prior * value) / (count + prior)
    return value


class Values:
    """Fit the same smoothed tabular regressor to expert and Bellman targets."""
    def __init__(self, train, budget, seed):
        rows = defaultdict(list)
        for audit in train:
            for row in transitions(audit, budget, seed):
                rows[row[0]].append(row)
        self.tables = {SL: {}, FQ: {}}
        # Every edge spends at least one credit. Successor models are frozen
        # by the time they are used, so one backward sweep suffices.
        for left in range(1, budget + 1):
            sl, fq = {}, {}
            for _, keys, teacher, cost, terminal, remaining, future in rows[left]:
                estimates = self.tables[FQ].get(remaining, {})
                value = 1.0 if terminal else max((_predict(estimates, k) for k in future), default=0.0)
                for table, target in ((sl, teacher), (fq, cost + value)):
                    for key in keys:
                        total, count = table.get(key, (0.0, 0))
                        table[key] = total + target, count + 1
            self.tables[SL][left], self.tables[FQ][left] = sl, fq

    def choose(self, name, state):
        table = self.tables[name][state.remaining]
        keys = _keys(state)
        return max(keys, key=lambda i: round(_predict(table, keys[i]), 10))


def fit(train, budget, seed):
    values = Values(train, budget, seed)
    return {"fixed": lambda s: s.calls[0], "cheap_first": cheap_first,
            ANCHOR: lru_cache(maxsize=1024)(Neighbors(train)), SL: lambda s: values.choose(SL, s),
            FQ: lambda s: values.choose(FQ, s)}
