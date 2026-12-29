"""Slate-conditioned supervision and expected Plackett-Luce log likelihood."""
from dataclasses import dataclass

import numpy as np

from ..preference import learning
from ..preference.desk import DEFER

MODES = ("rank_sl", "listwise", "local")
WIDTH = 24
TEMPERATURE = .2
EPOCHS = 60
L2 = .001


def teacher(cost, mode):
    """Marginalize every teacher permutation via its remaining candidate set.

    A row gives (remaining indices, target next choice, probability mass).
    Tied costs are exchangeable. The last item contributes zero log loss.
    """
    loss = np.asarray(cost, dtype=float)
    n = loss.size
    if (loss.ndim != 1 or not 2 <= n <= 4 or not np.isfinite(loss).all()
            or mode not in MODES):
        raise ValueError("Expected a finite legal slate and known objective")
    if mode == "rank_sl":
        # Grouped supervised ranker. Compete against all hard negatives in the
        # same state, splitting the label among equally good winners.
        wins = loss == loss.min()
        yield tuple(range(n)), wins / wins.sum(), 1.
        return
    mass = {(1 << n) - 1: 1.}
    for size in range(n, 1, -1):
        tail = {}
        for mask, prob in mass.items():
            ids = tuple(j for j in range(n) if mask & (1 << j))
            v = loss[list(ids)]
            p = np.exp((v.min() - v) / TEMPERATURE)
            p /= p.sum()
            yield ids, p, prob / (n - 1)
            if size > 2:
                for j, weight in zip(ids, p, strict=True):
                    child = mask ^ (1 << j)
                    tail[child] = tail.get(child, 0.) + prob * weight
        mass = tail


def targets(trials, mode):
    indices, labels, weights = [], [], []
    offset = 0
    for t in trials:
        if np.shape(t.current) != (len(t.x),) or np.shape(t.later) != (len(t.x),):
            raise ValueError("Missing candidate or counterfactual loss")
        costs = t.current if mode == "local" else t.current + t.later
        costs = np.round(costs, 7)
        for members, y, weight in teacher(costs, mode):
            indices.append([offset + j for j in members] + [-1] * (4 - len(members)))
            labels.append([*y, *([0.] * (4 - len(y)))])
            weights.append(weight / len(trials))
        offset += len(t.x)
    return np.array(indices), np.array(labels), np.array(weights)


def loss_grad(scores, table):
    """Gradient for each original candidate, aggregating all its suffix sets."""
    ix, y, weight = table
    logits = np.where(ix >= 0, scores[ix], -np.inf)
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponent = np.exp(shifted)
    normalizer = exponent.sum(axis=1, keepdims=True)
    loss = weight @ (np.log(normalizer[:, 0]) - (np.where(ix >= 0, shifted, 0.) * y).sum(axis=1))
    d = weight[:, None] * (exponent / normalizer - y)
    valid = ix >= 0
    return loss, np.bincount(ix[valid], weights=d[valid], minlength=len(scores))


@dataclass(frozen=True)
class Ranker:
    mean: np.ndarray
    scale: np.ndarray
    hidden: np.ndarray
    bias: np.ndarray
    head: np.ndarray
    linear: np.ndarray

    def predict(self, x):
        z = np.clip((x - self.mean) / self.scale, -5., 5.)
        return np.tanh(z @ self.hidden + self.bias) @ self.head + z @ self.linear

    def policy(self, offset):
        def decide(s):
            scores = self.predict(learning.design(s))
            if DEFER in s.actions:
                scores[0] += offset
            return s.actions[int(np.argmax(scores.round(7)))]
        return decide


def fit(trials, seed, epochs=EPOCHS):
    """Same residual MLP, data and initialization. Only the label rule varies."""
    if not trials:
        raise ValueError("No matched training states")
    x = np.concatenate([t.x for t in trials])
    if not np.isfinite(x).all() or epochs < 1:
        raise ValueError("Invalid features or update count")
    mean = x.mean(0).round(7)
    scale = np.maximum(x.std(0), .1).round(7)
    z = np.clip((x - mean) / scale, -5., 5.)
    rng = np.random.default_rng(seed)
    size = x.shape[1]
    init = [rng.normal(size=(size, WIDTH)) / np.sqrt(size), np.zeros(WIDTH),
            rng.normal(size=WIDTH) / np.sqrt(WIDTH), np.zeros(size)]
    models = {}
    for mode in MODES:
        table = targets(trials, mode)
        params = [p.copy() for p in init]
        m, v = ([np.zeros_like(p) for p in params] for _ in range(2))
        for step in range(1, epochs + 1):
            w, b, head, linear = params
            h = np.tanh(z @ w + b)
            _, d = loss_grad(h @ head + z @ linear, table)
            dh = d[:, None] * head * (1 - h * h)
            grad = (z.T @ dh, dh.sum(0), h.T @ d, z.T @ d)
            for i, p in enumerate(params):
                g = grad[i] + L2 * p
                m[i] = .9 * m[i] + .1 * g
                v[i] = .999 * v[i] + .001 * g * g
                p -= .012 * (m[i] / (1 - .9 ** step)) / (np.sqrt(v[i] / (1 - .999 ** step)) + 1e-8)
        if any(not np.isfinite(p).all() for p in params):
            raise FloatingPointError("Non-finite learned policy")
        models[mode] = Ranker(mean, scale, *(p.round(7) + 0. for p in params))
    return models
