"""Contrast hard, soft first-place and full-permutation targets on the same slates."""
import numpy as np

from ..listwise import ranking as previous
from ..listwise.ranking import EPOCHS, L2, TEMPERATURE, WIDTH, Ranker, loss_grad

MODES = ("rank_sl", "soft", "local", "listwise")


def teacher(cost, mode):
    """A soft label is the first draw of the same full-day Plackett-Luce teacher."""
    if mode != "soft":
        yield from previous.teacher(cost, mode)
        return
    ids, label, _ = next(previous.teacher(cost, "listwise"))
    # No subsequent ranks, so the first draw gets the entire slate weight.
    yield ids, label, 1.


def targets(trials, mode):
    if not trials:
        raise ValueError("No matched training states")
    if mode != "soft":
        return previous.targets(trials, mode)
    indices = np.full((len(trials), 4), -1, dtype=int)
    labels = np.zeros_like(indices, dtype=float)
    offset = 0
    for i, trial in enumerate(trials):
        n = len(trial.x)
        if np.shape(trial.current) != (n,) or np.shape(trial.later) != (n,):
            raise ValueError("Missing candidate or counterfactual loss")
        cost = np.round(np.add(trial.current, trial.later), 7)
        _, label, _ = next(teacher(cost, mode))
        labels[i, :n] = label
        indices[i, :n] = np.arange(offset, offset + n)
        offset += n
    return indices, labels, np.full(len(trials), 1. / len(trials))


def fit(trials, seed, epochs=EPOCHS):
    """Match the frozen listwise optimizer, which has no target injection hook."""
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
