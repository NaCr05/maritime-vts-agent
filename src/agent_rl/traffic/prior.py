"""Shared prefix estimates and a supervised, soft-label query ranker."""
from dataclasses import dataclass

import numpy as np

from ..stream.env import DEADLINE, target

# Three free bulletin types, with at most three retained. Paid detail is
# current (1..9), one block old (10..18) or absent (0).
HISTORY = 27
DETAILS = 9
KINDS = 1 + 2 * DETAILS
SIZE = (DEADLINE + 1) * HISTORY * KINDS
WAIT, POS_WAIT, QUERY = .02, .04, .03
MISS = 4.
TEMP = .15


@dataclass(frozen=True)
class Day:
    arrival: np.ndarray
    observed: np.ndarray
    detail: np.ndarray
    scored: np.ndarray
    labels: dict
    batches: tuple


def prepare(records):
    records = sorted(records, key=lambda r: r.case_id)
    if not records or len({r.case_id for r in records}) != len(records):
        raise ValueError("Missing or repeated traffic")
    arrival = np.array([r.arrival for r in records])
    if arrival.min() < 7 or arrival.max() > 137:
        raise ValueError("Out of day")
    m = np.frombuffer("".join(r.minutes for r in records).encode("ascii"), dtype="u1")
    m = m.reshape(-1, 8, 10)[:, :6].astype(int) - ord("0")
    reports = (m >= 0).sum(axis=2)
    signals = (reports > 0).astype(int) + (m.max(axis=2) >= 3)
    observed = np.empty_like(signals)
    previous = 0
    for t, column in enumerate(signals.T):
        previous = (3 * previous + column) % HISTORY
        observed[:, t] = (HISTORY * t + previous) * KINDS
    # Only env reads this channel, for the purchased indices at their current age.
    density = (reports >= 4).astype(int) + (reports >= 8)
    last = np.take_along_axis(m, 9 - np.argmax(m[:, :, ::-1] >= 0, axis=2)[:, :, None], 2)[:, :, 0]
    speed = np.where(((m == 0).sum(axis=2) >= 3) | (last <= 0), 0, 1 + (last >= 3).astype(int))
    detail = 1 + density * 3 + speed
    scored = np.array([r.scored for r in records], dtype=bool)
    labels = {task: np.array([target(r.minutes, task) for r in records]) for task in ("slow", "sparse")}
    batches = tuple(np.flatnonzero(arrival == t) for t in range(144))
    return Day(arrival, observed, detail, scored, labels, batches)


def _smooth(index, values, default, support=30):
    n = np.bincount(index, minlength=SIZE)
    total = np.bincount(index, values, minlength=SIZE)
    return (total + support * default) / (n + support)


def _distill(keys, realized, prior):
    """Minimize slate cross-entropy against soft action benefits, in training only.

    Shuffle into 16-way slates. The model sees prefix keys and cannot inspect
    unpaid details. Sparse cells shrink toward expected information gain.
    """
    order = np.random.default_rng(2026).permutation(len(keys))
    order = order[:len(order) // 16 * 16].reshape(-1, 16)
    index = keys[order]

    def prob(x):
        mass = np.exp(x - x.max(1, keepdims=True))
        return mass / mass.sum(1, keepdims=True)

    teacher = prob(np.clip(realized[order] / TEMP, -4, 4))
    base = prior / TEMP
    logits = base.copy()
    support = np.bincount(index.ravel(), minlength=SIZE)
    for _ in range(12):
        residual = (teacher - prob(logits[index])) * 16
        gradient = np.bincount(index.ravel(), residual.ravel(), minlength=SIZE)
        logits += .35 * (gradient + 24 * (base - logits)) / (support + 24)
    return logits


def fit(days, task):
    """Estimate stop costs, no-more-purchases continuation and query benefits.

    Each backward regression conditions on exactly one visible prefix. New
    information survives one extra decision. No date or identity is a feature.
    """
    obs = np.vstack([day.observed for day in days])
    paid = np.vstack([day.detail for day in days])
    y = np.concatenate([day.labels[task] for day in days]).astype(float)
    p, cont, gain = np.full(SIZE, y.mean()), np.full(SIZE, 8.), np.zeros(SIZE)
    keys, outcomes = [], []
    for t in reversed(range(DEADLINE + 1)):
        plain = obs[:, t]
        fresh = plain + paid[:, t]
        stale = plain + paid[:, t - 1] + DETAILS if t else plain
        cells = slice(t * HISTORY * KINDS, (t + 1) * HISTORY * KINDS)
        parent = np.arange(SIZE) // KINDS * KINDS
        p0 = _smooth(plain, y, y.mean())
        idx = np.concatenate([plain, fresh, stale] if t else [plain, fresh])
        p[cells] = _smooth(idx, np.tile(y, 3 if t else 2), p0[parent], 16)[cells]
        if t < DEADLINE:
            nxt = obs[:, t + 1]
            fees = WAIT + POS_WAIT * y
            no_reply = fees + value[nxt]
            new_reply = fees + value[nxt + DETAILS + paid[:, t]]
            future = np.concatenate([no_reply, new_reply, no_reply] if t else [no_reply, new_reply])
            fallback = _smooth(plain, no_reply, no_reply.mean())
            cont[cells] = _smooth(idx, future, fallback[parent], 16)[cells]
        clear, alert = MISS * p, 1 - p
        value = np.minimum(np.minimum(clear, alert), cont)

        def realized(ids):
            # Cost of committing now or the fitted continuation, conditional
            # on the actual training outcome for decisions that stop.
            return np.where(cont[ids] < np.minimum(clear[ids], alert[ids]), cont[ids],
                            np.where(alert[ids] < clear[ids], 1 - y, MISS * y))

        before = np.concatenate([plain, stale]) if t else plain
        benefits = .85 * (value[before] - np.tile(value[fresh], 2 if t else 1))
        gain[cells] = _smooth(before, benefits, 0.)[cells]
        keys.append(before)
        outcomes.append(.85 * (np.concatenate([realized(plain), realized(stale)]) - np.tile(
            realized(fresh), 2)) if t else .85 * (realized(plain) - realized(fresh)))
    rank = _distill(np.concatenate(keys), np.concatenate(outcomes), gain)
    return np.column_stack([p, cont, value, rank, gain]).round(10)
