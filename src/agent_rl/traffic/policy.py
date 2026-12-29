"""Allocation without replacement, then wait and alarm decisions after replies."""
from dataclasses import dataclass

import numpy as np

from .prior import MISS

WIDTH = 12
SHAPE = (3, WIDTH)
BASE = np.zeros(SHAPE)


@dataclass(frozen=True)
class View:
    # Local row positions only. The policy never receives records, outcome,
    # evaluation membership, future arrivals, fault tapes or the simulator.
    estimates: np.ndarray
    age: np.ndarray
    evidence: np.ndarray
    calls: np.ndarray
    cap: int
    load: float
    grants: int
    now: int


def features(view):
    p, cont, v, rank, gain = view.estimates.T
    margin = np.minimum(MISS * p, 1 - p) - cont
    pressure = len(p) / view.cap
    age = view.age / 5
    ones = np.ones_like(p)
    return np.column_stack((ones, age, p, v, np.clip(margin * 5, -1, 1),
                            view.evidence > 0, view.calls * .5, rank, gain * 10,
                            pressure * v, view.load * ones, age * pressure))


def critic_state(view):
    p, cont, v, rank, gain = view.estimates.T
    n, cap = len(p), view.cap
    return np.array([1., view.now / 144, n / cap, view.load, view.grants / 10,
                     (view.age == 0).sum() / cap, view.age.sum() / (5 * cap),
                     view.calls.sum() / cap, (view.age == 5).sum() / cap,
                     p.sum() / cap, v.sum() / cap, (v == cont).sum() / cap,
                     gain.sum() / cap, (n / cap) ** 2, view.load ** 2])


def pl_score(logits, order):
    """Derivative of the log probability of an ordered top-k PL sample."""
    mass = np.exp(logits - logits.max())
    removed = np.cumsum(mass[order])
    inv = 1 / (mass.sum() - np.r_[0., removed[:-1]])
    prefix = inv.cumsum()
    grad = -mass * prefix[-1]
    grad[order] = 1 - mass[order] * prefix
    return grad


def allocate(view, weights, greedy=False, rng=None):
    """The environment supplies the service count. All assignments are elective."""
    k = view.grants
    if not k:
        return np.empty(0, dtype=int), np.zeros(WIDTH)
    ids = np.flatnonzero(view.calls < 2)
    if k > len(ids):
        raise ValueError("Insufficient eligible requests")
    p, _, _, rank, _ = view.estimates[ids].T
    if greedy:
        score = np.minimum(MISS * p, 1 - p)
    else:
        x = features(view)[ids]
        score = rank + x @ weights[0]
    if rng is None or len(ids) == k:
        return ids[np.argsort(-score, kind="stable")[:k]], np.zeros(WIDTH)
    if greedy:
        raise ValueError("Training requires a differentiable ranker")
    order = np.argsort(-(score + rng.gumbel(size=len(ids))), kind="stable")[:k]
    return ids[order], pl_score(score, order) @ x


def decide(view, weights, greedy=False, rng=None):
    p, continuation, _, _, _ = view.estimates.T
    # Use a public marginal congestion estimate in the shared prior.
    projected = min(view.cap, int((np.minimum(MISS * p, 1 - p) > continuation).sum()))
    price = .04 * projected / 144 + .015 * view.load - .003
    stop = np.minimum(MISS * p, 1 - p)
    wait = (stop - continuation - (0 if greedy else price)) / .07
    alert = (MISS * p - (1 - p)) / .16
    grad = np.zeros((2, WIDTH))
    if not greedy:
        x = features(view)
        wait += x @ weights[1]
        alert += x @ weights[2]
    if rng is None:
        willing = (wait > 0) & (view.age < 5)
        alarm = alert > 0
    else:
        if greedy:
            raise ValueError("Cannot train greedy")
        pw = np.where(view.age < 5, 1 / (1 + np.exp(-wait)), 0.)
        pa = 1 / (1 + np.exp(-alert))
        willing = rng.random(len(p)) < pw
        alarm = rng.random(len(p)) < pa
        grad[0] = (willing - pw) @ x
    # The capacity projection is fixed for a sampled set of requests.
    # Break oversubscription by prior wait advantage, independent of actor weights.
    keep = willing.copy()
    ids = np.flatnonzero(willing)
    if len(ids) > view.cap:
        denied = ids[np.argsort((continuation - stop)[ids], kind="stable")[view.cap:]]
        keep[denied] = False
    if rng is not None:
        grad[1] = ((alarm - pa) * ~keep) @ x
    return keep, alarm & ~keep, grad, int(willing.sum() - keep.sum())
