"""One offline policy-improvement step from paired, equal-spend day returns."""
from dataclasses import dataclass
from itertools import combinations
from random import Random

import numpy as np

from .desk import DEFER, Desk, LAST, SETTLEMENT, START, WIDTH
from ..concurrent.env import PRICES

MODES = ("imitation", "value", "myopic", "preference")
POLICIES = ("priority_sl", "greedy", *MODES)
RATE = .42
RIDGE = 1.
# Fixed offsets are in the respective model's units (logit or loss).
OFFSETS = {"imitation": (-.5, 0., .5), "value": (-.04, 0., .04),
           "myopic": (-.5, 0., .5), "preference": (-.5, 0., .5)}


def greedy(s):
    return 0 if DEFER not in s.actions or s.offers[0].value > 0 else DEFER


def priority(supervisor):
    def choose(s):
        bids = [supervisor("priority_sl", o.signals, o.paid).value for o in s.offers]
        legal = [i for i, bid in enumerate(bids) if bid is not None]
        if legal:
            return max(legal, key=bids.__getitem__)
        return DEFER if DEFER in s.actions else 0
    return choose


def design(s):
    """Offer-specific features, public clock and pressure over the last two hours."""
    pressure = [1., s.balance / 6, s.until_refill / 4, s.issued / 66,
                s.now / 144, s.required / 6, min(1., s.arrivals / 20),
                min(1., s.active / 80), min(1., s.wait_limit / s.active)]
    for start, end in ((-12, -6), (-6, -1), (-1, None)):
        h = s.history[start:end]
        pressure.extend((sum(x[0] for x in h) / 60, sum(x[1] for x in h) / 360,
                         sum(x[2] for x in h) / 6))
    features = []
    for i, o in enumerate(s.offers):
        signal = [0] * (6 - len(o.signals)) + list(o.signals)
        value, raw = min(2., o.value), np.clip(o.raw, -1., 1.)
        row = [*pressure, i == 0, i == 1, len(o.signals) / 6, o.wait, o.alert, value, raw,
               np.clip(o.wait_gain, -1., 1.) if o.wait else 0., len(o.paid) / 2,
               o.paid[-1][1] / 72 if o.paid else 0., s.offers[0].value - o.value]
        row.extend(x == k for x in signal for k in (1, 2, 3))
        row.extend(x * value for x in pressure)
        row.extend((o.wait * o.alert, o.wait * raw, o.alert * raw))
        features.append(row)
    if DEFER in s.actions:
        features.insert(0, [0.] * len(features[0]))
    return np.asarray(features, dtype=float)


@dataclass(frozen=True)
class Trial:
    x: np.ndarray
    # Total loss on already admitted ships and on subsequent arrivals.
    current: np.ndarray
    later: np.ndarray
    span: int
    quota: int


def _key(q):
    # The continuation below does not read pressure history, path statistics or
    # settled labels. At the same tick, identical IDs determine free prefixes.
    return q.balance, q.calls, q.waits, tuple((w.record.case_id, w.paid) for w in q.active)


def _outcome(done, task):
    total = np.zeros(LAST + 1)
    for w in done:
        arrival = w.record.arrival
        row = w.settle(task, arrival + SETTLEMENT)
        # Identical total fees cancel. Subtract them before decomposing so
        # moving a bill alone cannot count as an effect on later ships.
        total[arrival] += row["loss"] - PRICES.query * row["queries"] / 1000
    return total


def _rollout(state, action, coins, reference):
    """Exact suffix cost. Reuse the closed reference tail only after recoupling."""
    q = state.fork()
    done = q.step(action)
    while q.now < LAST:
        if reference and _key(q) == reference[q.now][0]:
            return _outcome(done, q.task) + reference[q.now][1]
        q.advance()
        done.extend(q.step(behavior(q, coins[q.now])))
    q.check()
    # Prefix decisions already closed or awaiting settlement cancel in every pair.
    return _outcome(done, q.task)


def behavior(q, coin):
    if len(q.actions) == 1:
        return q.actions[0]
    # Hold a buffer for later traffic while exploring rank swaps. Use common
    # coins, but re-evaluate affordability and the ranking in each branch.
    probability = 1 / q.period + .1 * (q.balance - q.cap / 2)
    if not q.choices[q.order[q.fixed]].value:
        probability *= .6
    probability = 1. if DEFER not in q.actions else max(.08, min(.95, probability))
    if coin >= probability:
        return DEFER
    rank = coin / probability
    n = min(WIDTH, len(q.order) - q.fixed)
    return 0 if rank < .6 else min(n - 1, int((rank - .6) * 2.5 * n))


def intervene(q, coins, reference=None):
    losses = np.round([_rollout(q, a, coins, reference) for a in q.actions], 7)
    affected = np.flatnonzero(np.ptp(losses, axis=0))
    span = max(0, int(affected[-1]) - q.now) if len(affected) else 0
    current = np.round(losses[:, :q.now + 1].sum(axis=1), 7)
    later = np.round(losses[:, q.now + 1:].sum(axis=1), 7)
    return Trial(design(q.observe()), current, later, span, q.quota)


def collect(records, profile, task, tape, worker, seed, rate=RATE):
    rng = Random(seed)
    coins = [rng.random() for _ in range(LAST + 1)]
    q = Desk(records, profile, task, tape, worker)
    forks, trace, reference = [], [], {}
    for now in range(START, LAST + 1):
        q.advance()
        if len(q.actions) > 1 and rng.random() < rate:
            forks.append(q.fork())
        done = q.step(behavior(q, coins[now]))
        trace.append((now, _key(q), done))
    q.check()
    tail = np.zeros(LAST + 1)
    for now, key, done in reversed(trace):
        reference[now] = key, tail
        tail = tail + _outcome(done, task)
    for state in forks:
        yield intervene(state, coins, reference)


def logistic(x, target, weight):
    """L2-regularized logistic likelihood via damped Newton updates."""
    beta = np.zeros(x.shape[1])
    penalty = RIDGE * np.eye(len(beta))

    def objective(b):
        z = x @ b
        return weight @ (np.logaddexp(0., z) - target * z) + .5 * RIDGE * (b @ b)

    for _ in range(25):
        p = .5 + .5 * np.tanh((x @ beta) / 2)
        grad = x.T @ (weight * (p - target)) + RIDGE * beta
        if np.max(np.abs(grad)) < 1e-8:
            break
        hess = (x.T * (weight * p * (1 - p))) @ x + penalty
        direction = np.linalg.solve(hess, grad)
        step, old = 1., objective(beta)
        while step > 1e-8 and objective(beta - step * direction) > old:
            step *= .5
        beta -= step * direction
    return beta


def learn(trials):
    if not trials:
        raise ValueError("No comparable actions")
    point, pair, winner, gains, margins = [], [], [], [], []
    for t in trials:
        cost = np.round(t.current + t.later, 7)
        best = cost == cost.min()
        point.extend(t.x)
        winner.extend(best / best.sum())
        for i, j in combinations(range(len(cost)), 2):
            pair.append(t.x[i] - t.x[j])
            gains.append(cost[j] - cost[i])
            margins.append(t.current[j] - t.current[i])
    x, y = np.asarray(pair), np.round(gains, 7)
    models = dict(imitation=logistic(np.array(point), np.array(winner), np.ones(len(point))),
                  value=np.linalg.solve(x.T @ x + RIDGE * np.eye(x.shape[1]), x.T @ y))
    for mode, delta in (("myopic", np.round(margins, 7)), ("preference", y)):
        # Bradley-Terry on action differences. Exact ties carry a soft 50/50
        # label with low weight. Bound the influence of extreme loss gaps.
        models[mode] = logistic(x, .5 + .5 * np.sign(delta), .05 + np.minimum(4., abs(delta)))
    return {k: v.round(7) + 0. for k, v in models.items()}


def policy(beta, offset):
    def choose(s):
        scores = design(s) @ beta
        if DEFER in s.actions:
            scores[0] = offset
        return s.actions[np.argmax(scores.round(7))]
    return choose
