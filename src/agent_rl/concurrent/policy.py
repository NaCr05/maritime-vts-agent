"""Residual query timing and a finite-horizon value function for shared credits."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256

import numpy as np

from ..stream import risk
from .env import Bid, BUCKETS, LAST, PRICES, queues, refill, replay

MARGIN = 10  # thousandths, applied only to changing the supervised action
LOADS = 10
PRIOR = 5
TRAIN_TAPE = 1009


def correction(q, prior, fallback, can_query):
    """Local residual. A scarce credit's continuation value is applied separately.

    q contains four fitted costs and a held-out estimate of the net saving
    from querying now versus taking the best free action. The surcharge is
    the same as the supervised rule's. Never use an actual future outcome.
    """
    free = q[:3].copy()
    # Penalize a change of action, including switching between waiting and stopping.
    free += MARGIN
    if prior != risk.QUERY:
        free[prior] -= MARGIN
    action = int(free.argmin())
    if free[fallback] == free[action]:
        action = fallback
    ask = None
    if can_query:
        # Anchor the cross-fitted saving at the best free action. Subtract
        # the local change penalty when asking would override the prior.
        query = min(q[:3]) - q[4] + (MARGIN if prior != risk.QUERY else 0)
        gain = round(float(free[action] - query), 6)
        if gain > 0 or (gain == 0 and prior == risk.QUERY):
            ask = gain
    return Bid("CAW"[action], ask)


def make_worker(models, rules):
    sl, voi = rules["risk_sl"], rules["risk_voi"]
    index = risk.PENALTIES.index(risk.RULES[sl].penalty)

    @lru_cache(maxsize=32768)
    def offers(signals, paid):
        tick = len(signals) - 1
        replies = dict(paid)
        codes = risk._key(signals, replies, tick)
        q = models[tick, tuple(replies)].predict(codes).reshape(1, len(risk.PENALTIES), 5)
        can_query = len(paid) < 2 and tick not in replies
        blocked = risk.choices(q, tick, PRICES, can_query=False)[0]
        allowed = risk.choices(q, tick, PRICES, can_query=True)[0] if can_query else blocked
        # No threshold tuning on the evaluation days. Reuse the old rule grid.
        prior, fallback = int(allowed[sl]), int(blocked[sl])
        costs = q[0, index]
        urgency = min(costs[:2])
        common = correction(costs, prior, fallback, can_query)
        return {
            "risk_sl": Bid("CAW"[fallback], 1 if prior == risk.QUERY else None),
            "priority_sl": Bid("CAW"[fallback], urgency if prior == risk.QUERY else None),
            "risk_voi": Bid("CAW"[int(blocked[voi])], 1 if allowed[voi] == risk.QUERY else None),
            "local": common,
            "residual": common,
            "veto": common if prior == risk.QUERY else Bid(common.fallback),
        }

    def decide(rule, signals, paid):
        return offers(signals, paid)[rule]

    return decide


def demand(validation, task, seed, decide):
    """Calibrate demand on earlier, separate arrivals without capacity censoring."""
    for queue in queues(validation):
        series = []

        def see(now, load, bids):
            series.append((load, bids[:2]))

        for _ in replay(queue, task, TRAIN_TAPE + seed, "open", "local", decide,
                        observe=see, protect=False):
            pass
        for (load, bids), (nxt, _) in zip(series, series[1:]):
            yield load, nxt, bids


def continuation(samples, bucket):
    """Learn post-allocation values by backward induction over the UTC day.

    Estimate the next observed pressure and within-tick bid distributions
    conditional on load. The exogenous demand approximation treats future
    pressure as independent of how today's marginal token is allocated.
    """
    capacity, _ = bucket
    counts = np.zeros((LOADS, LOADS))
    histogram = Counter()
    for load, nxt, offers in samples:
        counts[load, nxt] += 1
        histogram[load, tuple(offers[:capacity])] += 1
    if not histogram:
        raise ValueError("Empty capacity training set")
    total = counts.sum()
    mass = counts.sum(axis=1)
    transition = (counts + PRIOR * counts.sum(axis=0) / total) / (mass[:, None] + PRIOR)
    # Average each feasible maximum over the observed bid sets, including idle ticks.
    load = np.array([i for i, _ in histogram])
    weights = np.array(list(histogram.values()), dtype=float)
    rewards = np.full((len(histogram), capacity + 1), -np.inf)
    rewards[:, 0] = 0
    for row, (_, bids) in zip(rewards, histogram):
        row[1:len(bids) + 1] = np.cumsum(bids)
    values = np.zeros((LOADS, capacity + 1))
    future = np.zeros((LAST + 1, LOADS, capacity + 1))
    for now in range(LAST, 6, -1):
        after = [refill(bucket, now + 1, b) for b in range(capacity + 1)]
        future[now] = transition @ values[:, after]
        for b in range(capacity + 1):
            best = (rewards[:, :b + 1] + future[now, load, b::-1]).max(axis=1)
            sums = np.bincount(load, weights=weights * best, minlength=LOADS)
            values[:, b] = (sums + PRIOR * sums.sum() / total) / (mass + PRIOR)
    # Comparing differences removes a large constant shared by all spending choices.
    return (future - future[:, :, :1]).round(6).tolist()


def _digest(models):
    """Hash all fitted tables independently of dictionary order and native byte order."""
    h = sha256()
    for key, model in sorted(models.items()):
        h.update(str((key, model.k)).encode())
        for depth, level in enumerate(model.levels):
            h.update(str(depth).encode())
            for code, (count, values) in sorted(level.items()):
                h.update(str((code, count)).encode())
                h.update(np.asarray(values, dtype="<f8").tobytes())
    return h.hexdigest()


def fit(train, validation, task, seed):
    models = risk.fit_risk(train, task, seed, PRICES)
    rules, _ = risk.select(models, validation, task, PRICES)
    worker = make_worker(models, rules)
    samples = list(demand(validation, task, seed, worker))
    values = {name: continuation(samples, b) for name, b in BUCKETS.items() if b}
    stamp = dict(task=task, seed=seed, rules=rules, worker=_digest(models),
                 reserve={k: sha256(np.asarray(v, dtype="<f8").tobytes()).hexdigest()
                          for k, v in values.items()})
    return worker, values, stamp
