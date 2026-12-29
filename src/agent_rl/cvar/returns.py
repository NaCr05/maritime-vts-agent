"""Learn grant returns from matched interventions and plan future saved costs."""
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import random

import numpy as np

from ..concurrent.env import Bid, LAST, PRICES, refill
from ..stream.env import DEADLINE, bulletin, failure, inspect, target
from ..stream.policy import SIGNAL, _detail
from ..world.dynamics import LEVELS, PRIOR, estimate
from ..world.sim import interventions
from .objective import total

SHRINK = 80


@dataclass(frozen=True)
class Tape:
    signals: tuple
    replies: tuple
    y: bool
    coins: tuple


def tapes(records, task, seed, *, fault_tape=None):
    """Prepare simulated training outcomes. Only revealed prefixes go to workers."""
    rng = random.Random(seed)
    for r in records:
        signals, replies = [], []
        for t in range(DEADLINE + 1):
            block = r.minutes[10 * t:10 * (t + 1)]
            signals.append(SIGNAL[bulletin(block)])
            failed = failure(r.case_id, t, 2000 + seed if fault_tape is None else fault_tape, PRICES)
            replies.append(0 if failed else _detail(inspect(block)))
        yield Tape(tuple(signals), tuple(replies), target(r.minutes, task),
                   tuple(rng.randrange(2) for _ in signals))


def finish(tape, worker, tick, paid):
    """Free continuation value in a training trajectory, including the current decision."""
    while tick <= DEADLINE:
        action = worker(tape.signals[:tick + 1], paid).fallback
        if action in ("A", "C"):
            return action, tick, len(paid)
        if action != "W":
            break
        tick += 1
    raise ValueError("Invalid free continuation")


def feature(signals, paid, offer):
    """Bucket only pre-query observables. Time to deadline and urgency affect the return."""
    return (len(signals) - 1, signals[-1], len(paid), offer.fallback,
            sum(offer.value >= b for b in (25, 75, 175, 400)))


def branches(tape, worker):
    """Evaluate both action prefixes on a common trajectory, then roll in one.

    Giving a token now vs denying it is measured to settlement with no later
    grants in either branch. Re-evaluating this potential at each actual grant
    makes the realized savings telescope, including a possible second grant.
    """
    paid = ()
    for t, coin in enumerate(tape.coins):
        signals = tape.signals[:t + 1]
        bid = worker(signals, paid)
        if bid.value is not None:
            new = (*paid, (t, tape.replies[t]))
            yield (feature(signals, paid, bid), bid.value, finish(tape, worker, t, paid),
                   finish(tape, worker, t, new))
            if coin:
                paid = new
                bid = worker(signals, paid)
        if bid.fallback != "W":
            break


def fit_returns(tapes, worker, task, prices):
    sums = defaultdict(float)
    counts = defaultdict(int)
    for tape in tapes:
        for key, bid, denied, granted in branches(tape, worker):
            realized = (total(task, tape.y, *denied, prices)
                        - total(task, tape.y, *granted, prices))
            sums[key] += realized - bid
            counts[key] += 1
    return {k: round(float(v) / (counts[k] + SHRINK), 6) for k, v in sums.items()}


def diagnostic(traces, worker, correction, task, prices):
    """Matched post-replay scoring. No decisions use these counterfactual labels."""
    n = 0
    sums = [0.] * 6
    for tape in traces:
        for key, bid, denied, granted in branches(tape, worker):
            actual = total(task, tape.y, *denied, prices) - total(task, tape.y, *granted, prices)
            predicted = bid + correction.get(key, 0.)
            n += 1
            for i, value in enumerate((bid, predicted)):
                error = (value - actual) / 1000
                sums[i] += abs(error)
                sums[i + 2] += error ** 2
                sums[i + 4] += int((value > 0) == (actual > 0))
    names = ("raw_mae", "task_mae", "raw_mse", "task_mse", "raw_sign", "task_sign")
    return dict(events=n, **{k: float(v / n) if n else None for k, v in zip(names, sums)})


def adjust(worker, corrections):
    """Use a locally predicted grant advantage. Never expose a future response."""
    @lru_cache(maxsize=16384)
    def act(signals, paid):
        bid = worker(signals, paid)
        if bid.value is None:
            return bid
        gain = round(bid.value + corrections.get(feature(signals, paid, bid), 0.), 6)
        return Bid(bid.fallback, gain if gain > 0 else None)
    return act


def plan(model, bucket):
    """Maximize expected cumulative task savings on the joint UTC clock.

    For each action j, integrate the next value over its fitted load transition
    at the deterministic post-refill balance. The simulator minimizes a cost,
    so the continuation sent to the auction is the negative future return.
    """
    cap, _ = bucket
    hist = model.histogram
    z = np.array([s for s, _ in hist])
    d = np.array([min(2, len(bids)) for _, bids in hist])
    weights = np.array(list(hist.values()), dtype=float)
    mass = np.bincount(z, weights=weights, minlength=LEVELS)
    cost = np.full((len(hist), cap + 1), np.inf)
    cost[:, 0] = 0.
    for i, (_, bids) in enumerate(hist):
        for j, value in enumerate(bids[:cap], 1):
            cost[i, j] = cost[i, j - 1] - value

    future = np.zeros((LAST + 1, LEVELS, 3, cap + 1, cap + 1))
    v = np.zeros((LEVELS, cap + 1))
    for now in range(LAST, 6, -1):
        expected = model.conditional @ v
        for b in range(cap + 1):
            f = future[now, :, :, b]
            for j in range(b + 1):
                f[:, :, j] = expected[:, :, j, refill(bucket, now + 1, b - j)]
            best = (cost[:, :b + 1] + f[z, d, :b + 1]).min(axis=1)
            sums = np.bincount(z, weights=weights * best, minlength=LEVELS)
            v[:, b] = (sums + PRIOR * sums.sum() / weights.sum()) / (mass + PRIOR)
    return np.round(future, 6)


def dynamics(groups, worker, task, seed):
    return estimate(interventions(groups, worker, task, seed))


def fingerprint(tables, correction, transitions, plans):
    h = sha256()
    for key, levels in sorted(tables.items()):
        h.update(str(key).encode())
        for level in levels:
            h.update(np.asarray(list(level), dtype="<i8").tobytes())
            h.update(np.asarray(list(level.values()), dtype="<f8").tobytes())
    h.update(repr(sorted(correction.items())).encode())
    for a in (transitions.conditional, *plans):
        h.update(np.asarray(a, dtype="<f8").tobytes())
    return h.hexdigest()
