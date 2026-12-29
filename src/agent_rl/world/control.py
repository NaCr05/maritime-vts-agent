"""Offline fitted Q and projected dual updates for three constrained costs."""
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from math import sqrt

import numpy as np

from ..concurrent.env import BUCKETS, PRICES, Bid, queues
from ..stream import risk
from .dynamics import estimate, plan
from .limits import LIMITS
from .sim import interventions, replay

EXTRA_MISS = {"slow": 2000, "sparse": 4000}  # thousandths, only for training and selection
SHRINK = 12
MARGIN = 10
ROUNDS = 16
VALID_TAPES = (3001, 3007)
STEPS = {"slow": (6500., 7., 820.), "sparse": (5500., 7., 420.)}
HEADROOM = (.02, 1.5, .04)
PROFILES = ("tight", "medium")


class Regression:
    """Pool sparsely observed histories toward shorter observable prefixes."""

    def __init__(self, codes, depth):
        self.levels = []
        for _ in range(depth + 1):
            unique, index, count = np.unique(codes, return_inverse=True, return_counts=True)
            self.levels.append((unique, index.ravel(), count[:, None]))
            codes = codes // 128

    def fit(self, targets):
        table = []
        prior = None
        for unique, index, count in reversed(self.levels):
            sums = np.column_stack([np.bincount(index, weights=col) for col in targets.T])
            if prior is None:
                values = sums / count
            else:
                parent = prior[np.searchsorted(prefixes, unique // 128)]
                values = (sums + SHRINK * parent) / (count + SHRINK)
            table.append(dict(zip(unique.tolist(), values)))
            prior, prefixes = values, unique
        return table[::-1], values[index].min(axis=1)


class FittedQ:
    """Precompute history groups once. Each dual step re-solves the Bellman equations."""

    def __init__(self, train, task, seed):
        ids = np.random.default_rng(seed).permutation(len(train))[:len(train) * 9 // 10]
        cases = [train[i] for i in ids]
        self.miss = PRICES.miss + EXTRA_MISS[task]
        self.y = np.array([risk.target(s.minutes, task) for s in cases], dtype=float)
        self.layers = {k: Regression(c, k[0] + 1 + len(k[1]))
                       for k, c in risk.histories(cases, seed, PRICES).items()}

    def solve(self, prices):
        fp, delay, query = prices
        values, tables = {}, {}
        for key in risk.layers():
            tick, paid = key
            pos_delay = self.y * tick * PRICES.delay
            targets = np.full((len(self.y), 4), float(risk.UNAVAILABLE))
            targets[:, risk.CLEAR] = self.y * self.miss + pos_delay
            targets[:, risk.ALERT] = (1 - self.y) * (1000 + fp) + pos_delay
            for action, fee, nxt in risk._successors(tick, paid, PRICES):
                surcharge = delay if action == risk.WAIT else query
                targets[:, action] = values[nxt] + fee + surcharge
            tables[key], values[key] = self.layers[key].fit(targets)
        return tables


def worker(tables, prior):
    """Change the reference action only when its estimated saving clears the margin."""
    @lru_cache(maxsize=16384)
    def choose(signals, paid):
        tick = len(signals) - 1
        code = risk._key(signals, dict(paid), tick)
        for layer in tables[tick, tuple(t for t, _ in paid)]:
            if code in layer:
                costs = layer[code].copy()
                break
            code //= 128
        else:
            raise ValueError("Missing history backoff")
        reference = prior("risk_sl", signals, paid)
        default = risk.QUERY if reference.value is not None else "CAW".index(reference.fallback)
        costs[default] -= MARGIN
        stop = int(costs[:3].argmin())
        gain = round(float(costs[stop] - costs[risk.QUERY]), 6)
        ask = gain > 0 or (gain == 0 and default == risk.QUERY)
        return Bid("CAW"[stop], gain if ask else None)
    return choose


def _fingerprint(tables, model, plans):
    h = sha256()
    for key, levels in sorted(tables.items()):
        h.update(str(key).encode())
        for level in levels:
            h.update(np.asarray(list(level), dtype="<i8").tobytes())
            h.update(np.asarray(list(level.values()), dtype="<f8").tobytes())
    for a in (model.conditional, model.pooled, *plans):
        h.update(np.asarray(a, dtype="<f8").tobytes())
    return h.hexdigest()


def validation(groups, task, profile, decide, future, tapes=VALID_TAPES):
    """Use complete queue trajectories, without charging dual prices to evaluation."""
    n = pos = fn = fp = ticks = q = cents = 0
    for tape in tapes:
        for group in groups:
            for row in replay(group, task, tape, profile, decide, future):
                n += 1
                pos += row["target"]
                fn += int(row["target"] and not row["alert"])
                fp += int(not row["target"] and row["alert"])
                ticks += row["tick"]
                q += row["queries"]
                cents += round(100 * row["loss"])
    if not 0 < pos < n:
        raise ValueError("Validation needs both classes")
    return dict(loss=cents / (100 * n), fnr=fn / pos, fpr=fp / (n - pos),
                delay_minutes=10 * ticks / n, queries=q / n,
                objective=(10 * cents + EXTRA_MISS[task] * fn) / (1000 * n))


def measures(row):
    return row["fpr"], row["delay_minutes"], row["queries"]


def update(prices, row, task, step):
    """Projected dual ascent. Prices include each constraint's fixed scale factor."""
    gradients = (x - (cap - pad) for x, cap, pad in zip(measures(row), LIMITS[task], HEADROOM))
    return tuple(round(max(0., old + rate * grad / sqrt(step + 1)), 6)
                 for old, rate, grad in zip(prices, STEPS[task], gradients))


def rank(row, task):
    bounds = LIMITS[task]
    excess = sum(max(0., x - cap) / cap for x, cap in zip(measures(row), bounds))
    buffered = all(x <= cap - pad for x, cap, pad in zip(measures(row), bounds, HEADROOM))
    return (excess > 0, excess, not buffered, row["objective"])


@dataclass
class Policy:
    act: object
    model: object
    conditioned: np.ndarray
    exogenous: np.ndarray | None
    digest: str


def candidate(fitted, reference, training, task, seed, prices, bucket):
    tables = fitted.solve(prices)
    act = worker(tables, reference)
    model = estimate(interventions(training, act, task, seed))
    future = plan(model, bucket)
    stamp = _fingerprint(tables, model, [future])
    return Policy(act, model, future, None, stamp)


def calibrate(fitted, reference, training, valid, task, seed, profile, rounds):
    """Keep round zero as the unconstrained control and select a feasible iterate."""
    bucket = BUCKETS[profile]
    prices = (0., 0., 0.)
    history = []
    winner = base = None
    for step in range(rounds):
        current = candidate(fitted, reference, training, task, seed, prices, bucket)
        if step == 0:
            base = current
        row = validation(valid, task, profile, current.act, current.conditioned)
        history.append(dict(step=step, prices=list(prices), **row))
        if winner is None or rank(row, task) < rank(history[best], task):
            winner, best = current, step
        new = update(prices, row, task, step)
        if new == prices:
            break
        prices = new
    winner.exogenous = plan(winner.model, bucket, conditioned=False)
    digest = sha256(winner.exogenous.astype("<f8").tobytes()).hexdigest()
    stamp = dict(task=task, seed=seed, profile=profile, unconstrained=base.digest,
                 selected=winner.digest, exogenous=digest, best=best, history=history)
    return (base, winner), stamp


def fit(train, training, validation_data, reference, task, seed, rounds=ROUNDS):
    fitted = FittedQ(train, task, seed)
    training, valid = queues(training), queues(validation_data)
    policies, stamps = {}, []
    for profile in PROFILES:
        pair, stamp = calibrate(fitted, reference, training, valid, task, seed, profile, rounds)
        policies[profile] = pair
        stamps.append(stamp)
    return policies, stamps
