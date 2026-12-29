"""Paired query labels, a calibrated success model and conditional amounts."""
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
from math import sqrt
import random

from ..cvar.returns import finish, tapes
from .policy import episode

PSEUDO = 24
CALIBRATION_WEIGHT = 60
BINS = (0.01, .025, .05, .10, .20, .35, .50, .65, .80)
CUTS = (-300, -100, -25, 0, 25, 75, 175, 400)
ROLL_IN = 16


def traces(records, task, seed, *, fault_tape=None):
    """Keep support for late first queries under realistic sparse prior grants."""
    rng = random.Random(9000 + seed)
    for tape in tapes(records, task, seed, fault_tape=fault_tape):
        yield replace(tape, coins=tuple(rng.randrange(ROLL_IN) == 0 for _ in tape.signals))


def features(signals, paid, choice):
    """Nested cells end with details from earlier paid replies only."""
    return (bisect_right(CUTS, choice.raw), len(signals) - 1, choice.fallback,
            signals[-1], len(paid), signals[-3:-1], paid)


def pairs(traces, act, task, prices, flat):
    """Include abstentions as well as requests, under common-random-number forks.

    An independent draw chooses the roll-in action when buying is legal.
    Each branch takes the corresponding response, then no further grants.
    """
    for tape in traces:
        paid = ()
        for tick, coin in enumerate(tape.coins):
            signals = tape.signals[:tick + 1]
            c = act(signals, paid)
            if c.raw is not None:
                after = (*paid, (tick, tape.replies[tick]))
                free = finish(tape, act, tick, paid)
                buy = finish(tape, act, tick, after)
                y = (episode(task, tape.y, free, prices, flat)
                     - episode(task, tape.y, buy, prices, flat))
                yield features(signals, paid, c), c.raw, round(float(y), 6)
                if coin:
                    paid = after
                    c = act(signals, paid)
            if c.fallback != "W":
                break


@dataclass(frozen=True)
class Stats:
    probability: float
    benefit: float   # conditional on a strictly positive net return
    harm: float      # absolute loss conditional on non-positive return
    direct: float    # single-stage mean over all training outcomes

    def value(self):
        return self.probability * self.benefit - (1. - self.probability) * self.harm


def _pool(rows):
    counts = defaultdict(lambda: [0, 0, 0., 0.])
    for key, _, y in rows:
        for depth in range(len(key) + 1):
            cell = counts[key[:depth]]
            cell[0] += 1
            cell[1] += int(y > 0)
            cell[2] += max(y, 0.)
            cell[3] += max(-y, 0.)
    if not counts:
        raise ValueError("Missing training branches")
    cells = {}
    for key in sorted(counts, key=len):
        n, hits, pos, neg = counts[key]
        prior = cells[key[:-1]] if key else Stats(0., 0., 0., 0.)
        w = PSEUDO if key else 0
        cells[key] = Stats(
            (hits + w * prior.probability) / (n + w),
            (pos + w * prior.benefit) / max(1, hits + w),
            (neg + w * prior.harm) / max(1, n - hits + w),
            (pos - neg + w * prior.direct) / (n + w))
    return cells


def _lookup(cells, key):
    while key not in cells:
        key = key[:-1]
    return cells[key]


@dataclass
class Head:
    cells: dict
    calibration: dict

    def predict(self, key):
        obs = _lookup(self.cells, key)
        n, successes = self.calibration.get(bisect_right(BINS, obs.probability), (0, 0))
        p = (successes + CALIBRATION_WEIGHT * obs.probability) / (n + CALIBRATION_WEIGHT)
        return replace(obs, probability=p)


def fit(train, calibration):
    cells = _pool(train)
    bins = defaultdict(lambda: [0, 0])
    for key, _, y in calibration:
        band = bisect_right(BINS, _lookup(cells, key).probability)
        bins[band][0] += 1
        bins[band][1] += int(y > 0)
    if not bins:
        raise ValueError("Missing calibration branches")
    return Head(cells, dict(bins))


def adjust(act, head, *, direct=False):
    @lru_cache(maxsize=16384)
    def choose(signals, paid):
        c = act(signals, paid)
        if c.raw is None:
            return c
        s = head.predict(features(signals, paid, c))
        amount = round(s.direct if direct else s.value(), 6)
        return replace(c, value=amount if amount > 0 else None)
    return choose


def diagnose(head, rows):
    """After evaluation only. Use identical legal states for both regressors."""
    n = positive = brier = 0
    totals = {k: [0, 0, 0., 0., 0.] for k in ("direct", "two_stage")}
    for key, _, y in rows:
        s = head.predict(key)
        n += 1
        positive += int(y > 0)
        brier += (s.probability - int(y > 0)) ** 2
        for name, value in (("direct", s.direct), ("two_stage", s.value())):
            a = totals[name]
            a[0] += int(value > 0)
            a[1] += int(value > 0 and y > 0)
            a[2] += abs(value - y) / 1000
            a[3] += ((value - y) / 1000) ** 2
            a[4] += (y / 1000 if value > 0 else 0.)
    for name, (asked, hits, error, squared, net) in totals.items():
        yield dict(head=name, events=n, positive=positive, offers=asked, useful=hits,
                   mae=error / n, rmse=sqrt(squared / n), net=net,
                   brier=brier / n if name == "two_stage" else None)
