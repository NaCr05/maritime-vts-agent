"""Learn distinct early-clear and early-alert rules from observed waits only."""
from collections import defaultdict
from dataclasses import replace
from functools import lru_cache
from math import sqrt
from random import Random

from ..concurrent.env import PRICES
from ..listwise.stopping import key, SUPPORT
from ..preference import desk, learning
from ..stream.env import DEADLINE, SETTLEMENT, terminal_cost

# Upper limits on the risk of introducing an error the continuation avoided.
CLEAR = (0., .01, .03)
ALERT = (0., .06, .15)
Z = 1.645


def upper(errors, n):
    """One-sided Wilson score, used for shrinkage rather than a guarantee."""
    if not 0 <= errors <= n or n <= 0:
        raise ValueError("Invalid support")
    p = errors / n
    return (p + Z**2 / (2 * n) + Z * sqrt((p * (1 - p) + Z**2 / (4 * n)) / n)) / (1 + Z**2 / n)


def samples(group, task, profile, worker, seed, index):
    q = desk.Desk(group, profile, task, seed + 20700 + index, worker)
    rng = Random(21700 + seed + index)
    done = []
    for _ in range(desk.START, desk.LAST + 1):
        q.advance()
        done.extend(q.step(learning.behavior(q, rng.random())))
    q.check()
    for ship in done:
        row = ship.settle(task, ship.record.arrival + SETTLEMENT)
        y, end = row["target"], row["tick"]
        final = terminal_cost(PRICES, end, y, row["alert"])
        for tick in range(1, end):
            signals = ship.signals[:tick + 1]
            paid = tuple(p for p in ship.paid if p[0] <= tick)
            c = worker(signals, paid)
            now = c.stop == "A"
            immediate = terminal_cost(PRICES, tick, y, now)
            gain = (final - immediate + PRICES.wait * (end - tick)) / 1000
            yield key(signals, paid, c), gain, int(now != y and row["alert"] == y)


def estimate(observations):
    bins = defaultdict(list)
    for k, gain, harm in observations:
        bins[k].append((gain, harm))
    table = {}
    for k, values in bins.items():
        n = len(values)
        if n >= SUPPORT:
            mean = sum(v for v, _ in values) / n
            se = sqrt(sum((v - mean)**2 for v, _ in values) / (n * (n - 1)))
            errors = sum(err for _, err in values)
            table[k] = (n, errors, round(upper(errors, n), 8), round((mean - se) * n / (n + SUPPORT), 8))
    return table, sum(map(len, bins.values()))


def fit(training, task, profile, worker, seed):
    return estimate(row for i, group in enumerate(training)
                    for row in samples(group, task, profile, worker, seed, i))


def wrap(worker, table, clear, alert):
    if clear not in CLEAR or alert not in ALERT:
        raise ValueError("Unknown risk ceiling")

    @lru_cache(maxsize=16384)
    def gated(signals, paid):
        c = worker(signals, paid)
        if c.fallback == "W" and 1 < len(signals) <= DEADLINE:
            item = table.get(key(signals, paid, c))
            limit = alert if c.stop == "A" else clear
            if item and limit and item[0] >= SUPPORT and item[2] <= limit and item[3] > 0:
                return replace(c, fallback=c.stop)
        return c
    return gated
