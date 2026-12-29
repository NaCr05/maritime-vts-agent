"""Learn when to exercise a worker's existing stop decision, using train days only."""
from collections import defaultdict
from dataclasses import replace
from functools import lru_cache
from math import sqrt
from random import Random

from ..concurrent.env import PRICES
from ..preference import desk, learning
from ..stream.env import DEADLINE, SETTLEMENT, terminal_cost

SUPPORT = 24
# Unit is one false alarm. Thresholds are calibrated on validation only.
CUTS = (0., .025, .06, .12)
EXPLORATION_CUT = .025
TIME_PRICE = .02


def key(signals, paid, choice):
    # Paid histories are sparse. Pool by the latest reply, preserving failure
    # vs absence and using a coarser evidence class for successful reports.
    reply = paid[-1][1] if paid else None
    evidence = -1 if reply is None else int(reply > 0) + int(reply >= 37)
    return (len(signals), signals[-3:], choice.stop, evidence)


def pairs(group, task, profile, worker, seed, index):
    """Observe the continuation of each actual wait under the roll-in policy."""
    q = desk.Desk(group, profile, task, seed + 20700 + index, worker)
    rng = Random(21700 + seed + index)
    done = []
    for _ in range(desk.START, desk.LAST + 1):
        q.advance()
        done.extend(q.step(learning.behavior(q, rng.random())))
    q.check()
    for w in done:
        row = w.settle(task, w.record.arrival + SETTLEMENT)
        y, end = row["target"], row["tick"]
        # The only alternative considered is committing now to the prefix
        # worker's alert/clear. Later query fees cancel at the desk level.
        final = terminal_cost(PRICES, end, y, row["alert"])
        for t in range(1, end):
            prefix = w.signals[:t + 1]
            paid = tuple(p for p in w.paid if p[0] <= t)
            c = worker(prefix, paid)
            instant = terminal_cost(PRICES, t, y, c.stop == "A")
            delta = (final - instant + PRICES.wait * (end - t)) / 1000
            yield key(prefix, paid, c), delta + TIME_PRICE * (end - t)


def fit(training, task, profile, worker, seed):
    bins = defaultdict(list)
    for i, group in enumerate(training):
        for k, gain in pairs(group, task, profile, worker, seed, i):
            bins[k].append(gain)
    scores = {}
    for k, xs in bins.items():
        n = len(xs)
        if n >= SUPPORT:
            mean = sum(xs) / n
            se = sqrt(sum((x - mean) ** 2 for x in xs) / (n * (n - 1)))
            scores[k] = round((mean - se) * n / (n + SUPPORT), 7)
    return scores, sum(map(len, bins.values()))


def wrap(worker, scores, cut):
    """Apply to the no-query fallback and re-evaluate after a paid response."""
    @lru_cache(maxsize=16384)
    def gated(signals, paid):
        c = worker(signals, paid)
        if (c.fallback == "W" and 1 < len(signals) <= DEADLINE
                and scores.get(key(signals, paid, c), -float("inf")) > cut):
            return replace(c, fallback=c.stop)
        return c
    return gated


def replay(group, profile, task, tape, base, policy, gate=None):
    worker = gate if gate is not None else base
    q = desk.Desk(group, profile, task, tape, worker)
    pending = [[] for _ in range(desk.END + 1)]
    rows, mandatory, exits = [], 0, 0
    for now in range(desk.START, desk.END + 1):
        for w in pending[now]:
            rows.append(w.settle(task, now))
        if now <= desk.LAST:
            q.advance()
            mandatory += q.required
            action = q.actions[0] if len(q.actions) == 1 else policy(q.observe())
            for w in q.step(action):
                # Count explicit overrides, not terminations solely due to
                # the waiting cap. Some overrides can coincide with that cap.
                if gate is not None and base(w.signals, w.paid).fallback == "W":
                    exits += int(gate(w.signals, w.paid).fallback != "W")
                pending[w.record.arrival + SETTLEMENT].append(w)
    q.check()
    if (len(rows) != len(group) or sum(r["queries"] for r in rows) != q.quota
            or sum(r["tick"] for r in rows) != q.waits):
        raise ValueError("Incomplete day or unbalanced ledger")
    return rows, dict(quota=q.quota, mandatory=mandatory, exits=exits)
